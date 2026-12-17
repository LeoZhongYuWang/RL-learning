"""RM75 统一强化学习环境：集中定义 21 维点到达、28 维历史兼容与 31 维方向到达任务。

坐标系与物理量约定：
- 关节角 q / 参考角 q_target：7 维（joint_1..joint_7），单位 rad；
- 关节速度 qd：7 维，单位 rad/s；
- 末端位置 ee / 目标位置 goal：3 维，基座/世界坐标系，单位 m（目标固定高度 z=0.2905 m）；
- 工具切入方向：ee_site 局部 +Z 轴在世界系下的单位向量，默认目标方向 [0, 0, -1]；
- 归一化动作 action：7 维，范围 [-1, 1]，按 action_scale=0.02 rad 映射为位置参考增量；
- 观测布局：
  * 21 维点任务（RM75-v0）：q(7) + qd(7) + ee(3) + goal(3) + collision(1)；
  * 28 维历史点任务（LegacyRM75ObservationEnv）：q(7) + qd(7) + (q_target-q)(7) + ee(3) + goal(3) + collision(1)；
  * 31 维方向任务（RM75Direction-v0）：28 维基础观测 + (goal_dir - ee_dir)(3)。
"""

from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path

import gymnasium as gym
import numpy as np

from src.simulation.collision import (
    RM75CollisionModel,
    build_collision_model,
    check_collision,
    contact_pair_kind,
)
from src.simulation.controller import (
    apply_action_delta,
    apply_position_ctrl,
    axis_alignment_rotvec,
    capture_sim_state,
    ee_approach_direction,
    ee_pos,
    randomize_table_friction,
    restore_sim_state,
    solve_direction_ik,
    solve_position_ik,
    step_simulation,
)
from src.simulation.scene import (
    DEFAULT_HOME_Q,
    DEFAULT_START_POS,
    RM75_SCENE_XML,
    build_rm75_scene,
    update_visualization_sites,
)

import mujoco as mj


# ==================== 1. 任务常量与默认配置 ====================

RM75_NQ = 7
RM75_NU = 7
RM75_HORIZON = 1024
RM75_SUBSTEPS = 10
RM75_ACTION_SCALE = 0.02
RM75_GOAL_Z = 0.2905
RM75_IK_TOLERANCE = 0.005

DEFAULT_GOAL_DIRECTION = np.array([0.0, 0.0, -1.0], dtype=np.float64)
DEFAULT_FIXED_GOAL = np.array([-0.4, 0.0, 0.1405 + 0.15], dtype=np.float64)
POINT_TARGET_BOX = np.array([-0.50, -0.35, -0.30, 0.30], dtype=np.float64)
DIRECTION_TARGET_BOX = np.array([-0.40, -0.35, -0.15, 0.15], dtype=np.float64)


def build_reward_cfg(
    *,
    dist_success_thresh: float = 0.05,
    collision_penalty: float = 75.0,
    require_direction: bool = False,
) -> dict[str, float | int]:
    """根据任务模式构造 RM75 奖励与成功判定超参数字典。"""
    return {
        "dist_success_thresh": float(dist_success_thresh),
        "direction_success_thresh": math.radians(15.0),
        "direction_hold_steps": 5,
        "direction_gate_distance": 0.20,
        "direction_gate_width": 0.15,
        "direction_progress_scale": 6.0,
        "direction_cost_weight": 0.05 if require_direction else 0.0,
        "time_penalty": 0.01,
        "timeout_penalty": 10.0,
        "collision_penalty": float(collision_penalty),
        "success_bonus": 100.0,
        "progress_scale": 50,
        "dist_weight": 0.5 if require_direction else 0.20,
    }


# ==================== 2. 脱离环境实例的观测、方向与奖励纯函数 ====================

def compute_direction_error(
    current_direction: np.ndarray,
    goal_direction: np.ndarray,
) -> np.ndarray:
    """计算目标切入方向与当前工具轴方向的 3 维向量差。"""
    return np.asarray(goal_direction, dtype=np.float64) - np.asarray(
        current_direction, dtype=np.float64
    )


def compute_direction_angle(
    current_direction: np.ndarray,
    goal_direction: np.ndarray,
) -> float:
    """计算当前工具轴方向与目标方向之间的无符号夹角（弧度）。"""
    alignment = float(
        np.dot(
            np.asarray(current_direction, dtype=np.float64),
            np.asarray(goal_direction, dtype=np.float64),
        )
    )
    return float(np.arccos(np.clip(alignment, -1.0, 1.0)))


def compute_direction_gate(
    dist: float | None,
    *,
    gate_distance: float = 0.20,
    gate_width: float = 0.15,
) -> float:
    """计算方向奖励的距离连续门控系数（20 cm 外为 0，5 cm 内为 1）。"""
    if dist is None:
        return 0.0
    return float(np.clip((gate_distance - float(dist)) / gate_width, 0.0, 1.0))


def compute_direction_progress(
    prev_angle: float | None,
    direction_angle: float | None,
    prev_dist: float | None,
    dist: float | None,
    *,
    cfg: dict[str, float | int],
    require_direction: bool,
) -> float:
    """计算带距离门控的方向角误差差分进度奖励。"""
    if (
        not require_direction
        or prev_angle is None
        or direction_angle is None
        or prev_dist is None
        or dist is None
    ):
        return 0.0
    outer = float(cfg["direction_gate_distance"])
    width = float(cfg["direction_gate_width"])
    previous_error = (
        compute_direction_gate(prev_dist, gate_distance=outer, gate_width=width)
        * float(prev_angle)
        / math.pi
    )
    current_error = (
        compute_direction_gate(dist, gate_distance=outer, gate_width=width)
        * float(direction_angle)
        / math.pi
    )
    return float(cfg["direction_progress_scale"]) * (
        previous_error - current_error
    )


def encode_rm75_obs(
    q: np.ndarray,
    qd: np.ndarray,
    ee: np.ndarray,
    goal: np.ndarray | None,
    collided: bool | float,
    *,
    q_target: np.ndarray | None = None,
    direction_error: np.ndarray | None = None,
    include_tracking_error: bool = False,
    include_direction: bool = False,
) -> np.ndarray:
    """按 21 维点任务、28 维历史兼容或 31 维方向任务格式编码观测向量。"""
    q_vec = np.asarray(q, dtype=np.float64)
    qd_vec = np.asarray(qd, dtype=np.float64)
    ee_vec = np.asarray(ee, dtype=np.float64)
    goal_vec = (
        np.asarray(goal, dtype=np.float64)
        if goal is not None
        else np.zeros(3, dtype=np.float64)
    )
    coll_vec = np.array([float(collided)], dtype=np.float64)

    base_obs = np.concatenate([q_vec, qd_vec, ee_vec, goal_vec, coll_vec]).astype(
        np.float32
    )
    if not include_tracking_error and not include_direction:
        return base_obs

    nq = q_vec.shape[0]
    tracking_error = (
        np.zeros(nq, dtype=np.float64)
        if q_target is None
        else np.asarray(q_target, dtype=np.float64) - q_vec
    )
    split = 2 * nq
    parts = [base_obs[:split], tracking_error, base_obs[split:]]
    if include_direction:
        if direction_error is None:
            raise ValueError("direction_error is required when include_direction=True")
        parts.append(np.asarray(direction_error, dtype=np.float64))
    return np.concatenate(parts).astype(np.float32)


def compute_rm75_reward(
    dist: float | None,
    prev_dist: float | None,
    collided: bool,
    success: bool,
    *,
    cfg: dict[str, float | int],
    require_direction: bool = False,
    timed_out: bool = False,
    direction_progress: float = 0.0,
    direction_angle: float | None = None,
) -> tuple[float, dict[str, float]]:
    """计算 RM75 单步总奖励及各项分项字典。"""
    progress = 0.0
    if (
        dist is not None
        and prev_dist is not None
        and (require_direction or prev_dist != 0.0)
    ):
        progress = cfg["progress_scale"] * (prev_dist - dist)

    dist_penalty = 0.0
    if dist is not None:
        dist_penalty = -cfg["dist_weight"] * dist

    direction_cost = 0.0
    if require_direction and direction_angle is not None:
        gate = compute_direction_gate(
            dist,
            gate_distance=float(cfg["direction_gate_distance"]),
            gate_width=float(cfg["direction_gate_width"]),
        )
        direction_cost = (
            -cfg["direction_cost_weight"] * gate * float(direction_angle) / math.pi
        )

    reward = 0.0
    reward += progress
    reward += dist_penalty
    reward -= cfg["time_penalty"]
    reward += direction_progress
    reward += direction_cost

    collision_reward = 0.0
    if collided:
        collision_reward = -cfg["collision_penalty"]
        reward += collision_reward

    success_reward = 0.0
    if success:
        success_reward = cfg["success_bonus"]
        reward += success_reward

    timeout_reward = 0.0
    if timed_out:
        timeout_reward = -cfg["timeout_penalty"]
        reward += timeout_reward

    components = {
        "progress": progress,
        "dist_penalty": dist_penalty,
        "time": -cfg["time_penalty"],
        "direction_progress": direction_progress,
        "direction_cost": direction_cost,
        "collision": collision_reward,
        "success": success_reward,
        "timeout": timeout_reward,
    }
    return reward, components


# ==================== 3. RM75 核心强化学习任务环境 ====================

class RM75P2PEnv(gym.Env):
    """RM75 七轴单臂强化学习环境：支持 21 维点到达与 31 维向下切入方向到达任务。"""

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    # ---------- 3.1 初始化与空间定义 ----------

    def __init__(
        self,
        render_mode=None,
        seed: int = 0,
        target_mode: str = "random",
        target_pos: list | tuple | np.ndarray | None = None,
        collision_penalty: float = 75.0,
        dist_success_thresh: float = 0.05,
        require_direction: bool = False,
        near_start_probability: float = 0.0,
        scene_xml: Path = RM75_SCENE_XML,
    ):
        """初始化 RM75 场景、观测/动作空间、奖励配置与 IK 探测资源。"""
        super().__init__()
        if collision_penalty < 0.0:
            raise ValueError("collision_penalty must be non-negative")
        if not np.isfinite(dist_success_thresh) or dist_success_thresh <= 0.0:
            raise ValueError("dist_success_thresh must be finite and positive")

        self.nq = RM75_NQ
        self.nu = RM75_NU
        self.render_mode = render_mode
        self.rng = np.random.default_rng(seed)
        self.horizon = RM75_HORIZON
        self.step_i = 0
        self.require_direction = bool(require_direction)
        self.near_start_probability = float(near_start_probability)
        if not np.isfinite(self.near_start_probability) or not (
            0.0 <= self.near_start_probability <= 1.0
        ):
            raise ValueError("near_start_probability must be in [0, 1]")
        if self.near_start_probability > 0.0 and not self.require_direction:
            raise ValueError("near starts require the direction task")

        self.near_start = False
        self.near_start_requested = False
        self.arrival_prefix_steps = 0
        self.goal_direction = DEFAULT_GOAL_DIRECTION.copy()

        self.action_scale = np.full(self.nu, RM75_ACTION_SCALE, dtype=np.float64)
        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(self.nu,), dtype=np.float32
        )

        obs_dim = 2 * self.nq + 3 + 3 + 1
        if self.require_direction:
            obs_dim += self.nq + 3
        obs_high = np.full(obs_dim, np.inf, dtype=np.float32)
        self.observation_space = gym.spaces.Box(
            -obs_high, obs_high, dtype=np.float32
        )

        self.viewer = None
        self.substeps = RM75_SUBSTEPS
        self.start_pos: np.ndarray | None = None
        self.goal_pos: np.ndarray | None = None
        self.viewer_failed = False
        self._viewer_builtin = False
        self.ctrl_mode = os.getenv("RM75_CTRL_MODE", "position")
        if self.ctrl_mode != "position":
            raise ValueError(
                "RM75 currently supports only position actuators; "
                f"got RM75_CTRL_MODE={self.ctrl_mode!r}"
            )
        self.debug = os.getenv("RM75_DEBUG", "0") == "1"
        self._once_logged = False

        self.prev_dist = 0.0
        self.prev_direction_angle: float | None = None
        self.direction_hold_steps = 0
        self.position_reached = False
        self.direction_reached = False
        self.angle_reached = False
        self.min_direction_angle_at_position_deg = 180.0
        self.q_target: np.ndarray | None = None
        self.use_ik_init = os.getenv("RM75_USE_IK", "1") == "1"
        self.ik_tolerance = RM75_IK_TOLERANCE

        self.approach_axis = os.getenv("RM75_APPROACH_AXIS", "z")
        if self.approach_axis not in {"x", "y", "z", "-x", "-y", "-z"}:
            raise ValueError(
                "RM75_APPROACH_AXIS must be x, y, z, -x, -y, or -z"
            )
        self.reward_cfg = build_reward_cfg(
            dist_success_thresh=dist_success_thresh,
            collision_penalty=collision_penalty,
            require_direction=self.require_direction,
        )

        self.scene_xml = Path(scene_xml)
        self._build_scene_and_model()

        self.target_mode = str(target_mode).lower().strip()
        if self.target_mode not in {"random", "fixed", "none"}:
            raise ValueError("target_mode must be one of: random, fixed, none")
        self.target_pos_cli = target_pos
        self.target_region = "none"
        self.target_random_box = (
            DIRECTION_TARGET_BOX.copy()
            if self.require_direction
            else POINT_TARGET_BOX.copy()
        )

    def _build_scene_and_model(self) -> None:
        """委托仿真层装配模型、碰撞规则与独立目标可达性探测数据。"""
        scene = build_rm75_scene(
            self.scene_xml, require_direction=self.require_direction
        )
        self.scene = scene
        self.model = scene.model
        self.data = scene.data
        self.ee_site_name = scene.ee_site_name
        self.geom_name2id = scene.geom_name2id
        self.site_name2id = scene.site_name2id
        self.ee_sid = scene.ee_sid
        self.start_sid = scene.start_sid
        self.goal_sid = scene.goal_sid
        self.goal_direction_sid = scene.goal_direction_sid
        self.table_names = scene.table_names
        self.active_table = None
        self.table_geom_ids = scene.table_geom_ids
        self.floor_geom_id = scene.floor_geom_id

        self.collision_model: RM75CollisionModel = build_collision_model(
            self.model,
            table_geom_ids=self.table_geom_ids,
            floor_geom_id=self.floor_geom_id,
        )
        self.robot_geom_ids = set(self.collision_model.robot_geom_ids)
        self.base_geom_ids = set(self.collision_model.base_geom_ids)
        self.allowed_adjacent_robot_geom_pairs = set(
            self.collision_model.allowed_adjacent_robot_geom_pairs
        )

        self._goal_ik_data = mj.MjData(self.model)
        self._goal_ik_seeds = np.tile(DEFAULT_HOME_Q, (3, 1))
        self._goal_ik_seeds[1, 0] = 2.5
        self._goal_ik_seeds[2, 0] = -2.5
        ranges = self.model.jnt_range[: self.nq]
        self._goal_ik_seeds = np.clip(
            self._goal_ik_seeds, ranges[:, 0], ranges[:, 1]
        )

        if self.debug and not self._once_logged:
            print(
                f"[ENV] ee_site_name='{self.ee_site_name}', ee_sid={self.ee_sid}"
            )
            print(
                f"[ENV] joints={self.nq}, actuators={self.nu}, ctrl_mode={self.ctrl_mode}"
            )
            self._once_logged = True

    # ---------- 3.2 目标采样与近处起点初始化 ----------

    def _sample_random_goal(self) -> tuple[np.ndarray, str]:
        """在目标盒内均匀采样，仅接受通过无碰撞 IK 检验的目标点。"""
        xmin, xmax, ymin, ymax = self.target_random_box.tolist()
        x_low, x_high = min(xmin, xmax), max(xmin, xmax)
        y_low, y_high = min(ymin, ymax), max(ymin, ymax)

        for _ in range(50):
            goal = np.array(
                [
                    self.rng.uniform(x_low, x_high),
                    self.rng.uniform(y_low, y_high),
                    RM75_GOAL_Z,
                ],
                dtype=np.float64,
            )
            if self._is_goal_reachable(goal):
                return goal, "uniform"

        raise RuntimeError(
            "No IK-verified collision-free goal found after 50 candidates. "
            "Check the target box, IK seeds, and collision model."
        )

    def _is_goal_reachable(self, goal: np.ndarray) -> bool:
        """在不改动主仿真状态的前提下校验目标点存在无碰撞且限位内 IK 解。"""
        goal = np.asarray(goal, dtype=np.float64)
        if goal.shape != (3,) or not np.all(np.isfinite(goal)):
            return False

        data = self._goal_ik_data
        ranges = self.model.jnt_range[: self.nq]
        for seed in self._goal_ik_seeds:
            mj.mj_resetData(self.model, data)
            try:
                q = self._solve_ik(goal, seed, data=data)
            except np.linalg.LinAlgError:
                continue
            if q is None:
                continue
            q = np.asarray(q, dtype=np.float64)
            if q.shape != (self.nq,) or not np.all(np.isfinite(q)):
                continue
            if np.any(q < ranges[:, 0]) or np.any(q > ranges[:, 1]):
                continue

            data.qpos[: self.nq] = q
            data.qvel[:] = 0.0
            if self._check_collision(data=data):
                continue
            error = np.linalg.norm(data.site_xpos[self.ee_sid] - goal)
            if error < self.ik_tolerance:
                return True
        return False

    def _reset_near_goal(self) -> bool:
        """为方向任务构造未达标但临近目标的 IK 起点，失败时无损回滚。"""
        saved = capture_sim_state(self.model, self.data)
        reference = self.q_target.copy()
        goal_direction = self.goal_direction.copy()
        for _ in range(8):
            radius = self.rng.uniform(0.045, 0.055)
            height = self.rng.uniform(0.03, 0.04)
            azimuth = self.rng.uniform(-math.pi / 2, math.pi / 2)
            horizontal = math.sqrt(radius ** 2 - height ** 2)
            start = self.goal_pos + np.array([
                horizontal * math.cos(azimuth),
                horizontal * math.sin(azimuth),
                height,
            ])
            tilt = self.rng.uniform(math.radians(29), math.radians(31))
            yaw = self.rng.uniform(0.0, 2.0 * math.pi)
            self.goal_direction = np.array([
                math.sin(tilt) * math.cos(yaw),
                math.sin(tilt) * math.sin(yaw),
                -math.cos(tilt),
            ])
            try:
                q = self.solve_direction_ik(
                    start, reference + self.rng.normal(0.0, 0.02, self.nq)
                )
            except np.linalg.LinAlgError:
                q = None
            finally:
                self.goal_direction = goal_direction
            if q is None or not np.all(np.isfinite(q)):
                continue
            mj.mj_resetData(self.model, self.data)
            self.data.qpos[: self.nq] = q
            self.q_target = q.copy()
            self._pd_to_ctrl(self.q_target)
            self._step_sim(max(0, int(getattr(self, "warmup_steps", 10))))
            distance = float(np.linalg.norm(self._ee_pos() - self.goal_pos))
            angle = math.degrees(self._direction_angle())
            if (
                0.04 <= distance <= 0.06
                and 25.0 <= angle <= 35.0
                and not self._check_collision()
            ):
                self.start_pos = self._ee_pos()
                return True
        restore_sim_state(self.model, self.data, saved)
        self.q_target = reference
        return False

    # ---------- 3.3 回合重置（reset） ----------

    def reset(self, *, seed=None, options=None):
        """重置仿真状态、桌面摩擦、IK 起始构型与目标点并返回初始观测。"""
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.arrival_prefix_steps = 0

        mj.mj_resetData(self.model, self.data)
        self.table_friction = randomize_table_friction(
            self.model, self.geom_name2id, self.table_names, self.rng
        )

        self.start_pos = DEFAULT_START_POS.copy()
        q0 = DEFAULT_HOME_Q.copy() + self.rng.normal(0.0, 0.02, size=self.nq)

        if self.use_ik_init and self.start_pos is not None:
            try:
                q_ik = self._solve_ik(self.start_pos, q0)
                if q_ik is not None:
                    q0 = q_ik
            except Exception as e:
                if self.debug:
                    print(f"[RESET] IK solver error: {e}, using default config")

        self.data.qpos[: self.nq] = q0
        self.data.qvel[:] = 0.0
        mj.mj_forward(self.model, self.data)
        self.q_target = self.data.qpos[: self.nq].copy()
        self._pd_to_ctrl(self.q_target)

        warmup_steps = max(0, int(getattr(self, "warmup_steps", 10)))
        if warmup_steps:
            self._step_sim(warmup_steps)

        self.goal_pos = None
        self._update_visualization_sites()

        if self.target_mode == "fixed":
            if self.target_pos_cli is not None:
                self.goal_pos = np.array(self.target_pos_cli, dtype=np.float64)
            else:
                self.goal_pos = DEFAULT_FIXED_GOAL.copy()
            self.target_region = "fixed"
        elif self.target_mode == "random":
            self.goal_pos, self.target_region = self._sample_random_goal()
        elif self.target_mode == "none":
            self.goal_pos = None
            self.target_region = "none"

        self.near_start_requested = bool(
            self.near_start_probability > 0.0
            and self.goal_pos is not None
            and self.rng.random() < self.near_start_probability
        )
        self.near_start = self.near_start_requested and self._reset_near_goal()
        self._update_visualization_sites()
        return self._finish_reset()

    def _finish_reset(self):
        """清零回合统计并返回重置后的观测与诊断信息字典。"""
        self.step_i = 0
        self.direction_hold_steps = 0
        self.position_reached = False
        self.direction_reached = False
        self.angle_reached = False
        self.min_direction_angle_at_position_deg = 180.0

        ee = self._ee_pos()
        self.prev_dist = (
            float(np.linalg.norm(ee - self.goal_pos))
            if self.goal_pos is not None
            else 0.0
        )
        direction_angle = (
            self._direction_angle()
            if self.require_direction and self.goal_pos is not None
            else None
        )
        self.prev_direction_angle = direction_angle

        if self.render_mode == "human":
            self.render()

        obs = self._get_obs()
        info = {
            "q_start": self.data.qpos[: self.nq].copy(),
            "active_table": getattr(self, "active_table", None),
            "target_region": self.target_region,
            "near_start": self.near_start,
            "near_start_requested": self.near_start_requested,
            "arrival_prefix_steps": self.arrival_prefix_steps,
            "dist": self.prev_dist,
            "direction_angle": direction_angle,
            "direction_angle_deg": (
                math.degrees(direction_angle)
                if direction_angle is not None
                else None
            ),
        }
        return obs, info

    # ---------- 3.4 观测、动作执行与单步推进（step） ----------

    def _get_obs(self) -> np.ndarray:
        """读取当前仿真状态并编码为 21 维点任务或 31 维方向任务观测。"""
        q = self.data.qpos[: self.nq].copy()
        qd = self.data.qvel[: self.nq].copy()
        ee = self._ee_pos()
        coll = self._check_collision()
        direction_error = (
            self._direction_error() if self.require_direction else None
        )
        return encode_rm75_obs(
            q,
            qd,
            ee,
            self.goal_pos,
            coll,
            q_target=self.q_target,
            direction_error=direction_error,
            include_tracking_error=self.require_direction,
            include_direction=self.require_direction,
        )

    def step(self, action):
        """应用关节参考增量、推进物理子步、评估碰撞与任务成功并返回转移五元组。"""
        self.step_i += 1
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (self.nu,):
            raise ValueError(
                f"Expected RM75 action shape {(self.nu,)}, got {action.shape}"
            )
        if self.q_target is None or self.q_target.shape[0] != self.nq:
            self.q_target = self.data.qpos[: self.nq].copy()

        jrange = (
            self.model.jnt_range[: self.nq]
            if self.model is not None and getattr(self.model, "njnt", 0) >= self.nq
            else None
        )
        self.q_target = apply_action_delta(
            self.q_target,
            action,
            self.action_scale,
            jrange,
            action_low=self.action_space.low,
            action_high=self.action_space.high,
        )

        self._update_visualization_sites()
        self._step_sim(self.substeps)

        if self.render_mode == "human":
            self.render()

        collided = self._check_collision()
        ee = self._ee_pos()
        cfg = self.reward_cfg
        if self.goal_pos is not None:
            dist = np.linalg.norm(ee - self.goal_pos)
            position_success = dist < cfg["dist_success_thresh"]
        else:
            dist = None
            position_success = False

        direction_angle = (
            self._direction_angle()
            if self.require_direction and self.goal_pos is not None
            else None
        )
        direction_success = bool(
            not self.require_direction
            or (
                direction_angle is not None
                and direction_angle < cfg["direction_success_thresh"]
            )
        )
        candidate_success = bool(
            position_success and direction_success and not collided
        )
        self.position_reached = bool(self.position_reached or position_success)
        self.direction_reached = bool(
            self.direction_reached or candidate_success
        )
        self.angle_reached = bool(self.angle_reached or direction_success)
        if position_success and direction_angle is not None:
            self.min_direction_angle_at_position_deg = min(
                self.min_direction_angle_at_position_deg,
                math.degrees(direction_angle),
            )
        if self.require_direction:
            self.direction_hold_steps = (
                self.direction_hold_steps + 1 if candidate_success else 0
            )
            success = self.direction_hold_steps >= cfg["direction_hold_steps"]
        else:
            success = candidate_success

        direction_progress = compute_direction_progress(
            self.prev_direction_angle,
            direction_angle,
            self.prev_dist,
            dist,
            cfg=cfg,
            require_direction=self.require_direction,
        )

        truncated = self.step_i >= self.horizon
        timed_out = bool(truncated and not success and not collided)

        reward, reward_components = compute_rm75_reward(
            dist=dist,
            prev_dist=self.prev_dist,
            collided=collided,
            success=success,
            cfg=cfg,
            require_direction=self.require_direction,
            timed_out=timed_out,
            direction_progress=direction_progress,
            direction_angle=direction_angle,
        )
        self.prev_dist = dist if dist is not None else 0.0
        self.prev_direction_angle = direction_angle
        terminated = bool(success or collided)

        obs = self._get_obs()
        info = {
            "success": success,
            "collision": collided,
            "timeout": timed_out,
            "dist": dist,
            "position_success": position_success,
            "direction_success": direction_success,
            "position_reached": self.position_reached,
            "direction_reached": self.direction_reached,
            "angle_reached": self.angle_reached,
            "pose_reached": self.direction_reached,
            "min_direction_angle_at_position_deg": self.min_direction_angle_at_position_deg,
            "direction_angle": direction_angle,
            "direction_angle_deg": (
                math.degrees(direction_angle)
                if direction_angle is not None
                else None
            ),
            "direction_hold_steps": self.direction_hold_steps,
            "target_region": self.target_region,
            "near_start": self.near_start,
            "near_start_requested": self.near_start_requested,
            "arrival_prefix_steps": self.arrival_prefix_steps,
            "reward_components": reward_components,
            "active_table": getattr(self, "active_table", None),
        }
        return obs, reward, terminated, truncated, info

    # ---------- 3.5 仿真层委托辅助方法（保留原有内部调用兼容） ----------

    def _check_collision(self, *, data=None) -> bool:
        """查询当前仿真数据或独立探测数据是否发生碰撞。"""
        target_data = self.data if data is None else data
        return check_collision(self.model, target_data, self.collision_model)

    def _contact_pair_is_collision(self, geom1: int, geom2: int) -> bool:
        """判断一对接触几何体是否命中桌面、地面或非相邻自碰撞规则。"""
        return contact_pair_kind(self.collision_model, geom1, geom2) is not None

    def _ee_pos(self) -> np.ndarray:
        """读取当前末端 ee_site 在基座/世界系下的三维位置（米）。"""
        return ee_pos(self.model, self.data, self.ee_sid)

    def _ee_approach_direction(self) -> np.ndarray:
        """读取末端选定局部轴在世界系下的单位方向向量。"""
        return ee_approach_direction(
            self.model,
            self.data,
            self.ee_sid,
            approach_axis=self.approach_axis,
        )

    def _direction_error(self) -> np.ndarray:
        """计算目标切入方向与当前工具轴方向之差。"""
        return compute_direction_error(
            self._ee_approach_direction(), self.goal_direction
        )

    def _direction_angle(self) -> float:
        """计算当前工具轴方向与目标方向的夹角（弧度）。"""
        return compute_direction_angle(
            self._ee_approach_direction(), self.goal_direction
        )

    def _solve_ik(
        self,
        target_pos: np.ndarray,
        initial_guess: np.ndarray,
        *,
        data=None,
    ) -> np.ndarray | None:
        """调用阻尼最小二乘位置逆运动学求解目标末端位置对应关节角。"""
        target_data = self.data if data is None else data
        return solve_position_ik(
            self.model,
            target_data,
            self.ee_sid,
            target_pos,
            initial_guess,
            nq=self.nq,
            tolerance=self.ik_tolerance,
        )

    @staticmethod
    def _axis_alignment_rotvec(
        current: np.ndarray,
        target: np.ndarray,
    ) -> np.ndarray:
        """计算对齐两个单位方向向量的最短旋转向量。"""
        return axis_alignment_rotvec(current, target)

    def solve_direction_ik(
        self,
        target_pos: np.ndarray,
        initial_guess: np.ndarray,
    ) -> np.ndarray | None:
        """调用位置加切入方向（绕轴偏航自由）的无碰撞逆运动学求解器。"""
        return solve_direction_ik(
            self.model,
            self.data,
            self.ee_sid,
            self.collision_model,
            target_pos,
            self.goal_direction,
            initial_guess,
            approach_axis=self.approach_axis,
            direction_thresh=float(self.reward_cfg["direction_success_thresh"]),
            nq=self.nq,
        )

    def _pd_to_ctrl(self, q_des: np.ndarray) -> None:
        """将期望关节角写入七轴位置执行器控制输入。"""
        apply_position_ctrl(self.data, q_des, nu=self.nu)

    def _step_sim(self, n: int = 1, hold_target: bool = True) -> None:
        """推进指定步数的 MuJoCo 物理仿真。"""
        step_simulation(
            self.model,
            self.data,
            self.q_target,
            n_steps=n,
            hold_target=hold_target,
            nu=self.nu,
        )

    def _update_visualization_sites(self) -> None:
        """更新仿真场景中起点、目标点与切入方向线的可视化位置。"""
        update_visualization_sites(
            self.model,
            start_sid=self.start_sid,
            goal_sid=self.goal_sid,
            goal_direction_sid=self.goal_direction_sid,
            start_pos=self.start_pos,
            goal_pos=self.goal_pos,
            goal_direction=self.goal_direction,
        )

    # ---------- 3.6 渲染与资源释放 ----------

    def render(self):
        """按 human 或 rgb_array 模式渲染当前 MuJoCo 仿真帧。"""
        if self.render_mode == "rgb_array":
            if not hasattr(self, "_offscreen_renderer"):
                from mujoco import Renderer

                self._offscreen_renderer = Renderer(
                    self.model, height=480, width=1280
                )
            self._update_visualization_sites()
            mj.mj_forward(self.model, self.data)
            self._offscreen_renderer.update_scene(self.data)
            return self._offscreen_renderer.render()

        if self.render_mode == "human":
            if getattr(self, "viewer_failed", False):
                return
            if self.viewer is None:
                try:
                    import mujoco.viewer as mjv

                    self.viewer = mjv.launch_passive(self.model, self.data)
                    self._viewer_builtin = True
                except Exception:
                    try:
                        import mujoco_viewer

                        self.viewer = mujoco_viewer.MujocoViewer(
                            self.model, self.data
                        )
                        self._viewer_builtin = False
                    except Exception as e:
                        if not self.viewer_failed:
                            print("Viewer unavailable (will not retry):", e)
                        self.viewer_failed = True
                        return
            try:
                if self._viewer_builtin:
                    if (
                        hasattr(self.viewer, "is_running")
                        and not self.viewer.is_running()
                    ):
                        self.viewer_failed = True
                        return
                    self.viewer.sync()
                else:
                    self.viewer.render()
            except Exception:
                self.viewer_failed = True
                return

    def close(self) -> None:
        """释放交互式窗口与离屏渲染器资源。"""
        if self.viewer is not None:
            try:
                if hasattr(self.viewer, "close"):
                    self.viewer.close()
            except Exception:
                pass
            self.viewer = None

        if hasattr(self, "_offscreen_renderer"):
            try:
                self._offscreen_renderer.close()
            except Exception:
                pass
            del self._offscreen_renderer


# ==================== 4. 历史 28 维观测兼容环境（供旧 V3/V4 与真机部署复用） ====================

class LegacyRM75ObservationEnv(RM75P2PEnv):
    """兼容历史 28 维点到达策略（含 7 维参考跟踪误差）的 RM75 环境子类。"""

    def __init__(self, **kwargs):
        """初始化基类并将观测空间扩展为 28 维以兼容历史 V3/V4 权重。"""
        super().__init__(**kwargs)
        self.observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(3 * self.nq + 3 + 3 + 1,),
            dtype=np.float32,
        )

    def _get_obs(self) -> np.ndarray:
        """在 21 维基础观测中插入 7 维关节参考跟踪误差（q_target - q）。"""
        q = self.data.qpos[: self.nq].copy()
        qd = self.data.qvel[: self.nq].copy()
        ee = self._ee_pos()
        coll = self._check_collision()
        return encode_rm75_obs(
            q,
            qd,
            ee,
            self.goal_pos,
            coll,
            q_target=self.q_target,
            include_tracking_error=True,
            include_direction=False,
        )


# ==================== 5. Gymnasium 环境注册 ====================

def register_rm75_envs() -> None:
    """幂等注册 RM75-v0 点到达环境与 RM75Direction-v0 方向到达环境。"""
    if "RM75-v0" not in gym.registry:
        gym.register(
            id="RM75-v0",
            entry_point=RM75P2PEnv,
            kwargs={"render_mode": None, "target_mode": "random"},
            max_episode_steps=None,
        )
    if "RM75Direction-v0" not in gym.registry:
        gym.register(
            id="RM75Direction-v0",
            entry_point=RM75P2PEnv,
            kwargs={
                "render_mode": None,
                "target_mode": "random",
                "require_direction": True,
            },
            max_episode_steps=None,
        )


register_rm75_envs()
