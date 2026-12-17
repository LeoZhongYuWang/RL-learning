"""RM75 仿真控制、物理步进、正逆运动学与状态快照工具。"""

from __future__ import annotations

import math

import mujoco as mj
import numpy as np

from src.simulation.collision import RM75CollisionModel, check_collision


def apply_position_ctrl(
    data: mj.MjData,
    q_des: np.ndarray,
    *,
    nu: int = 7,
) -> None:
    """将期望关节角直接下发到七轴位置执行器控制量。"""
    data.ctrl[:nu] = q_des[:nu]


def apply_action_delta(
    q_target: np.ndarray,
    action: np.ndarray,
    action_scale: np.ndarray,
    jnt_range: np.ndarray | None,
    *,
    action_low: np.ndarray | float = -1.0,
    action_high: np.ndarray | float = 1.0,
) -> np.ndarray:
    """将归一化动作映射为关节参考增量、累加并按有限关节限位裁剪。"""
    normalized_action = np.clip(action, action_low, action_high).astype(
        np.float64
    )
    next_target = q_target.astype(np.float64) + action_scale * normalized_action
    if jnt_range is not None:
        nq = next_target.shape[0]
        for j in range(nq):
            lo, hi = jnt_range[j]
            if np.isfinite(lo) and np.isfinite(hi):
                next_target[j] = np.clip(next_target[j], lo, hi)
    return next_target


def step_simulation(
    model: mj.MjModel,
    data: mj.MjData,
    q_target: np.ndarray | None,
    *,
    n_steps: int = 1,
    hold_target: bool = True,
    nu: int = 7,
) -> None:
    """在保持位置参考的前提下连续推进指定数量的 MuJoCo 物理子步。"""
    for _ in range(n_steps):
        if hold_target and q_target is not None:
            apply_position_ctrl(data, q_target, nu=nu)
        mj.mj_step(model, data)


def randomize_table_friction(
    model: mj.MjModel,
    geom_name2id: dict[str, int],
    table_names: list[str],
    rng: np.random.Generator,
) -> np.ndarray:
    """在不重新编译模型的情况下按随机种子更新双桌滑动摩擦系数。"""
    table_friction = np.empty((len(table_names), 3), dtype=np.float64)
    for index, name in enumerate(table_names):
        table_friction[index] = [rng.uniform(0.4, 0.9), 0.005, 0.0001]
        geom_id = geom_name2id[name]
        model.geom_friction[geom_id] = table_friction[index]
    return table_friction


def capture_sim_state(model: mj.MjModel, data: mj.MjData) -> np.ndarray:
    """抓取当前 MuJoCo 积分状态向量用于无损回滚。"""
    spec = mj.mjtState.mjSTATE_INTEGRATION
    saved = np.empty(mj.mj_stateSize(model, spec))
    mj.mj_getState(model, data, saved, spec)
    return saved


def restore_sim_state(
    model: mj.MjModel,
    data: mj.MjData,
    saved: np.ndarray,
) -> None:
    """恢复此前抓取的 MuJoCo 积分状态并刷新前向动力学。"""
    spec = mj.mjtState.mjSTATE_INTEGRATION
    mj.mj_setState(model, data, saved, spec)
    mj.mj_forward(model, data)


def ee_pos(
    model: mj.MjModel,
    data: mj.MjData,
    ee_sid: int | None,
) -> np.ndarray:
    """计算并返回末端 ee_site 在基座/世界坐标系下的三维位置（米）。"""
    if ee_sid is None:
        return np.zeros(3)
    mj.mj_forward(model, data)
    return data.site_xpos[ee_sid].copy()


def ee_approach_direction(
    model: mj.MjModel,
    data: mj.MjData,
    ee_sid: int,
    *,
    approach_axis: str = "z",
) -> np.ndarray:
    """计算末端选定局部轴在世界坐标系下的单位切入方向向量。"""
    mj.mj_forward(model, data)
    rotation = data.site_xmat[ee_sid].reshape(3, 3)
    sign = -1.0 if approach_axis.startswith("-") else 1.0
    axis_name = (
        approach_axis[1:] if approach_axis.startswith("-") else approach_axis
    )
    axis_index = {"x": 0, "y": 1, "z": 2}[axis_name]
    direction = sign * rotation[:, axis_index]
    return direction / max(float(np.linalg.norm(direction)), 1e-12)


def axis_alignment_rotvec(
    current: np.ndarray,
    target: np.ndarray,
) -> np.ndarray:
    """计算将当前单位工具轴旋转对齐到目标单位轴的最短旋转向量（弧度）。"""
    current = np.asarray(current, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    cross = np.cross(current, target)
    sin_angle = float(np.linalg.norm(cross))
    cos_angle = float(np.clip(np.dot(current, target), -1.0, 1.0))
    if sin_angle > 1e-9:
        return cross * (math.atan2(sin_angle, cos_angle) / sin_angle)
    if cos_angle > 0.0:
        return np.zeros(3, dtype=np.float64)
    basis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(current, basis))) > 0.9:
        basis = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    axis = np.cross(current, basis)
    axis /= np.linalg.norm(axis)
    return math.pi * axis


def solve_position_ik(
    model: mj.MjModel,
    data: mj.MjData,
    ee_sid: int,
    target_pos: np.ndarray,
    initial_guess: np.ndarray,
    *,
    nq: int = 7,
    tolerance: float = 0.005,
    max_iters: int = 500,
) -> np.ndarray | None:
    """使用阻尼最小二乘法求解仅位置约束的七轴逆运动学。"""
    q = np.asarray(initial_guess, dtype=np.float64).copy()
    target_pos = np.asarray(target_pos, dtype=np.float64)
    if (
        q.shape != (nq,)
        or target_pos.shape != (3,)
        or not np.all(np.isfinite(q))
        or not np.all(np.isfinite(target_pos))
    ):
        return None

    ranges = model.jnt_range[:nq]
    q = np.clip(q, ranges[:, 0], ranges[:, 1])
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    damping = 1e-3
    lam_i3 = (damping ** 2) * np.eye(3)

    for _ in range(max_iters):
        data.qpos[:nq] = q
        data.qvel[:] = 0.0
        mj.mj_forward(model, data)
        e_pos = target_pos - data.site_xpos[ee_sid]
        if np.linalg.norm(e_pos) < tolerance:
            return q

        mj.mj_jacSite(model, data, jacp, jacr, ee_sid)
        jp = jacp[:, :nq]
        dq = jp.T @ np.linalg.solve(jp @ jp.T + lam_i3, e_pos)
        if not np.all(np.isfinite(dq)):
            return None
        q = np.clip(
            q + 0.2 * np.clip(dq, -0.2, 0.2),
            ranges[:, 0],
            ranges[:, 1],
        )
    return None


def solve_direction_ik(
    model: mj.MjModel,
    data: mj.MjData,
    ee_sid: int,
    collision_model: RM75CollisionModel,
    target_pos: np.ndarray,
    goal_direction: np.ndarray,
    initial_guess: np.ndarray,
    *,
    approach_axis: str = "z",
    direction_thresh: float = math.radians(15.0),
    nq: int = 7,
    max_iters: int = 500,
) -> np.ndarray | None:
    """求解位置加工具轴切入方向约束（绕轴偏航自由）的无碰撞逆运动学。"""
    q = np.asarray(initial_guess, dtype=np.float64).copy()
    target_pos = np.asarray(target_pos, dtype=np.float64)
    jacp = np.zeros((3, model.nv), dtype=np.float64)
    jacr = np.zeros((3, model.nv), dtype=np.float64)
    joint_ranges = model.jnt_range[:nq]
    damping = 1e-3
    direction_weight = 0.20

    for _ in range(max_iters):
        data.qpos[:nq] = q
        data.qvel[:] = 0.0
        mj.mj_forward(model, data)
        position_error = target_pos - data.site_xpos[ee_sid]
        current_direction = ee_approach_direction(
            model, data, ee_sid, approach_axis=approach_axis
        )
        rotation_error = axis_alignment_rotvec(
            current_direction, goal_direction
        )
        direction_angle = float(np.linalg.norm(rotation_error))
        if (
            np.linalg.norm(position_error) < 0.01
            and direction_angle < direction_thresh
        ):
            return (
                None if check_collision(model, data, collision_model) else q
            )

        mj.mj_jacSite(model, data, jacp, jacr, ee_sid)
        jacobian = np.vstack([
            jacp[:, :nq],
            direction_weight * jacr[:, :nq],
        ])
        error = np.concatenate([
            position_error,
            direction_weight * rotation_error,
        ])
        system = jacobian @ jacobian.T
        dq = jacobian.T @ np.linalg.solve(
            system + (damping ** 2) * np.eye(6),
            error,
        )
        q += 0.2 * np.clip(dq, -0.2, 0.2)
        for joint_index, (lower, upper) in enumerate(joint_ranges):
            if np.isfinite(lower) and np.isfinite(upper):
                q[joint_index] = np.clip(q[joint_index], lower, upper)
    return None
