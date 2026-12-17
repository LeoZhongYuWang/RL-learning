"""真机部署用 28 维冻结策略封装：契约校验、实时状态编码、动作推理与参考累加。"""

from __future__ import annotations

import json
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from src.algorithms.policy import (
    CONTROL_PERIOD_S as PERIOD,
    DEFAULT_FIXED_TARGET,
    DEFAULT_POINT_V4_MODEL as DEFAULT_MODEL,
    DeterministicActor as Actor,
    export_point_actor as export_actor,
    sha256_file as sha256,
)
from src.envs.env_rm75 import LegacyRM75ObservationEnv
from src.simulation.scene import JOINT_NAMES, PROJECT_ROOT as ROOT


class PointPolicy:
    """加载并校验冻结 TorchScript Actor，并在部署闭环中生成 28 维观测与关节参考。"""

    def __init__(self, actor_dir: Path | str):
        """核对 metadata 契约、生效源文件与模型哈希，预热 Actor 并初始化本地运动学模型。"""
        actor_dir = Path(actor_dir)
        self.meta = json.loads(
            (actor_dir / "metadata.json").read_text(encoding="utf-8")
        )
        meta = self.meta
        if (
            meta["format"] != "rm75-point-actor-v1"
            or meta["obs_dim"] != 28
            or meta["action_dim"] != 7
            or meta["joint_names"] != JOINT_NAMES
            or meta["control_period_s"] != PERIOD
            or meta["action_scale_rad"] != [0.02] * 7
            or meta["dist_success_thresh_m"] != 0.05
            or sha256(actor_dir / "actor.pt") != meta["actor_sha256"]
        ):
            raise ValueError("Actor contract mismatch")
        for name, digest in meta["model_inputs_sha256"].items():
            path = (ROOT / name).resolve()
            if (
                not path.is_relative_to(ROOT)
                or not path.is_file()
                or sha256(path) != digest
            ):
                raise ValueError(f"Model/observation source changed: {name}")

        self.actor = torch.jit.load(
            str(actor_dir / "actor.pt"), map_location="cpu"
        ).eval()
        with torch.inference_mode():
            for _ in range(3):
                self.actor(torch.zeros(1, 28))

        self.env = LegacyRM75ObservationEnv(target_mode="none")
        self.reference = np.asarray(meta["initial_q_rad"], dtype=float)
        self.limits = self.env.model.jnt_range[:7].copy()
        if not np.allclose(
            self.limits, meta["joint_limits_rad"], rtol=0, atol=1e-12
        ):
            raise ValueError("Joint limits changed")

    def close(self) -> None:
        """释放本地运动学与碰撞校验环境资源。"""
        self.env.close()

    def build_obs(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        goal: np.ndarray,
    ) -> np.ndarray:
        """将实测七轴状态和基座目标编码为 28 维历史观测，同时拦截越限与碰撞构型。"""
        if (
            q.shape != (7,)
            or dq.shape != (7,)
            or goal.shape != (3,)
            or not np.isfinite(np.r_[q, dq, goal]).all()
        ):
            raise ValueError("Invalid state/goal dimensions or nonfinite values")
        outside = (q < self.limits[:, 0]) | (q > self.limits[:, 1])
        if np.any(outside):
            joints = (np.flatnonzero(outside) + 1).tolist()
            raise RuntimeError(
                f"Measured position outside model limits: joints={joints}, q_rad={q.tolist()}"
            )
        env = self.env
        env.data.qpos[:7] = q
        env.data.qvel[:7] = dq
        env.q_target = self.reference.copy()
        env.goal_pos = goal.copy()
        mj.mj_forward(env.model, env.data)
        obs = env._get_obs()
        if obs[-1]:
            raise RuntimeError("Current model configuration is in collision")
        return obs

    def action(self, obs: np.ndarray) -> np.ndarray:
        """执行确定性冻结 Actor 前向推理并校验输出有限且位于 [-1, 1]。"""
        with torch.inference_mode():
            action = (
                self.actor(torch.as_tensor(obs).unsqueeze(0))[0].numpy().copy()
            )
        if not np.isfinite(action).all() or np.any(np.abs(action) > 1):
            raise RuntimeError("Invalid Actor output")
        return action

    def next_reference(
        self,
        q: np.ndarray,
        action: np.ndarray,
        max_tracking_error: np.ndarray,
        action_scale: float = 1.0,
    ) -> np.ndarray:
        """按批准缩放系数累加关节参考、裁剪至模型限位并核查跟踪误差上限。"""
        if (
            type(action_scale) not in (int, float)
            or not np.isfinite(action_scale)
            or not 0 < action_scale <= 1
        ):
            raise ValueError("action_scale must be finite and in (0,1]")
        candidate = np.clip(
            self.reference + 0.02 * action_scale * action,
            self.limits[:, 0],
            self.limits[:, 1],
        )
        if np.any(np.abs(candidate - q) > max_tracking_error):
            raise RuntimeError(
                "Requested reference / measured tracking gap exceeded"
            )
        self.reference = candidate
        return candidate.copy()

    def select_goal(self, target, seed: int) -> np.ndarray:
        """按种子在模型空间内采样或校验指定固定目标点的无碰撞 IK 可达性。"""
        if target is None:
            self.env.rng = np.random.default_rng(seed)
            goal, _ = self.env._sample_random_goal()
        else:
            goal = np.asarray(target, dtype=float)
            if not self.env._is_goal_reachable(goal):
                raise ValueError(
                    "Target fails model endpoint IK/collision check"
                )
        return goal


__all__ = [
    "Actor",
    "DEFAULT_FIXED_TARGET",
    "DEFAULT_MODEL",
    "JOINT_NAMES",
    "PERIOD",
    "PointPolicy",
    "ROOT",
    "export_actor",
    "sha256",
]
