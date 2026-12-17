"""RM75 统一强化学习环境包：导出核心环境类、纯函数接口并注册 Gym ID。"""

from src.envs.env_rm75 import (
    DIRECTION_TARGET_BOX,
    POINT_TARGET_BOX,
    LegacyRM75ObservationEnv,
    RM75P2PEnv,
    build_reward_cfg,
    compute_direction_angle,
    compute_direction_error,
    compute_direction_gate,
    compute_direction_progress,
    compute_rm75_reward,
    encode_rm75_obs,
    register_rm75_envs,
)

register_rm75_envs()

__all__ = [
    "DIRECTION_TARGET_BOX",
    "POINT_TARGET_BOX",
    "LegacyRM75ObservationEnv",
    "RM75P2PEnv",
    "build_reward_cfg",
    "compute_direction_angle",
    "compute_direction_error",
    "compute_direction_gate",
    "compute_direction_progress",
    "compute_rm75_reward",
    "encode_rm75_obs",
    "register_rm75_envs",
]
