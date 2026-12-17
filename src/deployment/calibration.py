"""RM75 真机零位、方向与速度单位映射（无设备通信调用）。"""

from __future__ import annotations

import numpy as np


def map_feedback(
    config: dict,
    q_deg,
    speed_native,
) -> tuple[np.ndarray, np.ndarray]:
    """将控制器反馈的关节角度（度）与原始速度转换为模型坐标 SI 单位（rad、rad/s）。"""
    sign = np.asarray(config["joint_sign"], dtype=float)
    q = sign * np.deg2rad(np.asarray(q_deg) - config["joint_zero_deg"])
    factor = (
        np.pi / 180.0
        if config["joint_speed_unit"] == "deg_s"
        else 2.0 * np.pi / 60.0
    )
    dq = sign * np.asarray(speed_native) * factor
    return q, dq


def driver_reference(config: dict, q_rad) -> np.ndarray:
    """将模型坐标系下的目标关节角（rad）转换为控制器驱动角度（度）。"""
    return np.asarray(config["joint_zero_deg"]) + np.asarray(
        config["joint_sign"]
    ) * np.rad2deg(q_rad)
