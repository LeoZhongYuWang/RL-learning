"""Site configuration boundary and SI coordinate transforms; no device calls."""
import ipaddress
import json
from pathlib import Path

import numpy as np

from deployment.policy import JOINT_NAMES

CONFIRMATIONS = (
    "calibration_confirmed", "velocity_units_confirmed",
    "installation_payload_confirmed", "tcp_and_scene_confirmed",
    "motion_limits_confirmed", "physical_stop_confirmed", "stop_behavior_confirmed",
)


def load_config(path, command):
    config = json.loads(Path(path).read_text())
    if config["format"] != "rm75-point-site-v1" or config["joint_names"] != JOINT_NAMES:
        raise ValueError("Unexpected site format or joint order")
    if config["sdk_version"] != "1.1.4":
        raise ValueError("This adapter is pinned to robotic-arm 1.1.4")
    if config["goal_frame"] != "robot_base":
        raise ValueError("Targets must use the robot base frame")
    for key in ["robot_ip", "feedback_ip"]:
        value = config[key]
        if value is None and (command == "model" or (key == "feedback_ip" and command == "probe")):
            continue
        address = ipaddress.IPv4Address(value)
        if address.is_unspecified or address.is_multicast or address.is_loopback:
            raise ValueError(f"Use an actual device/network address for {key}")
    for key in ["robot_port", "feedback_port"]:
        value = config[key]
        if type(value) is not int or not 1 <= value <= 65535:
            raise ValueError(f"Invalid {key}")
    if config["feedback_cycle_ms"] != 5:
        raise ValueError("Baseline UDP feedback cycle must be 5ms")
    for key in ["joint_sign", "joint_zero_deg"]:
        values = np.asarray(config[key], dtype=float)
        if values.shape != (7,) or not np.isfinite(values).all():
            raise ValueError(f"{key} requires seven finite values")
    if not np.isin(config["joint_sign"], [-1, 1]).all():
        raise ValueError("joint_sign entries must be +1 or -1")
    unit = config["joint_speed_unit"]
    if unit not in (None, "deg_s", "rpm"):
        raise ValueError("joint_speed_unit must be deg_s or rpm")
    if command in ("shadow", "prepare-start", "run"):
        if unit is None or config["calibration_confirmed"] is not True:
            raise ValueError("Confirm joint mapping and specify joint_speed_unit first")
    action_scale = config.get("policy_action_scale")
    if action_scale is not None and (type(action_scale) not in (int, float)
                                     or not np.isfinite(action_scale)
                                     or not 0 < action_scale <= 1):
        raise ValueError("policy_action_scale must be finite and in (0,1]")
    if command in ("shadow", "run") and action_scale is None:
        raise ValueError("Set an approved policy_action_scale before shadow/run")
    if config.get("stop_mode") not in ("slow", "quick"):
        raise ValueError("stop_mode must be slow or quick")
    stop_velocity = config.get("stop_velocity_threshold_rad_s")
    if (type(stop_velocity) not in (int, float) or not np.isfinite(stop_velocity)
            or not .002 <= stop_velocity <= .01):
        raise ValueError("stop_velocity_threshold_rad_s outside [0.002, 0.01]")
    for key in ["max_tracking_error_rad", "max_joint_velocity_rad_s",
                "max_reference_velocity_rad_s"]:
        values = config[key]
        if values is None and command in ("model", "probe", "feedback-setup"):
            continue
        array = np.asarray(values, dtype=float)
        if array.shape != (7,) or not np.isfinite(array).all() or np.any(array <= 0):
            raise ValueError(f"Fill seven positive site-approved values for {key}")
    for key, low, high in [("max_feedback_age_s", .005, .1),
                           ("max_control_gap_s", .02, .1),
                           ("stop_timeout_s", .1, 10.),
                           ("prepare_timeout_s", 1., 120.)]:
        value = config[key]
        if not isinstance(value, (int, float)) or not np.isfinite(value) or not low <= value <= high:
            raise ValueError(f"{key} outside [{low}, {high}]")
    if type(config["prepare_speed_percent"]) is not int or not 1 <= config["prepare_speed_percent"] <= 5:
        raise ValueError("Initial prepare-start speed must be in [1,5] percent")
    install = config["expected_install_pose_deg"]
    if install is not None:
        values = np.asarray(install, dtype=float)
        if values.shape != (3,) or not np.isfinite(values).all():
            raise ValueError("expected_install_pose_deg requires three finite readback values")
    if config["expected_tool"] is not None and not isinstance(config["expected_tool"], dict):
        raise ValueError("expected_tool must contain the complete probe tool dictionary")
    if command in ("prepare-start", "run"):
        missing = [key for key in CONFIRMATIONS if config[key] is not True]
        if missing:
            raise ValueError("Execution blocked; unconfirmed: " + ", ".join(missing))
        if config["expected_install_pose_deg"] is None or config["expected_tool"] is None:
            raise ValueError("Copy verified installation/tool readbacks from probe into site configuration")
    return config


def map_feedback(config, q_deg, speed_native):
    sign = np.asarray(config["joint_sign"], dtype=float)
    q = sign * np.deg2rad(np.asarray(q_deg) - config["joint_zero_deg"])
    factor = np.pi / 180 if config["joint_speed_unit"] == "deg_s" else 2 * np.pi / 60
    dq = sign * np.asarray(speed_native) * factor
    return q, dq


def driver_reference(config, q_rad):
    return np.asarray(config["joint_zero_deg"]) + np.asarray(config["joint_sign"]) * np.rad2deg(q_rad)
