"""RM75 真机部署包：标定变换、安全门控、SDK 通信、策略包装与闭环运行时。"""

from src.deployment.calibration import driver_reference, map_feedback
from src.deployment.communication import Realman, Snapshot, StopError
from src.deployment.policy import (
    DEFAULT_FIXED_TARGET,
    DEFAULT_MODEL,
    JOINT_NAMES,
    PERIOD,
    PointPolicy,
    export_actor,
)
from src.deployment.runtime import (
    check_model,
    execute_loop,
    inspect_device,
    run_policy,
    wait_for_start,
    write_json,
)
from src.deployment.safety import CONFIRMATIONS, load_config

__all__ = [
    "CONFIRMATIONS",
    "DEFAULT_FIXED_TARGET",
    "DEFAULT_MODEL",
    "JOINT_NAMES",
    "PERIOD",
    "PointPolicy",
    "Realman",
    "Snapshot",
    "StopError",
    "check_model",
    "driver_reference",
    "execute_loop",
    "export_actor",
    "inspect_device",
    "load_config",
    "map_feedback",
    "run_policy",
    "wait_for_start",
    "write_json",
]
