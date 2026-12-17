"""Pinned RealMan SDK boundary. UDP callbacks only copy real device feedback."""
from dataclasses import asdict, dataclass
from importlib.metadata import version
import json
import threading
import time

import numpy as np

from deployment.config import driver_reference, map_feedback


def checked(result, operation):
    """Unwrap the documented (return_code, data) SDK responses."""
    code, data = result
    if code != 0:
        raise RuntimeError(f"{operation} failed, SDK return code {code}")
    return data


def check_code(code, operation):
    if code != 0:
        raise RuntimeError(f"{operation} failed, SDK return code {code}")


class StopError(RuntimeError):
    def __init__(self, message, report):
        super().__init__(message)
        self.report = report


@dataclass(frozen=True)
class Snapshot:
    received_ns: int
    sequence: int
    q_deg: tuple
    speed_native: tuple
    enabled: tuple
    joint_errors: tuple
    system_errors: tuple
    arm_status: int


# ==================== 1. SDK connection and read-only controller queries ====================
class Realman:
    def __init__(self, config, arm=None, api=None):
        self.config = config
        self.arm = arm
        self.api = api
        self.owns_sdk = arm is None
        self.connected = False
        self.closed = False
        self.latest = None
        self.callback_error = None
        self.sequence = 0
        self.lock = threading.Lock()
        self.callback = None

    def connect(self):
        if self.owns_sdk:
            if version("robotic-arm") != self.config["sdk_version"]:
                raise RuntimeError("Install the pinned SDK from deployment/requirements.txt")
            from Robotic_Arm import rm_robot_interface as api
            self.api = api
            self.arm = api.RoboticArm(api.rm_thread_mode_e.RM_TRIPLE_MODE_E)
        handle = self.arm.rm_create_robot_arm(self.config["robot_ip"], self.config["robot_port"])
        if handle.id <= 0:
            raise RuntimeError("RM75 connection handle is invalid")
        self.connected = True
        info = checked(self.arm.rm_get_robot_info(), "get_robot_info")
        if info["arm_dof"] != 7 or info["arm_model"] != "RM_75":
            raise RuntimeError(f"Expected RM_75 / 7 axes, received {info}")

    def probe(self):
        arm = self.arm
        install = arm.rm_get_install_pose()
        check_code(install["return_code"], "get_install_pose")
        return {
            "sdk_version": self.config["sdk_version"],
            "robot_info": checked(arm.rm_get_robot_info(), "get_robot_info"),
            "software": checked(arm.rm_get_arm_software_info(), "get_arm_software_info"),
            "run_mode": checked(arm.rm_get_arm_run_mode(), "get_arm_run_mode"),
            "current_state": checked(arm.rm_get_current_arm_state(), "get_current_arm_state"),
            "install_pose_deg": [install["x"], install["y"], install["z"]],
            "tool": checked(arm.rm_get_current_tool_frame(), "get_current_tool_frame"),
            "work_frame": checked(arm.rm_get_current_work_frame(), "get_current_work_frame"),
            "lower_deg": checked(arm.rm_get_joint_min_pos(), "get_joint_min_pos"),
            "upper_deg": checked(arm.rm_get_joint_max_pos(), "get_joint_max_pos"),
            "max_speed_deg_s": checked(arm.rm_get_joint_max_speed(), "get_joint_max_speed"),
            "max_acc_deg_s2": checked(arm.rm_get_joint_max_acc(), "get_joint_max_acc"),
            "feedback": checked(arm.rm_get_realtime_push(), "get_realtime_push"),
            "motion_requested": False,
        }

    def check_site(self, policy):
        report = self.probe()
        if report["run_mode"] != 1:
            raise RuntimeError("Controller is not in real-hardware mode")
        install = self.config["expected_install_pose_deg"]
        if not np.allclose(report["install_pose_deg"], install, rtol=0, atol=.1):
            raise RuntimeError("Installation settings differ from the verified site configuration")
        if report["tool"] != self.config["expected_tool"]:
            raise RuntimeError("Tool/payload settings differ from the verified site configuration")
        lower, _ = map_feedback(self.config, report["lower_deg"], [0.] * 7)
        upper, _ = map_feedback(self.config, report["upper_deg"], [0.] * 7)
        # Mapping a joint with sign -1 reverses its limit endpoints.
        hardware_limits = np.sort(np.stack([lower, upper]), axis=0).T
        initial = np.asarray(policy.meta["initial_q_rad"])
        if np.any(initial < hardware_limits[:, 0]) or np.any(initial > hardware_limits[:, 1]):
            raise RuntimeError("Selected start is outside controller joint limits")
        hardware_speed = np.deg2rad(report["max_speed_deg_s"])
        for key in ["max_joint_velocity_rad_s", "max_reference_velocity_rad_s"]:
            if np.any(np.asarray(self.config[key]) > hardware_speed):
                raise RuntimeError(f"{key} exceeds controller speed limits")
        self.hardware_limits = hardware_limits
        return report

    # ==================== 2. Explicit UDP setup and latest-state callback ====================
    def configure_feedback(self, before_path):
        import json
        previous = checked(self.arm.rm_get_realtime_push(), "get_realtime_push")
        before_path.write_text(json.dumps(previous, indent=2) + "\n")
        custom = self.api.rm_udp_custom_config_t(joint_speed=1, arm_current_status=1)
        settings = self.api.rm_realtime_push_config_t(
            cycle=self.config["feedback_cycle_ms"] // 5, enable=True,
            port=self.config["feedback_port"], force_coordinate=-1,
            ip=self.config["feedback_ip"], custom_config=custom,
        )
        check_code(self.arm.rm_set_realtime_push(settings), "set_realtime_push")
        result = checked(self.arm.rm_get_realtime_push(), "get_realtime_push")
        self.check_push_config(result)
        return result

    def check_push_config(self, settings):
        if (not settings["enable"] or settings["ip"] != self.config["feedback_ip"]
                or settings["port"] != self.config["feedback_port"]
                or settings["cycle"] != self.config["feedback_cycle_ms"] // 5
                or settings["custom_config"]["joint_speed"] != 1
                or settings["custom_config"]["arm_current_status"] != 1):
            raise RuntimeError("UDP push configuration mismatch; use explicit feedback-setup")

    def start_feedback(self):
        self.check_push_config(checked(self.arm.rm_get_realtime_push(), "get_realtime_push"))
        self.callback = self.api.rm_realtime_arm_state_callback_ptr(self._receive)
        self.arm.rm_realtime_arm_state_call_back(self.callback)

    def _receive(self, packet):
        if self.closed:
            return
        try:
            if packet.arm_ip.decode("ascii") != self.config["robot_ip"]:
                return
            if packet.errCode != 0:
                raise ValueError(f"SDK UDP parser error {packet.errCode}")
            joint = packet.joint_status
            q = tuple(joint.joint_position)
            speed = tuple(joint.joint_speed)
            if len(q) != 7 or len(speed) != 7 or not np.isfinite(q + speed).all():
                raise ValueError("UDP joint state is incomplete or nonfinite")
            with self.lock:
                self.sequence += 1
                self.latest = Snapshot(
                    time.monotonic_ns(), self.sequence, q, speed,
                    tuple(joint.joint_en_flag), tuple(joint.joint_err_code),
                    tuple(packet.err.err[:packet.err.err_len]), int(packet.arm_current_status),
                )
        except (ValueError, TypeError, AttributeError, UnicodeDecodeError) as error:
            with self.lock:
                self.callback_error = str(error)

    def read_snapshot(self, require_enabled=False):
        with self.lock:
            frame = self.latest
            error = self.callback_error
        if error:
            raise RuntimeError(error)
        if frame is None or (time.monotonic_ns() - frame.received_ns) / 1e9 > self.config["max_feedback_age_s"]:
            raise RuntimeError("UDP feedback missing or stale")
        if any(frame.joint_errors) or any(frame.system_errors):
            raise RuntimeError(f"Robot fault: joint={frame.joint_errors}, system={frame.system_errors}")
        if require_enabled and not all(frame.enabled):
            raise RuntimeError("All seven joints must already be enabled")
        return frame

    def wait_feedback(self, timeout=3.):
        deadline = time.monotonic() + timeout
        while self.latest is None and self.callback_error is None and time.monotonic() < deadline:
            time.sleep(.005)
        return self.read_snapshot()

    # ==================== 3. Explicit motion and one stop/confirmation path ====================
    def send_reference(self, reference):
        if np.any(reference < self.hardware_limits[:, 0]) or np.any(reference > self.hardware_limits[:, 1]):
            raise RuntimeError("Reference exceeds controller joint limits")
        target = driver_reference(self.config, reference).tolist()
        check_code(self.arm.rm_movej_canfd(target, False, 0., 0, 0), "movej_canfd")

    def prepare_start(self, initial):
        target = driver_reference(self.config, initial).tolist()
        check_code(self.arm.rm_movej(target, self.config["prepare_speed_percent"], 0, 0, 0), "movej")

    def stop_and_confirm(self, trace_path=None):
        mode = self.config["stop_mode"]
        report = {
            "stop_attempted": True,
            "stop_requested": False,
            "stop_mode": mode,
            "stationary_feedback_confirmed": False,
            "stop_frames": 0,
        }
        trace_rows = []
        # An immutable cached snapshot is optional evidence, never a prerequisite to stop.
        initial = self.latest
        request_started_ns = time.monotonic_ns()
        try:
            if mode == "quick":
                check_code(self.arm.rm_set_arm_stop(), "arm_stop")
            else:
                check_code(self.arm.rm_set_arm_slow_stop(), "arm_slow_stop")
            report["stop_requested"] = True
            acknowledged_ns = time.monotonic_ns()
            self._confirm_stationary(acknowledged_ns, report, trace_rows, trace_path is not None)
            if (initial is not None and not any(initial.joint_errors)
                    and not any(initial.system_errors)
                    and 0 <= request_started_ns - initial.received_ns
                    <= self.config["max_feedback_age_s"] * 1e9):
                report["stop_initial_q_deg"] = list(initial.q_deg)
                report["stop_post_request_delta_deg"] = (
                    np.asarray(report["stopped_q_deg"]) - initial.q_deg
                ).tolist()
            return report
        except (OSError, RuntimeError, KeyboardInterrupt) as error:
            raise StopError(str(error) or type(error).__name__, report) from error
        finally:
            if trace_path is not None and report["stop_requested"]:
                try:
                    with open(trace_path, "w") as trace:
                        for row in trace_rows:
                            trace.write(json.dumps(row) + "\n")
                except (OSError, KeyboardInterrupt) as error:
                    report["stop_trace_error"] = str(error) or type(error).__name__

    def _confirm_stationary(self, acknowledged_ns, report, trace_rows, record_trace):
        acknowledged_at = acknowledged_ns / 1e9
        deadline = acknowledged_at + self.config["stop_timeout_s"]
        threshold = self.config["stop_velocity_threshold_rad_s"]
        stationary_since = None
        last_sequence = -1
        statuses = set()
        max_speed = 0.
        while time.monotonic() < deadline:
            frame = self.read_snapshot()
            if frame.received_ns > acknowledged_ns and frame.sequence > last_sequence:
                last_sequence = frame.sequence
                _, dq = map_feedback(self.config, frame.q_deg, frame.speed_native)
                speed = float(np.max(np.abs(dq)))
                elapsed = (frame.received_ns - acknowledged_ns) / 1e9
                report["stop_frames"] += 1
                statuses.add(frame.arm_status)
                max_speed = max(max_speed, speed)
                if record_trace:
                    trace_rows.append({**asdict(frame), "stop_elapsed_s": elapsed,
                                       "dq_model": dq.tolist()})
                if speed <= threshold:
                    if stationary_since is None:
                        stationary_since = frame.received_ns
                    if frame.received_ns - stationary_since >= 100_000_000:
                        report.update(
                            stop_elapsed_s=elapsed,
                            stop_velocity_threshold_rad_s=threshold,
                            max_stop_speed_rad_s=max_speed,
                            observed_stop_statuses=sorted(statuses),
                            stopped_q_deg=list(frame.q_deg),
                            stopped_speed_native=list(frame.speed_native),
                            stationary_feedback_confirmed=True,
                        )
                        return
                else:
                    stationary_since = None
            time.sleep(.005)
        raise RuntimeError("Stop request sent; fresh feedback did not confirm stationary state")

    def close(self):
        self.closed = True
        if self.connected:
            self.connected = False
            check_code(self.arm.rm_delete_robot_arm(), "delete_robot_arm")
        if self.owns_sdk and self.arm is not None:
            check_code(self.arm.rm_destroy(), "destroy_sdk_threads")
