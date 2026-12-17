"""RM75 真机部署编排：离线契约检查、设备探测、影子试算、起点回位与 50 Hz 策略闭环。"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np

from src.deployment.calibration import map_feedback
from src.deployment.communication import Realman, StopError
from src.deployment.policy import DEFAULT_FIXED_TARGET, PERIOD, PointPolicy


def write_json(path: Path | str, value: dict) -> None:
    """以严格无 NaN JSON 格式持久化运行报告与配置快照。"""
    Path(path).write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def check_model(actor_dir: Path | str, config: dict) -> dict:
    """纯离线检查冻结 Actor、28 维观测构造与单次确定性推理（不连接真机）。"""
    policy = PointPolicy(actor_dir)
    try:
        q = np.asarray(policy.meta["initial_q_rad"])
        goal = policy.select_goal(DEFAULT_FIXED_TARGET, 42)
        obs = policy.build_obs(q, np.zeros(7), goal)
        action = policy.action(obs)
        return {
            "software_contract_passed": True,
            "obs_dim": len(obs),
            "action_dim": len(action),
            "initial_q_rad": q.tolist(),
            "initial_tcp_base_m": obs[21:24].tolist(),
            "configuration_calibrated": config["calibration_confirmed"],
            "devices_connected": False,
            "motion_readiness_verified": False,
        }
    finally:
        policy.close()


def inspect_device(cli, config: dict, device_factory=Realman) -> dict:
    """执行只读 probe 或显式 feedback-setup，并按需记录原始 UDP 反馈帧。"""
    device = device_factory(config)
    report = {"command": cli.command, "error": None, "motion_requested": False}
    try:
        device.connect()
        report["controller"] = device.probe()
        if cli.command == "feedback-setup":
            report["new_feedback"] = device.configure_feedback(
                cli.output_dir / "feedback_before.json"
            )
        if cli.seconds > 0:
            device.start_feedback()
            device.wait_feedback()
            end = time.monotonic() + cli.seconds
            count = 0
            previous_sequence = -1
            with (cli.output_dir / "raw_feedback.jsonl").open(
                "w", encoding="utf-8"
            ) as trace:
                while time.monotonic() < end:
                    frame = device.read_snapshot()
                    if frame.sequence != previous_sequence:
                        trace.write(json.dumps(asdict(frame)) + "\n")
                        count += 1
                        previous_sequence = frame.sequence
                    time.sleep(0.005)
            report["recorded_frames"] = count
    except (OSError, ValueError, RuntimeError, KeyboardInterrupt) as error:
        report["error"] = str(error) or type(error).__name__
    finally:
        try:
            device.close()
        except RuntimeError as error:
            report["close_error"] = str(error)
            report["error"] = report["error"] or str(error)
        write_json(cli.output_dir / "summary.json", report)
    return report


def run_policy(cli, config: dict, device_factory=Realman) -> dict:
    """统一编排 shadow、prepare-start 与 run 单回合流程，确保退出时先停机再落盘日志。"""
    policy = PointPolicy(cli.actor_dir)
    device = device_factory(config)
    report = {
        "mode": cli.command,
        "error": None,
        "frames": 0,
        "actor_evaluations": 0,
        "sent_reference_packets": 0,
        "position_threshold_observed": False,
        "physical_success_verified": False,
        "actor_sha256": policy.meta["actor_sha256"],
        "source_sha256": policy.meta["source_sha256"],
        "policy_action_scale": config.get("policy_action_scale"),
        "max_feedback_age_s": 0.0,
        "max_control_gap_s": 0.0,
    }
    motion_owned = False
    trace_rows = []
    trace_started = False
    try:
        if cli.command == "prepare-start":
            goal = np.asarray(policy.meta["initial_tcp_base_m"])
        else:
            goal = policy.select_goal(
                cli.target_pos if not cli.random_target else None, cli.seed
            )
        report["target_base_m"] = goal.tolist()
        report["seed"] = cli.seed
        print("Target in robot base (m)", goal.tolist(), flush=True)
        device.connect()
        if cli.command in ("run", "prepare-start"):
            report["controller_before"] = device.check_site(policy)
        device.start_feedback()
        first = device.wait_feedback()
        if cli.command in ("run", "prepare-start"):
            first = device.read_snapshot(require_enabled=True)
        q, dq = map_feedback(config, first.q_deg, first.speed_native)
        initial = np.asarray(policy.meta["initial_q_rad"])
        if cli.command in ("run", "prepare-start"):
            from_stop = (
                cli.command == "prepare-start"
                and first.arm_status == 9
                and getattr(cli, "from_software_stop", False)
            )
            speed_limit = (
                min(0.01, config["stop_velocity_threshold_rad_s"])
                if from_stop
                else 0.01
            )
            if np.max(np.abs(dq)) > speed_limit or (
                first.arm_status != 0 and not from_stop
            ):
                raise RuntimeError(
                    "Start with an enabled, stationary and idle robot"
                )
            report["entry_arm_status"] = first.arm_status
        report["fixed_start_error_rad"] = np.abs(q - initial).tolist()
        report["fixed_start_passed"] = bool(np.max(np.abs(q - initial)) <= 0.02)
        if cli.command == "run" and not report["fixed_start_passed"]:
            raise RuntimeError(
                "Not at selected training start; use explicit prepare-start first"
            )
        policy.reference = q.copy()

        if cli.command == "prepare-start":
            policy.build_obs(initial, np.zeros(7), goal)
            motion_owned = True
            device.prepare_start(initial)
            trace_started = True
            report.update(wait_for_start(device, config, initial, trace_rows))
            motion_owned = False
        else:
            trace_started = True
            execute_loop(device, policy, goal, cli, config, report, trace_rows)
    except (OSError, ValueError, RuntimeError, KeyboardInterrupt) as error:
        report["error"] = str(error) or type(error).__name__
    finally:
        if motion_owned or report.get("motion_attempted", False):
            try:
                report.update(
                    device.stop_and_confirm(cli.output_dir / "stop_trace.jsonl")
                )
            except (OSError, RuntimeError, KeyboardInterrupt) as error:
                if isinstance(error, StopError):
                    report.update(error.report)
                report["stop_error"] = str(error) or type(error).__name__
                report["error"] = report["error"] or report["stop_error"]
            if "stop_trace_error" in report:
                report["error"] = report["error"] or report["stop_trace_error"]
        try:
            device.close()
        except (OSError, RuntimeError, KeyboardInterrupt) as error:
            report["close_error"] = str(error) or type(error).__name__
            report["error"] = report["error"] or report["close_error"]
        finally:
            policy.close()
        if trace_started:
            started = time.monotonic()
            try:
                with (cli.output_dir / "trace.jsonl").open(
                    "w", encoding="utf-8"
                ) as trace:
                    for row in trace_rows:
                        trace.write(json.dumps(row) + "\n")
            except (OSError, KeyboardInterrupt) as error:
                report["trace_error"] = str(error) or type(error).__name__
                report["error"] = report["error"] or report["trace_error"]
            report["io_flush_elapsed_s"] = time.monotonic() - started
        write_json(cli.output_dir / "summary.json", report)
    return report


def wait_for_start(
    device,
    config: dict,
    initial: np.ndarray,
    trace_rows: list,
) -> dict:
    """持续监控 MoveJ 回位反馈，直至七轴位置误差、速度与空闲状态连续稳定 100 ms。"""
    deadline = time.monotonic() + config["prepare_timeout_s"]
    stable_since = None
    while time.monotonic() < deadline:
        frame = device.read_snapshot(require_enabled=True)
        q, dq = map_feedback(config, frame.q_deg, frame.speed_native)
        trace_rows.append(
            {**asdict(frame), "q_model": q.tolist(), "dq_model": dq.tolist()}
        )
        reached = (
            np.max(np.abs(q - initial)) <= 0.02
            and np.max(np.abs(dq)) <= 0.01
        )
        if reached and frame.arm_status == 0:
            if stable_since is None:
                stable_since = time.monotonic()
            if time.monotonic() - stable_since >= 0.1:
                return {"prepared_start": True, "final_q_rad": q.tolist()}
        else:
            stable_since = None
        time.sleep(PERIOD)
    raise RuntimeError(
        "MoveJ did not reach a stationary training start within prepare_timeout_s"
    )


def execute_loop(
    device,
    policy: PointPolicy,
    goal: np.ndarray,
    cli,
    config: dict,
    report: dict,
    trace_rows: list,
) -> None:
    """运行 50 Hz 策略控制或影子试算主循环并执行周期、速度与龄期硬拦截。"""
    start = time.monotonic()
    tick = start
    previous_tick = start
    previous_sequence = -1
    max_tracking = np.asarray(config["max_tracking_error_rad"])
    max_velocity = np.asarray(config["max_joint_velocity_rad_s"])
    max_reference_velocity = np.asarray(config["max_reference_velocity_rad_s"])
    action_scale = config["policy_action_scale"]
    while time.monotonic() - start < cli.seconds:
        now = time.monotonic()
        gap = now - previous_tick
        previous_tick = now
        report["max_control_gap_s"] = max(report["max_control_gap_s"], gap)
        if gap > config["max_control_gap_s"]:
            raise RuntimeError("50Hz control cycle deadline exceeded")
        frame = device.read_snapshot(require_enabled=cli.command == "run")
        if frame.sequence <= previous_sequence:
            raise RuntimeError("No new UDP feedback for this policy tick")
        previous_sequence = frame.sequence
        q, dq = map_feedback(config, frame.q_deg, frame.speed_native)
        if np.any(np.abs(dq) > max_velocity):
            raise RuntimeError("Measured joint speed exceeds site limit")
        if cli.command == "run" and frame.arm_status not in (0, 5):
            raise RuntimeError(
                f"Unexpected robot execution mode {frame.arm_status}"
            )
        obs = policy.build_obs(q, dq, goal)
        distance = float(np.linalg.norm(obs[21:24] - goal))
        age = (time.monotonic_ns() - frame.received_ns) / 1e9
        report["max_feedback_age_s"] = max(report["max_feedback_age_s"], age)
        report["frames"] += 1
        report["final_distance_m"] = distance
        report["min_distance_m"] = min(
            report.get("min_distance_m", distance), distance
        )
        row = {
            **asdict(frame),
            "q_model": q.tolist(),
            "dq_model": dq.tolist(),
            "tcp_base_m": obs[21:24].tolist(),
            "distance_m": distance,
            "feedback_age_s": age,
            "tracking_error_rad": obs[14:21].tolist(),
            "reference_before_rad": policy.reference.tolist(),
        }
        if (
            cli.command == "run"
            and distance < policy.meta["dist_success_thresh_m"]
        ):
            report["position_threshold_observed"] = True
            trace_rows.append(row)
            break
        action = policy.action(obs)
        report["actor_evaluations"] += 1
        reference = policy.next_reference(
            q, action, max_tracking, action_scale=action_scale
        )
        row.update(
            action=action.tolist(),
            applied_action=(action * action_scale).tolist(),
            requested_reference_rad=reference.tolist(),
        )
        if np.any(
            np.abs(reference - row["reference_before_rad"]) / PERIOD
            > max_reference_velocity
        ):
            raise RuntimeError("Requested reference rate exceeds site limit")
        trace_rows.append(row)
        if cli.command == "run":
            if (
                time.monotonic_ns() - frame.received_ns
            ) / 1e9 > config["max_feedback_age_s"]:
                raise RuntimeError(
                    "Feedback became stale while computing the policy command"
                )
            report["motion_attempted"] = True
            device.send_reference(reference)
            report["sent_reference_packets"] += 1
        tick += PERIOD
        delay = tick - time.monotonic()
        if delay <= 0:
            raise RuntimeError(
                "Policy/SDK work overran 20ms; stop instead of sending catch-up commands"
            )
        time.sleep(delay)
    report["elapsed_s"] = time.monotonic() - start
