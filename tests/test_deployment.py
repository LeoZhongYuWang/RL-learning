"""RM75 冻结 28 维点到达策略与 RealMan SDK 1.1.4 边界回归测试（纯离线，不连真机）。"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts.demo_ppo import load_agent
from src.algorithms.policy import select_action
from src.deployment.calibration import driver_reference, map_feedback
from src.deployment.communication import Realman, Snapshot, StopError
from src.deployment.policy import DEFAULT_MODEL, ROOT, PointPolicy, export_actor
from src.deployment.runtime import run_policy
from src.deployment.safety import load_config
from src.envs.env_rm75 import LegacyRM75ObservationEnv


def site_config():
    """构造用于离线单元测试的现场配置字典。"""
    config = json.loads(
        (ROOT / "config/deployment/site.example.json").read_text(encoding="utf-8")
    )
    config.update(
        robot_ip="192.168.1.18",
        feedback_ip="192.168.1.100",
        joint_speed_unit="deg_s",
        calibration_confirmed=True,
        policy_action_scale=0.25,
        stop_mode="quick",
        stop_velocity_threshold_rad_s=0.003,
        max_tracking_error_rad=[0.2] * 7,
        max_joint_velocity_rad_s=[2.0] * 7,
        max_reference_velocity_rad_s=[1.0] * 7,
        expected_install_pose_deg=[180.0, 0.0, 0.0],
        expected_tool={},
    )
    return config


def packet(position=None, speed=None, arm_status=0):
    """构造模拟的 RealMan UDP 实时状态包。"""
    return SimpleNamespace(
        arm_ip=b"192.168.1.18",
        errCode=0,
        arm_current_status=arm_status,
        joint_status=SimpleNamespace(
            joint_position=[0.0] * 7 if position is None else position,
            joint_speed=[0.0] * 7 if speed is None else speed,
            joint_en_flag=[True] * 7,
            joint_err_code=[0] * 7,
        ),
        err=SimpleNamespace(err_len=0, err=[]),
    )


class FakeArm:
    """记录低跟随、MoveJ 与停机调用序列的离线假 SDK 机械臂对象。"""

    def __init__(self):
        self.calls = []
        self.send_code = 0

    def rm_movej_canfd(self, *arguments):
        self.calls.append(("canfd", arguments))
        return self.send_code

    def rm_movej(self, *arguments):
        self.calls.append(("movej", arguments))
        return self.send_code

    def rm_set_arm_slow_stop(self):
        self.calls.append(("slow_stop",))
        return 0

    def rm_set_arm_stop(self):
        self.calls.append(("quick_stop",))
        return 0

    def rm_delete_robot_arm(self):
        return 0


class SDKTests(unittest.TestCase):
    """校验单位映射、UDP 故障拦截、停机停稳确认、配置门控与 SDK 回调 ABI。"""

    def test_unit_mapping_and_low_follow_send(self):
        config = site_config()
        config["joint_sign"][0] = -1
        config["joint_zero_deg"][0] = 10.0
        q, dq = map_feedback(config, [20.0] * 7, [30.0] * 7)
        np.testing.assert_allclose(q[0], -np.pi / 18)
        np.testing.assert_allclose(dq[0], -np.pi / 6)
        np.testing.assert_allclose(driver_reference(config, q), [20.0] * 7)
        config["joint_speed_unit"] = "rpm"
        _, rpm_velocity = map_feedback(config, [20.0] * 7, [60.0] * 7)
        np.testing.assert_allclose(rpm_velocity[0], -2 * np.pi)
        arm = FakeArm()
        device = Realman(config, arm=arm)
        device.hardware_limits = np.array([[-7.0, 7.0]] * 7)
        device.send_reference(q)
        np.testing.assert_allclose(arm.calls[0][1][0], [20.0] * 7)
        self.assertEqual(arm.calls[0][1][1:], (False, 0.0, 0, 0))
        device.prepare_start(q)
        self.assertEqual(arm.calls[1][1][1:], (5, 0, 0, 0))
        arm.send_code = -1
        with self.assertRaisesRegex(RuntimeError, "movej_canfd"):
            device.send_reference(q)

    def test_real_udp_velocity_stale_and_fault(self):
        device = Realman(site_config(), arm=FakeArm())
        device._receive(packet(speed=[17.0] * 7))
        frame = device.read_snapshot(require_enabled=True)
        self.assertEqual(frame.speed_native, (17.0,) * 7)
        device.latest = Snapshot(
            time.monotonic_ns() - 1_000_000_000,
            2,
            frame.q_deg,
            frame.speed_native,
            frame.enabled,
            frame.joint_errors,
            frame.system_errors,
            0,
        )
        with self.assertRaisesRegex(RuntimeError, "stale"):
            device.read_snapshot()
        bad = packet()
        bad.joint_status.joint_err_code[3] = 12
        device._receive(bad)
        with self.assertRaisesRegex(RuntimeError, "Robot fault"):
            device.read_snapshot()
        bad.errCode = -3
        device._receive(bad)
        with self.assertRaisesRegex(RuntimeError, "parser"):
            device.read_snapshot()

    def test_stop_waits_for_new_stationary_feedback(self):
        arm = FakeArm()
        device = Realman(site_config(), arm=arm)
        samples = 0

        def fresh():
            nonlocal samples
            samples += 1
            speed = [0.24] * 7 if samples <= 3 else [0.12] * 7
            device._receive(packet(speed=speed))
            return Realman.read_snapshot(device)

        with tempfile.TemporaryDirectory() as temp:
            trace = Path(temp) / "stop_trace.jsonl"
            with patch.object(device, "read_snapshot", side_effect=fresh):
                result = device.stop_and_confirm(trace)
            rows = [
                json.loads(row)
                for row in trace.read_text(encoding="utf-8").splitlines()
            ]
        self.assertTrue(result["stationary_feedback_confirmed"])
        self.assertEqual(result["stop_mode"], "quick")
        self.assertGreaterEqual(result["stop_frames"], 4)
        self.assertEqual(result["observed_stop_statuses"], [0])
        self.assertGreaterEqual(len(rows), 4)
        self.assertEqual(arm.calls, [("quick_stop",)])

        slow_config = site_config()
        slow_config["stop_mode"] = "slow"
        slow_arm = FakeArm()
        slow_device = Realman(slow_config, arm=slow_arm)

        def slow_fresh():
            slow_device._receive(packet(speed=[0.0] * 7))
            return Realman.read_snapshot(slow_device)

        with patch.object(slow_device, "read_snapshot", side_effect=slow_fresh):
            slow_result = slow_device.stop_and_confirm()
        self.assertEqual(slow_result["stop_mode"], "slow")
        self.assertEqual(slow_arm.calls, [("slow_stop",)])

    def test_quick_stop_records_stop_state_separately_from_stationarity(self):
        for final_status in (0, 9):
            with self.subTest(final_status=final_status), tempfile.TemporaryDirectory() as temp:
                arm = FakeArm()
                device = Realman(site_config(), arm=arm)
                trace = Path(temp) / "stop_trace.jsonl"

                def fresh():
                    status = final_status if arm.calls else 5
                    device._receive(packet(arm_status=status))
                    return Realman.read_snapshot(device)

                with patch.object(device, "read_snapshot", side_effect=fresh):
                    report = device.stop_and_confirm(trace)
                frames = [
                    json.loads(line)
                    for line in trace.read_text(encoding="utf-8").splitlines()
                ]
                self.assertEqual(arm.calls, [("quick_stop",)])
                self.assertTrue(report["stationary_feedback_confirmed"])
                self.assertEqual(
                    report["observed_stop_statuses"], [final_status]
                )
                self.assertEqual(frames[-1]["arm_status"], final_status)

    def test_stop_is_attempted_even_when_feedback_is_stale_or_faulty(self):
        for faulty in (False, True):
            with self.subTest(faulty=faulty):
                arm = FakeArm()
                device = Realman(site_config(), arm=arm)
                sample = packet()
                if faulty:
                    sample.joint_status.joint_err_code[0] = 1
                    device._receive(sample)
                else:
                    with patch(
                        "src.deployment.communication.time.monotonic_ns",
                        return_value=0,
                    ):
                        device._receive(sample)
                with self.assertRaises(StopError) as raised:
                    device.stop_and_confirm()
                self.assertEqual(arm.calls, [("quick_stop",)])
                self.assertTrue(raised.exception.report["stop_attempted"])
                self.assertTrue(raised.exception.report["stop_requested"])
                self.assertFalse(
                    raised.exception.report["stationary_feedback_confirmed"]
                )
                self.assertIn(
                    "Robot fault" if faulty else "stale", str(raised.exception)
                )

    def test_stop_sdk_rejection_is_separate_from_feedback_confirmation(self):
        device = Realman(site_config(), arm=FakeArm())
        with patch.object(
            device.arm, "rm_set_arm_stop", return_value=-2
        ) as stop:
            with self.assertRaisesRegex(StopError, "return code -2") as raised:
                device.stop_and_confirm()
        stop.assert_called_once_with()
        self.assertTrue(raised.exception.report["stop_attempted"])
        self.assertFalse(raised.exception.report["stop_requested"])
        self.assertFalse(
            raised.exception.report["stationary_feedback_confirmed"]
        )

    def test_unconfirmed_site_cannot_execute(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "site.json"
            path.write_text(json.dumps(site_config()), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Execution blocked"):
                load_config(path, "run")
            config = site_config()
            config["policy_action_scale"] = 0.0
            path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "policy_action_scale"):
                load_config(path, "shadow")
            config = site_config()
            config["stop_mode"] = "unknown"
            path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "stop_mode"):
                load_config(path, "run")
            config["stop_mode"] = "quick"
            config["stop_velocity_threshold_rad_s"] = 0.02
            path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(
                ValueError, "stop_velocity_threshold_rad_s"
            ):
                load_config(path, "run")

    def test_installed_sdk_callback_abi_and_explicit_feedback_setup(self):
        from Robotic_Arm import rm_robot_interface as api

        config = site_config()

        class PushArm(FakeArm):
            def __init__(self):
                super().__init__()
                self.push = {
                    "cycle": 100,
                    "enable": False,
                    "port": 8089,
                    "ip": "192.168.1.100",
                    "force_coordinate": 0,
                    "custom_config": {
                        "joint_speed": 0,
                        "arm_current_status": 0,
                    },
                }

            def rm_get_realtime_push(self):
                return 0, self.push.copy()

            def rm_set_realtime_push(self, settings):
                self.push = settings.to_dict()
                self.calls.append(("configure",))
                return 0

            def rm_realtime_arm_state_call_back(self, callback):
                self.callback = callback

        arm = PushArm()
        device = Realman(config, arm=arm, api=api)
        with tempfile.TemporaryDirectory() as temp:
            before = Path(temp) / "before.json"
            result = device.configure_feedback(before)
            self.assertEqual(result["cycle"], 1)
            self.assertEqual(
                json.loads(before.read_text(encoding="utf-8"))["cycle"], 100
            )
            device.start_feedback()
            raw = api.rm_realtime_arm_joint_state_t()
            raw.arm_ip = b"192.168.1.18"
            raw.joint_status.joint_speed[2] = 12.5
            arm.callback(raw)
            self.assertEqual(device.read_snapshot().speed_native[2], 12.5)


class PolicyTests(unittest.TestCase):
    """校验导出 Actor 数值一致、缩放增量、起点门禁与连续随机回合状态机。"""

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.temp = tempfile.TemporaryDirectory()
        cls.actor_dir = Path(cls.temp.name) / "actor"
        cls.meta = export_actor(DEFAULT_MODEL, cls.actor_dir)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_export_matches_visualizer_and_legacy_observation(self):
        policy = PointPolicy(self.actor_dir)
        env = LegacyRM75ObservationEnv(
            target_mode="fixed", target_pos=[-0.4, 0, 0.2905]
        )
        try:
            env.reset(seed=42)
            state = torch.load(
                DEFAULT_MODEL, map_location="cpu", weights_only=True
            )
            agent = load_agent(state, env, "RM75-v0")
            for _step in range(8):
                legacy_obs = env._get_obs()
                policy.reference = env.q_target.copy()
                obs = policy.build_obs(
                    env.data.qpos[:7].copy(),
                    env.data.qvel[:7].copy(),
                    env.goal_pos,
                )
                np.testing.assert_allclose(obs, legacy_obs, rtol=0, atol=1e-7)
                action = select_action(agent, legacy_obs, stochastic=False)
                np.testing.assert_allclose(
                    policy.action(obs), action, rtol=0, atol=1e-5
                )
                reference = policy.next_reference(
                    env.data.qpos[:7], action, np.full(7, 10.0)
                )
                env.step(action)
                np.testing.assert_allclose(
                    reference, env.q_target, rtol=0, atol=1e-7
                )
        finally:
            env.close()
            policy.close()

    def test_scaled_reference_increment(self):
        policy = PointPolicy(self.actor_dir)
        try:
            q = np.asarray(self.meta["initial_q_rad"])
            action = np.ones(7)
            policy.reference = q.copy()
            reference = policy.next_reference(
                q, action, np.full(7, 10.0), action_scale=0.25
            )
            np.testing.assert_allclose(
                reference - q, np.full(7, 0.005), rtol=0, atol=1e-12
            )
            with self.assertRaisesRegex(ValueError, "action_scale"):
                policy.next_reference(
                    q, action, np.full(7, 10.0), action_scale=0.0
                )
        finally:
            policy.close()

    def test_start_blocking_and_stop_after_partial_sdk_failure(self):
        meta = self.meta
        config = site_config()

        class FakeDevice:
            def __init__(self, site):
                self.q = np.asarray(meta["initial_q_rad"])
                self.stops = 0
                self.sends = 0
                self.prepares = 0
                self.sequence = 0
                self.arm_status = 0
                self.speed_native = (0.0,) * 7

            def connect(self):
                pass

            def start_feedback(self):
                pass

            def close(self):
                self.closed = True

            def check_site(self, policy):
                return {"fake": True}

            def read_snapshot(self, require_enabled=False):
                self.sequence += 1
                return Snapshot(
                    time.monotonic_ns(),
                    self.sequence,
                    tuple(np.rad2deg(self.q)),
                    self.speed_native,
                    (True,) * 7,
                    (0,) * 7,
                    (),
                    self.arm_status,
                )

            def wait_feedback(self):
                return self.read_snapshot()

            def send_reference(self, reference):
                self.sends += 1
                raise RuntimeError("Fake partial command failure")

            def prepare_start(self, initial):
                self.prepares += 1
                self.q = np.asarray(initial)
                self.arm_status = 0

            def stop_and_confirm(self, trace_path=None):
                self.stops += 1
                if (
                    trace_path is not None
                    and trace_path.with_name("trace.jsonl").is_file()
                ):
                    raise AssertionError(
                        "Motion trace was written before the stop request"
                    )
                return {"stationary_feedback_confirmed": True}

        for outside_start, trace_blocked in (
            (True, False),
            (False, False),
            (False, True),
        ):
            device = FakeDevice(config)
            if outside_start:
                device.q[0] += 0.1
            output = Path(self.temp.name) / f"run-{outside_start}-{trace_blocked}"
            output.mkdir()
            if trace_blocked:
                (output / "trace.jsonl").mkdir()
            cli = SimpleNamespace(
                command="run",
                actor_dir=self.actor_dir,
                target_pos=[-0.4, 0.0, 0.2905],
                random_target=False,
                seed=42,
                output_dir=output,
                seconds=0.05,
            )
            report = run_policy(cli, config, device_factory=lambda site: device)
            self.assertTrue(device.closed)
            self.assertTrue((output / "summary.json").is_file())
            if trace_blocked:
                self.assertIn("trace_error", report)
            elif not outside_start:
                rows = (
                    (output / "trace.jsonl")
                    .read_text(encoding="utf-8")
                    .splitlines()
                )
                self.assertEqual(len(rows), 1)
                self.assertIn("requested_reference_rad", json.loads(rows[0]))
            if outside_start:
                self.assertIn("Not at selected training start", report["error"])
                self.assertEqual(device.sends, 0)
                self.assertEqual(device.stops, 0)
            else:
                self.assertIn("Fake partial command failure", report["error"])
                self.assertEqual(device.stops, 1)

        device = FakeDevice(config)
        output = Path(self.temp.name) / "prepare-start"
        output.mkdir()
        cli = SimpleNamespace(
            command="prepare-start",
            actor_dir=self.actor_dir,
            target_pos=None,
            random_target=False,
            seed=42,
            output_dir=output,
            seconds=0.0,
        )
        report = run_policy(cli, config, device_factory=lambda site: device)
        self.assertIsNone(report["error"])
        self.assertTrue(report["prepared_start"])
        self.assertEqual(device.prepares, 1)
        self.assertEqual(device.stops, 0)

        for command in ("prepare-start", "run"):
            with self.subTest(command=command):
                device = FakeDevice(config)
                device.arm_status = 9
                output = Path(self.temp.name) / f"status-9-{command}"
                output.mkdir()
                result = run_policy(
                    SimpleNamespace(
                        command=command,
                        actor_dir=self.actor_dir,
                        target_pos=[-0.4, 0.0, 0.2905],
                        random_target=False,
                        seed=42,
                        output_dir=output,
                        seconds=0.05,
                    ),
                    config,
                    device_factory=lambda site: device,
                )
                self.assertIn("enabled, stationary and idle", result["error"])
                self.assertEqual(
                    (device.prepares, device.sends, device.stops), (0, 0, 0)
                )

        for status, speed, allowed in (
            (9, 0.0, True),
            (9, 0.25, False),
            (11, 0.0, False),
        ):
            with self.subTest(status=status, speed=speed):
                device = FakeDevice(config)
                device.arm_status = status
                device.speed_native = (speed,) * 7
                device.q = device.q.copy()
                device.q[0] += 0.1
                output = (
                    Path(self.temp.name) / f"software-stop-{status}-{speed}"
                )
                output.mkdir()
                result = run_policy(
                    SimpleNamespace(
                        command="prepare-start",
                        actor_dir=self.actor_dir,
                        target_pos=None,
                        random_target=False,
                        from_software_stop=True,
                        seed=42,
                        output_dir=output,
                        seconds=0.0,
                    ),
                    config,
                    device_factory=lambda site: device,
                )
                self.assertEqual(device.prepares, int(allowed))
                if allowed:
                    self.assertIsNone(result["error"])
                    self.assertEqual(result["entry_arm_status"], 9)
                    self.assertTrue(result["prepared_start"])
                    self.assertEqual(device.stops, 0)
                else:
                    self.assertIn(
                        "enabled, stationary and idle", result["error"]
                    )

        device = FakeDevice(config)
        output = Path(self.temp.name) / "shadow"
        output.mkdir()
        cli = SimpleNamespace(
            command="shadow",
            actor_dir=self.actor_dir,
            target_pos=[-0.4, 0.0, 0.2905],
            random_target=False,
            seed=42,
            output_dir=output,
            seconds=0.05,
        )
        report = run_policy(cli, config, device_factory=lambda site: device)
        self.assertIsNone(report["error"])
        self.assertGreater(report["actor_evaluations"], 0)
        self.assertEqual(report["sent_reference_packets"], 0)
        self.assertEqual(device.sends, 0)

    def test_random_episodes_return_to_start_and_halt_on_stop_state(self):
        initial = np.asarray(self.meta["initial_q_rad"])
        config = site_config()
        moves = []
        goals = []
        state = SimpleNamespace(q=initial.copy(), status=0, sequence=0)

        class FakeController:
            def connect(self):
                pass

            def start_feedback(self):
                pass

            def close(self):
                pass

            def check_site(self, policy):
                return {}

            def read_snapshot(self, require_enabled=False):
                state.sequence += 1
                return Snapshot(
                    time.monotonic_ns(),
                    state.sequence,
                    tuple(np.rad2deg(state.q)),
                    (0.0,) * 7,
                    (True,) * 7,
                    (0,) * 7,
                    (),
                    state.status,
                )

            def wait_feedback(self):
                return self.read_snapshot()

            def prepare_start(self, target):
                moves.append("movej")
                state.q = target.copy()

            def stop_and_confirm(self, trace_path):
                moves.append("stop")
                state.status = 9 if len(goals) == 2 else 0
                trace_path.write_text(
                    json.dumps({"arm_status": state.status}) + "\n",
                    encoding="utf-8",
                )
                return {"stationary_feedback_confirmed": True}

        def simulated_rollout(
            device, policy, goal, cli, site, report, trace_rows
        ):
            np.testing.assert_allclose(state.q, initial)
            goals.append(goal.copy())
            moves.append("run")
            state.q = initial.copy()
            state.q[0] += 0.1
            report["position_threshold_observed"] = True
            report["motion_attempted"] = True

        def invoke(command, seed):
            output = Path(self.temp.name) / f"continuous-{seed}-{command}"
            output.mkdir()
            cli = SimpleNamespace(
                command=command,
                actor_dir=self.actor_dir,
                seed=seed,
                target_pos=None,
                random_target=command == "run",
                output_dir=output,
                seconds=1.0,
            )
            return run_policy(
                cli, config, device_factory=lambda site: FakeController()
            )

        with patch(
            "src.deployment.runtime.execute_loop", side_effect=simulated_rollout
        ):
            for seed in (42, 43):
                prepared = invoke("prepare-start", seed)
                self.assertIsNone(prepared["error"])
                self.assertTrue(prepared["prepared_start"])
                run = invoke("run", seed)
                self.assertIsNone(run["error"])
                self.assertTrue(run["position_threshold_observed"])
                self.assertTrue(run["stationary_feedback_confirmed"])
            blocked = invoke("prepare-start", 44)

        self.assertIn("enabled, stationary and idle", blocked["error"])
        self.assertFalse(np.allclose(goals[0], goals[1]))
        self.assertEqual(moves, ["movej", "run", "stop"] * 2)


if __name__ == "__main__":
    unittest.main()
