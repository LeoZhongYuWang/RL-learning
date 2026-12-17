#!/usr/bin/env python3
"""纯离线策略链路与倒吊反向重力仿真对照诊断脚本（无硬件 SDK 访问）。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mujoco as mj
import numpy as np
import torch

from src.deployment.policy import PointPolicy
from src.deployment.runtime import write_json
from src.envs.env_rm75 import LegacyRM75ObservationEnv


def evaluate(
    actor_dir: Path | str,
    episodes: int,
    horizon: int,
    seed: int,
    policy_action_scale: float = 1.0,
) -> dict:
    """在正装与反向重力下对比冻结 Actor 与部署安全门禁的离线闭环表现。"""
    policy = PointPolicy(actor_dir)
    results = []
    try:
        for inverted in [False, True]:
            for target_mode in ["fixed", "random"]:
                count = 1 if target_mode == "fixed" else episodes
                for index in range(count):
                    goal = policy.select_goal(
                        [-0.4, 0.0, 0.2905] if target_mode == "fixed" else None,
                        seed + index,
                    )
                    env = LegacyRM75ObservationEnv(
                        target_mode="fixed", target_pos=goal
                    )
                    try:
                        env.model.opt.gravity[:] = [
                            0.0,
                            0.0,
                            9.81 if inverted else -9.81,
                        ]
                        env.reset(seed=seed + index)
                        env.data.qpos[:7] = policy.meta["initial_q_rad"]
                        env.data.qvel[:] = 0.0
                        env.q_target = env.data.qpos[:7].copy()
                        env._pd_to_ctrl(env.q_target)
                        env.horizon = horizon
                        mj.mj_forward(env.model, env.data)
                        obs, _ = env._finish_reset()
                        policy.reference = env.q_target.copy()
                        minimum = float(
                            np.linalg.norm(env._ee_pos() - env.goal_pos)
                        )
                        tracking = 0.0
                        max_reference_rate = np.zeros(7)
                        observation_error = 0.0
                        info = {}
                        blocked = None
                        blocked_step = None
                        blocked_distance = None
                        steps = 0
                        for _step in range(horizon):
                            if blocked is None:
                                try:
                                    live_obs = policy.build_obs(
                                        env.data.qpos[:7].copy(),
                                        env.data.qvel[:7].copy(),
                                        env.goal_pos,
                                    )
                                    observation_error = max(
                                        observation_error,
                                        float(np.max(np.abs(live_obs - obs))),
                                    )
                                except (ValueError, RuntimeError) as error:
                                    blocked = str(error)
                                    blocked_step = steps
                                    blocked_distance = float(
                                        np.linalg.norm(
                                            env._ee_pos() - env.goal_pos
                                        )
                                    )
                            action = policy.action(obs)
                            max_reference_rate = np.maximum(
                                max_reference_rate,
                                np.abs(action * policy_action_scale),
                            )
                            reference = policy.next_reference(
                                env.data.qpos[:7],
                                action,
                                np.full(7, 10.0),
                                action_scale=policy_action_scale,
                            )
                            obs, _, terminated, truncated, info = env.step(
                                action * policy_action_scale
                            )
                            steps += 1
                            if not np.allclose(
                                reference, env.q_target, atol=1e-7, rtol=0
                            ):
                                raise RuntimeError(
                                    "Deployment and simulation reference updates differ"
                                )
                            minimum = min(minimum, float(info["dist"]))
                            tracking = max(
                                tracking,
                                float(
                                    np.max(
                                        np.abs(env.q_target - env.data.qpos[:7])
                                    )
                                ),
                            )
                            if terminated or truncated:
                                break
                        results.append(
                            {
                                "gravity_base_m_s2": env.model.opt.gravity.tolist(),
                                "target_mode": target_mode,
                                "seed": seed + index,
                                "goal_base_m": env.goal_pos.tolist(),
                                "steps": steps,
                                "success": bool(
                                    info.get("success", False)
                                    and not info.get("collision", False)
                                    and blocked is None
                                ),
                                "legacy_success": bool(
                                    info.get("success", False)
                                    and not info.get("collision", False)
                                ),
                                "collision": bool(info.get("collision", False)),
                                "timeout": bool(info.get("timeout", False)),
                                "deployment_blocked": blocked,
                                "deployment_would_stop_step": blocked_step,
                                "deployment_distance_at_block_m": blocked_distance,
                                "final_q_rad": env.data.qpos[:7].tolist(),
                                "final_distance_m": float(
                                    np.linalg.norm(env._ee_pos() - env.goal_pos)
                                ),
                                "min_distance_m": minimum,
                                "max_tracking_error_rad": tracking,
                                "max_reference_rate_rad_s": max_reference_rate.tolist(),
                                "max_observation_abs_error": observation_error,
                            }
                        )
                    finally:
                        env.close()
    finally:
        policy.close()

    summaries = []
    for z in [-9.81, 9.81]:
        for mode in ["fixed", "random"]:
            group = [
                r
                for r in results
                if r["gravity_base_m_s2"][2] == z and r["target_mode"] == mode
            ]
            summaries.append(
                {
                    "gravity_z": z,
                    "target_mode": mode,
                    "episodes": len(group),
                    "success_rate": float(np.mean([r["success"] for r in group])),
                    "legacy_success_rate": float(
                        np.mean([r["legacy_success"] for r in group])
                    ),
                    "deployment_blocked_rate": float(
                        np.mean([r["deployment_blocked"] is not None for r in group])
                    ),
                    "mean_final_distance_m": float(
                        np.mean([r["final_distance_m"] for r in group])
                    ),
                    "mean_min_distance_m": float(
                        np.mean([r["min_distance_m"] for r in group])
                    ),
                    "max_tracking_error_rad": max(
                        r["max_tracking_error_rad"] for r in group
                    ),
                    "max_reference_rate_rad_s": np.max(
                        [r["max_reference_rate_rad_s"] for r in group], axis=0
                    ).tolist(),
                }
            )
    return {
        "summaries": summaries,
        "episodes": results,
        "devices_connected": False,
        "policy_action_scale": policy_action_scale,
        "scope": (
            "One fixed target and N random targets per gravity setting, all from "
            "selected seed-42 joint start. Legacy simulation continues after recording "
            "the first strict deployment guard failure; success_rate counts only "
            "successes without that guard failure."
        ),
    }


def main() -> None:
    """解析参数、运行离线重力对照评估并将报告写入指定 JSON 路径。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--actor-dir", type=Path, default=ROOT / "assets/model/point_actor"
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=3,
        help="Random goals per gravity setting, plus one fixed goal",
    )
    parser.add_argument("--horizon", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--policy-action-scale", type=float, default=1.0)
    parser.add_argument("--output", type=Path, required=True)
    cli = parser.parse_args()
    if (
        cli.episodes < 1
        or not 1 <= cli.horizon <= 1024
        or cli.output.exists()
        or not np.isfinite(cli.policy_action_scale)
        or not 0 < cli.policy_action_scale <= 1
    ):
        parser.error(
            "Use positive episodes, horizon in [1,1024] and a new output file"
        )
    torch.set_num_threads(1)
    report = evaluate(
        cli.actor_dir,
        cli.episodes,
        cli.horizon,
        cli.seed,
        policy_action_scale=cli.policy_action_scale,
    )
    cli.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(cli.output, report)
    print(json.dumps(report["summaries"], indent=2))


if __name__ == "__main__":
    main()
