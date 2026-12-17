#!/usr/bin/env python3
"""纯离线固定种子批量评估入口，输出结构化 JSON 指标汇总。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.demo_ppo import (
    create_environment,
    infer_environment_id,
    load_agent,
    resolve_model_path,
)
from src.algorithms.policy import load_model_state, model_dimensions, select_action


def parse_args() -> argparse.Namespace:
    """解析批量评估脚本命令行参数。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument(
        "--env-id",
        choices=("auto", "UR5-v0", "RM75-v0", "RM75Direction-v0"),
        default="auto",
    )
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=30000)
    parser.add_argument(
        "--target-mode", choices=("random", "fixed"), default="random"
    )
    parser.add_argument(
        "--target-pos", type=float, nargs=3, default=None, metavar=("X", "Y", "Z")
    )
    parser.add_argument("--dist-success-thresh", type=float, default=0.05)
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    """加载指定模型在固定种子集上无头评估并打印/写入 JSON 摘要。"""
    args = parse_args()
    torch.set_num_threads(1)
    model_path = resolve_model_path(args.model_path)
    state = load_model_state(model_path)
    obs_dim, act_dim = model_dimensions(state)
    env_id = (
        infer_environment_id(state) if args.env_id == "auto" else args.env_id
    )

    env = create_environment(
        env_id,
        seed=args.seed,
        target_mode=args.target_mode,
        target_pos=args.target_pos,
        dist_success_thresh=args.dist_success_thresh,
        render_mode=None,
        observation_dim=obs_dim,
    )
    agent = load_agent(state, env, env_id)

    rows = []
    try:
        for episode in range(args.episodes):
            obs, _ = env.reset(seed=args.seed + episode)
            min_dist = float(env.prev_dist)
            total_reward = 0.0
            info: dict = {}
            steps = 0
            for steps in range(1, env.horizon + 1):
                action = select_action(agent, obs, stochastic=args.stochastic)
                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += float(reward)
                if info.get("dist") is not None:
                    min_dist = min(min_dist, float(info["dist"]))
                if terminated or truncated:
                    break
            rows.append(
                {
                    "seed": args.seed + episode,
                    "success": bool(info.get("success", False)),
                    "collision": bool(info.get("collision", False)),
                    "steps": steps,
                    "final_distance": float(info.get("dist", np.nan)),
                    "min_distance": min_dist,
                    "direction_angle_deg": (
                        None
                        if info.get("direction_angle_deg") is None
                        else float(info["direction_angle_deg"])
                    ),
                    "return": total_reward,
                }
            )
    finally:
        env.close()

    angles = [
        r["direction_angle_deg"]
        for r in rows
        if r["direction_angle_deg"] is not None
    ]
    summary = {
        "model_path": str(model_path),
        "env_id": env_id,
        "obs_dim": obs_dim,
        "action_dim": act_dim,
        "episodes": len(rows),
        "seed": args.seed,
        "dist_success_thresh": args.dist_success_thresh,
        "stochastic": bool(args.stochastic),
        "success_rate": float(np.mean([r["success"] for r in rows])),
        "collision_rate": float(np.mean([r["collision"] for r in rows])),
        "mean_steps": float(np.mean([r["steps"] for r in rows])),
        "mean_final_distance": float(
            np.mean([r["final_distance"] for r in rows])
        ),
        "mean_min_distance": float(np.mean([r["min_distance"] for r in rows])),
        "entered_5cm_rate": float(
            np.mean([r["min_distance"] < 0.05 for r in rows])
        ),
        "mean_direction_angle_deg": (
            float(np.mean(angles)) if angles else None
        ),
        "mean_return": float(np.mean([r["return"] for r in rows])),
    }
    text = json.dumps(summary, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
