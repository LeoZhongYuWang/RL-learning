#!/usr/bin/env python3
"""RM75 策略模型仿真演示与诊断入口（支持 21/28/31 维 RM75 及归档 19 维 UR5 模型）。"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import sys
import time

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.algorithms.policy import (
    Agent,
    load_model_state,
    model_dimensions,
    select_action,
)
from src.envs.env_rm75 import LegacyRM75ObservationEnv, RM75P2PEnv


SUPPORTED_MODEL_ENVS = {
    (19, 6): "UR5-v0",
    (21, 7): "RM75-v0",
    (28, 7): "RM75-v0",
    (31, 7): "RM75Direction-v0",
}


def parse_args() -> argparse.Namespace:
    """解析策略演示与诊断脚本的命令行参数。"""
    parser = argparse.ArgumentParser(
        description="Visualize or batch-evaluate a trained RM75 (or archived UR5) policy."
    )
    parser.add_argument(
        "--env-id",
        choices=("auto", "UR5-v0", "RM75-v0", "RM75Direction-v0"),
        default="auto",
        help="目标环境 ID，默认根据模型权重维度自动识别。",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="模型文件路径（.cleanrl_model 或 checkpoint_latest.pt），省略时自动选 runs/ 最新模型。",
    )
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--target-mode", choices=("random", "fixed"), default="random"
    )
    parser.add_argument(
        "--target-pos",
        type=float,
        nargs=3,
        default=None,
        metavar=("X", "Y", "Z"),
    )
    parser.add_argument("--dist-success-thresh", type=float, default=0.05)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument("--progress-every", type=int, default=100)
    parser.add_argument(
        "--realtime",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="是否按仿真实时节拍播放渲染窗口。",
    )

    args = parser.parse_args()
    if (
        not np.isfinite(args.dist_success_thresh)
        or args.dist_success_thresh <= 0.0
    ):
        parser.error("--dist-success-thresh must be finite and positive")
    if args.episodes <= 0:
        parser.error("--episodes must be greater than zero")
    if args.progress_every < 0:
        parser.error("--progress-every must be non-negative")
    if args.target_mode == "fixed" and args.target_pos is None:
        parser.error("--target-mode fixed requires --target-pos X Y Z")
    return args


def latest_model_path() -> Path:
    """查找 runs/ 目录下最近修改的 .cleanrl_model 模型文件。"""
    candidates = list((PROJECT_ROOT / "runs").glob("**/*.cleanrl_model"))
    if not candidates:
        raise FileNotFoundError("No .cleanrl_model file was found under runs/.")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def resolve_model_path(model_path: str | None) -> Path:
    """解析显式传入的模型路径，或在省略时选取最新模型。"""
    if model_path is None:
        return latest_model_path()
    candidate = Path(model_path).expanduser()
    if candidate.is_file():
        return candidate.resolve()
    project_candidate = PROJECT_ROOT / candidate
    if project_candidate.is_file():
        return project_candidate.resolve()
    raise FileNotFoundError(f"Model file does not exist: {model_path}")


def infer_environment_id(state: dict[str, torch.Tensor]) -> str:
    """根据保存权重中的观测与动作维度推断对应环境 ID。"""
    dimensions = model_dimensions(state)
    try:
        return SUPPORTED_MODEL_ENVS[dimensions]
    except KeyError as exc:
        raise ValueError(
            f"Unsupported model dimensions: {dimensions[0]} obs / {dimensions[1]} act. "
            "Supported: RM75-v0 (21/7 or legacy 28/7), RM75Direction-v0 (31/7), UR5-v0 (19/6)."
        ) from exc


def _load_archived_ur5_env_class():
    """按需加载归档中的历史 UR5P2PEnv 以兼容 19 维旧模型展示。"""
    candidates = [
        PROJECT_ROOT / "archive/ur5_legacy/env.py",
        PROJECT_ROOT / "env.py",
    ]
    env_file = next((p for p in candidates if p.is_file()), None)
    if env_file is None:
        raise FileNotFoundError(
            "Archived UR5 environment file not found under archive/ur5_legacy/env.py"
        )
    spec = importlib.util.spec_from_file_location("_archived_ur5_env", env_file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    ur5_scene = PROJECT_ROOT / "archive/ur5_legacy/assets/scene.xml"
    if ur5_scene.is_file():
        module.UR5_SCENE_XML = str(ur5_scene)
    return module.UR5P2PEnv


def create_environment(
    env_id: str,
    *,
    seed: int,
    target_mode: str,
    target_pos,
    dist_success_thresh: float,
    render_mode,
    observation_dim: int,
):
    """按环境 ID 与观测维度实例化匹配的仿真环境。"""
    kwargs = {
        "render_mode": render_mode,
        "seed": seed,
        "target_mode": target_mode,
        "target_pos": tuple(target_pos) if target_pos is not None else None,
    }
    if env_id == "UR5-v0":
        ur5_cls = _load_archived_ur5_env_class()
        return ur5_cls(**kwargs)
    if env_id == "RM75Direction-v0":
        if observation_dim != 31:
            raise ValueError("RM75Direction-v0 requires 31 observations")
        return RM75P2PEnv(
            **kwargs,
            require_direction=True,
            dist_success_thresh=dist_success_thresh,
        )
    if env_id == "RM75-v0":
        if observation_dim == 28:
            env_class = LegacyRM75ObservationEnv
        elif observation_dim == 21:
            env_class = RM75P2PEnv
        else:
            raise ValueError("RM75-v0 requires 21 or 28 observations")
        return env_class(**kwargs, dist_success_thresh=dist_success_thresh)
    raise ValueError(f"Unsupported environment: {env_id}")


def load_agent(state: dict[str, torch.Tensor], env, env_id: str) -> Agent:
    """校验权重维度与环境一致并构建 CPU 推理用 Agent。"""
    model_shape = model_dimensions(state)
    env_shape = (
        int(np.prod(env.observation_space.shape)),
        int(np.prod(env.action_space.shape)),
    )
    if model_shape != env_shape:
        raise ValueError(
            f"The model expects {model_shape[0]} observations and "
            f"{model_shape[1]} actions, but {env_id} provides "
            f"{env_shape[0]} observations and {env_shape[1]} actions."
        )
    agent = Agent(env).to(torch.device("cpu"))
    agent.load_state_dict(state)
    agent.eval()
    return agent


def main() -> None:
    """运行多回合策略演示与逐回合诊断统计。"""
    args = parse_args()
    model_path = resolve_model_path(args.model_path)
    state = load_model_state(model_path)
    observation_dim, action_dim = model_dimensions(state)
    env_id = (
        infer_environment_id(state) if args.env_id == "auto" else args.env_id
    )

    render_mode = None if args.headless else "human"
    env = create_environment(
        env_id,
        seed=args.seed,
        target_mode=args.target_mode,
        target_pos=args.target_pos,
        dist_success_thresh=args.dist_success_thresh,
        render_mode=render_mode,
        observation_dim=observation_dim,
    )
    agent = load_agent(state, env, env_id)

    action_mode = "stochastic" if args.stochastic else "deterministic"
    print(f"Model: {model_path}")
    print(f"Environment: {env_id}")
    print(f"Observation dimensions: {observation_dim}")
    print(f"Action dimensions: {action_dim}")
    print(f"Action mode: {action_mode}")
    print(f"Target mode: {args.target_mode}")

    if env_id in {"RM75-v0", "RM75Direction-v0"}:
        print(
            "Success distance threshold: "
            f"{env.reward_cfg['dist_success_thresh']:.3f} m"
        )
        if observation_dim == 28:
            print(
                "Legacy 28-D observation compatibility enabled. "
                "Physics and reset logic use the current environment."
            )

    results: list[dict[str, float | int | bool | str]] = []
    simulation_step_seconds = float(env.model.opt.timestep * env.substeps)

    try:
        for episode in range(args.episodes):
            observation, _ = env.reset(seed=args.seed + episode)
            initial_distance = float(env.prev_dist)
            min_distance = initial_distance
            previous_tcp = env.data.site_xpos[env.ee_sid].copy()
            total_reward = 0.0
            info: dict = {}

            if not args.headless:
                print(
                    f"\nEpisode {episode + 1}/{args.episodes}: "
                    f"goal={np.round(env.goal_pos, 4)}, "
                    f"initial_dist={initial_distance:.4f}"
                )

            step = 0
            for step in range(1, env.horizon + 1):
                wall_start = time.perf_counter()
                action = select_action(
                    agent, observation, stochastic=args.stochastic
                )
                previous_q = env.data.qpos[: env.nq].copy()
                previous_q_ref = env.q_target[: env.nq].copy()
                observation, reward, terminated, truncated, info = env.step(
                    action
                )

                min_distance = min(min_distance, float(info["dist"]))
                reference_delta = env.q_target[: env.nq] - previous_q_ref
                joint_delta = env.data.qpos[: env.nq] - previous_q
                current_tcp = env.data.site_xpos[env.ee_sid].copy()
                tcp_speed = float(
                    np.linalg.norm(current_tcp - previous_tcp)
                    / simulation_step_seconds
                )
                previous_tcp = current_tcp
                total_reward += float(reward)

                if args.progress_every and step % args.progress_every == 0:
                    q = env.data.qpos[: env.nq]
                    q_ref = env.q_target[: env.nq]
                    tracking_error = float(np.max(np.abs(q_ref - q)))
                    lag_joint = int(np.argmax(np.abs(q_ref - q)))
                    joint_ranges = env.model.jnt_range[: env.nq]
                    limited = env.model.jnt_limited[: env.nq].astype(bool)
                    near_limit = (
                        np.flatnonzero(
                            limited
                            & (
                                (np.abs(q_ref - joint_ranges[:, 0]) < 0.01)
                                | (np.abs(q_ref - joint_ranges[:, 1]) < 0.01)
                            )
                        )
                        + 1
                    )
                    print(
                        f"  step={step}, dist={float(info['dist']):.4f}, "
                        f"reward={float(reward):.3f}, "
                        f"tcp_speed={tcp_speed:.4f}m/s, "
                        f"track_err={tracking_error:.4f}rad, "
                        f"dqref_max={np.max(np.abs(reference_delta)):.4f}rad, "
                        f"lag_joint={lag_joint + 1}, "
                        f"dqref_j={reference_delta[lag_joint]:+.4f}rad, "
                        f"dq_j={joint_delta[lag_joint]:+.4f}rad, "
                        f"qref_limits={near_limit.tolist()}"
                    )

                if not args.headless and args.realtime:
                    elapsed = time.perf_counter() - wall_start
                    time.sleep(max(0.0, simulation_step_seconds - elapsed))

                if terminated or truncated:
                    break

            success = bool(info.get("success", False))
            collision = bool(info.get("collision", False))
            timeout = not success and not collision
            reason = (
                "success"
                if success
                else "collision"
                if collision
                else "timeout"
            )
            final_distance = float(info.get("dist", np.nan))
            final_direction_angle = info.get("direction_angle_deg", np.nan)
            final_direction_angle = (
                np.nan
                if final_direction_angle is None
                else float(final_direction_angle)
            )
            results.append(
                {
                    "success": success,
                    "collision": collision,
                    "timeout": timeout,
                    "reason": reason,
                    "steps": step,
                    "initial_distance": initial_distance,
                    "final_distance": final_distance,
                    "min_distance": min_distance,
                    "final_direction_angle_deg": final_direction_angle,
                    "position_success": bool(
                        info.get(
                            "position_reached",
                            info.get("position_success", success),
                        )
                    ),
                    "angle_success": bool(info.get("angle_reached", False)),
                    "pose_reached": bool(info.get("pose_reached", False)),
                    "min_direction_angle_at_position_deg": float(
                        info.get("min_direction_angle_at_position_deg", 180.0)
                    ),
                    "return": total_reward,
                }
            )
            print(
                f"Episode {episode + 1:03d}: {reason:9s} | "
                f"seed={args.seed + episode} | "
                f"goal={np.round(env.goal_pos, 4)} | "
                f"steps={step:4d} | final_dist={final_distance:.4f} | "
                f"min_dist={min_distance:.4f} | "
                f"entered_5cm={min_distance < 0.05} | "
                f"direction={final_direction_angle:6.2f} deg | "
                f"return={total_reward:.2f}"
            )
    finally:
        env.close()

    success_rate = np.mean([item["success"] for item in results])
    collision_rate = np.mean([item["collision"] for item in results])
    timeout_rate = np.mean([item["timeout"] for item in results])
    mean_steps = np.mean([item["steps"] for item in results])
    mean_initial_distance = np.mean(
        [item["initial_distance"] for item in results]
    )
    mean_final_distance = np.mean([item["final_distance"] for item in results])
    mean_return = np.mean([item["return"] for item in results])
    position_success_rate = np.mean(
        [item["position_success"] for item in results]
    )
    angle_success_rate = np.mean([item["angle_success"] for item in results])
    pose_reached_rate = np.mean([item["pose_reached"] for item in results])
    mean_min_angle_at_position = np.mean(
        [item["min_direction_angle_at_position_deg"] for item in results]
    )
    direction_angles = np.asarray(
        [item["final_direction_angle_deg"] for item in results],
        dtype=np.float64,
    )
    mean_direction_angle = (
        float(np.nanmean(direction_angles))
        if not np.all(np.isnan(direction_angles))
        else np.nan
    )
    entered_5cm_rate = np.mean([item["min_distance"] < 0.05 for item in results])
    mean_min_distance = np.mean([item["min_distance"] for item in results])

    print("\nEvaluation summary")
    print(f"  episodes:             {len(results)}")
    print(f"  success_rate:         {success_rate:.3f}")
    if env_id == "RM75Direction-v0":
        print(f"  position_success_rate:{position_success_rate:9.3f}")
        print(f"  angle_success_rate:   {angle_success_rate:.3f}")
        print(f"  pose_reached_rate:    {pose_reached_rate:.3f}")
        print(
            f"  mean_min_angle_at_position_deg: {mean_min_angle_at_position:.2f}"
        )
        print("  (180 deg represents an episode that never reached position.)")
    print(f"  collision_rate:       {collision_rate:.3f}")
    print(f"  timeout_rate:         {timeout_rate:.3f}")
    print(f"  mean_steps:           {mean_steps:.1f}")
    print(f"  mean_initial_distance:{mean_initial_distance:9.4f}")
    print(f"  mean_final_distance:  {mean_final_distance:.4f}")
    if env_id == "RM75Direction-v0":
        print(f"  mean_direction_deg:   {mean_direction_angle:.2f}")
    print(f"  mean_return:          {mean_return:.2f}")
    print(f"  entered_5cm_rate:     {entered_5cm_rate:.3f}")
    print(f"  mean_min_distance:    {mean_min_distance:.4f}")


if __name__ == "__main__":
    main()
