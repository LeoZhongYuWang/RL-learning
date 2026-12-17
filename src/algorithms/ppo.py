"""RM75 连续动作 PPO 训练流程、近处起点包装器、固定评估与断点续训。"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import random
import signal
import time
from typing import Optional, Tuple

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter

import src.envs  # noqa: F401  # 注册 RM75-v0 与 RM75Direction-v0
from src.algorithms.policy import (
    CHECKPOINT_FORMAT_VERSION,
    Agent,
    compute_action_std,
    is_full_training_checkpoint,
    load_agent_weights,
    resolve_training_path,
    torch_load_weights,
)
from src.simulation.controller import capture_sim_state, restore_sim_state
from src.simulation.scene import PROJECT_ROOT


# ==================== 1. 训练参数配置 ====================

@dataclass
class Args:
    """PPO 训练、微调、断点续训与固定种子评估参数定义。"""

    exp_name: str = "ppo_continuous_action"
    seed: int = 1
    torch_deterministic: bool = True
    cuda: bool = True
    track: bool = True
    wandb_project_name: str = "rm75"
    wandb_entity: Optional[str] = None
    save_model: bool = True
    init_from: Optional[str] = None
    resume_from: Optional[str] = None
    checkpoint_interval: int = 100000

    env_id: str = "RM75-v0"
    total_timesteps: int = 1000000
    learning_rate: float = 1e-4
    num_envs: int = 1
    num_steps: int = 2048
    anneal_lr: bool = True
    gamma: float = 0.995
    gae_lambda: float = 0.95
    num_minibatches: int = 16
    update_epochs: int = 5
    norm_adv: bool = True
    clip_coef: float = 0.2
    clip_vloss: bool = True
    ent_coef: float = 0.0001
    initial_action_std: float = 0.30
    final_action_std: float = 0.12
    action_std_hold_fraction: float = 0.25
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float = 0.02

    target_mode: str = "random"
    target_pos: Optional[Tuple[float, float, float]] = None
    dist_success_thresh: float = 0.05
    collision_penalty: float = 75.0
    near_start_probability: float = 0.0
    near_start_from: Optional[str] = None

    eval_interval: int = 0
    eval_episodes: int = 100
    eval_seed: int = 20000
    eval_max_collision_rate: float = 0.10
    eval_target_success: float = 0.82

    batch_size: int = 0
    minibatch_size: int = 0
    num_iterations: int = 0


# ==================== 2. 环境工厂与方向近处起点包装器 ====================

def environment_kwargs(env_id: str, args: Args, *, render_mode=None) -> dict:
    """按环境 ID 构造对应的 Gym 初始化参数字典。"""
    kwargs = {
        "render_mode": render_mode,
        "target_mode": args.target_mode,
        "target_pos": args.target_pos,
    }
    if env_id in {"RM75-v0", "RM75Direction-v0"}:
        kwargs.update(
            {
                "collision_penalty": args.collision_penalty,
                "dist_success_thresh": args.dist_success_thresh,
            }
        )
    if env_id == "RM75Direction-v0":
        kwargs["near_start_probability"] = args.near_start_probability
    return kwargs


class ArrivalStartWrapper(gym.Wrapper):
    """仅限训练期 reset：用冻结策略前置推进构造方向任务近处起点。"""

    prefix_limit = 512

    def __init__(self, env, model_path: str, probability: float):
        """加载冻结前置教师策略并校验方向任务配置。"""
        super().__init__(env)
        if (
            not self.unwrapped.require_direction
            or self.unwrapped.near_start_probability != 0
        ):
            raise ValueError(
                "arrival starts require a direction environment with IK near starts disabled"
            )
        if not np.isfinite(probability) or not 0.0 <= probability <= 1.0:
            raise ValueError("arrival-start probability must be in [0, 1]")
        self.probability = float(probability)
        self.teacher = Agent(env)
        load_agent_weights(model_path, self.teacher, "cpu")
        self.teacher.eval().requires_grad_(False)

    def reset(self, *, seed=None, options=None):
        """按概率运行冻结教师策略到达 6 cm 近邻，失败则回滚至原始起点。"""
        obs, info = self.env.reset(seed=seed, options=options)
        base = self.unwrapped
        if self.probability == 0.0 or base.rng.random() >= self.probability:
            return obs, info
        base.near_start_requested = True
        saved = capture_sim_state(base.model, base.data)
        q_target = base.q_target.copy()
        for _ in range(min(self.prefix_limit, base.horizon)):
            with torch.no_grad():
                action = torch.tanh(
                    self.teacher.actor_mean(
                        torch.as_tensor(obs[None], dtype=torch.float32)
                    )
                )[0].numpy()
            obs, _, terminated, truncated, info = self.env.step(action)
            base.arrival_prefix_steps += 1
            qualified = info["position_success"] and info["direction_success"]
            if terminated or truncated or info["collision"] or qualified:
                break
            if info["dist"] <= 0.06:
                base.near_start = True
                base.start_pos = base._ee_pos()
                base._update_visualization_sites()
                return base._finish_reset()
        restore_sim_state(base.model, base.data, saved)
        base.q_target = q_target
        return base._finish_reset()


def make_env(env_id: str, *, args: Args):
    """生成用于 SyncVectorEnv 的单环境构建闭包。"""

    def thunk():
        kwargs = environment_kwargs(env_id, args, render_mode=None)
        arrival_starts = (
            env_id == "RM75Direction-v0"
            and args.near_start_from is not None
            and args.near_start_probability > 0.0
        )
        if arrival_starts:
            kwargs["near_start_probability"] = 0.0
        env = gym.make(env_id, **kwargs)
        if arrival_starts:
            env = ArrivalStartWrapper(
                env, args.near_start_from, args.near_start_probability
            )
        env = gym.wrappers.RecordEpisodeStatistics(env)
        return env

    return thunk


def log_scalars(
    writer: SummaryWriter,
    metrics: dict,
    global_step: int,
    *,
    prefix: str = "charts",
) -> None:
    """将一组标量指标写入 TensorBoard。"""
    for name, value in metrics.items():
        writer.add_scalar(f"{prefix}/{name}", float(value), global_step)


# ==================== 3. 断点序列化与续训恢复 ====================

def _capture_numpy_random_state() -> dict:
    """捕获全局 NumPy 随机数生成器状态。"""
    name, keys, position, has_gauss, cached_gaussian = np.random.get_state()
    return {
        "name": name,
        "keys": torch.as_tensor(keys.astype(np.int64)),
        "position": int(position),
        "has_gauss": int(has_gauss),
        "cached_gaussian": float(cached_gaussian),
    }


def _restore_numpy_random_state(state: dict) -> None:
    """恢复全局 NumPy 随机数生成器状态。"""
    keys = state["keys"].cpu().numpy().astype(np.uint32)
    np.random.set_state(
        (
            state["name"],
            keys,
            int(state["position"]),
            int(state["has_gauss"]),
            float(state["cached_gaussian"]),
        )
    )


def save_training_checkpoint(
    path: Path | str,
    agent: Agent,
    optimizer: optim.Optimizer,
    *,
    global_step: int,
    completed_iteration: int,
    args: Args,
    run_name: str,
    wandb_run_id=None,
    best_eval_metrics=None,
) -> Path:
    """原子保存完整 PPO 训练状态（网络、优化器、步数、参数与随机种子）。"""
    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = checkpoint_path.with_suffix(
        checkpoint_path.suffix + ".tmp"
    )
    agent_device = next(agent.parameters()).device
    payload = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "agent_state_dict": agent.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "global_step": int(global_step),
        "completed_iteration": int(completed_iteration),
        "args": asdict(args),
        "run_name": str(run_name),
        "wandb_run_id": wandb_run_id,
        "best_eval_metrics": best_eval_metrics,
        "python_random_state": random.getstate(),
        "numpy_random_state": _capture_numpy_random_state(),
        "torch_random_state": torch.get_rng_state(),
        "cuda_random_state": (
            torch.cuda.get_rng_state_all()
            if agent_device.type == "cuda"
            else None
        ),
    }
    try:
        torch.save(payload, temporary_path)
        os.replace(temporary_path, checkpoint_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    return checkpoint_path


def load_training_checkpoint(
    path: Path | str,
    agent: Agent,
    optimizer: optim.Optimizer,
    device: torch.device | str,
) -> dict:
    """从完整检查点恢复网络、优化器与各级随机数生成器状态。"""
    checkpoint_path = resolve_training_path(path)
    payload = torch_load_weights(checkpoint_path, device)
    if not is_full_training_checkpoint(payload):
        raise ValueError(
            "--resume-from requires a versioned full training checkpoint; "
            "use --init-from for legacy .cleanrl_model weights"
        )

    agent.load_state_dict(payload["agent_state_dict"], strict=True)
    optimizer.load_state_dict(payload["optimizer_state_dict"])
    random.setstate(payload["python_random_state"])
    _restore_numpy_random_state(payload["numpy_random_state"])
    torch.set_rng_state(payload["torch_random_state"].cpu())
    cuda_state = payload.get("cuda_random_state")
    if cuda_state is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([state.cpu() for state in cuda_state])
    return payload


def next_checkpoint_step(
    global_step: int,
    checkpoint_interval: int,
) -> int | None:
    """计算下一个严格步数保存/评估边界，间隔不大于 0 时返回 None。"""
    if checkpoint_interval <= 0:
        return None
    return ((int(global_step) // int(checkpoint_interval)) + 1) * int(
        checkpoint_interval
    )


RESUME_CONFIG_FIELDS = (
    "seed",
    "torch_deterministic",
    "track",
    "wandb_project_name",
    "wandb_entity",
    "save_model",
    "checkpoint_interval",
    "env_id",
    "total_timesteps",
    "learning_rate",
    "num_envs",
    "num_steps",
    "anneal_lr",
    "gamma",
    "gae_lambda",
    "num_minibatches",
    "update_epochs",
    "norm_adv",
    "clip_coef",
    "clip_vloss",
    "ent_coef",
    "initial_action_std",
    "final_action_std",
    "action_std_hold_fraction",
    "vf_coef",
    "max_grad_norm",
    "target_kl",
    "target_mode",
    "target_pos",
    "collision_penalty",
    "dist_success_thresh",
    "near_start_probability",
    "near_start_from",
    "eval_interval",
    "eval_episodes",
    "eval_seed",
    "eval_max_collision_rate",
    "eval_target_success",
)


def apply_resume_configuration(args: Args, checkpoint_payload: dict) -> Args:
    """将检查点中保存的训练超参数回填到当前 Args 实例。"""
    saved_args = checkpoint_payload["args"]
    for field_name in RESUME_CONFIG_FIELDS:
        if field_name in saved_args:
            setattr(args, field_name, saved_args[field_name])
    return args


# ==================== 4. 固定种子确定性评估与选模 ====================

def should_update_best(
    metrics: dict,
    best_metrics: dict | None,
    max_collision_rate: float,
) -> bool:
    """在碰撞率满足上限时按任务优先级比较是否更新最佳模型。"""
    if metrics["collision_rate"] > max_collision_rate:
        return False
    if best_metrics is None:
        return True
    if "pose_reached_rate" in metrics:

        def direction_rank(item):
            return (
                item["success_rate"],
                item.get("pose_reached_rate", 0.0),
                -item.get("mean_min_direction_angle_at_position_deg", 180.0),
                -item["collision_rate"],
                item.get("position_success_rate", 0.0),
                -item["mean_final_distance"],
            )

        return direction_rank(metrics) > direction_rank(best_metrics)
    candidate_rank = (
        metrics["success_rate"],
        -metrics["collision_rate"],
        -metrics["mean_final_distance"],
        -metrics.get("mean_final_direction_angle_deg", 0.0),
    )
    best_rank = (
        best_metrics["success_rate"],
        -best_metrics["collision_rate"],
        -best_metrics["mean_final_distance"],
        -best_metrics.get("mean_final_direction_angle_deg", 0.0),
    )
    return candidate_rank > best_rank


@torch.no_grad()
def evaluate_policy(
    agent: Agent,
    args: Args,
    device: torch.device | str,
    *,
    near_start: bool = False,
) -> dict:
    """执行固定种子确定性策略评估并汇总成功率、碰撞率与距离/角度指标。"""
    kwargs = environment_kwargs(args.env_id, args, render_mode=None)
    if args.env_id == "RM75Direction-v0":
        kwargs["near_start_probability"] = 1.0 if near_start else 0.0
    eval_env = gym.make(args.env_id, **kwargs)
    successes, collisions, final_distances, min_distances = [], [], [], []
    final_direction_angles, position_successes = [], []
    angle_successes, pose_reached, min_angles_at_position = [], [], []
    episode_lengths, valid_starts = [], []
    was_training = agent.training
    agent.eval()
    try:
        horizon = int(getattr(eval_env.unwrapped, "horizon", 1024))
        for episode in range(args.eval_episodes):
            observation, reset_info = eval_env.reset(
                seed=args.eval_seed + episode
            )
            valid_start = not near_start or bool(
                reset_info.get("near_start", False)
            )
            valid_starts.append(float(valid_start))
            info = reset_info
            min_distance = float(reset_info.get("dist", np.inf))
            step = 0
            for step in range(1, horizon + 1):
                if not valid_start:
                    step = 0
                    break
                observation_tensor = torch.as_tensor(
                    observation[None, :], dtype=torch.float32, device=device
                )
                action = (
                    torch.tanh(agent.actor_mean(observation_tensor))[0]
                    .cpu()
                    .numpy()
                )
                observation, _, terminated, truncated, info = eval_env.step(
                    action
                )
                if info.get("dist") is not None:
                    min_distance = min(min_distance, float(info["dist"]))
                if terminated or truncated:
                    break
            successes.append(float(bool(info.get("success", False))))
            collisions.append(float(bool(info.get("collision", False))))
            final_distances.append(float(info.get("dist", np.nan)))
            min_distances.append(min_distance)
            direction_angle = info.get("direction_angle_deg", np.nan)
            final_direction_angles.append(
                np.nan if direction_angle is None else float(direction_angle)
            )
            position_successes.append(
                float(
                    bool(
                        info.get(
                            "position_reached",
                            info.get(
                                "position_success", info.get("success", False)
                            ),
                        )
                    )
                )
            )
            angle_successes.append(
                float(bool(info.get("angle_reached", False)))
            )
            pose_reached.append(float(bool(info.get("pose_reached", False))))
            min_angles_at_position.append(
                float(info.get("min_direction_angle_at_position_deg", 180.0))
            )
            episode_lengths.append(float(step))
    finally:
        eval_env.close()
        agent.train(was_training)

    metrics = {
        "success_rate": float(np.mean(successes)),
        "collision_rate": float(np.mean(collisions)),
        "mean_final_distance": float(np.mean(final_distances)),
        "mean_final_direction_angle_deg": float(
            np.nanmean(final_direction_angles)
            if not np.all(np.isnan(final_direction_angles))
            else 0.0
        ),
        "position_success_rate": float(np.mean(position_successes)),
        "mean_episode_length": float(np.mean(episode_lengths)),
    }
    if args.env_id == "RM75-v0" and args.target_mode != "none":
        entered_5cm = np.asarray(min_distances) < 0.05
        failed = np.asarray(successes) == 0.0
        metrics.update(
            {
                "entered_5cm_rate": float(np.mean(entered_5cm)),
                "near_failure_rate": float(np.mean(entered_5cm & failed)),
                "never_entered_5cm_rate": float(np.mean(~entered_5cm & failed)),
                "mean_min_distance": float(np.mean(min_distances)),
            }
        )
    if args.env_id == "RM75Direction-v0":
        metrics.update(
            {
                "angle_success_rate": float(np.mean(angle_successes)),
                "pose_reached_rate": float(np.mean(pose_reached)),
                "mean_min_direction_angle_at_position_deg": float(
                    np.mean(min_angles_at_position)
                ),
            }
        )
    if near_start:
        metrics["valid_start_rate"] = float(np.mean(valid_starts))
    return metrics


def save_best_metrics(path: Path | str, metrics: dict) -> Path:
    """原子写入最佳模型的评估指标 JSON 文件。"""
    metrics_path = Path(path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = metrics_path.with_suffix(metrics_path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8"
    )
    os.replace(temporary_path, metrics_path)
    return metrics_path


def evaluate_and_maybe_save_best(
    agent: Agent,
    args: Args,
    device: torch.device | str,
    writer: SummaryWriter,
    *,
    global_step: int,
    best_metrics: dict | None,
    best_model_path: Path,
    best_metrics_path: Path,
) -> tuple[dict | None, bool]:
    """执行评估、记录日志并在成绩提升时保存最佳权重。"""
    metrics = evaluate_policy(agent, args, device)
    metrics["global_step"] = int(global_step)
    metrics["meets_acceptance"] = bool(
        metrics["success_rate"] >= args.eval_target_success
        and metrics["collision_rate"] <= args.eval_max_collision_rate
    )
    log_scalars(writer, metrics, global_step, prefix="eval")

    print(
        "Fixed-seed evaluation: "
        f"success={metrics['success_rate']:.3f}, "
        f"collision={metrics['collision_rate']:.3f}, "
        f"final_dist={metrics['mean_final_distance']:.4f}, "
        f"direction_deg={metrics['mean_final_direction_angle_deg']:.2f}, "
        f"steps={metrics['mean_episode_length']:.1f}, "
        f"acceptance={metrics['meets_acceptance']}"
    )
    if args.env_id == "RM75Direction-v0" and args.near_start_probability > 0.0:
        near_metrics = evaluate_policy(agent, args, device, near_start=True)
        log_scalars(writer, near_metrics, global_step, prefix="eval_near")
        print(
            f"Near-start evaluation: success={near_metrics['success_rate']:.3f}, "
            f"pose_reached={near_metrics['pose_reached_rate']:.3f}, "
            f"valid_start={near_metrics['valid_start_rate']:.3f}"
        )
    if not should_update_best(metrics, best_metrics, args.eval_max_collision_rate):
        return best_metrics, False

    if args.save_model:
        torch.save(agent.state_dict(), best_model_path)
        save_best_metrics(best_metrics_path, metrics)
        print(f"new best model saved to {best_model_path}")
    return metrics, True


# ==================== 5. PPO 训练主循环 ====================

def train(args: Args) -> Path:
    """运行完整的 RM75 PPO 训练、定期评估与安全断点保存主流程。"""
    if args.init_from is not None and args.resume_from is not None:
        raise ValueError("--init-from and --resume-from are mutually exclusive")
    if args.checkpoint_interval < 0:
        raise ValueError("checkpoint_interval must be non-negative")
    if args.collision_penalty < 0.0:
        raise ValueError("collision_penalty must be non-negative")
    if not 0.0 <= args.near_start_probability <= 1.0:
        raise ValueError("near_start_probability must be within [0, 1]")
    if args.near_start_probability > 0.0 and args.env_id != "RM75Direction-v0":
        raise ValueError("near starts require RM75Direction-v0")
    if args.eval_interval < 0:
        raise ValueError("eval_interval must be non-negative")
    if args.eval_episodes <= 0:
        raise ValueError("eval_episodes must be positive")
    if not 0.0 <= args.eval_max_collision_rate <= 1.0:
        raise ValueError("eval_max_collision_rate must be within [0, 1]")
    if not 0.0 <= args.eval_target_success <= 1.0:
        raise ValueError("eval_target_success must be within [0, 1]")

    resume_preview = None
    resume_path = None
    if args.resume_from is not None:
        resume_path = resolve_training_path(args.resume_from)
        resume_preview = torch_load_weights(resume_path, "cpu")
        if not is_full_training_checkpoint(resume_preview):
            raise ValueError(
                "--resume-from requires checkpoint_latest.pt; "
                "use --init-from for legacy .cleanrl_model weights"
            )
        apply_resume_configuration(args, resume_preview)

    if args.near_start_from is not None:
        if args.env_id != "RM75Direction-v0" or args.near_start_probability <= 0:
            raise ValueError(
                "--near-start-from requires RM75Direction-v0 and a positive near-start probability"
            )
        if args.target_mode == "none":
            raise ValueError("arrival starts require a target")
        args.near_start_from = str(resolve_training_path(args.near_start_from))

    args.batch_size = int(args.num_envs * args.num_steps)
    args.minibatch_size = int(args.batch_size // args.num_minibatches)
    args.num_iterations = args.total_timesteps // args.batch_size
    if not (args.initial_action_std >= args.final_action_std > 0.0):
        raise ValueError(
            "action std schedule requires initial_action_std >= final_action_std > 0"
        )
    if not 0.0 <= args.action_std_hold_fraction < 1.0:
        raise ValueError("action_std_hold_fraction must be within [0, 1)")
    if args.num_iterations < 1:
        raise ValueError(
            "total_timesteps must contain at least one complete PPO batch"
        )

    if resume_preview is None:
        run_name = (
            f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
        )
        run_directory = PROJECT_ROOT / "runs" / run_name
        resume_global_step = 0
    else:
        if resume_path.parent.name == "checkpoints":
            run_directory = resume_path.parent.parent
            run_name = run_directory.name
        else:
            run_name = resume_preview["run_name"]
            run_directory = PROJECT_ROOT / "runs" / run_name
        resume_global_step = int(resume_preview["global_step"])

    wandb_run = None
    if args.track:
        import wandb

        wandb_kwargs = {}
        if resume_preview is not None and resume_preview.get("wandb_run_id"):
            wandb_kwargs.update(
                {"id": resume_preview["wandb_run_id"], "resume": "allow"}
            )
        wandb_run = wandb.init(
            project=args.wandb_project_name,
            entity=args.wandb_entity,
            sync_tensorboard=True,
            config=vars(args),
            name=run_name,
            monitor_gym=True,
            save_code=True,
            **wandb_kwargs,
        )
    writer = SummaryWriter(
        str(run_directory),
        purge_step=(resume_global_step if resume_preview is not None else None),
    )
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s"
        % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
    )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic
    device = torch.device(
        "cuda" if torch.cuda.is_available() and args.cuda else "cpu"
    )

    envs = gym.vector.SyncVectorEnv(
        [make_env(args.env_id, args=args) for _ in range(args.num_envs)],
        autoreset_mode=gym.vector.AutoresetMode.DISABLED,
    )
    assert isinstance(
        envs.single_action_space, gym.spaces.Box
    ), "only continuous action space is supported"

    agent = Agent(envs, initial_action_std=args.initial_action_std).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)

    global_step = 0
    completed_iteration = 0
    start_iteration = 1
    if args.init_from is not None:
        source_kind = load_agent_weights(args.init_from, agent, device)
        print(
            f"Fine-tune initialization loaded ({source_kind}): "
            f"{resolve_training_path(args.init_from)}"
        )
    elif resume_path is not None:
        resume_payload = load_training_checkpoint(
            resume_path, agent, optimizer, device
        )
        global_step = int(resume_payload["global_step"])
        completed_iteration = int(resume_payload["completed_iteration"])
        start_iteration = completed_iteration + 1
        if completed_iteration > args.num_iterations:
            raise ValueError(
                "checkpoint iteration exceeds the saved training plan"
            )
        print(
            f"Resuming run {run_name} from global_step={global_step}, "
            f"next_iteration={start_iteration}/{args.num_iterations}"
        )

    obs = torch.zeros(
        (args.num_steps, args.num_envs) + envs.single_observation_space.shape
    ).to(device)
    actions = torch.zeros(
        (args.num_steps, args.num_envs) + envs.single_action_space.shape
    ).to(device)
    logprobs = torch.zeros((args.num_steps, args.num_envs)).to(device)
    rewards = torch.zeros((args.num_steps, args.num_envs)).to(device)
    dones = torch.zeros((args.num_steps, args.num_envs)).to(device)
    values = torch.zeros((args.num_steps, args.num_envs)).to(device)

    start_time = time.time()
    session_start_step = global_step
    reset_seed = args.seed + completed_iteration
    next_obs, _ = envs.reset(seed=reset_seed)
    next_obs = torch.as_tensor(next_obs, dtype=torch.float32, device=device)
    next_done = torch.zeros(args.num_envs).to(device)

    finished_episodes = 0
    recent_successes = deque(maxlen=100)
    recent_collisions = deque(maxlen=100)
    recent_position_successes = deque(maxlen=100)
    recent_angle_successes = deque(maxlen=100)
    recent_pose_reached = deque(maxlen=100)
    recent_near_starts = deque(maxlen=100)
    recent_region_successes = {
        "uniform": deque(maxlen=100),
        "fixed": deque(maxlen=100),
    }

    latest_checkpoint_path = (
        run_directory / "checkpoints" / "checkpoint_latest.pt"
    )
    best_model_path = run_directory / f"{args.exp_name}.best.cleanrl_model"
    best_metrics_path = run_directory / "best_metrics.json"
    best_eval_metrics = (
        resume_preview.get("best_eval_metrics")
        if resume_preview is not None
        else None
    )
    next_save_step = next_checkpoint_step(global_step, args.checkpoint_interval)
    next_eval_step = next_checkpoint_step(global_step, args.eval_interval)
    last_eval_step = None
    stop_requested = {"value": False}

    def save_latest_checkpoint():
        return save_training_checkpoint(
            latest_checkpoint_path,
            agent,
            optimizer,
            global_step=global_step,
            completed_iteration=completed_iteration,
            args=args,
            run_name=run_name,
            wandb_run_id=wandb_run.id if wandb_run is not None else None,
            best_eval_metrics=best_eval_metrics,
        )

    def request_graceful_stop(signum, frame):
        del signum, frame
        if stop_requested["value"]:
            return
        stop_requested["value"] = True
        print(
            "\nCtrl+C received: finishing the current PPO iteration, "
            "then saving checkpoint_latest.pt."
        )

    previous_sigint_handler = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, request_graceful_stop)
    interrupted = False

    if args.init_from is not None and args.eval_interval > 0:
        print("Evaluating initialization before PPO updates...")
        best_eval_metrics, _ = evaluate_and_maybe_save_best(
            agent,
            args,
            device,
            writer,
            global_step=global_step,
            best_metrics=None,
            best_model_path=best_model_path,
            best_metrics_path=best_metrics_path,
        )
        last_eval_step = global_step

    for iteration in range(start_iteration, args.num_iterations + 1):
        scheduled_action_std = compute_action_std(
            initial_action_std=args.initial_action_std,
            final_action_std=args.final_action_std,
            iteration=iteration,
            num_iterations=args.num_iterations,
            hold_fraction=args.action_std_hold_fraction,
        )
        agent.set_action_std_ceiling(scheduled_action_std)

        if args.anneal_lr:
            frac = 1.0 - (iteration - 1.0) / args.num_iterations
            optimizer.param_groups[0]["lr"] = frac * args.learning_rate

        for step in range(0, args.num_steps):
            global_step += args.num_envs
            obs[step] = next_obs
            dones[step] = next_done

            with torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(next_obs)
                values[step] = value.flatten()
            actions[step] = action
            logprobs[step] = logprob

            next_obs, reward, terminations, truncations, infos = envs.step(
                action.cpu().numpy()
            )
            finished_envs = np.logical_or(terminations, truncations)
            if np.any(finished_envs):
                next_obs, _ = envs.reset(options={"reset_mask": finished_envs})
            next_done = finished_envs
            rewards[step] = torch.as_tensor(
                reward, dtype=torch.float32, device=device
            ).view(-1)
            next_obs = torch.as_tensor(
                next_obs, dtype=torch.float32, device=device
            )
            next_done = torch.as_tensor(
                next_done.astype(np.float32), dtype=torch.float32, device=device
            )

            if "episode" in infos:
                episode_mask = infos.get(
                    "_episode", np.ones(args.num_envs, dtype=bool)
                )
                for env_idx in np.flatnonzero(episode_mask):
                    episode_return = float(infos["episode"]["r"][env_idx])
                    episode_length = int(infos["episode"]["l"][env_idx])
                    success = float(
                        infos.get("success", np.zeros(args.num_envs))[env_idx]
                    )
                    collision = float(
                        infos.get("collision", np.zeros(args.num_envs))[env_idx]
                    )
                    timeout = float(
                        infos.get("timeout", np.zeros(args.num_envs))[env_idx]
                    )
                    final_dist = float(
                        infos.get("dist", np.full(args.num_envs, np.nan))[
                            env_idx
                        ]
                    )
                    position_success = float(
                        infos.get(
                            "position_reached",
                            infos.get(
                                "position_success",
                                infos.get("success", np.zeros(args.num_envs)),
                            ),
                        )[env_idx]
                    )
                    angle_success = float(
                        infos.get("angle_reached", np.zeros(args.num_envs))[
                            env_idx
                        ]
                    )
                    pose_reached = float(
                        infos.get("pose_reached", np.zeros(args.num_envs))[
                            env_idx
                        ]
                    )
                    direction_angle_deg = infos.get(
                        "direction_angle_deg", np.full(args.num_envs, np.nan)
                    )[env_idx]
                    direction_angle_deg = (
                        np.nan
                        if direction_angle_deg is None
                        else float(direction_angle_deg)
                    )
                    target_region = str(
                        infos.get(
                            "target_region",
                            np.full(args.num_envs, "unknown", dtype=object),
                        )[env_idx]
                    )

                    finished_episodes += 1
                    recent_successes.append(success)
                    recent_collisions.append(collision)
                    recent_position_successes.append(position_success)
                    recent_angle_successes.append(angle_success)
                    recent_pose_reached.append(pose_reached)
                    recent_near_starts.append(
                        float(
                            infos.get("near_start", np.zeros(args.num_envs))[
                                env_idx
                            ]
                        )
                    )
                    if target_region in recent_region_successes:
                        recent_region_successes[target_region].append(success)

                    if finished_episodes % 10 == 0 or success:
                        print(
                            f"global_step={global_step}, "
                            f"episodic_return={episode_return:.3f}, "
                            f"episodic_length={episode_length}, "
                            f"success={bool(success)}, "
                            f"collision={bool(collision)}, "
                            f"timeout={bool(timeout)}, "
                            f"target_region={target_region}, "
                            f"final_dist={final_dist:.4f}, "
                            f"direction_deg={direction_angle_deg:.2f}"
                        )

                    episode_metrics = {
                        "episodic_return": episode_return,
                        "episodic_length": episode_length,
                        "episodic_success": success,
                        "collision": collision,
                        "timeout": timeout,
                        "final_distance": final_dist,
                        "position_success": position_success,
                    }
                    if np.isfinite(direction_angle_deg):
                        episode_metrics["final_direction_angle_deg"] = (
                            direction_angle_deg
                        )
                    if args.env_id == "RM75Direction-v0":
                        episode_metrics.update(
                            {
                                "arrival_prefix_steps": infos.get(
                                    "arrival_prefix_steps",
                                    np.zeros(args.num_envs),
                                )[env_idx],
                                "angle_success": angle_success,
                                "pose_reached": pose_reached,
                                "min_direction_angle_at_position_deg": infos[
                                    "min_direction_angle_at_position_deg"
                                ][env_idx],
                            }
                        )
                    log_scalars(writer, episode_metrics, global_step)

        with torch.no_grad():
            next_value = agent.get_value(next_obs).reshape(1, -1)
            advantages = torch.zeros_like(rewards).to(device)
            lastgaelam = 0
            for t in reversed(range(args.num_steps)):
                if t == args.num_steps - 1:
                    nextnonterminal = 1.0 - next_done
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - dones[t + 1]
                    nextvalues = values[t + 1]
                delta = (
                    rewards[t]
                    + args.gamma * nextvalues * nextnonterminal
                    - values[t]
                )
                advantages[t] = lastgaelam = (
                    delta
                    + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
                )
            returns = advantages + values

        b_obs = obs.reshape((-1,) + envs.single_observation_space.shape)
        b_logprobs = logprobs.reshape(-1)
        b_actions = actions.reshape((-1,) + envs.single_action_space.shape)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_values = values.reshape(-1)

        b_inds = np.arange(args.batch_size)
        clipfracs = []
        for _epoch in range(args.update_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, args.batch_size, args.minibatch_size):
                end = start + args.minibatch_size
                mb_inds = b_inds[start:end]

                _, newlogprob, entropy, newvalue = agent.get_action_and_value(
                    b_obs[mb_inds], b_actions[mb_inds]
                )
                logratio = newlogprob - b_logprobs[mb_inds]
                ratio = logratio.exp()

                with torch.no_grad():
                    old_approx_kl = (-logratio).mean()
                    approx_kl = ((ratio - 1) - logratio).mean()
                    clipfracs += [
                        ((ratio - 1.0).abs() > args.clip_coef)
                        .float()
                        .mean()
                        .item()
                    ]

                mb_advantages = b_advantages[mb_inds]
                if args.norm_adv:
                    mb_advantages = (mb_advantages - mb_advantages.mean()) / (
                        mb_advantages.std() + 1e-8
                    )

                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(
                    ratio, 1 - args.clip_coef, 1 + args.clip_coef
                )
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                newvalue = newvalue.view(-1)
                if args.clip_vloss:
                    v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                    v_clipped = b_values[mb_inds] + torch.clamp(
                        newvalue - b_values[mb_inds],
                        -args.clip_coef,
                        args.clip_coef,
                    )
                    v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                    v_loss = 0.5 * torch.max(
                        v_loss_unclipped, v_loss_clipped
                    ).mean()
                else:
                    v_loss = (
                        0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()
                    )

                entropy_loss = entropy.mean()
                loss = (
                    pg_loss
                    - args.ent_coef * entropy_loss
                    + v_loss * args.vf_coef
                )

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                optimizer.step()

            if args.target_kl is not None and approx_kl > args.target_kl:
                break

        y_pred, y_true = b_values.cpu().numpy(), b_returns.cpu().numpy()
        var_y = np.var(y_true)
        explained_var = (
            np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y
        )

        log_scalars(
            writer,
            {
                "value_loss": v_loss.item(),
                "policy_loss": pg_loss.item(),
                "entropy": entropy_loss.item(),
                "old_approx_kl": old_approx_kl.item(),
                "approx_kl": approx_kl.item(),
                "clipfrac": np.mean(clipfracs),
                "explained_variance": explained_var,
            },
            global_step,
            prefix="losses",
        )
        action_saturation_rate = float(
            (actions.abs() > 0.98).float().mean().item()
        )
        session_steps = global_step - session_start_step
        sps = int(session_steps / max(time.time() - start_time, 1e-6))
        print("SPS:", sps)
        log_scalars(
            writer,
            {
                "learning_rate": optimizer.param_groups[0]["lr"],
                "action_std_ceiling": scheduled_action_std,
                "action_saturation_rate": action_saturation_rate,
                "SPS": sps,
            },
            global_step,
        )
        if recent_successes:
            success_rate = float(np.mean(recent_successes))
            collision_rate = float(np.mean(recent_collisions))
            print(
                "Recent-100 success/collision rate: "
                f"{success_rate:.3f}/{collision_rate:.3f}"
            )
            recent_metrics = {
                "success_rate": success_rate,
                "collision_rate": collision_rate,
                "position_success_rate": np.mean(recent_position_successes),
            }
            if args.env_id == "RM75Direction-v0":
                recent_metrics.update(
                    {
                        "near_start_rate": np.mean(recent_near_starts),
                        "angle_success_rate": np.mean(recent_angle_successes),
                        "pose_reached_rate": np.mean(recent_pose_reached),
                    }
                )
            log_scalars(writer, recent_metrics, global_step)

        for region, outcomes in recent_region_successes.items():
            if outcomes:
                writer.add_scalar(
                    f"charts/region_success_rate/{region}",
                    float(np.mean(outcomes)),
                    global_step,
                )

        completed_iteration = iteration
        if (
            not stop_requested["value"]
            and next_eval_step is not None
            and global_step >= next_eval_step
        ):
            best_eval_metrics, _ = evaluate_and_maybe_save_best(
                agent,
                args,
                device,
                writer,
                global_step=global_step,
                best_metrics=best_eval_metrics,
                best_model_path=best_model_path,
                best_metrics_path=best_metrics_path,
            )
            last_eval_step = global_step
            next_eval_step = next_checkpoint_step(
                global_step, args.eval_interval
            )

        if (
            args.save_model
            and next_save_step is not None
            and global_step >= next_save_step
        ):
            save_latest_checkpoint()
            print(f"checkpoint saved to {latest_checkpoint_path}")
            next_save_step = next_checkpoint_step(
                global_step, args.checkpoint_interval
            )

        if stop_requested["value"]:
            interrupted = True
            if args.save_model:
                save_latest_checkpoint()
                print(
                    f"graceful-stop checkpoint saved to {latest_checkpoint_path}"
                )
            break

    signal.signal(signal.SIGINT, previous_sigint_handler)

    if (
        not interrupted
        and args.eval_interval > 0
        and last_eval_step != global_step
    ):
        best_eval_metrics, _ = evaluate_and_maybe_save_best(
            agent,
            args,
            device,
            writer,
            global_step=global_step,
            best_metrics=best_eval_metrics,
            best_model_path=best_model_path,
            best_metrics_path=best_metrics_path,
        )

    if interrupted:
        resume_device_flag = " --no-cuda" if not args.cuda else ""
        print(
            "Training stopped safely. Resume with:\n"
            ".venv/bin/python scripts/train.py "
            f"--resume-from {latest_checkpoint_path}{resume_device_flag}"
        )
    elif args.save_model:
        agent.set_action_std_ceiling(args.final_action_std)
        model_path = run_directory / f"{args.exp_name}.cleanrl_model"
        torch.save(agent.state_dict(), model_path)
        print(f"model saved to {model_path}")
        save_latest_checkpoint()
        print(f"final checkpoint saved to {latest_checkpoint_path}")

    envs.close()
    writer.close()
    return run_directory
