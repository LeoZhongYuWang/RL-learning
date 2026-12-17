"""策略网络结构、探索标准差调度、权重加载迁移与 TorchScript 导出。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.distributions.normal import Normal

from src.envs.env_rm75 import LegacyRM75ObservationEnv
from src.simulation.scene import JOINT_NAMES, PROJECT_ROOT, RM75_MODEL_DIR

CHECKPOINT_FORMAT_VERSION = 1
CONTROL_PERIOD_S = 0.02
DEFAULT_FIXED_TARGET = (-0.4, 0.0, 0.2905)
DEFAULT_POINT_V4_MODEL = (
    PROJECT_ROOT
    / "runs/RM75-v0__RM75-v4-high-success__1__1791429044"
    / "RM75-v4-high-success.best.cleanrl_model"
)


def sha256_file(path: Path | str) -> str:
    """计算单个文件的 SHA256 十六进制摘要。"""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def layer_init(
    layer: nn.Linear,
    std: float = float(np.sqrt(2)),
    bias_const: float = 0.0,
) -> nn.Linear:
    """使用正交初始化和常数偏置初始化线性层。"""
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


def build_actor_mlp(
    obs_dim: int,
    action_dim: int,
    *,
    init_weights: bool = True,
) -> nn.Sequential:
    """构建训练与真机部署共享的两层 64 宽 Tanh Actor 主干网络。"""
    fc1 = nn.Linear(obs_dim, 64)
    fc2 = nn.Linear(64, 64)
    fc3 = nn.Linear(64, action_dim)
    if init_weights:
        layer_init(fc1)
        layer_init(fc2)
        layer_init(fc3, std=0.01)
    return nn.Sequential(fc1, nn.Tanh(), fc2, nn.Tanh(), fc3)


def compute_action_std(
    initial_action_std: float,
    final_action_std: float,
    iteration: int,
    num_iterations: int,
    hold_fraction: float,
) -> float:
    """计算先保持后线性衰减的探索标准差上限。"""
    if num_iterations < 1:
        raise ValueError("num_iterations must be at least 1")
    if iteration < 1 or iteration > num_iterations:
        raise ValueError("iteration must be within [1, num_iterations]")
    if not 0.0 <= hold_fraction < 1.0:
        raise ValueError("hold_fraction must be within [0, 1)")

    training_progress = (iteration - 1.0) / max(num_iterations - 1, 1)
    if training_progress <= hold_fraction:
        return float(initial_action_std)

    decay_progress = (training_progress - hold_fraction) / (1.0 - hold_fraction)
    return float(
        initial_action_std
        + decay_progress * (final_action_std - initial_action_std)
    )


class Agent(nn.Module):
    """连续动作 PPO Actor-Critic 网络，采用 tanh 压缩高斯策略分布。"""

    def __init__(self, envs, initial_action_std: float = 0.30):
        """根据环境观测与动作空间维度构造 Actor、Critic 与可学习对数标准差。"""
        super().__init__()
        if initial_action_std <= 0.0:
            raise ValueError("initial_action_std must be positive")
        observation_space = getattr(
            envs, "single_observation_space", envs.observation_space
        )
        action_space = getattr(envs, "single_action_space", envs.action_space)
        obs_dim = int(np.array(observation_space.shape).prod())
        action_dim = int(np.prod(action_space.shape))

        self.critic = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 1), std=1.0),
        )
        self.actor_mean = build_actor_mlp(obs_dim, action_dim, init_weights=True)
        self.actor_logstd = nn.Parameter(
            torch.full((1, action_dim), float(np.log(initial_action_std)))
        )
        self.register_buffer(
            "action_logstd_ceiling",
            torch.tensor(
                [[float(np.log(initial_action_std))]], dtype=torch.float32
            ),
            persistent=False,
        )

    def set_action_std_ceiling(self, action_std: float) -> None:
        """更新所有关节共享的探索标准差上限并裁剪当前对数标准差。"""
        if not np.isfinite(action_std) or action_std <= 0.0:
            raise ValueError("action_std must be finite and positive")
        logstd_ceiling = float(np.log(action_std))
        with torch.no_grad():
            self.action_logstd_ceiling.fill_(logstd_ceiling)
            self.actor_logstd.clamp_(max=logstd_ceiling)

    def _effective_action_logstd(self, action_mean: torch.Tensor) -> torch.Tensor:
        """计算受上下限约束的有效对数标准差张量。"""
        learned_logstd = torch.minimum(
            self.actor_logstd, self.action_logstd_ceiling
        )
        learned_logstd = torch.clamp(learned_logstd, min=float(np.log(0.05)))
        return learned_logstd.expand_as(action_mean)

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        """前向计算状态价值估计。"""
        return self.critic(x)

    def get_action_and_value(
        self,
        x: torch.Tensor,
        action: torch.Tensor | None = None,
    ):
        """采样或评估给定 tanh 压缩动作，返回动作、修正对数概率、熵与价值。"""
        action_mean = self.actor_mean(x)
        action_logstd = self._effective_action_logstd(action_mean)
        action_std = torch.exp(action_logstd)
        probs = Normal(action_mean, action_std)

        if action is None:
            raw_action = probs.rsample()
            action = torch.tanh(raw_action)
        else:
            action = torch.clamp(action, -1.0 + 1e-6, 1.0 - 1e-6)
            raw_action = torch.atanh(action)

        logprob = probs.log_prob(raw_action) - torch.log(
            1.0 - action.pow(2) + 1e-6
        )
        logprob = logprob.sum(1)
        entropy = probs.entropy().sum(1)
        return action, logprob, entropy, self.critic(x)


class DeterministicActor(nn.Module):
    """供 TorchScript 冻结导出的纯确定性策略推理模块。"""

    def __init__(self, obs_dim: int = 28, action_dim: int = 7):
        """构造与训练期 actor_mean 拓扑一致的确定性前向网络。"""
        super().__init__()
        self.network = build_actor_mlp(obs_dim, action_dim, init_weights=False)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """输出 tanh 压缩后的确定性归一化动作。"""
        return torch.tanh(self.network(obs))


def resolve_training_path(path_value: Path | str) -> Path:
    """按当前工作目录或项目根目录解析模型与检查点文件路径。"""
    candidate = Path(path_value).expanduser()
    if candidate.is_file():
        return candidate.resolve()
    project_candidate = PROJECT_ROOT / candidate
    if project_candidate.is_file():
        return project_candidate.resolve()
    raise FileNotFoundError(f"Training file does not exist: {path_value}")


def torch_load_weights(path: Path | str, device: torch.device | str):
    """安全加载本地 PyTorch 权重或完整训练检查点字典。"""
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


def is_full_training_checkpoint(payload) -> bool:
    """判断加载对象是否为带版本号的完整可续训检查点。"""
    return (
        isinstance(payload, dict)
        and payload.get("format_version") == CHECKPOINT_FORMAT_VERSION
        and "agent_state_dict" in payload
        and "optimizer_state_dict" in payload
    )


def extract_agent_state_dict(payload) -> tuple[dict[str, torch.Tensor], str]:
    """从裸权重或完整检查点中提取 Agent 状态字典及其来源类型。"""
    if is_full_training_checkpoint(payload):
        return payload["agent_state_dict"], "full_checkpoint_weights"
    if isinstance(payload, dict) and "agent_state_dict" in payload:
        return payload["agent_state_dict"], "wrapped_weights"
    if isinstance(payload, dict):
        return payload, "legacy_weights"
    raise ValueError("Model file does not contain a state dictionary")


def load_model_state(model_path: Path | str) -> dict[str, torch.Tensor]:
    """读取权重文件或完整检查点中的 CPU Agent 参数字典。"""
    payload = torch_load_weights(resolve_training_path(model_path), "cpu")
    state, _ = extract_agent_state_dict(payload)
    return state


def model_dimensions(state: dict[str, torch.Tensor]) -> tuple[int, int]:
    """从保存的参数字典推断观测维度与动作维度。"""
    try:
        observation_dim = int(state["critic.0.weight"].shape[1])
        action_dim = int(state["actor_logstd"].shape[-1])
    except (KeyError, IndexError, AttributeError) as exc:
        raise ValueError(
            "Cannot determine model dimensions from critic.0.weight and "
            "actor_logstd."
        ) from exc
    return observation_dim, action_dim


def load_agent_weights(
    path: Path | str,
    agent: Agent,
    device: torch.device | str,
) -> str:
    """将历史权重加载到 Agent，支持 28 维点到达策略零扩展迁移至 31 维方向策略。"""
    payload = torch_load_weights(resolve_training_path(path), device)
    state_dict, source_kind = extract_agent_state_dict(payload)
    target_state = agent.state_dict()
    source_obs_dim = int(state_dict["actor_mean.0.weight"].shape[1])
    target_obs_dim = int(target_state["actor_mean.0.weight"].shape[1])

    if source_obs_dim == target_obs_dim:
        agent.load_state_dict(state_dict, strict=True)
    elif source_obs_dim == 28 and target_obs_dim == 31:
        expanded_state = {}
        expandable_keys = {"actor_mean.0.weight", "critic.0.weight"}
        for key, target_value in target_state.items():
            if key not in state_dict:
                raise ValueError(f"initialization is missing parameter {key}")
            source_value = state_dict[key]
            if key in expandable_keys:
                if (
                    source_value.shape[0] != target_value.shape[0]
                    or source_value.shape[1] != 28
                    or target_value.shape[1] != 31
                ):
                    raise ValueError(
                        f"unsupported input-layer shapes for {key}: "
                        f"{tuple(source_value.shape)} -> {tuple(target_value.shape)}"
                    )
                expanded = torch.zeros_like(target_value)
                expanded[:, :28] = source_value.to(
                    device=expanded.device, dtype=expanded.dtype
                )
                expanded_state[key] = expanded
            elif source_value.shape == target_value.shape:
                expanded_state[key] = source_value
            else:
                raise ValueError(
                    f"unsupported parameter shape for {key}: "
                    f"{tuple(source_value.shape)} -> {tuple(target_value.shape)}"
                )
        agent.load_state_dict(expanded_state, strict=True)
        source_kind += "_expanded_28_to_31"
    else:
        raise ValueError(
            "unsupported observation-size transfer: "
            f"{source_obs_dim} -> {target_obs_dim}"
        )
    return source_kind


def select_action(
    agent: Agent,
    observation: np.ndarray,
    *,
    stochastic: bool = False,
) -> np.ndarray:
    """对单条观测执行确定性均值推理或随机分布采样。"""
    obs_tensor = torch.as_tensor(observation[None, :], dtype=torch.float32)
    with torch.no_grad():
        if stochastic:
            action = agent.get_action_and_value(obs_tensor)[0]
        else:
            action = torch.tanh(agent.actor_mean(obs_tensor))
    return action[0].cpu().numpy()


def model_input_source_files() -> list[Path]:
    """返回参与部署完整性校验的生效仿真源码、环境源码与 RM75 模型文件列表。"""
    inputs = [
        PROJECT_ROOT / "src/simulation/scene.py",
        PROJECT_ROOT / "src/simulation/collision.py",
        PROJECT_ROOT / "src/simulation/controller.py",
        PROJECT_ROOT / "src/envs/env_rm75.py",
    ]
    inputs += sorted(RM75_MODEL_DIR.rglob("*.xml"))
    inputs += sorted(RM75_MODEL_DIR.rglob("*.STL"))
    inputs += sorted(RM75_MODEL_DIR.rglob("*.stl"))
    return inputs


def export_point_actor(model_path: Path | str, output_dir: Path | str) -> dict:
    """将历史 28 维 RM75 点到达检查点冻结为 TorchScript actor.pt 与 metadata.json。"""
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise ValueError("Export directory already exists; select a new directory")

    resolved_model = resolve_training_path(model_path)
    state = load_model_state(resolved_model)
    actor = DeterministicActor(obs_dim=28, action_dim=7).eval()
    actor.network.load_state_dict(
        {
            name.removeprefix("actor_mean."): value
            for name, value in state.items()
            if name.startswith("actor_mean.")
        },
        strict=True,
    )
    if not all(torch.isfinite(value).all() for value in actor.parameters()):
        raise ValueError("Nonfinite Actor weights")

    frozen = torch.jit.freeze(torch.jit.script(actor))
    samples = torch.randn(128, 28, generator=torch.Generator().manual_seed(42))
    with torch.inference_mode():
        error = float((actor(samples) - frozen(samples)).abs().max())
    if error > 1e-5:
        raise RuntimeError("Export numerical parity failed")

    env = LegacyRM75ObservationEnv(
        target_mode="fixed", target_pos=list(DEFAULT_FIXED_TARGET)
    )
    try:
        env.use_ik_init = True
        obs, _ = env.reset(seed=42)
        if env._check_collision() or not np.isfinite(obs).all():
            raise RuntimeError("Seed-42 deployment start is invalid or colliding")
        initial_q = env.data.qpos[:7].copy()
        initial_tcp = env._ee_pos().copy()
        limits = env.model.jnt_range[:7].copy()
    finally:
        env.close()

    inputs = model_input_source_files()
    meta = {
        "format": "rm75-point-actor-v1",
        "obs_dim": 28,
        "action_dim": 7,
        "joint_names": JOINT_NAMES,
        "control_period_s": CONTROL_PERIOD_S,
        "obs_order": [
            "q:7",
            "dq:7",
            "requested_reference_minus_q:7",
            "base_tcp:3",
            "base_goal:3",
            "model_collision:1",
        ],
        "action": "tanh(actor_mean(obs)); cumulative joint reference",
        "action_scale_rad": [0.02] * 7,
        "dist_success_thresh_m": 0.05,
        "initial_q_rad": initial_q.tolist(),
        "initial_tcp_base_m": initial_tcp.tolist(),
        "initial_source": (
            "Current LegacyRM75ObservationEnv.reset(seed=42), IK enabled, "
            "default warmup; selected deployment start, not recovered training metadata"
        ),
        "joint_limits_rad": limits.tolist(),
        "tcp_site": "ee_site",
        "goal_box_base_m": [-0.50, -0.35, -0.30, 0.30, 0.2905],
        "source_checkpoint": str(resolved_model),
        "source_sha256": sha256_file(resolved_model),
        "export_max_abs_error": error,
        "model_inputs_sha256": {
            str(p.relative_to(PROJECT_ROOT)): sha256_file(p) for p in inputs
        },
    }
    output_dir.mkdir(parents=True)
    frozen.save(str(output_dir / "actor.pt"))
    meta["actor_sha256"] = sha256_file(output_dir / "actor.pt")
    (output_dir / "metadata.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    return meta
