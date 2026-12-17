"""Frozen legacy RM75 point Actor and its original observation/action contract."""
from pathlib import Path
import hashlib
import json

import mujoco as mj
import numpy as np
import torch
from torch import nn

from Scripts.visualize_agent import LegacyRM75ObservationEnv

ROOT = Path(__file__).resolve().parents[1]
JOINT_NAMES = [f"joint_{i}" for i in range(1, 8)]
DEFAULT_MODEL = ROOT / "runs/RM75-v0__RM75-v4-high-success__1__1791429044/RM75-v4-high-success.best.cleanrl_model"
PERIOD = 0.02
DEFAULT_FIXED_TARGET = (-0.4, 0.0, 0.2905)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(28, 64), nn.Tanh(), nn.Linear(64, 64),
            nn.Tanh(), nn.Linear(64, 7),
        )

    def forward(self, obs):
        return torch.tanh(self.network(obs))


# ==================== 1. Export and frozen training contract ====================
def export_actor(model_path, output_dir):
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise ValueError("Export directory already exists; select a new directory")
    state = torch.load(model_path, map_location="cpu", weights_only=True)
    actor = Actor().eval()
    actor.network.load_state_dict({
        name.removeprefix("actor_mean."): value
        for name, value in state.items() if name.startswith("actor_mean.")
    }, strict=True)
    if not all(torch.isfinite(value).all() for value in actor.parameters()):
        raise ValueError("Nonfinite Actor weights")
    frozen = torch.jit.freeze(torch.jit.script(actor))
    samples = torch.randn(128, 28, generator=torch.Generator().manual_seed(42))
    with torch.inference_mode():
        error = float((actor(samples) - frozen(samples)).abs().max())
    if error > 1e-5:
        raise RuntimeError("Export numerical parity failed")

    env = LegacyRM75ObservationEnv(target_mode="fixed", target_pos=[-0.4, 0, 0.2905])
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
    inputs = [ROOT / "env_rm75.py", ROOT / "Scripts/visualize_agent.py"]
    inputs += sorted((ROOT / "assets/rm75").rglob("*.xml"))
    inputs += sorted((ROOT / "assets/rm75").rglob("*.STL"))
    inputs += sorted((ROOT / "assets/rm75").rglob("*.stl"))
    meta = {
        "format": "rm75-point-actor-v1", "obs_dim": 28, "action_dim": 7,
        "joint_names": JOINT_NAMES, "control_period_s": PERIOD,
        "obs_order": ["q:7", "dq:7", "requested_reference_minus_q:7",
                      "base_tcp:3", "base_goal:3", "model_collision:1"],
        "action": "tanh(actor_mean(obs)); cumulative joint reference",
        "action_scale_rad": [0.02] * 7, "dist_success_thresh_m": 0.05,
        "initial_q_rad": initial_q.tolist(), "initial_tcp_base_m": initial_tcp.tolist(),
        "initial_source": "Current LegacyRM75ObservationEnv.reset(seed=42), IK enabled, default warmup; selected deployment start, not recovered training metadata",
        "joint_limits_rad": limits.tolist(), "tcp_site": "ee_site",
        "goal_box_base_m": [-0.50, -0.35, -0.30, 0.30, 0.2905],
        "source_checkpoint": str(Path(model_path).resolve()),
        "source_sha256": sha256(model_path), "export_max_abs_error": error,
        "model_inputs_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in inputs},
    }
    output_dir.mkdir(parents=True)
    frozen.save(str(output_dir / "actor.pt"))
    meta["actor_sha256"] = sha256(output_dir / "actor.pt")
    (output_dir / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


# ==================== 2. Real state -> legacy 28D observation ====================
class PointPolicy:
    def __init__(self, actor_dir):
        actor_dir = Path(actor_dir)
        self.meta = json.loads((actor_dir / "metadata.json").read_text())
        meta = self.meta
        if (meta["format"] != "rm75-point-actor-v1" or meta["obs_dim"] != 28
                or meta["action_dim"] != 7 or meta["joint_names"] != JOINT_NAMES
                or meta["control_period_s"] != PERIOD
                or meta["action_scale_rad"] != [0.02] * 7
                or meta["dist_success_thresh_m"] != 0.05
                or sha256(actor_dir / "actor.pt") != meta["actor_sha256"]):
            raise ValueError("Actor contract mismatch")
        for name, digest in meta["model_inputs_sha256"].items():
            path = (ROOT / name).resolve()
            if not path.is_relative_to(ROOT) or sha256(path) != digest:
                raise ValueError(f"Model/observation source changed: {name}")
        self.actor = torch.jit.load(str(actor_dir / "actor.pt"), map_location="cpu").eval()
        with torch.inference_mode():
            for _ in range(3):
                self.actor(torch.zeros(1, 28))
        self.env = LegacyRM75ObservationEnv(target_mode="none")
        self.reference = np.asarray(meta["initial_q_rad"], dtype=float)
        self.limits = self.env.model.jnt_range[:7].copy()
        if not np.allclose(self.limits, meta["joint_limits_rad"], rtol=0, atol=1e-12):
            raise ValueError("Joint limits changed")

    def close(self):
        self.env.close()

    def build_obs(self, q, dq, goal):
        if (q.shape != (7,) or dq.shape != (7,) or goal.shape != (3,)
                or not np.isfinite(np.r_[q, dq, goal]).all()):
            raise ValueError("Invalid state/goal dimensions or nonfinite values")
        outside = (q < self.limits[:, 0]) | (q > self.limits[:, 1])
        if np.any(outside):
            joints = (np.flatnonzero(outside) + 1).tolist()
            raise RuntimeError(f"Measured position outside model limits: joints={joints}, q_rad={q.tolist()}")
        env = self.env
        env.data.qpos[:7] = q
        env.data.qvel[:7] = dq
        env.q_target = self.reference.copy()
        env.goal_pos = goal.copy()
        mj.mj_forward(env.model, env.data)
        obs = env._get_obs()
        if obs[-1]:
            raise RuntimeError("Current model configuration is in collision")
        return obs

    def action(self, obs):
        with torch.inference_mode():
            action = self.actor(torch.as_tensor(obs).unsqueeze(0))[0].numpy().copy()
        if not np.isfinite(action).all() or np.any(np.abs(action) > 1):
            raise RuntimeError("Invalid Actor output")
        return action

    def next_reference(self, q, action, max_tracking_error, action_scale=1.):
        if type(action_scale) not in (int, float) or not np.isfinite(action_scale) or not 0 < action_scale <= 1:
            raise ValueError("action_scale must be finite and in (0,1]")
        candidate = np.clip(self.reference + 0.02 * action_scale * action,
                            self.limits[:, 0], self.limits[:, 1])
        if np.any(np.abs(candidate - q) > max_tracking_error):
            raise RuntimeError("Requested reference / measured tracking gap exceeded")
        self.reference = candidate
        return candidate.copy()

    def select_goal(self, target, seed):
        if target is None:
            self.env.rng = np.random.default_rng(seed)
            goal, _ = self.env._sample_random_goal()
        else:
            goal = np.asarray(target, dtype=float)
            if not self.env._is_goal_reachable(goal):
                raise ValueError("Target fails model endpoint IK/collision check")
        return goal
