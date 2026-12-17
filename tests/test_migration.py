"""迁移回归测试：四类历史模型加载、28→31 维权重扩展、冻结产物校验与部署门控。"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from scripts.demo_ppo import create_environment, infer_environment_id, load_agent
from src.algorithms.policy import (
    Agent,
    load_agent_weights,
    load_model_state,
    model_dimensions,
    select_action,
)
from src.deployment.policy import PointPolicy
from src.envs.env_rm75 import RM75P2PEnv
from src.simulation.scene import PROJECT_ROOT


class MigrationCompatibilityTests(unittest.TestCase):
    """验证整理后所有保留与归档模型均可正常加载推理，部署契约与门控不回退。"""

    def test_all_four_model_families_load_and_step(self):
        cases = [
            (
                PROJECT_ROOT
                / "runs/RM75-v0__RM75-point-3cm-90p-v8__2__1792482897"
                / "RM75-point-3cm-90p-v8.best.cleanrl_model",
                (21, 7),
                "RM75-v0",
                0.03,
            ),
            (
                PROJECT_ROOT
                / "runs/RM75-v0__RM75-v4-high-success__1__1791429044"
                / "RM75-v4-high-success.best.cleanrl_model",
                (28, 7),
                "RM75-v0",
                0.05,
            ),
            (
                PROJECT_ROOT
                / "runs/RM75Direction-v0__RM75-direction-v6-finetune__1__1791869875"
                / "RM75-direction-v6-finetune.best.cleanrl_model",
                (31, 7),
                "RM75Direction-v0",
                0.05,
            ),
            (
                PROJECT_ROOT
                / "archive/ur5_legacy/runs/UR5-v3/ppo_continuous_action.cleanrl_model",
                (19, 6),
                "UR5-v0",
                0.05,
            ),
        ]
        for model_path, expected_dims, expected_env, thresh in cases:
            with self.subTest(model=model_path.name):
                self.assertTrue(model_path.is_file(), f"Missing {model_path}")
                state = load_model_state(model_path)
                self.assertEqual(model_dimensions(state), expected_dims)
                env_id = infer_environment_id(state)
                self.assertEqual(env_id, expected_env)
                env = create_environment(
                    env_id,
                    seed=30000,
                    target_mode="random",
                    target_pos=None,
                    dist_success_thresh=thresh,
                    render_mode=None,
                    observation_dim=expected_dims[0],
                )
                try:
                    agent = load_agent(state, env, env_id)
                    obs, _ = env.reset(seed=30000)
                    action = select_action(agent, obs, stochastic=False)
                    self.assertEqual(action.shape, (expected_dims[1],))
                    self.assertTrue(np.isfinite(action).all())
                    self.assertTrue(np.all(np.abs(action) <= 1.0))
                    next_obs, reward, _, _, _ = env.step(action)
                    self.assertEqual(next_obs.shape, (expected_dims[0],))
                    self.assertTrue(np.isfinite(reward))
                finally:
                    env.close()

    def test_28_to_31_weight_expansion_preserves_28d_weights(self):
        v4_path = (
            PROJECT_ROOT
            / "runs/RM75-v0__RM75-v4-high-success__1__1791429044"
            / "RM75-v4-high-success.best.cleanrl_model"
        )
        env = RM75P2PEnv(target_mode="random", require_direction=True)
        try:
            agent = Agent(env)
            kind = load_agent_weights(v4_path, agent, "cpu")
            self.assertIn("expanded_28_to_31", kind)
            self.assertEqual(
                tuple(agent.actor_mean[0].weight.shape), (64, 31)
            )
            np.testing.assert_array_equal(
                agent.actor_mean[0].weight[:, 28:].detach().numpy(),
                np.zeros((64, 3), dtype=np.float32),
            )
        finally:
            env.close()

    def test_canonical_point_actor_live_hash_and_deploy_execute_gate(self):
        policy = PointPolicy(PROJECT_ROOT / "assets/model/point_actor")
        try:
            self.assertIn("src/envs/env_rm75.py", policy.meta["model_inputs_sha256"])
            self.assertIn("model/rm75/scene.xml", policy.meta["model_inputs_sha256"])
            q = np.asarray(policy.meta["initial_q_rad"])
            goal = np.array([-0.4, 0.0, 0.2905])
            obs = policy.build_obs(q, np.zeros(7), goal)
            act = policy.action(obs)
            self.assertEqual(obs.shape, (28,))
            self.assertEqual(act.shape, (7,))
        finally:
            policy.close()

        with tempfile.TemporaryDirectory() as temp:
            proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(PROJECT_ROOT / "scripts/deploy.py"),
                    "run",
                    "--config",
                    str(PROJECT_ROOT / "config/deployment/site.example.json"),
                    "--output-dir",
                    str(Path(temp) / "blocked_run"),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("--execute", proc.stderr)


if __name__ == "__main__":
    unittest.main()
