"""真实 MuJoCo 下的 RM75 仿真层、碰撞规则与 21/28/31 维环境契约回归测试。"""

from __future__ import annotations

import unittest

import gymnasium as gym
import mujoco as mj
import numpy as np

import src.envs  # noqa: F401
from src.envs.env_rm75 import (
    LegacyRM75ObservationEnv,
    RM75P2PEnv,
    build_reward_cfg,
    compute_rm75_reward,
    encode_rm75_obs,
)
from src.simulation.collision import (
    build_collision_model,
    check_collision,
    classify_contacts,
)
from src.simulation.controller import apply_action_delta
from src.simulation.scene import (
    ACTUATOR_NAMES,
    DEFAULT_HOME_Q,
    JOINT_NAMES,
    build_rm75_scene,
)


class RM75SimulationAndEnvTests(unittest.TestCase):
    """验证真实 MuJoCo 场景构建、碰撞分类、纯函数编码及 Gym 环境行为。"""

    def test_scene_and_collision_model_contract(self):
        scene = build_rm75_scene(require_direction=False)
        collision_model = build_collision_model(
            scene.model,
            table_geom_ids=scene.table_geom_ids,
            floor_geom_id=scene.floor_geom_id,
        )
        self.assertEqual(scene.nq, 7)
        self.assertEqual(scene.nu, 7)
        self.assertEqual(len(collision_model.robot_geom_ids), 8)
        self.assertEqual(len(collision_model.allowed_adjacent_robot_geom_pairs), 7)

        actual_joints = [
            mj.mj_id2name(scene.model, mj.mjtObj.mjOBJ_JOINT, i)
            for i in range(scene.model.njnt)
        ]
        actual_actuators = [
            mj.mj_id2name(scene.model, mj.mjtObj.mjOBJ_ACTUATOR, i)
            for i in range(scene.model.nu)
        ]
        self.assertEqual(actual_joints, JOINT_NAMES)
        self.assertEqual(actual_actuators, ACTUATOR_NAMES)

        scene.data.qpos[:7] = DEFAULT_HOME_Q
        scene.data.qvel[:] = 0.0
        self.assertFalse(
            check_collision(scene.model, scene.data, collision_model)
        )
        self.assertEqual(
            classify_contacts(scene.model, scene.data, collision_model), []
        )

    def test_gym_registration_and_observation_dimensions(self):
        env_point = gym.make("RM75-v0")
        env_dir = gym.make("RM75Direction-v0")
        env_legacy = LegacyRM75ObservationEnv()
        try:
            obs_p, _ = env_point.reset(seed=42)
            obs_d, _ = env_dir.reset(seed=42)
            obs_l, _ = env_legacy.reset(seed=42)
            self.assertEqual(obs_p.shape, (21,))
            self.assertEqual(obs_l.shape, (28,))
            self.assertEqual(obs_d.shape, (31,))
            self.assertTrue(np.isfinite(obs_p).all())
            self.assertTrue(np.isfinite(obs_l).all())
            self.assertTrue(np.isfinite(obs_d).all())
        finally:
            env_point.close()
            env_dir.close()
            env_legacy.close()

    def test_seeded_determinism_and_pure_obs_reward_parity(self):
        env_a = RM75P2PEnv(target_mode="random", dist_success_thresh=0.03)
        env_b = RM75P2PEnv(target_mode="random", dist_success_thresh=0.03)
        try:
            obs_a, _ = env_a.reset(seed=100)
            obs_b, _ = env_b.reset(seed=100)
            np.testing.assert_array_equal(obs_a, obs_b)
            action = np.array([0.5, -0.3, 0.2, 0.1, -0.4, 0.6, 0.0], dtype=np.float32)
            next_a, rew_a, term_a, trunc_a, info_a = env_a.step(action)
            next_b, rew_b, term_b, trunc_b, info_b = env_b.step(action)
            np.testing.assert_array_equal(next_a, next_b)
            self.assertEqual(rew_a, rew_b)
            self.assertEqual((term_a, trunc_a), (term_b, trunc_b))

            standalone_obs = encode_rm75_obs(
                env_a.data.qpos[:7],
                env_a.data.qvel[:7],
                env_a._ee_pos(),
                env_a.goal_pos,
                info_a["collision"],
            )
            np.testing.assert_array_equal(standalone_obs, next_a)

            cfg = build_reward_cfg(dist_success_thresh=0.03, require_direction=False)
            r_check, _ = compute_rm75_reward(
                dist=0.02, prev_dist=0.05, collided=False, success=True, cfg=cfg
            )
            self.assertAlmostEqual(
                r_check, 50 * 0.03 - 0.20 * 0.02 - 0.01 + 100.0, places=9
            )
        finally:
            env_a.close()
            env_b.close()

    def test_action_delta_clips_to_joint_limits(self):
        jrange = np.array([[-1.0, 1.0]] * 7, dtype=np.float64)
        q_next = apply_action_delta(
            np.full(7, 0.995, dtype=np.float64),
            np.full(7, 5.0, dtype=np.float32),
            np.full(7, 0.02, dtype=np.float64),
            jrange,
        )
        np.testing.assert_allclose(q_next, np.ones(7), rtol=0, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
