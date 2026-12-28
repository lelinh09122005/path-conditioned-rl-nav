import unittest

import mujoco
import numpy as np
from gymnasium.spaces import flatten
from gymnasium.utils.env_checker import check_env

from pathnav.env import MAX_DEPTH, PathNavEnv, encode_path, read_depth


class TestPathNav(unittest.TestCase):
    def test_gymnasium(self):
        check_env(PathNavEnv(), skip_render_check=True)

    def test_modes(self):
        for mode in ("astar", "noisy", "detour", "mixed"):
            with self.subTest(mode=mode):
                env = PathNavEnv(mode)
                obs, _ = env.reset(seed=42)
                self.assertTrue(env.observation_space.contains(obs))
                np.testing.assert_allclose(obs["goal"], [8, 8, 0])
                flat = flatten(env.observation_space, obs)
                self.assertEqual(flat.shape, (2635,))
                self.assertEqual(flat.dtype, np.float32)
                self.assertTrue(np.isfinite(flat).all())
                np.testing.assert_allclose(flat[2560:2563], obs["goal"])
                np.testing.assert_allclose(flat[2563:2575], obs["proprio"])
                np.testing.assert_allclose(flat[2575:], obs["path"].ravel())
                np.testing.assert_allclose(obs["depth"][0] * MAX_DEPTH,
                                           read_depth(env.model, env.data), atol=1e-6)
                obs, _, _, _, _ = env.step([1, 0, 0])
                self.assertTrue(env.observation_space.contains(obs))
                self.assertAlmostEqual(env.data.time, 0.2)
                self.assertLess(obs["goal"][0], 8)
                np.testing.assert_allclose(obs["proprio"][-3:], [1, 0, 0])

    def test_path_encoding(self):
        paths = np.zeros((2, 15, 3), dtype=np.float32)
        paths[0, 1] = [3, -4, 0]
        paths[0, 2] = [0, 0, 1]
        encoded = encode_path(paths)
        self.assertEqual(encoded.shape, (2, 15, 4))
        np.testing.assert_array_equal(encoded[1], 0)
        np.testing.assert_array_equal(encoded[0, 0], 0)
        np.testing.assert_allclose(encoded[0, 1], [0.6, -0.8, 0, 1])
        np.testing.assert_allclose(encoded[0, 2], [0, 0, 1, np.log(2) / np.log(6)])

    def test_robot_frame(self):
        env = PathNavEnv()
        initial, _ = env.reset(seed=42)
        env.data.qpos[2] = np.pi / 2
        env.data.qvel[:] = [1, 0, 0.5]
        mujoco.mj_forward(env.model, env.data)
        obs = env.observe()
        np.testing.assert_allclose(obs["goal"], [8, -8, 0])
        np.testing.assert_allclose(obs["proprio"][:6], [0, -1, 0, 0, 0, 0.5], atol=1e-6)
        expected = initial["path"][:, [1, 0, 2, 3]].copy()
        expected[:, 1] *= -1
        np.testing.assert_allclose(obs["path"], expected, atol=1e-6)

    def test_wall_and_timeout(self):
        env = PathNavEnv(max_steps=6)
        env.reset(seed=42)
        for _ in range(6):
            _, reward, terminated, truncated, info = env.step([0, 1, 0])
        self.assertTrue(info["collision"])
        self.assertEqual(info["reward_components"]["collision"], -0.5)
        self.assertEqual((terminated, truncated), (False, True))
        self.assertLess(reward, 0)
        with self.assertRaises(RuntimeError):
            env.step([0, 0, 0])

    def test_goal_and_invalid_actions(self):
        env = PathNavEnv()
        env.reset(seed=42)
        for action in ([0, 0], [0, 0, 2], [np.nan, 0, 0]):
            with self.assertRaises(ValueError):
                env.step(action)
        env.data.qpos[:2] = env.goal - env.model.body("robot").pos[:2]
        _, reward, terminated, truncated, info = env.step([0, 0, 0])
        self.assertTrue(info["success"])
        self.assertEqual(info["reward_components"]["success"], 20.0)
        self.assertEqual((terminated, truncated), (True, False))
        self.assertEqual(reward, info["reward_components"]["total"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
