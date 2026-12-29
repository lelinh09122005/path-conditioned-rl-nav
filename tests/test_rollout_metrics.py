import unittest

import numpy as np
import torch

from pathnav.env import PathNavEnv
from pathnav.models import ActorCritic
from pathnav.rl import evaluate_episode, polyline_distance_stats


class TestRolloutMetrics(unittest.TestCase):
    def test_polyline_distance_stats(self):
        poly = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 2.0]])
        pts = np.array([[0.5, 0.0], [1.0, 1.0], [2.0, 1.0]])
        mean_d, max_d = polyline_distance_stats(pts, poly)
        self.assertAlmostEqual(mean_d, 1.0 / 3.0)
        self.assertAlmostEqual(max_d, 1.0)

    def test_evaluate_episode_reports_path_comparison_fields(self):
        torch.manual_seed(42)
        model = ActorCritic()
        model.eval()
        env = PathNavEnv(mode="detour", max_steps=5)
        self.addCleanup(env.close)
        obs, _ = env.reset(seed=20001)
        res = evaluate_episode(model, env, obs, deterministic=True)
        for key in ("travel", "ref_len", "opt_len", "ratio_vs_ref",
                    "ratio_vs_opt", "shortcut_gain", "mean_dev_ref",
                    "max_dev_ref", "mean_dev_opt", "max_dev_opt"):
            self.assertIn(key, res)
            self.assertTrue(np.isfinite(res[key]))
        self.assertGreater(res["ref_len"], res["opt_len"])


if __name__ == "__main__":
    unittest.main()
