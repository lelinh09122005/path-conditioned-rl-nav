import unittest

import numpy as np

from pathnav.env import PathNavEnv, RewardConfig, RewardFunction, path_progress


class TestReward(unittest.TestCase):
    def setUp(self):
        self.fn = RewardFunction(RewardConfig(legacy=True, check_probability=0))
        self.fn.reset(np.array([[0., 0.], [20., 0.]]), np.zeros(2), np.zeros(2), 42)

    def step(self, x=0, distance=1, action=(0, 0, 0), velocity=(0, 0), remaining=10):
        reward, info = self.fn.compute(np.array([x, 0]), np.array(velocity),
                                       np.array(action), distance, False, 0.2, remaining)
        parts = info["reward_components"]
        self.assertAlmostEqual(reward, sum(v for k, v in parts.items() if k != "total"))
        return parts

    def test_idle_and_task_window(self):
        self.assertEqual(self.step(remaining=5)["total"], 0)
        self.assertAlmostEqual(self.step(remaining=4.8)["task"], 0.5)
        self.assertAlmostEqual(self.step(distance=2, remaining=4.8)["task"], 0.2)
        self.assertEqual(self.step(distance=0.39)["success"], 20)
        self.assertEqual(self.step(distance=0.4)["success"], 0)

    def test_smoothness_and_acceleration(self):
        first = self.step(action=(1, 0, 0), velocity=(1, 0))
        steady = self.step(action=(1, 0, 0), velocity=(1, 0))
        reverse = self.step(action=(-1, 0, 0), velocity=(-1, 0))
        self.assertAlmostEqual(first["smoothness"], -0.008)
        self.assertAlmostEqual(first["acceleration"], -0.005)
        self.assertEqual(steady["acceleration"], 0)
        self.assertGreater(steady["smoothness"], first["smoothness"])
        self.assertLess(reverse["smoothness"], steady["smoothness"])

    def test_threshold_and_backtracking(self):
        self.assertEqual(self.step(x=1)["shortcut"], 0)
        self.assertEqual(self.step(x=1.2)["shortcut"], 0)
        self.assertEqual(self.step(x=0)["shortcut"], 0)
        self.assertAlmostEqual(self.step(x=2)["shortcut"], 0.2)
        self.assertEqual(self.step(x=0)["shortcut"], 0)
        self.assertAlmostEqual(self.step(x=2)["shortcut"], 0.2)

    def test_projection_jump(self):
        path = np.array([[-5, 0], [0, 0], [0, 3], [4, 3], [4, 0], [9, 0]])
        self.fn.reset(path, np.array([1.9, 0]), np.zeros(2), 42)
        self.assertAlmostEqual(self.fn.progress, 0.25)
        self.assertAlmostEqual(self.step(x=2.1)["shortcut"], 1.0)
        self.assertAlmostEqual(self.fn.progress, 0.75)

    def test_duplicate_waypoints(self):
        path = np.zeros((15, 2))
        self.assertEqual(path_progress(np.ones(2), path), 0)
        path[-1] = [4, 0]
        self.assertAlmostEqual(path_progress(np.array([2, 1]), path), 0.5)

    def test_seeded_reset(self):
        env = PathNavEnv("mixed", reward_config=RewardConfig(legacy=True))
        def rollout():
            env.reset(seed=42)
            return [env.step([1, 0, 0])[4] for _ in range(30)]
        first = rollout()
        self.assertEqual(first, rollout())
        self.assertTrue(any(row["reward_components"]["task"] > 0 for row in first))
        self.assertTrue(any(row["reward_components"]["task"] == 0 for row in first))


class TestNavigationReward(unittest.TestCase):
    def setUp(self):
        self.fn = RewardFunction(RewardConfig(
            progress_mode="waypoint", progress_weight=1.0, step_cost=0.005, effort_weight=-0.125
        ))
        self.route = np.array([[0., 0.], [2., 0.], [2., 2.]])
        self.fn.reset(self.route, np.zeros(2), np.zeros(2), 42)

    def step(self, x, y=0., yaw=0., collision=False):
        position = np.array([x, y])
        reward, info = self.fn.compute(position, np.zeros(2), np.array([0, 0, yaw]),
                                       np.linalg.norm(self.route[-1] - position),
                                       collision, 0.2, 0.)
        parts = info["reward_components"]
        self.assertAlmostEqual(reward, sum(v for k, v in parts.items() if k != "total"))
        return parts

    def test_idle_turn_forward_reverse(self):
        idle = self.step(0)["total"]
        self.assertLess(idle, 0)
        self.assertLess(self.step(0, yaw=1.5)["total"], idle)
        forward = self.step(0.1)
        self.assertGreater(forward["total"], 0)
        self.assertAlmostEqual(forward["progress"], 0.1)
        reverse = self.step(0)
        self.assertAlmostEqual(reverse["progress"], -0.1)
        self.assertLess(forward["total"] + reverse["total"], 0)
        self.assertLess(self.step(0.1, collision=True)["total"], 0)

    def test_handoff_and_reset(self):
        self.step(1.5)
        self.assertAlmostEqual(self.step(1.7)["progress"], 0.2)
        self.assertEqual(self.fn.waypoint, 2)
        self.assertEqual(self.step(1.7)["progress"], 0.)
        self.assertGreater(self.step(1.7, 0.1)["progress"], 0.)
        self.assertEqual(self.step(2., 1.8)["success"], 20.)
        self.fn.reset(self.route, np.zeros(2), np.zeros(2), 42)
        self.assertEqual(self.fn.waypoint, 1)
        self.assertAlmostEqual(self.step(0.1)["progress"], 0.1)

    def test_approach_waypoint_while_moving_away_from_goal(self):
        path = np.array([[0., 0.], [-2., 0.], [-2., 2.], [2., 2.]])
        self.fn.reset(path, np.zeros(2), np.zeros(2), 42)
        self.assertGreater(self.step(-0.1)["total"], 0.)

    def test_projection_jump_cannot_pay_twice(self):
        path = np.array([[0., 0.], [0., 3.], [4., 3.], [4., 0.]])
        self.fn.reset(path, np.zeros(2), np.zeros(2), 42)
        self.step(1.9)
        before = self.fn.progress
        across = self.step(2.1)
        self.assertGreater(self.fn.progress - before, 0.5)
        self.assertLess(across["progress"], 0.)
        self.assertAlmostEqual(across["progress"] + self.step(1.9)["progress"], 0.)

    def test_noisy_observation_uses_clean_reward_target(self):
        self.fn.reset(self.route[:, ::-1], np.zeros(2), np.zeros(2), 42, base=self.route)
        self.assertAlmostEqual(self.step(0.1)["progress"], 0.1)

    def test_full_spin_loses_to_idle(self):
        total = 0.
        for angle in np.linspace(0, 2 * np.pi, 22)[1:]:
            total += self.step(0.4 * np.sin(angle), 0.4 * (1 - np.cos(angle)), 1.5)["total"]
        self.assertLess(total, -21 * self.fn.config.step_cost)

    def test_effort_cost_when_pushing_against_wall(self):
        fn = RewardFunction(RewardConfig(effort_weight=-0.125))
        fn.reset(self.route, np.zeros(2), np.zeros(2), 42)
        for _ in range(50):
            reward, info = fn.compute(np.zeros(2), np.zeros(2), np.array([1., 0., 0.]),
                                      2., True, 0.2, 8.)
        parts = info["reward_components"]
        self.assertEqual(parts["progress"], 0.)
        self.assertAlmostEqual(parts["effort"], -0.125)
        self.assertLess(reward, parts["collision"] - fn.config.step_cost)

    def test_following_clean_route_reaches_goal(self):
        with PathNavEnv("mixed") as env:
            env.reset(seed=10001)
            k = 1
            total = 0.
            for _ in range(env.max_steps):
                position = env.data.body("robot").xpos[:2]
                while k < len(env.base) - 1 and np.linalg.norm(env.base[k] - position) < 0.09:
                    k += 1
                delta = env.base[k] - position
                action = np.r_[delta / max(0.24, np.linalg.norm(delta)), 0.]
                _, reward, success, timeout, info = env.step(action)
                total += reward
                self.assertFalse(info["collision"])
                if success or timeout:
                    break
            self.assertTrue(success)
            self.assertEqual(info["waypoint"], len(env.base) - 1)
            self.assertEqual(info["intermediate_waypoints"], len(env.base) - 2)
            self.assertGreater(total, env.reward_fn.config.success_bonus)


class TestArcLengthReward(unittest.TestCase):
    def setUp(self):
        self.fn = RewardFunction()
        self.route = np.array([[0., 0.], [2., 0.], [2., 2.]])
        self.fn.reset(self.route, np.zeros(2), np.zeros(2), 42)

    def step(self, x, y=0., action=(0., 0., 0.), collision=False):
        position = np.array([x, y])
        reward, info = self.fn.compute(
            position, np.zeros(2), np.array(action),
            np.linalg.norm(self.route[-1] - position), collision, 0.2, 0.
        )
        parts = info["reward_components"]
        self.assertAlmostEqual(reward, sum(v for k, v in parts.items() if k != "total"))
        return parts, info

    def test_defaults_and_forward_reverse_potential(self):
        cfg = self.fn.config
        self.assertEqual(cfg.progress_mode, "arc_length")
        self.assertEqual(cfg.progress_weight, 1.0)
        self.assertEqual(cfg.collision_weight, -0.5)
        self.assertEqual(cfg.success_bonus, 20.0)
        self.assertEqual(cfg.effort_weight, -0.01)
        self.assertEqual(cfg.step_cost, 0.01)
        self.assertEqual(cfg.proximity_weight, -0.1)

        fwd, _ = self.step(0.5, action=(1., 0., 0.))
        self.assertAlmostEqual(fwd["progress"], 0.5)
        self.assertAlmostEqual(fwd["effort"], -0.01)
        self.assertAlmostEqual(fwd["time"], -0.01)
        self.assertGreater(fwd["total"], 0.0)

        rev, _ = self.step(0.0, action=(-1., 0., 0.))
        self.assertAlmostEqual(rev["progress"], -0.5)
        self.assertAlmostEqual(fwd["progress"] + rev["progress"], 0.0)
        self.assertLess(fwd["total"] + rev["total"], 0.0)

        wall, _ = self.step(0.2, action=(1., 0., 0.), collision=True)
        self.assertLess(wall["total"], 0.0)

    def test_proximity_penalty(self):
        r_far, info_far = self.fn.compute(
            np.array([0.2, 0.0]), np.zeros(2), np.array([1., 0., 0.]),
            1.8, False, 0.2, 0.0, min_depth=1.0
        )
        r_near, info_near = self.fn.compute(
            np.array([0.4, 0.0]), np.zeros(2), np.array([1., 0., 0.]),
            1.6, False, 0.2, 0.0, min_depth=0.15
        )
        self.assertEqual(info_far["reward_components"]["proximity"], 0.0)
        self.assertLess(info_near["reward_components"]["proximity"], 0.0)
        self.assertLess(r_near, r_far)

    def test_bypass_waypoint_outside_tolerance_does_not_get_stuck(self):
        self.step(1.5, 0.0)
        parts, info = self.step(2.3, 0.4)
        self.assertEqual(self.fn.seg_idx, 1)
        self.assertEqual(info["waypoint"], 2)
        self.assertAlmostEqual(self.fn.arc_length, 2.4)
        self.assertAlmostEqual(parts["progress"], 0.9)

    def test_no_wall_jump_across_uturn(self):
        path = np.array([[0., 0.], [0., 3.], [4., 3.], [4., 0.]])
        self.fn.reset(path, np.zeros(2), np.zeros(2), 42)
        self.step(1.9, 0.0)
        parts, _ = self.step(2.1, 0.0)
        self.assertEqual(self.fn.seg_idx, 0)
        self.assertEqual(parts["progress"], 0.0)

    def test_step_back_across_corner_is_zero_sum(self):
        self.step(1.6, 0.0)
        p1, _ = self.step(2.0, 0.4)
        self.assertEqual(self.fn.seg_idx, 1)
        p2, _ = self.step(1.6, 0.0)
        self.assertEqual(self.fn.seg_idx, 0)
        p3, _ = self.step(2.0, 0.4)
        self.assertAlmostEqual(p2["progress"] + p3["progress"], 0.0)
        self.assertGreater(p1["progress"], 0.0)

    def test_zero_length_segments(self):
        path = np.array([[0., 0.], [0., 0.], [2., 0.], [2., 0.]])
        self.fn.reset(path, np.zeros(2), np.zeros(2), 42)
        self.assertEqual(self.fn.seg_idx, 1)
        parts, _ = self.step(1.0, 0.0)
        self.assertAlmostEqual(parts["progress"], 1.0)

    def test_checkpoint_backward_compatibility(self):
        legacy_cfg = RewardConfig.from_checkpoint({})
        self.assertTrue(legacy_cfg.legacy)
        self.assertEqual(legacy_cfg.progress_mode, "waypoint")

        old_d = RewardConfig.from_checkpoint({
            "reward_config": {
                "progress_weight": 1.0,
                "effort_weight": -0.125,
                "step_cost": 0.005,
            }
        })
        self.assertEqual(old_d.progress_mode, "waypoint")
        self.assertEqual(old_d.progress_weight, 1.0)
        self.assertEqual(old_d.effort_weight, -0.125)
        self.assertEqual(old_d.step_cost, 0.005)


if __name__ == "__main__":
    unittest.main(verbosity=2)
