import tempfile
import unittest
from pathlib import Path

import torch

from pathnav.env import PathNavEnv, RewardConfig
from pathnav.models import ActorCritic
from pathnav.rl import PPOConfig, RecurrentPPO, RolloutCollector, compute_gae


class TestRecurrentPPO(unittest.TestCase):
    def test_gae_boundaries(self):
        rewards = torch.tensor([[1., 1.], [2., 2.], [10., 10.]])
        values = torch.ones_like(rewards)
        done = torch.tensor([[False, False], [True, True], [False, False]])
        timeout = torch.zeros_like(rewards)
        timeout[1, 1] = 4
        adv, returns = compute_gae(rewards, values, torch.tensor([2., 2.]),
                                   done, timeout, 0.5, 0.5)
        expected = torch.tensor([[0.75, 1.25], [1., 3.], [10., 10.]])
        torch.testing.assert_close(adv, expected)
        torch.testing.assert_close(returns, expected + 1)

    def test_rollout_replay_without_update(self):
        torch.manual_seed(42)
        model = ActorCritic()
        trainer = RecurrentPPO(
            model,
            PPOConfig(rollout_steps=3, value_coef=0.5, value_clip=0.0,
                      entropy_coef=0.0, normalize_returns=False),
        )
        envs = [PathNavEnv(mode="mixed", max_steps=n) for n in (2, 4)]
        for env in envs:
            self.addCleanup(env.close)
        collector = RolloutCollector(envs)
        before = [p.detach().clone() for p in model.parameters()]
        first, initial = collector.collect(model, trainer.config)
        self.assertIsNone(initial)
        self.assertEqual(first["depth"].shape, (3, 2, 1, 40, 64))
        self.assertEqual(first["raw_action"].shape, (3, 2, 3))
        self.assertTrue(torch.equal(first["start"], torch.tensor(
            [[True, True], [False, False], [True, False]])))
        self.assertTrue(first["timeout"][1, 0].abs() > 0)
        self.assertEqual(first["timeout"].count_nonzero(), 1)
        prev = collector.hidden.clone()
        data, hidden = collector.collect(model, trainer.config)
        torch.testing.assert_close(hidden, prev)
        self.assertFalse(hidden.requires_grad)
        self.assertFalse(any(x.requires_grad for x in data.values()))
        self.assertTrue(torch.equal(data["start"][1:], data["done"][:-1]))
        loss, ratio = trainer.loss(data, hidden, torch.tensor([1, 0]))
        torch.testing.assert_close(ratio, torch.ones(3, 2))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for p, old in zip(model.parameters(), before):
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertTrue(torch.equal(p, old))
        self.assertFalse(trainer.optimizer.state)
        self.assertEqual(trainer.updates, 0)

        with torch.no_grad():
            data["advantage"].fill_(1)
            data["log_prob"] -= torch.log(torch.tensor(2.))
            clipped, ratio = trainer.loss(data, hidden, torch.tensor([0]))
            torch.testing.assert_close(ratio, torch.full((3, 1), 2.))
            mse = (data["value"][:, 0] - data["returns"][:, 0]).square().mean()
            torch.testing.assert_close(clipped, -1.2 + 0.5 * mse)

    def test_checkpoint_without_update(self):
        trainer = RecurrentPPO(ActorCritic(), PPOConfig(rollout_steps=5),
                               RewardConfig(angular_weight=-0.0123))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.pt"
            trainer.save(path)
            with self.assertRaises(FileExistsError):
                trainer.save(path)
            restored = RecurrentPPO.load(path)
            self.assertEqual(restored.config, trainer.config)
            self.assertEqual(restored.reward_config, trainer.reward_config)
            self.assertEqual(restored.updates, 0)
            self.assertEqual(restored.optimizer.state_dict(), trainer.optimizer.state_dict())
            torch.testing.assert_close(restored.model.state_dict(), trainer.model.state_dict())

            old = torch.load(path, map_location="cpu", weights_only=True)
            del old["reward_config"]
            legacy = Path(folder) / "legacy.pt"
            torch.save(old, legacy)
            restored = RecurrentPPO.load(legacy)
            self.assertTrue(restored.reward_config.legacy)
            self.assertEqual(restored.reward_config.collision_weight, -1.)

    def test_stabilized_update_and_normalizer(self):
        torch.manual_seed(42)
        model = ActorCritic()
        trainer = RecurrentPPO(model, PPOConfig(rollout_steps=4, sequences_per_batch=2, epochs=2))
        envs = [PathNavEnv(mode="astar", max_steps=10) for _ in range(2)]
        for env in envs:
            self.addCleanup(env.close)
        norm = trainer.ensure_normalizer(len(envs))
        collector = RolloutCollector(envs, seed=42, return_normalizer=norm)
        data, initial_hidden = collector.collect(model, trainer.config)
        self.assertIn("raw_reward", data)
        loss = trainer.update(data, initial_hidden, lr=2e-4)
        self.assertTrue(torch.isfinite(torch.tensor(loss)))
        self.assertEqual(trainer.updates, 1)
        self.assertIn("explained_variance", trainer.last_stats)
        self.assertAlmostEqual(trainer.last_stats["lr"], 2e-4)


if __name__ == "__main__":
    unittest.main()
