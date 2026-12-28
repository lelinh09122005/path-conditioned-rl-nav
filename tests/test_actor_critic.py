import unittest

import torch
from torch.distributions import Normal

from pathnav.env import LIMITS, PRIVILEGED_DIM, PathNavEnv
from pathnav.models import ActorCritic


class TestActorCritic(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = ActorCritic()
        self.obs = dict(depth=torch.rand(3, 1, 40, 64), goal=torch.rand(3, 3),
                        proprio=torch.rand(3, 12), path=torch.rand(3, 15, 4))
        self.privileged = torch.rand(3, PRIVILEGED_DIM)

    def test_privileged_isolation(self):
        privileged = self.privileged.requires_grad_()
        result = self.model(self.obs, privileged=privileged, deterministic=True)
        changed = self.model(self.obs, privileged=privileged + 1, deterministic=True)
        actor_only = self.model(self.obs, deterministic=True)
        self.assertIsNone(actor_only.value)
        self.assertEqual(result.value.shape, (3,))
        self.assertFalse(torch.allclose(result.value, changed.value))
        for other in (changed, actor_only):
            torch.testing.assert_close(result.action, other.action)
            torch.testing.assert_close(result.log_prob, other.log_prob)
            torch.testing.assert_close(result.hidden, other.hidden)
        result.action.sum().backward()
        self.assertIsNone(privileged.grad)
        self.assertTrue(all(p.grad is None for p in self.model.critic.parameters()))

    @torch.no_grad()
    def test_log_probability(self):
        raw = torch.tensor([[0., 0.5, -1.]]).repeat(3, 1)
        result = self.model(self.obs, raw_action=raw)
        mean = self.model(self.obs, deterministic=True).raw_action
        limits = torch.tensor(LIMITS)
        torch.testing.assert_close(result.action, raw.tanh() * limits)
        jacobian = limits * (1 - raw.tanh().square())
        expected = Normal(mean, 1.).log_prob(raw) - jacobian.log()
        torch.testing.assert_close(result.log_prob, expected.sum(-1))
        saturated = self.model(self.obs, raw_action=raw * 100)
        self.assertTrue(torch.isfinite(saturated.log_prob).all())
        self.assertTrue((saturated.action.abs() <= limits).all())

    def test_replay_and_gradients(self):
        devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
        for device in devices:
            model = self.model.to(device)
            model.zero_grad()
            obs = {k: v.to(device) for k, v in self.obs.items()}
            privileged = self.privileged.to(device)
            hidden = torch.randn(3, 256, device=device)
            start = torch.tensor([False, True, False], device=device)
            with torch.no_grad():
                sample = model(obs, hidden, start, privileged=privileged)
            replay = model(obs, hidden, start, privileged=privileged, raw_action=sample.raw_action)
            self.assertEqual(sample.action.shape, (3, 3))
            self.assertEqual(sample.log_prob.shape, (3,))
            self.assertEqual(sample.hidden.shape, (3, 256))
            torch.testing.assert_close(replay.action, sample.action)
            torch.testing.assert_close(replay.log_prob, sample.log_prob)
            loss = -replay.log_prob.mean() + replay.value.square().mean()
            loss.backward()
            for name, param in model.named_parameters():
                self.assertIsNotNone(param.grad, name)
                self.assertTrue(torch.isfinite(param.grad).all(), name)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            self.model(self.obs, privileged=torch.zeros(3, 4))
        with self.assertRaises(ValueError):
            self.model(self.obs, raw_action=torch.zeros(1, 3))

    @torch.no_grad()
    def test_environment(self):
        env = PathNavEnv(mode="mixed", max_steps=3)
        self.addCleanup(env.close)
        obs, _ = env.reset(seed=42)
        hidden = None
        for step in range(3):
            batch = {k: torch.from_numpy(v)[None] for k, v in obs.items()}
            privileged = torch.from_numpy(env.privileged_obs())[None]
            self.assertAlmostEqual(privileged[0, 1].item(), 1 - step / 3)
            result = self.model(batch, hidden, privileged=privileged)
            self.assertEqual(result.value.shape, (1,))
            self.assertTrue(torch.isfinite(result.value).all())
            hidden = result.hidden
            obs, _, _, truncated, info = env.step(result.action[0].numpy())
            priv_now = env.privileged_obs()
            self.assertAlmostEqual(priv_now[0], info["arc_fraction"])
            self.assertGreater(priv_now[5], 0.0)
        self.assertTrue(truncated)
        env.reset(seed=42)
        torch.testing.assert_close(torch.from_numpy(env.privileged_obs()[1:5]),
                                   torch.tensor([1., 0., 0., 0.]))


if __name__ == "__main__":
    unittest.main()
