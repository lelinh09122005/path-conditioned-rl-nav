import unittest

import torch

from pathnav.env import PathNavEnv
from pathnav.models import RecurrentEncoder


class TestRecurrentEncoder(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.encoder = RecurrentEncoder()
        self.obs = dict(depth=torch.rand(2, 1, 40, 64), goal=torch.rand(2, 3),
                        proprio=torch.rand(2, 12), path=torch.rand(2, 15, 4))

    @torch.no_grad()
    def test_fusion(self):
        features, hidden = self.encoder(self.obs)
        self.assertEqual(features.shape, (2, 288))
        self.assertEqual(hidden.shape, (2, 256))
        depth = self.encoder.depth_encoder(self.obs["depth"])
        inputs = torch.cat((depth, self.obs["goal"], self.obs["proprio"]), 1)
        self.assertEqual(inputs.shape, (2, 143))
        torch.testing.assert_close(hidden, self.encoder.gru(inputs, torch.zeros_like(hidden)))
        torch.testing.assert_close(features[:, :256], hidden)
        torch.testing.assert_close(features[:, 256:], self.encoder.path_encoder(self.obs["path"]))
        mask = torch.ones(2, 15, dtype=torch.bool)
        masked, state = self.encoder(self.obs, padding_mask=mask)
        torch.testing.assert_close(state, hidden)
        self.assertEqual(masked[:, 256:].count_nonzero(), 0)

    @torch.no_grad()
    def test_episode_start(self):
        fresh, hidden = self.encoder(self.obs)
        continued, _ = self.encoder(self.obs, hidden)
        mixed, _ = self.encoder(self.obs, hidden, torch.tensor([True, False]))
        self.assertFalse(torch.allclose(continued, fresh))
        torch.testing.assert_close(mixed[0], fresh[0])
        torch.testing.assert_close(mixed[1], continued[1])
        torch.testing.assert_close(hidden, fresh[:, :256])

    def test_gradients(self):
        devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
        for device in devices:
            encoder = self.encoder.to(device)
            encoder.zero_grad()
            obs = {k: v.to(device) for k, v in self.obs.items()}
            _, hidden = encoder(obs)
            hidden.retain_grad()
            features, _ = encoder(obs, hidden, torch.tensor([True, False], device=device))
            features[:, [0, 256]].sum().backward()
            self.assertEqual(hidden.grad[0].count_nonzero(), 0)
            self.assertGreater(hidden.grad[1].count_nonzero(), 0)
            for name, param in encoder.named_parameters():
                self.assertIsNotNone(param.grad, name)
                self.assertTrue(torch.isfinite(param.grad).all(), name)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            self.encoder(self.obs, torch.zeros(1, 256))
        for mask in (torch.zeros(2), torch.zeros(2, 1, dtype=torch.bool)):
            with self.assertRaises(ValueError):
                self.encoder(self.obs, episode_start=mask)
        with self.assertRaises(ValueError):
            self.encoder(dict(self.obs, goal=torch.zeros(2, 4), proprio=torch.zeros(2, 11)))

    @torch.no_grad()
    def test_environment(self):
        env = PathNavEnv(mode="mixed")
        self.addCleanup(env.close)
        obs, _ = env.reset(seed=42)
        next_obs, *_ = env.step([1, 0, 0])
        hidden = None
        for observation in (obs, next_obs):
            batch = {k: torch.from_numpy(v).unsqueeze(0) for k, v in observation.items()}
            features, hidden = self.encoder(batch, hidden)
            self.assertEqual(features.shape, (1, 288))
            self.assertTrue(torch.isfinite(features).all())

    @torch.no_grad()
    def test_sequence_matches_stepwise(self):
        steps, batch = 4, 3
        obs_seq = {
            "depth": torch.rand(steps, batch, 1, 40, 64),
            "goal": torch.rand(steps, batch, 3),
            "proprio": torch.rand(steps, batch, 12),
            "path": torch.rand(steps, batch, 15, 4),
        }
        start = torch.tensor([
            [True, False, True],
            [False, True, False],
            [False, False, True],
            [True, False, False],
        ])
        init_h = torch.randn(batch, 256)
        seq_features, seq_h = self.encoder.forward_sequence(obs_seq, init_h, start)

        step_features = []
        h = init_h
        for t in range(steps):
            step_obs = {k: v[t] for k, v in obs_seq.items()}
            f, h = self.encoder(step_obs, h, start[t])
            step_features.append(f)
        torch.testing.assert_close(seq_features, torch.stack(step_features, dim=0))
        torch.testing.assert_close(seq_h, h)


if __name__ == "__main__":
    unittest.main()
