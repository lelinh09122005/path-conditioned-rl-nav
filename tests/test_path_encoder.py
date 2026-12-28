import unittest

import torch

from pathnav.env import PathNavEnv
from pathnav.models import PathEncoder


class TestPathEncoder(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.encoder = PathEncoder()

    @torch.no_grad()
    def test_batches_and_weights(self):
        for batch in (1, 8, 32):
            path = torch.rand(batch, 15, 4)
            features, attn, cross = self.encoder(path, return_attention=True)
            self.assertEqual(features.shape, (batch, 32))
            self.assertEqual(attn.shape, (batch, 4, 15, 15))
            self.assertEqual(cross.shape, (batch, 4, 1, 15))
            self.assertTrue(torch.isfinite(features).all())
            torch.testing.assert_close(features, self.encoder(path))
            for weights in (attn, cross):
                self.assertTrue((weights >= 0).all())
                torch.testing.assert_close(weights.sum(-1), torch.ones_like(weights[..., 0]))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            self.encoder(torch.rand(1, 4, 15))
        for mask in (torch.zeros(1, 15), torch.zeros(1, 14, dtype=torch.bool)):
            with self.assertRaises(ValueError):
                self.encoder(torch.rand(1, 15, 4), mask)

    @torch.no_grad()
    def test_order(self):
        path = torch.rand(1, 15, 4)
        self.assertFalse(torch.allclose(self.encoder(path), self.encoder(path.flip(1))))

    def test_mixed_masks(self):
        path = torch.rand(3, 15, 4)
        path[1, 0] = 0
        mask = torch.zeros(3, 15, dtype=torch.bool)
        mask[1, 5:] = True
        mask[2] = True
        clean = self.encoder(path, mask).detach()
        path[mask] = float("nan")
        path.requires_grad_()
        features, attn, cross = self.encoder(path, mask, return_attention=True)
        torch.testing.assert_close(features, clean)
        torch.testing.assert_close(features[:1], self.encoder(path[:1]))
        for tensor in (features, attn, cross):
            self.assertTrue(torch.isfinite(tensor).all())
            self.assertEqual(tensor[2].count_nonzero(), 0)
        for weights in (attn, cross):
            self.assertEqual(weights[1, :, :, 5:].count_nonzero(), 0)
            self.assertTrue((weights[1, :, :5, 0] > 0).all())
            sums = weights[1, :, :5].sum(-1)
            torch.testing.assert_close(sums, torch.ones_like(sums))
        self.assertEqual(attn[1, :, 5:].count_nonzero(), 0)
        features[:, 0].sum().backward()
        self.assertTrue(torch.isfinite(path.grad).all())
        self.assertEqual(path.grad[mask].count_nonzero(), 0)

    def test_update(self):
        devices = ["cpu"]
        if torch.cuda.is_available():
            devices.append("cuda")
        for device in devices:
            encoder = self.encoder.to(device)
            optimizer = torch.optim.SGD(encoder.parameters(), lr=0.01)
            optimizer.zero_grad()
            before = encoder.query.detach().clone()
            path = torch.rand(8, 15, 4, device=device)
            mask = torch.zeros(8, 15, dtype=torch.bool, device=device)
            mask[-1] = True
            features = encoder(path, mask)
            self.assertEqual(features[-1].count_nonzero(), 0)
            (features - torch.randn_like(features)).square().mean().backward()
            for name, param in encoder.named_parameters():
                self.assertIsNotNone(param.grad, name)
                self.assertTrue(torch.isfinite(param.grad).all(), name)
            optimizer.step()
            self.assertFalse(torch.equal(before, encoder.query))

    @torch.no_grad()
    def test_environment(self):
        for mode in ("astar", "detour", "noisy", "mixed"):
            with self.subTest(mode=mode):
                env = PathNavEnv(mode=mode)
                self.addCleanup(env.close)
                obs, _ = env.reset(seed=42)
                next_obs, *_ = env.step([1, 0, 0])
                path = torch.stack([torch.from_numpy(o["path"]) for o in (obs, next_obs)])
                features = self.encoder(path)
                self.assertEqual(features.shape, (2, 32))
                self.assertTrue(torch.isfinite(features).all())


if __name__ == "__main__":
    unittest.main()
