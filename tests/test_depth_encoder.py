import unittest

import torch

from pathnav.env import PathNavEnv
from pathnav.models import DepthEncoder


class TestDepthEncoder(unittest.TestCase):
    def setUp(self):
        self.encoder = DepthEncoder()

    @torch.no_grad()
    def test_shapes(self):
        x = torch.rand(1, 1, 40, 64)
        shapes = [(1, 16, 20, 32), (1, 32, 10, 16), (1, 64, 5, 8),
                  (1, 2560), (1, 128)]
        for layer in self.encoder.layers:
            x = layer(x)
            if not isinstance(layer, torch.nn.ELU):
                self.assertEqual(x.shape, shapes.pop(0))
        self.assertFalse(shapes)
        with self.assertRaises(ValueError):
            self.encoder(torch.rand(1, 1, 64, 40))

    @torch.no_grad()
    def test_batches(self):
        for batch in (1, 8, 32):
            for value in (0.0, 1.0):
                with self.subTest(batch=batch, value=value):
                    features = self.encoder(torch.full((batch, 1, 40, 64), value))
                    self.assertEqual(features.shape, (batch, 128))
                    self.assertTrue(torch.isfinite(features).all())

    def test_update(self):
        devices = ["cpu"]
        if torch.cuda.is_available():
            devices.append("cuda")
        for device in devices:
            with self.subTest(device=device):
                encoder = self.encoder.to(device)
                optimizer = torch.optim.SGD(encoder.parameters(), lr=0.01)
                before = encoder.layers[0].weight.detach().clone()
                features = encoder(torch.rand(8, 1, 40, 64, device=device))
                self.assertEqual(features.device.type, device)
                features.square().mean().backward()
                for param in encoder.parameters():
                    self.assertIsNotNone(param.grad)
                    self.assertTrue(torch.isfinite(param.grad).all())
                    self.assertTrue(param.grad.ne(0).any())
                optimizer.step()
                self.assertFalse(torch.equal(before, encoder.layers[0].weight))

    @torch.no_grad()
    def test_environment(self):
        env = PathNavEnv(mode="mixed")
        self.addCleanup(env.close)
        obs, _ = env.reset(seed=42)
        next_obs, *_ = env.step([1, 0, 0])
        for frame in (obs, next_obs):
            features = self.encoder(torch.from_numpy(frame["depth"]).unsqueeze(0))
            self.assertEqual(features.shape, (1, 128))
            self.assertTrue(torch.isfinite(features).all())


if __name__ == "__main__":
    unittest.main()
