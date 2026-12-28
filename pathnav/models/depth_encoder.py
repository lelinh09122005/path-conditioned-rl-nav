from torch import nn


class DepthEncoder(nn.Module):
    """Encode normalized (B, 1, 40, 64) depth images into (B, 128) features."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(1, 16, 5, stride=2, padding=2),
            nn.ELU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.ELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ELU(),
            nn.Flatten(),
            nn.Linear(64 * 5 * 8, 128),
            nn.ELU(),
        )

    def forward(self, depth):
        if depth.ndim != 4 or depth.shape[1:] != (1, 40, 64):
            raise ValueError(f"Expected (B, 1, 40, 64), got {tuple(depth.shape)}")
        return self.layers(depth)
