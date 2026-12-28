import torch
from torch import nn


class PathEncoder(nn.Module):
    """Encode ordered (B, 15, 4) waypoints into (B, 32) features."""

    def __init__(self):
        super().__init__()
        self.embedding = nn.Linear(4, 32)
        self.position = nn.Parameter(torch.randn(1, 15, 32) * 0.02)
        self.self_attention = nn.MultiheadAttention(32, 4, batch_first=True)
        self.self_norm = nn.LayerNorm(32)
        self.feed_forward = nn.Sequential(nn.Linear(32, 64), nn.ELU(), nn.Linear(64, 32))
        self.ff_norm = nn.LayerNorm(32)
        self.query = nn.Parameter(torch.randn(1, 1, 32))
        self.cross_attention = nn.MultiheadAttention(32, 4, batch_first=True)
        self.output_norm = nn.LayerNorm(32)

    def forward(self, path, padding_mask=None, return_attention=False):
        """True in the boolean (B, 15) padding_mask marks a missing waypoint."""
        if path.ndim != 3 or path.shape[1:] != (15, 4):
            raise ValueError(f"Expected (B, 15, 4), got {tuple(path.shape)}")
        key_mask = padding_mask
        if padding_mask is not None:
            if padding_mask.shape != path.shape[:2] or padding_mask.dtype != torch.bool:
                raise ValueError("Expected a boolean padding_mask of shape (B, 15)")
            path = path.masked_fill(padding_mask.unsqueeze(-1), 0)
            missing = padding_mask.all(dim=1, keepdim=True)
            # Keep one key for empty paths to avoid softmax over all -inf.
            key_mask = padding_mask.clone()
            key_mask[:, :1] &= ~missing

        options = dict(key_padding_mask=key_mask, need_weights=return_attention,
                       average_attn_weights=False)
        x = self.embedding(path) + self.position
        attended, self_weights = self.self_attention(x, x, x, **options)
        x = self.self_norm(x + attended)
        x = self.ff_norm(x + self.feed_forward(x))
        query = self.query.expand(path.size(0), -1, -1)
        pooled, cross_weights = self.cross_attention(query, x, x, **options)
        features = self.output_norm(pooled.squeeze(1))

        if padding_mask is not None:
            features = features.masked_fill(missing, 0)
            if return_attention:
                self_weights = self_weights.masked_fill(padding_mask[:, None, :, None], 0)
                cross_weights = cross_weights.masked_fill(missing[:, None, :, None], 0)
        if return_attention:
            return features, self_weights, cross_weights
        return features
