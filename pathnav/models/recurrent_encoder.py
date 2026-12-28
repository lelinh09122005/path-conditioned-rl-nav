import torch
from torch import nn

from pathnav.models.depth_encoder import DepthEncoder
from pathnav.models.path_encoder import PathEncoder


class RecurrentEncoder(nn.Module):
    """Fuse one batched observation with the previous GRU state."""

    def __init__(self):
        super().__init__()
        self.depth_encoder = DepthEncoder()
        self.path_encoder = PathEncoder()
        self.gru = nn.GRUCell(128 + 3 + 12, 256)

    def forward(self, obs, hidden=None, episode_start=None, padding_mask=None):
        """Reset rows marked True in episode_start before processing this step."""
        batch = obs["depth"].size(0)
        if obs["goal"].shape != (batch, 3) or obs["proprio"].shape != (batch, 12):
            raise ValueError("Expected goal (B, 3) and proprio (B, 12)")
        if obs["path"].size(0) != batch:
            raise ValueError("Expected matching depth and path batch sizes")
        if hidden is not None and hidden.shape != (batch, self.gru.hidden_size):
            raise ValueError("Expected hidden (B, 256)")
        if episode_start is not None:
            if episode_start.shape != (batch,) or episode_start.dtype != torch.bool:
                raise ValueError("Expected boolean episode_start (B,)")
            if hidden is not None:
                hidden = hidden.masked_fill(episode_start[:, None], 0)

        depth = self.depth_encoder(obs["depth"])
        inputs = torch.cat((depth, obs["goal"], obs["proprio"]), dim=1)
        hidden = self.gru(inputs, hidden)
        path = self.path_encoder(obs["path"], padding_mask)
        return torch.cat((hidden, path), dim=1), hidden

    def forward_sequence(self, obs_seq, hidden=None, episode_start=None, padding_mask=None):
        """Process time-major (T, B, ...) observations with batched CNN and path encoders."""
        steps, batch = obs_seq["depth"].shape[:2]
        flat_obs = {k: v.reshape(steps * batch, *v.shape[2:]) for k, v in obs_seq.items()}
        flat_mask = None if padding_mask is None else padding_mask.reshape(steps * batch, -1)

        depth = self.depth_encoder(flat_obs["depth"]).reshape(steps, batch, -1)
        path = self.path_encoder(flat_obs["path"], flat_mask).reshape(steps, batch, -1)
        inputs = torch.cat((depth, obs_seq["goal"], obs_seq["proprio"]), dim=2)

        hiddens = []
        h = hidden
        for t in range(steps):
            if episode_start is not None and h is not None:
                h = h.masked_fill(episode_start[t, :, None], 0)
            h = self.gru(inputs[t], h)
            hiddens.append(h)
        stacked_hidden = torch.stack(hiddens, dim=0)
        return torch.cat((stacked_hidden, path), dim=2), h
