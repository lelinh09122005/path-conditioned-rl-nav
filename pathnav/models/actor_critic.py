from typing import NamedTuple, Optional

import torch
from torch import nn
from torch.distributions import Normal, TanhTransform

from pathnav.env.pathnav_env import LIMITS, PRIVILEGED_DIM
from pathnav.models.recurrent_encoder import RecurrentEncoder


class PolicyOutput(NamedTuple):
    action: torch.Tensor
    raw_action: torch.Tensor
    log_prob: torch.Tensor
    value: Optional[torch.Tensor]
    hidden: torch.Tensor


class ActorCritic(nn.Module):
    def __init__(self, privileged_dim=PRIVILEGED_DIM):
        super().__init__()
        self.privileged_dim = privileged_dim
        self.encoder = RecurrentEncoder()
        self.actor = nn.Sequential(nn.Linear(288, 128), nn.ELU(), nn.Linear(128, 3))
        self.log_std = nn.Parameter(torch.zeros(3))
        self.register_buffer("limits", torch.tensor(LIMITS))
        self.critic = nn.Sequential(nn.Linear(288 + privileged_dim, 128), nn.ELU(), nn.Linear(128, 1))

    @classmethod
    def from_checkpoint(cls, state):
        priv_dim = state["model"]["critic.0.weight"].shape[1] - 288
        model = cls(privileged_dim=priv_dim)
        model.load_state_dict(state["model"])
        return model

    def _distribution(self, features):
        mean = self.actor(features)
        return Normal(mean, self.log_std.clamp(-5, 2).exp())

    def forward(self, obs, hidden=None, episode_start=None, padding_mask=None, *,
                privileged=None, deterministic=False, raw_action=None):
        """Replay a stored pre-tanh sample or draw a new action for this step."""
        features, hidden = self.encoder(obs, hidden, episode_start, padding_mask)
        dist = self._distribution(features)
        if raw_action is None:
            raw_action = dist.mean if deterministic else dist.sample()
        elif deterministic or raw_action.shape != dist.mean.shape:
            raise ValueError("Replay requires raw_action (B, 3) and deterministic=False")

        transform = TanhTransform()
        squashed = transform(raw_action)
        action = squashed * self.limits
        log_det = transform.log_abs_det_jacobian(raw_action, squashed) + self.limits.log()
        log_prob = (dist.log_prob(raw_action) - log_det).sum(dim=-1)

        value = None
        if privileged is not None:
            if privileged.shape != (features.size(0), self.privileged_dim):
                raise ValueError(f"Expected privileged (B, {self.privileged_dim})")
            value = self.critic(torch.cat((features, privileged), dim=1)).squeeze(-1)
        return PolicyOutput(action, raw_action, log_prob, value, hidden)

    def forward_sequence(self, obs_seq, hidden=None, episode_start=None, padding_mask=None, *,
                         privileged=None, raw_action=None):
        """Batched time-major sequence replay for PPO training."""
        features, hidden = self.encoder.forward_sequence(obs_seq, hidden, episode_start, padding_mask)
        steps, batch = features.shape[:2]
        flat_features = features.reshape(steps * batch, -1)
        dist = self._distribution(flat_features)
        if raw_action is None:
            raw = dist.sample()
        else:
            raw = raw_action.reshape(steps * batch, 3)
            if raw.shape != dist.mean.shape:
                raise ValueError("Replay requires raw_action (T, B, 3)")

        transform = TanhTransform()
        squashed = transform(raw)
        log_det = transform.log_abs_det_jacobian(raw, squashed) + self.limits.log()
        log_prob = (dist.log_prob(raw) - log_det).sum(dim=-1).reshape(steps, batch)
        entropy = dist.entropy().sum(dim=-1).reshape(steps, batch)

        value = None
        if privileged is not None:
            flat_priv = privileged.reshape(steps * batch, self.privileged_dim)
            value = self.critic(torch.cat((flat_features, flat_priv), dim=1)).squeeze(-1).reshape(steps, batch)
        return log_prob, value, entropy, hidden
