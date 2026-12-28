from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn

from pathnav.env.reward import RewardConfig
from pathnav.models.actor_critic import ActorCritic


@dataclass(frozen=True)
class PPOConfig:
    rollout_steps: int = 64
    sequences_per_batch: int = 4
    epochs: int = 4
    learning_rate: float = 3e-4
    min_learning_rate: float = 3e-5
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    value_clip: float = 0.2
    value_coef: float = 0.25
    entropy_coef: float = 0.002
    max_grad_norm: float = 0.5
    normalize_returns: bool = True

    @classmethod
    def from_checkpoint(cls, raw):
        defaults = {
            "min_learning_rate": raw.get("learning_rate", 3e-4),
            "value_clip": 0.0,
            "entropy_coef": 0.0,
            "normalize_returns": False,
        }
        return cls(**{**defaults, **raw})


class RunningReturnNormalizer:
    """Scale step rewards by running std of discounted returns without shifting zero."""

    def __init__(self, num_envs, gamma=0.99, clip=10.0, epsilon=1e-4):
        self.gamma = gamma
        self.clip = clip
        self.epsilon = epsilon
        self.returns = np.zeros(num_envs, dtype=np.float64)
        self.mean = 0.0
        self.var = 1.0
        self.count = epsilon

    def _update_moments(self, batch):
        batch_mean = float(np.mean(batch))
        batch_var = float(np.var(batch))
        batch_count = len(batch)
        delta = batch_mean - self.mean
        total = self.count + batch_count
        self.mean = self.mean + delta * batch_count / total
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + (delta ** 2) * self.count * batch_count / total
        self.var = m2 / total
        self.count = total

    def normalize(self, rewards, dones):
        """rewards: (T, B) numpy array, dones: (T, B) bool numpy array."""
        scaled = np.empty_like(rewards, dtype=np.float32)
        for t in range(len(rewards)):
            self.returns = self.returns * self.gamma + rewards[t]
            self._update_moments(self.returns)
            std = max(1.0, float(np.sqrt(self.var + self.epsilon)))
            scaled[t] = np.clip(rewards[t] / std, -self.clip, self.clip)
            self.returns[dones[t]] = 0.0
        return scaled

    def state_dict(self):
        return {
            "gamma": self.gamma,
            "clip": self.clip,
            "epsilon": self.epsilon,
            "mean": self.mean,
            "var": self.var,
            "count": self.count,
        }

    def load_state_dict(self, state):
        self.gamma = state["gamma"]
        self.clip = state["clip"]
        self.epsilon = state["epsilon"]
        self.mean = state["mean"]
        self.var = state["var"]
        self.count = state["count"]


def compute_gae(rewards, values, last_value, done, timeout_values, gamma, gae_lambda):
    """Time-major tensors. Bootstrap timeouts without carrying GAE across resets."""
    advantages = torch.empty_like(rewards)
    carry = torch.zeros_like(last_value)
    next_value = last_value
    for t in reversed(range(len(rewards))):
        bootstrap = torch.where(done[t], timeout_values[t], next_value)
        delta = rewards[t] + gamma * bootstrap - values[t]
        carry = delta + gamma * gae_lambda * (~done[t]) * carry
        advantages[t] = carry
        next_value = values[t]
    return advantages, advantages + values


class RolloutCollector:
    def __init__(self, envs, seed=42, return_normalizer=None):
        self.envs = envs
        self.is_vec = hasattr(envs, "step_vec")
        if self.is_vec:
            self.obs, self.priv = envs.reset_vec(seed=seed)
            n = envs.num_envs
        else:
            self.obs = [env.reset(seed=seed + i)[0] for i, env in enumerate(envs)]
            self.priv = None
            n = len(envs)
        self.start = [True] * n
        self.hidden = None
        self.return_normalizer = return_normalizer

    @torch.no_grad()
    def collect(self, model, config):
        device = model.limits.device

        def to_tensors(observations, priv_array):
            if self.is_vec:
                obs = {k: torch.as_tensor(v, device=device) for k, v in observations.items()}
                priv = torch.as_tensor(priv_array, device=device)
            else:
                obs = {k: torch.as_tensor(np.stack([o[k] for o in observations]), device=device)
                       for k in observations[0]}
                priv = torch.as_tensor(np.stack([env.privileged_obs() for env in self.envs]), device=device)
            return obs, priv

        rows = []
        initial_hidden = self.hidden
        for _ in range(config.rollout_steps):
            obs, privileged = to_tensors(self.obs, self.priv)
            start = torch.tensor(self.start, device=device)
            out = model(obs, self.hidden, start, privileged=privileged)
            self.hidden = out.hidden
            actions_np = out.action.cpu().numpy()
            timeout_values = torch.zeros_like(out.value)

            if self.is_vec:
                next_obs, next_priv, rewards_np, terms, truncs, final_obs, final_priv = self.envs.step_vec(actions_np)
                dones = terms | truncs
                for i in np.flatnonzero(truncs & ~terms):
                    f_obs = {k: torch.as_tensor(v[None], device=device) for k, v in final_obs[i].items()}
                    f_priv = torch.as_tensor(final_priv[i][None], device=device)
                    timeout_values[i] = model(f_obs, self.hidden[i:i+1],
                                              privileged=f_priv, deterministic=True).value[0]
                self.start = dones.tolist()
                self.obs = next_obs
                self.priv = next_priv
                rewards_t = torch.as_tensor(rewards_np, device=device, dtype=out.value.dtype)
                done_t = torch.as_tensor(dones, device=device)
            else:
                rewards = []
                for i, (env, action) in enumerate(zip(self.envs, actions_np)):
                    observation, reward, terminated, truncated, _ = env.step(action)
                    rewards.append(reward)
                    self.start[i] = terminated or truncated
                    if truncated and not terminated:
                        f_obs = {k: torch.as_tensor(v[None], device=device) for k, v in observation.items()}
                        f_priv = torch.as_tensor(env.privileged_obs()[None], device=device)
                        timeout_values[i] = model(f_obs, self.hidden[i:i+1],
                                                  privileged=f_priv, deterministic=True).value[0]
                    if self.start[i]:
                        observation, _ = env.reset()
                    self.obs[i] = observation
                rewards_t = torch.tensor(rewards, device=device, dtype=out.value.dtype)
                done_t = torch.tensor(self.start, device=device)

            rows.append(dict(**obs, privileged=privileged, start=start, raw_action=out.raw_action,
                             log_prob=out.log_prob, value=out.value, timeout=timeout_values,
                             reward=rewards_t, done=done_t))

        data = {k: torch.stack([row[k] for row in rows]) for k in rows[0]}
        data["raw_reward"] = data["reward"]
        if self.return_normalizer is not None:
            scaled = self.return_normalizer.normalize(
                data["raw_reward"].cpu().numpy(), data["done"].cpu().numpy()
            )
            data["reward"] = torch.as_tensor(scaled, device=device, dtype=data["value"].dtype)

        obs, privileged = to_tensors(self.obs, self.priv)
        last = model(obs, self.hidden, data["done"][-1], privileged=privileged, deterministic=True)
        advantages, data["returns"] = compute_gae(
            data["reward"], data["value"], last.value, data["done"], data["timeout"],
            config.gamma, config.gae_lambda)
        data["advantage"] = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
        return data, initial_hidden


class RecurrentPPO:
    def __init__(self, model, config=PPOConfig(), reward_config=RewardConfig()):
        if min(config.rollout_steps, config.sequences_per_batch, config.epochs) < 1:
            raise ValueError("Rollout length, batch size and epochs must be positive")
        self.model = model
        self.config = config
        self.reward_config = reward_config
        self.optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
        self.updates = 0
        self.return_normalizer = None
        self.last_stats = {}
        self._batch_metrics = None

    def ensure_normalizer(self, num_envs):
        if not self.config.normalize_returns:
            return None
        if self.return_normalizer is None:
            self.return_normalizer = RunningReturnNormalizer(num_envs, gamma=self.config.gamma)
        elif len(self.return_normalizer.returns) != num_envs:
            self.return_normalizer.returns = np.zeros(num_envs, dtype=np.float64)
        return self.return_normalizer

    def set_learning_rate(self, lr):
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def loss(self, data, initial_hidden, indices):
        hidden = None if initial_hidden is None else initial_hidden[indices]
        obs_seq = {k: data[k][:, indices] for k in ("depth", "goal", "proprio", "path")}
        log_probs, values, entropy, _ = self.model.forward_sequence(
            obs_seq, hidden, data["start"][:, indices],
            privileged=data["privileged"][:, indices],
            raw_action=data["raw_action"][:, indices],
        )
        log_ratio = log_probs - data["log_prob"][:, indices]
        ratio = log_ratio.exp()
        advantage = data["advantage"][:, indices]
        clipped = ratio.clamp(1 - self.config.clip, 1 + self.config.clip)
        policy_loss = -torch.minimum(ratio * advantage, clipped * advantage).mean()

        returns = data["returns"][:, indices]
        if self.config.value_clip > 0:
            v_old = data["value"][:, indices]
            v_clipped = v_old + (values - v_old).clamp(-self.config.value_clip, self.config.value_clip)
            value_loss = torch.maximum((values - returns).square(), (v_clipped - returns).square()).mean()
        else:
            value_loss = (values - returns).square().mean()

        entropy_mean = entropy.mean()
        total = (policy_loss
                 + self.config.value_coef * value_loss
                 - self.config.entropy_coef * entropy_mean)
        with torch.no_grad():
            approx_kl = ((ratio - 1) - log_ratio).mean()
            clip_frac = ((ratio - 1).abs() > self.config.clip).float().mean()
        self._batch_metrics = (
            policy_loss.detach(), value_loss.detach(), entropy_mean.detach(),
            approx_kl, clip_frac,
        )
        return total, ratio.detach()

    def update(self, data, initial_hidden, lr=None):
        if lr is not None:
            self.set_learning_rate(lr)
        count = data["start"].size(1)
        losses, metrics, grad_norms = [], [], []
        with torch.no_grad():
            v_old = data["value"]
            ret = data["returns"]
            ev = 1.0 - (ret - v_old).var() / (ret.var() + 1e-8)

        for _ in range(self.config.epochs):
            order = torch.randperm(count, device=data["start"].device)
            for indices in order.split(self.config.sequences_per_batch):
                self.optimizer.zero_grad(set_to_none=True)
                loss, _ = self.loss(data, initial_hidden, indices)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite PPO loss")
                loss.backward()
                grad_norm = nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.config.max_grad_norm, error_if_nonfinite=True
                )
                self.optimizer.step()
                losses.append(loss.detach())
                metrics.append(self._batch_metrics)
                grad_norms.append(grad_norm.detach())

        self.updates += 1
        mean_loss = torch.stack(losses).mean().item()
        p_loss, v_loss, ent, kl, cf = [torch.stack(col).mean().item() for col in zip(*metrics)]
        self.last_stats = {
            "policy_loss": p_loss,
            "value_loss": v_loss,
            "entropy": ent,
            "approx_kl": kl,
            "clip_frac": cf,
            "explained_variance": float(ev.item()),
            "grad_norm": torch.stack(grad_norms).mean().item(),
            "lr": self.optimizer.param_groups[0]["lr"],
        }
        return mean_loss

    def save(self, path):
        payload = dict(
            config=asdict(self.config),
            reward_config=asdict(self.reward_config),
            model=self.model.state_dict(),
            optimizer=self.optimizer.state_dict(),
            updates=self.updates,
        )
        if self.return_normalizer is not None:
            payload["return_normalizer"] = self.return_normalizer.state_dict()
        with open(path, "xb") as file:
            torch.save(payload, file)

    @classmethod
    def load(cls, path, model=None):
        state = torch.load(path, map_location="cpu", weights_only=True)
        if model is None:
            model = ActorCritic.from_checkpoint(state)
        else:
            model.load_state_dict(state["model"])
        trainer = cls(model, PPOConfig.from_checkpoint(state["config"]), RewardConfig.from_checkpoint(state))
        trainer.optimizer.load_state_dict(state["optimizer"])
        trainer.updates = state["updates"]
        if "return_normalizer" in state:
            trainer.return_normalizer = RunningReturnNormalizer(1)
            trainer.return_normalizer.returns = np.zeros(0, dtype=np.float64)
            trainer.return_normalizer.load_state_dict(state["return_normalizer"])
        return trainer
