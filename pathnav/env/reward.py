from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RewardConfig:
    goal_tolerance: float = 0.4
    task_weight: float = 1.0
    task_sigma: float = 1.0
    terminal_window: float = 5.0
    check_probability: float = 0.1
    success_bonus: float = 20.0
    momentum_lambda: float = 0.8
    smooth_weight: float = -0.01
    acceleration_weight: float = -0.001
    collision_weight: float = -0.5
    shortcut_threshold: float = 0.05
    shortcut_weight: float = 2.0
    legacy: bool = False
    waypoint_tolerance: float = 0.4
    progress_mode: str = "arc_length"
    progress_weight: float = 1.0
    angular_weight: float = -0.02
    step_cost: float = 0.01
    effort_weight: float = -0.01
    proximity_weight: float = -0.1
    proximity_margin: float = 0.6

    @classmethod
    def from_checkpoint(cls, state):
        if "reward_config" not in state:
            return cls(legacy=True, collision_weight=-1.0, progress_mode="waypoint",
                       success_bonus=10.0, proximity_weight=0.0)
        # Early checkpoints did not store effort_weight, progress_mode, or proximity fields.
        return cls(**{
            "effort_weight": 0.0,
            "progress_mode": "waypoint",
            "proximity_weight": 0.0,
            "proximity_margin": 0.6,
            **state["reward_config"],
        })


def path_progress(position, path):
    """Fraction of arc length at the nearest projection in world coordinates."""
    segments = np.diff(path, axis=0)
    lengths = np.linalg.norm(segments, axis=1)
    total = lengths.sum()
    if total < 1e-8:
        return 0.0
    offsets = position - path[:-1]
    dot = np.sum(offsets * segments, axis=1)
    u = np.divide(dot, lengths ** 2, out=np.zeros_like(lengths), where=lengths > 0)
    u = np.clip(u, 0, 1)
    k = np.argmin(np.linalg.norm(offsets - u[:, None] * segments, axis=1))
    return float((lengths[:k].sum() + u[k] * lengths[k]) / total)


class RewardFunction:
    def __init__(self, config=RewardConfig()):
        if config.progress_mode not in ("arc_length", "waypoint"):
            raise ValueError(f"Unsupported progress_mode: {config.progress_mode}")
        self.config = config

    def _init_route(self, route):
        self.route = route
        self._segments = np.diff(route, axis=0)
        self._lengths = np.linalg.norm(self._segments, axis=1)
        self._cum_lengths = (
            np.concatenate(([0.0], np.cumsum(self._lengths[:-1])))
            if len(self._lengths) else np.zeros(0)
        )
        self.total_length = float(self._lengths.sum())
        self.seg_idx = 0

    @property
    def arc_fraction(self):
        if self.total_length < 1e-8:
            return 0.0
        return float(np.clip(self.arc_length / self.total_length, 0.0, 1.0))

    def _project_segment(self, position, idx):
        length = float(self._lengths[idx])
        if length < 1e-8:
            err = float(np.linalg.norm(position - self.route[idx]))
            return 0.0, float(self._cum_lengths[idx]), err
        offset = position - self.route[idx]
        u = float(np.clip(np.dot(offset, self._segments[idx]) / (length * length), 0.0, 1.0))
        proj = self.route[idx] + u * self._segments[idx]
        err = float(np.linalg.norm(position - proj))
        arc = float(self._cum_lengths[idx] + u * length)
        return u, arc, err

    def _advance_arc(self, position):
        """Project onto the active {k-1, k, k+1} segment window without jumping walls."""
        n_seg = len(self._lengths)
        if n_seg == 0:
            self.waypoint = 0
            return 0.0

        while self.seg_idx < n_seg - 1:
            u_cur, _, err_cur = self._project_segment(position, self.seg_idx)
            cur_len = float(self._lengths[self.seg_idx])
            near_end = cur_len < 1e-8 or u_cur >= 0.7 or (1.0 - u_cur) * cur_len <= 0.8
            if not near_end:
                break
            u_next, _, err_next = self._project_segment(position, self.seg_idx + 1)
            next_len = float(self._lengths[self.seg_idx + 1])
            if cur_len < 1e-8 or (err_next < err_cur - 1e-6 and (u_next > 0.0 or next_len < 1e-8)):
                self.seg_idx += 1
            else:
                break

        if self.seg_idx > 0:
            u_cur, _, err_cur = self._project_segment(position, self.seg_idx)
            cur_len = float(self._lengths[self.seg_idx])
            near_start = cur_len < 1e-8 or u_cur <= 0.3 or u_cur * cur_len <= 0.8
            if near_start:
                u_prev, _, err_prev = self._project_segment(position, self.seg_idx - 1)
                if err_prev < err_cur - 1e-6 and u_prev < 1.0:
                    self.seg_idx -= 1

        _, arc, _ = self._project_segment(position, self.seg_idx)
        self.waypoint = min(len(self.route) - 1, self.seg_idx + 1)
        return arc

    def reset(self, path, position, velocity, seed, *, base=None):
        self.path = path
        self.progress = path_progress(position, path)
        self._init_route(path if base is None else base)
        self.waypoint = 0
        if not self.config.legacy and self.config.progress_mode == "arc_length":
            self.arc_length = self._advance_arc(position)
            self.target_distance = float(np.linalg.norm(self.route[self.waypoint] - position))
        else:
            self.target_distance = self._next_distance(position)
            self.arc_length = 0.0
        self.velocity = velocity.copy()
        self.momentum = np.zeros(3)
        self.rng = np.random.default_rng([seed, 73])

    def _next_distance(self, position):
        distance = float(np.linalg.norm(self.route[self.waypoint] - position))
        while self.waypoint < len(self.route) - 1 and distance <= self.config.waypoint_tolerance:
            self.waypoint += 1
            distance = float(np.linalg.norm(self.route[self.waypoint] - position))
        return distance

    def compute(self, position, velocity, action, distance, collision, dt, remaining, min_depth=None):
        cfg = self.config
        success = distance < cfg.goal_tolerance

        self.momentum += (1 - cfg.momentum_lambda) * (action - self.momentum)
        smoothness = float(np.abs(action - self.momentum).sum())
        acceleration = float(np.abs(velocity - self.velocity).sum() / dt)
        self.velocity = velocity.copy()

        progress = path_progress(position, self.path)
        delta = progress - self.progress
        self.progress = progress
        shortcut = delta > cfg.shortcut_threshold
        parts = {
            "success": cfg.success_bonus if success else 0.0,
            "smoothness": cfg.smooth_weight * smoothness,
            "acceleration": cfg.acceleration_weight * acceleration,
            "collision": cfg.collision_weight if collision else 0.0,
        }
        if cfg.legacy:
            check = remaining < cfg.terminal_window or self.rng.random() < cfg.check_probability
            parts["task"] = cfg.task_weight / (1 + (distance / cfg.task_sigma) ** 2) if check else 0.0
            parts["shortcut"] = cfg.shortcut_weight * delta if shortcut else 0.0
            self.target_distance = self._next_distance(position)
        else:
            if cfg.progress_mode == "arc_length":
                arc = self._advance_arc(position)
                parts["progress"] = cfg.progress_weight * (arc - self.arc_length)
                self.arc_length = arc
            else:
                # Measure both ends of the step against the same feasible waypoint.
                current = float(np.linalg.norm(self.route[self.waypoint] - position))
                parts["progress"] = cfg.progress_weight * (self.target_distance - current)
                self.target_distance = self._next_distance(position)
            parts["angular"] = cfg.angular_weight * float(action[2]) ** 2
            parts["effort"] = cfg.effort_weight * float(action[:2] @ action[:2])
            parts["time"] = -cfg.step_cost
            if min_depth is not None and cfg.proximity_margin > 0.0 and cfg.proximity_weight != 0.0:
                prox = max(0.0, (cfg.proximity_margin - float(min_depth)) / cfg.proximity_margin)
                parts["proximity"] = cfg.proximity_weight * prox
            else:
                parts["proximity"] = 0.0
        parts["total"] = sum(parts.values())
        return parts["total"], {
            "distance": distance,
            "success": success,
            "collision": bool(collision),
            "reward_components": parts,
            "path_progress": progress,
            "arc_fraction": self.arc_fraction,
            "delta_progress": delta,
            "shortcut_detected": shortcut,
            "waypoint": self.waypoint,
            "intermediate_waypoints": max(0, self.waypoint - 1),
        }
