import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from pathnav.env.planner import reference_path
from pathnav.env.reward import RewardConfig, RewardFunction
from pathnav.env.scene import MAX_DEPTH, build_maze, drive, maze_centers, read_depth


MODES = ("astar", "detour", "noisy", "mixed")
LIMITS = np.array([1, 1, 1.5], dtype=np.float32)
PRIVILEGED_DIM = 7


def encode_path(relative_path):
    """Encode robot-frame xyz as unit directions and relative log distances."""
    distances = np.linalg.norm(relative_path, axis=-1, keepdims=True)
    directions = relative_path / np.maximum(distances, 1e-8)
    log_distances = np.log1p(distances)
    scale = np.maximum(log_distances.max(axis=-2, keepdims=True), 1e-8)
    return np.concatenate((directions, log_distances / scale), axis=-1).astype(np.float32)


class PathNavEnv(gym.Env):
    def __init__(self, mode="astar", max_steps=300, reward_config=RewardConfig()):
        if mode not in MODES or max_steps < 1:
            raise ValueError("Invalid path mode or episode length")
        self.mode = mode
        self.max_steps = max_steps
        self.reward_fn = RewardFunction(reward_config)
        self.done = True
        self.action_space = spaces.Box(-LIMITS, LIMITS, dtype=np.float32)
        # Explicit order for gymnasium.spaces.flatten.
        self.observation_space = spaces.Dict([
            ("depth", spaces.Box(0, 1, (1, 40, 64), dtype=np.float32)),
            ("goal", spaces.Box(-np.inf, np.inf, (3,), dtype=np.float32)),
            ("proprio", spaces.Box(-np.inf, np.inf, (12,), dtype=np.float32)),
            ("path", spaces.Box(-1, 1, (15, 4), dtype=np.float32)),
        ])

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is None:
            seed = int(self.np_random.integers(2**32))
        self.done = True
        self.model = build_maze(seed)
        self.data = mujoco.MjData(self.model)
        self.substeps = round(0.2 / self.model.opt.timestep)
        self.goal = self.model.site("goal").pos[:2].copy()
        self.base, self.path, self.valid, method = reference_path(
            self.model, seed, maze_centers(), self.mode)
        self.previous = np.zeros(3, dtype=np.float32)
        self.steps = 0
        self.done = False
        mujoco.mj_forward(self.model, self.data)
        self.reward_fn.reset(self.path, self.data.body("robot").xpos[:2],
                             self.data.qvel[:2], seed, base=self.base)
        return self.observe(), {"seed": seed, "planner": method, "mode": self.mode}

    def observe(self):
        robot = self.data.body("robot")
        rotation = robot.xmat.reshape(3, 3)[:2, :2]
        position = robot.xpos[:2]
        velocity = self.data.qvel[:2] @ rotation
        path = np.zeros((15, 3), dtype=np.float32)
        path[:, :2] = (self.path - position) @ rotation
        return {
            "depth": read_depth(self.model, self.data)[None] / MAX_DEPTH,
            "goal": np.array([*((self.goal - position) @ rotation), 0], dtype=np.float32),
            "proprio": np.array([*velocity, 0, 0, 0, self.data.qvel[2],
                                 0, 0, -1, *self.previous], dtype=np.float32),
            "path": encode_path(path),
        }

    def privileged_obs(self):
        """Critic-only state at the same time as the current observation."""
        pos = self.data.body("robot").xpos[:2]
        prog = (self.reward_fn.arc_fraction
                if (not self.reward_fn.config.legacy
                    and self.reward_fn.config.progress_mode == "arc_length")
                else self.reward_fn.progress)
        goal_dist = float(np.linalg.norm(self.goal - pos) / 15.0)
        wp_dist = float(np.linalg.norm(
            self.reward_fn.route[self.reward_fn.waypoint] - pos) / 5.0)
        return np.array([prog, 1 - self.steps / self.max_steps,
                         *self.reward_fn.momentum, goal_dist, wp_dist], dtype=np.float32)

    def step(self, action):
        if self.done:
            raise RuntimeError("Call reset() before step()")
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (3,) or not np.all(np.abs(action) <= LIMITS):
            raise ValueError("Expected finite [vx, vy, wz] within +/- [1, 1, 1.5]")
        collision = False
        for _ in range(self.substeps):
            drive(self.model, self.data, *action)
            collision |= self.data.ncon > 0
        mujoco.mj_forward(self.model, self.data)
        self.previous = action.copy()
        self.steps += 1
        obs = self.observe()
        distance = float(np.linalg.norm(obs["goal"]))
        min_depth = float(obs["depth"].min() * MAX_DEPTH)
        dt = self.substeps * self.model.opt.timestep
        reward, info = self.reward_fn.compute(
            self.data.body("robot").xpos[:2], self.data.qvel[:2], action,
            distance, collision, dt, (self.max_steps - self.steps) * dt,
            min_depth=min_depth)
        terminated = info["success"]
        truncated = self.steps >= self.max_steps and not terminated
        self.done = terminated or truncated
        return obs, reward, terminated, truncated, info


class TrainingEnv(PathNavEnv):
    """PathNavEnv wrapper that retries rare unplannable maze seeds."""

    _PLANNER_ERRORS = (
        "Không có đường khả thi",
        "Cần ít nhất",
        "GBFS: no route",
        "No longer feasible path",
    )

    def reset(self, *, seed=None, options=None):
        for attempt in range(10):
            if seed is None:
                seed = int(self.np_random.integers(2**32))
            try:
                return super().reset(seed=seed, options=options)
            except ValueError as exc:
                if attempt == 9 or not str(exc).startswith(self._PLANNER_ERRORS):
                    raise
                print(f"Skipped {self.mode} seed={seed}: {exc}", flush=True)
                seed = None
