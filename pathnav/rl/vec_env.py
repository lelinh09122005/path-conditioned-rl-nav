import multiprocessing as mp

import numpy as np
import torch

from pathnav.env.pathnav_env import TrainingEnv
from pathnav.rl.rollout import evaluate_mode_seeds


def _vec_worker(conn, mode, reward_config):
    torch.set_num_threads(1)
    env = TrainingEnv(mode=mode, reward_config=reward_config)
    try:
        while True:
            cmd, arg = conn.recv()
            if cmd == "reset":
                obs, _ = env.reset(seed=arg)
                conn.send((obs, env.privileged_obs()))
            elif cmd == "step":
                obs, reward, terminated, truncated, _ = env.step(arg)
                final_obs = final_priv = None
                if truncated and not terminated:
                    final_obs = obs
                    final_priv = env.privileged_obs()
                if terminated or truncated:
                    obs, _ = env.reset()
                conn.send((obs, env.privileged_obs(), float(reward),
                           bool(terminated), bool(truncated), final_obs, final_priv))
            elif cmd == "eval":
                model_state, privileged_dim, eval_mode, seeds = arg
                conn.send(evaluate_mode_seeds(
                    model_state, privileged_dim, reward_config, eval_mode, seeds
                ))
            elif cmd == "close":
                conn.close()
                break
    finally:
        env.close()


class SubprocVecEnv:
    """Parallel TrainingEnv pool supporting batched rollout stepping and parallel eval."""

    def __init__(self, modes, reward_config):
        ctx = mp.get_context("spawn")
        self.num_envs = len(modes)
        self._conns = []
        self._procs = []
        for mode in modes:
            parent_conn, child_conn = ctx.Pipe()
            proc = ctx.Process(target=_vec_worker, args=(child_conn, mode, reward_config), daemon=True)
            proc.start()
            child_conn.close()
            self._conns.append(parent_conn)
            self._procs.append(proc)

    def reset_vec(self, seed=42):
        for i, conn in enumerate(self._conns):
            conn.send(("reset", seed + i))
        results = [conn.recv() for conn in self._conns]
        obs_list, priv_list = zip(*results)
        obs = {k: np.stack([o[k] for o in obs_list]) for k in obs_list[0]}
        priv = np.stack(priv_list)
        return obs, priv

    def step_vec(self, actions):
        for conn, action in zip(self._conns, actions):
            conn.send(("step", action))
        results = [conn.recv() for conn in self._conns]
        obs_list, priv_list, rewards, terms, truncs, final_obs, final_priv = zip(*results)
        obs = {k: np.stack([o[k] for o in obs_list]) for k in obs_list[0]}
        priv = np.stack(priv_list)
        return (
            obs,
            priv,
            np.asarray(rewards, dtype=np.float32),
            np.asarray(terms, dtype=bool),
            np.asarray(truncs, dtype=bool),
            final_obs,
            final_priv,
        )

    def eval_vec(self, model_state, privileged_dim, tasks):
        all_rows = []
        for start in range(0, len(tasks), self.num_envs):
            batch = tasks[start:start + self.num_envs]
            for conn, task in zip(self._conns, batch):
                conn.send(("eval", (model_state, privileged_dim, *task)))
            for conn in self._conns[:len(batch)]:
                all_rows.extend(conn.recv())
        return all_rows

    def close(self):
        for conn in self._conns:
            try:
                conn.send(("close", None))
            except OSError:
                pass
        for proc in self._procs:
            proc.join(timeout=2)
            if proc.is_alive():
                proc.terminate()
