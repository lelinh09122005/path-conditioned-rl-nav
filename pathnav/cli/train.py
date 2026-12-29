import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch

from pathnav.env.pathnav_env import MODES
from pathnav.env.reward import RewardConfig
from pathnav.models.actor_critic import ActorCritic
from pathnav.rl.ppo import PPOConfig, RecurrentPPO, RolloutCollector
from pathnav.rl.rollout import evaluate_mode_seeds
from pathnav.rl.vec_env import SubprocVecEnv


DEFAULT_EVAL_SEEDS = tuple(range(10001, 10021))


@torch.no_grad()
def evaluate(model, iteration, writer, reward_config=RewardConfig(),
             seeds=DEFAULT_EVAL_SEEDS, vec_env=None):
    model.eval()
    state_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    if vec_env is not None:
        n_per_mode = max(1, vec_env.num_envs // len(MODES))
        seed_lists = [tuple(int(x) for x in s) for s in np.array_split(seeds, n_per_mode) if len(s)]
        tasks = [(mode, chunk) for mode in MODES for chunk in seed_lists]
        all_rows = vec_env.eval_vec(state_cpu, model.privileged_dim, tasks)
    else:
        all_rows = [
            row
            for mode in MODES
            for row in evaluate_mode_seeds(state_cpu, model.privileged_dim, reward_config, mode, seeds)
        ]

    for row in all_rows:
        writer.writerow([iteration, *row])

    n = len(all_rows)
    sr = sum(r[2] for r in all_rows) / n
    spl = sum(r[3] for r in all_rows) / n
    steps = sum(r[4] for r in all_rows) / n
    ret = sum(r[5] for r in all_rows) / n
    col = sum(r[6] for r in all_rows) / n
    dist = sum(r[7] for r in all_rows) / n
    turns = sum(r[10] for r in all_rows) / n
    sat = sum(r[12] for r in all_rows) / n
    print(
        f"[eval {iteration}] n={n} SR={sr:.1%} SPL={spl:.3f} dist={dist:.2f}m "
        f"steps={steps:.1f} col={col:.1f} turns={turns:.2f} sat={sat:.1%} ret={ret:+.2f}",
        flush=True,
    )
    model.train()
    return sr, spl, dist


def train(folder, iterations, resume=None, reward_config=RewardConfig(), ppo_config=PPOConfig(),
          num_envs=8, eval_interval=250, eval_seeds=DEFAULT_EVAL_SEEDS):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    if num_envs % len(MODES) != 0:
        raise ValueError(f"num_envs ({num_envs}) must be a multiple of {len(MODES)}")
    if resume:
        trainer = RecurrentPPO.load(resume)
        ppo_config = trainer.config
    else:
        trainer = RecurrentPPO(ActorCritic(), config=ppo_config, reward_config=reward_config)
    if iterations <= trainer.updates:
        raise ValueError("Target must exceed completed iterations")

    folder.mkdir(parents=True, exist_ok=False)
    print(f"PPO: {trainer.config}", flush=True)
    print(f"Reward: {trainer.reward_config}", flush=True)
    env_modes = [MODES[i % len(MODES)] for i in range(num_envs)]
    envs = SubprocVecEnv(env_modes, trainer.reward_config)
    start = time.monotonic()
    best_score = (-1.0, -1.0, -1e9)
    try:
        normalizer = trainer.ensure_normalizer(num_envs)
        collector = RolloutCollector(envs, seed=42 + trainer.updates * num_envs,
                                     return_normalizer=normalizer)
        with (folder / "train.csv").open("x", newline="") as log, (
            folder / "eval.csv"
        ).open("x", newline="") as evaluation:
            writer = csv.writer(log)
            writer.writerow([
                "iteration", "steps", "loss", "policy_loss", "value_loss", "entropy",
                "approx_kl", "clip_frac", "explained_variance", "grad_norm", "lr",
                "mean_step_reward", "episodes", "elapsed_seconds",
            ])
            metrics = csv.writer(evaluation)
            metrics.writerow([
                "iteration", "mode", "seed", "success", "spl", "steps", "return",
                "collision_steps", "distance", "path_progress", "arc_fraction",
                "abs_turns", "intermediate_waypoints", "yaw_saturation",
                "travel", "ref_len", "opt_len", "mean_dev_ref", "mean_dev_opt",
            ])
            first = trainer.updates + 1
            while trainer.updates < iterations:
                frac = max(0.0, 1.0 - trainer.updates / iterations)
                lr = (trainer.config.min_learning_rate
                      + frac * (trainer.config.learning_rate - trainer.config.min_learning_rate))
                data, hidden = collector.collect(trainer.model, trainer.config)
                if trainer.updates + 1 == first:
                    before = trainer.model.actor[-1].weight.detach().clone()
                loss = trainer.update(data, hidden, lr=lr)
                i = trainer.updates
                if not all(torch.isfinite(p).all() for p in trainer.model.parameters()):
                    raise FloatingPointError(f"Invalid weights at iteration {i}")
                stop = (folder / "STOP").exists()
                if i in (first, iterations) or i % 100 == 0 or stop:
                    path = folder / f"ppo_{i:05d}.pt"
                    trainer.save(path)
                    if i == first:
                        if torch.equal(before, trainer.model.actor[-1].weight):
                            raise RuntimeError("Actor weights did not change")
                        restored = RecurrentPPO.load(path)
                        torch.testing.assert_close(restored.model.state_dict(), trainer.model.state_dict())
                        torch.testing.assert_close(restored.optimizer.state_dict(), trainer.optimizer.state_dict())
                        del restored
                        print("Actor updated, model and Adam checkpoint verified", flush=True)
                reward = data["raw_reward"].mean().item()
                s = trainer.last_stats
                writer.writerow([
                    i, i * data["raw_reward"].numel(), round(loss, 6),
                    round(s["policy_loss"], 6), round(s["value_loss"], 6),
                    round(s["entropy"], 5), round(s["approx_kl"], 6),
                    round(s["clip_frac"], 5), round(s["explained_variance"], 5),
                    round(s["grad_norm"], 5), round(s["lr"], 7),
                    round(reward, 6), data["done"].sum().item(),
                    round(time.monotonic() - start, 2),
                ])
                log.flush()
                if i == first or i % 25 == 0:
                    std = [round(float(x), 3) for x in trainer.model.log_std.clamp(-5, 2).exp().tolist()]
                    print(
                        f"{i}/{iterations} loss={loss:.4f} p={s['policy_loss']:+.4f} "
                        f"v={s['value_loss']:.4f} ev={s['explained_variance']:+.2f} "
                        f"kl={s['approx_kl']:.4f} ent={s['entropy']:.2f} "
                        f"rew={reward:+.4f} std={std}",
                        flush=True,
                    )
                if i % eval_interval == 0 or i == iterations or stop:
                    sr, spl, dist = evaluate(
                        trainer.model, i, metrics, trainer.reward_config,
                        seeds=eval_seeds, vec_env=envs,
                    )
                    evaluation.flush()
                    score = (sr, spl, -dist)
                    if score > best_score:
                        best_score = score
                        best_path = folder / "ppo_best.pt"
                        if best_path.exists():
                            best_path.unlink()
                        trainer.save(best_path)
                        print(f"  -> New best saved: SR={sr:.1%} SPL={spl:.3f} dist={dist:.2f}m", flush=True)
                if stop:
                    break
            print(f"Stopped at {trainer.updates}", flush=True)
    finally:
        envs.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Huấn luyện Recurrent PPO cho PathNav.")
    parser.add_argument("folder", type=Path, help="Thư mục lưu checkpoint và log (vd: runs/ppo_v3)")
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--rollout-steps", type=int, default=64)
    parser.add_argument("--seq-batch", type=int, default=4)
    parser.add_argument("--eval-interval", type=int, default=250)
    parser.add_argument("--eval-seeds", type=int, default=20)
    args = parser.parse_args(argv)
    ppo_cfg = PPOConfig(
        rollout_steps=args.rollout_steps,
        sequences_per_batch=args.seq_batch,
    )
    seeds = tuple(range(10001, 10001 + args.eval_seeds))
    train(
        args.folder, args.iterations, args.resume,
        ppo_config=ppo_cfg, num_envs=args.num_envs,
        eval_interval=args.eval_interval, eval_seeds=seeds,
    )


if __name__ == "__main__":
    main()
