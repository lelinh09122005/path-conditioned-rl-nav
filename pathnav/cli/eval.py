import argparse
from contextlib import ExitStack
import csv
from pathlib import Path
import statistics

import mujoco.viewer
import numpy as np
import torch

from pathnav.env.pathnav_env import MODES, TrainingEnv
from pathnav.env.reward import RewardConfig
from pathnav.models.actor_critic import ActorCritic
from pathnav.rl.rollout import configure_camera, evaluate_episode, render_overlay


DEFAULT_CHECKPOINT = Path("runs/ppo_v2/ppo_best.pt")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Đánh giá và quan sát policy Recurrent PPO trong MuJoCo.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=["astar"])
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--seed-range", nargs=2, type=int, metavar=("START", "END"),
                        help="Khoảng seed đóng [START, END], vd: --seed-range 20001 20025")
    parser.add_argument("--camera", choices=("overhead", "overview", "free"), default="overhead")
    parser.add_argument("--speed", type=float, default=1.0, help="Hệ số tốc độ phát")
    parser.add_argument("--depth", action="store_true", help="Mở thêm cửa sổ ảnh độ sâu 64x40")
    parser.add_argument("--stochastic", action="store_true", help="Lấy mẫu ngẫu nhiên thay vì deterministic")
    parser.add_argument("--headless", action="store_true", help="Chạy không mở cửa sổ MuJoCo")
    parser.add_argument("--zero-path", action="store_true", help="Xóa đầu vào path (kiểm tra ablation)")
    parser.add_argument("--zero-depth", action="store_true", help="Xóa đầu vào depth (kiểm tra ablation)")
    parser.add_argument("--log-every", type=int, default=20, help="In log sau mỗi N bước (0 để tắt)")
    parser.add_argument("--csv-out", type=Path, help="Xuất kết quả chi tiết từng lượt ra tệp CSV")
    args = parser.parse_args(argv)

    if not args.checkpoint.is_file():
        parser.error(f"Không tìm thấy checkpoint: {args.checkpoint}")
    if args.seeds is not None and args.seed_range is not None:
        parser.error("Chỉ dùng --seeds hoặc --seed-range, không dùng cả hai.")
    if args.seed_range is not None:
        start, end = args.seed_range
        if end < start:
            parser.error("Cần END >= START cho --seed-range")
        seeds = list(range(start, end + 1))
    else:
        seeds = args.seeds if args.seeds is not None else [20001]

    if any(s < 0 for s in seeds) or not np.isfinite(args.speed) or args.speed <= 0:
        parser.error("Cần seed >= 0 và speed > 0")

    zero_keys = tuple(k for k, on in (("path", args.zero_path), ("depth", args.zero_depth)) if on)

    torch.set_num_threads(1)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = ActorCritic.from_checkpoint(state)
    model.eval()
    config = RewardConfig.from_checkpoint(state)
    print(f"Checkpoint: {args.checkpoint} (iter={state['updates']}) | deterministic={not args.stochastic} | zero={zero_keys}")

    results = []
    for mode in args.modes:
        for seed in seeds:
            print(f"\n=== Test mode={mode} seed={seed} ===", flush=True)
            with ExitStack() as stack:
                env = stack.enter_context(TrainingEnv(mode=mode, reward_config=config))
                obs, _ = env.reset(seed=seed)
                viewer = None
                if not args.headless:
                    viewer = stack.enter_context(mujoco.viewer.launch_passive(env.model, env.data))
                    with viewer.lock():
                        configure_camera(viewer, env.model, args.camera)
                        render_overlay(viewer, env, [env.data.body("robot").xpos[:2].copy()],
                                       env.reward_fn.waypoint)
                    viewer.sync()
                res = evaluate_episode(
                    model, env, obs,
                    deterministic=not args.stochastic,
                    viewer=viewer,
                    speed=args.speed,
                    show_depth=args.depth,
                    log_every=args.log_every,
                    zero_keys=zero_keys,
                )
                res.update(mode=mode, seed=seed)
                results.append(res)
                comp_str = ", ".join(f"{k}={v:+.2f}" for k, v in res["components"].items())
                print(
                    f"Kết quả: end={res['reason']} steps={res['steps']} dist={res['distance']:.2f}m "
                    f"SPL={res['spl']:.3f} travel={res['travel']:.2f}m ref={res['ref_len']:.2f}m "
                    f"A*={res['opt_len']:.2f}m dev_ref={res['mean_dev_ref']:.2f}m "
                    f"dev_A*={res['mean_dev_opt']:.2f}m col={res['collisions']} "
                    f"turns={res['turns']:.2f} return={res['return']:+.2f}\n  Chi tiết reward: {comp_str}"
                )
                if res["reason"] == "closed":
                    return

    if args.csv_out is not None and results:
        args.csv_out.parent.mkdir(parents=True, exist_ok=True)
        fields = [
            "mode", "seed", "success", "spl", "steps", "distance",
            "travel", "ref_len", "opt_len", "ratio_vs_ref", "ratio_vs_opt",
            "shortcut_gain", "mean_dev_ref", "max_dev_ref",
            "mean_dev_opt", "max_dev_opt", "collisions", "turns", "yaw_sat", "return",
        ]
        with args.csv_out.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(results)

    if len(results) > 1:
        n = len(results)
        sr = sum(r["success"] for r in results) / n
        spl = sum(r["spl"] for r in results) / n
        won = [r for r in results if r["success"]]
        print(
            f"\n=== Tổng hợp {n} lượt: SR={sr:.1%} | SPL={spl:.3f} | "
            f"dist={statistics.mean(r['distance'] for r in results):.2f}m | "
            f"travel={statistics.mean(r['travel'] for r in results):.2f}m | "
            f"ref={statistics.mean(r['ref_len'] for r in results):.2f}m | "
            f"A*={statistics.mean(r['opt_len'] for r in results):.2f}m | "
            f"col={statistics.mean(r['collisions'] for r in results):.2f} | "
            f"turns={statistics.mean(r['turns'] for r in results):.2f} | "
            f"return={statistics.mean(r['return'] for r in results):+.2f} ==="
        )
        if won:
            print(
                f"  Lượt về đích ({len(won)}/{n}): "
                f"travel/ref={statistics.mean(r['ratio_vs_ref'] for r in won):.3f} | "
                f"travel/A*={statistics.mean(r['ratio_vs_opt'] for r in won):.3f} | "
                f"shortcut_gain={statistics.mean(r['shortcut_gain'] for r in won):+.1%} | "
                f"dev_ref={statistics.mean(r['mean_dev_ref'] for r in won):.2f}m | "
                f"dev_A*={statistics.mean(r['mean_dev_opt'] for r in won):.2f}m"
            )
        for mode in args.modes:
            sub = [r for r in results if r["mode"] == mode]
            sub_won = [r for r in sub if r["success"]]
            ratio_ref = statistics.mean(r["ratio_vs_ref"] for r in sub_won) if sub_won else float("nan")
            ratio_opt = statistics.mean(r["ratio_vs_opt"] for r in sub_won) if sub_won else float("nan")
            dev_ref = statistics.mean(r["mean_dev_ref"] for r in sub_won) if sub_won else float("nan")
            dev_opt = statistics.mean(r["mean_dev_opt"] for r in sub_won) if sub_won else float("nan")
            print(
                f"  {mode:6s} ({len(sub):2d}): SR={sum(r['success'] for r in sub)/len(sub):5.1%} "
                f"SPL={sum(r['spl'] for r in sub)/len(sub):.3f} "
                f"travel/ref={ratio_ref:.3f} travel/A*={ratio_opt:.3f} "
                f"dev_ref={dev_ref:.2f}m dev_A*={dev_opt:.2f}m "
                f"col={statistics.mean(r['collisions'] for r in sub):4.2f}"
            )


if __name__ == "__main__":
    main()
