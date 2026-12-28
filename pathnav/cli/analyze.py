import argparse
import csv
from pathlib import Path
import statistics

import torch


def _opt_mean(grp, key):
    if not grp or key not in grp[0]:
        return float("nan")
    return statistics.mean(float(r[key]) for r in grp)


def summarize_run(run_dir: Path):
    train_csv = run_dir / "train.csv"
    eval_csv = run_dir / "eval.csv"
    if train_csv.exists():
        rows = list(csv.DictReader(train_csv.open()))
        if rows:
            secs = float(rows[-1]["elapsed_seconds"])
            eps = sum(int(float(r["episodes"])) for r in rows)
            print(f"=== TRAIN {run_dir.name}: iters={rows[0]['iteration']}..{rows[-1]['iteration']}, "
                  f"episodes={eps}, time={secs:.1f}s ({secs/3600:.2f}h) ===")
            step = max(1, len(rows) // 5)
            for k in range(0, len(rows), step):
                chunk = rows[k:k + step]
                ev_str = f" ev={_opt_mean(chunk, 'explained_variance'):+.2f}" if "explained_variance" in chunk[0] else ""
                print(f"  iter {int(chunk[0]['iteration']):5d}..{int(chunk[-1]['iteration']):5d}: "
                      f"loss={_opt_mean(chunk, 'loss'):.4f}{ev_str} "
                      f"rew={_opt_mean(chunk, 'mean_step_reward'):+.4f}")

    if eval_csv.exists():
        rows = list(csv.DictReader(eval_csv.open()))
        if rows:
            by_iter = {}
            for r in rows:
                by_iter.setdefault(int(r["iteration"]), []).append(r)
            print(f"\n=== EVAL {run_dir.name}: {len(by_iter)} checkpoints ===")
            for it in sorted(by_iter):
                grp = by_iter[it]
                sr = sum(int(r["success"]) for r in grp) / len(grp)
                spl = _opt_mean(grp, "spl")
                dist = _opt_mean(grp, "distance")
                col = _opt_mean(grp, "collision_steps")
                turns = _opt_mean(grp, "abs_turns")
                ret = _opt_mean(grp, "return")
                spl_str = f" SPL={spl:.3f}" if spl == spl else ""
                print(f"  iter={it:5d} (n={len(grp):2d}): SR={sr:5.1%}{spl_str} "
                      f"dist={dist:5.2f}m col={col:5.1f} turns={turns:4.2f} ret={ret:+6.2f}")

    pts = sorted(run_dir.glob("*.pt"))
    if pts:
        latest = run_dir / "ppo_best.pt" if (run_dir / "ppo_best.pt").exists() else pts[-1]
        st = torch.load(latest, map_location="cpu", weights_only=True)
        std = [round(float(x), 3) for x in st["model"]["log_std"].clamp(-5, 2).exp().tolist()]
        print(f"\nHighlighted checkpoint: {latest.name} (updates={st['updates']}, std={std})")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Tổng hợp nhanh log train.csv và eval.csv của một run.")
    parser.add_argument("run_dir", type=Path, help="Đường dẫn thư mục run (vd: runs/ppo_v2)")
    args = parser.parse_args(argv)
    if not args.run_dir.is_dir():
        parser.error(f"Không tìm thấy thư mục: {args.run_dir}")
    summarize_run(args.run_dir)


if __name__ == "__main__":
    main()
