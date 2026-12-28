import argparse
import time
from contextlib import ExitStack

import mujoco.viewer

from pathnav.env.pathnav_env import MODES, PathNavEnv
from pathnav.env.scene import MAX_DEPTH, depth_preview, draw_path


def main(argv=None):
    parser = argparse.ArgumentParser(description="Chạy hành động ngẫu nhiên để kiểm tra môi trường và reward.")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--rewards", action="store_true", help="Print reward components")
    parser.add_argument("--mode", choices=MODES, default="astar")
    display = parser.add_mutually_exclusive_group()
    display.add_argument("--headless", action="store_true")
    display.add_argument("--depth", action="store_true")
    args = parser.parse_args(argv)
    if args.steps < 1 or (args.seed is not None and args.seed < 0):
        parser.error("Expected steps >= 1 and seed >= 0")

    with ExitStack() as stack:
        env = stack.enter_context(PathNavEnv(args.mode, max_steps=args.steps))
        obs, meta = env.reset(seed=args.seed)
        env.action_space.seed(meta["seed"])
        print(meta, {name: value.shape for name, value in obs.items()}, flush=True)
        print(f"Observation size: {sum(value.size for value in obs.values())}", flush=True)
        viewer = None
        if not args.headless:
            viewer = stack.enter_context(mujoco.viewer.launch_passive(env.model, env.data))
            with viewer.lock():
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                viewer.cam.fixedcamid = env.model.cam("overhead").id
                draw_path(viewer.user_scn, env.path, env.base, env.valid)
            viewer.sync()
        if args.depth:
            import cv2

            stack.callback(cv2.destroyAllWindows)

        collisions = 0
        total = 0.0
        reason = "closed"
        while viewer is None or viewer.is_running():
            start = time.perf_counter()
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            total += reward
            collisions += info["collision"]
            print(f"step={env.steps:03d} action={action.round(2)} "
                  f"distance={info['distance']:.2f}m reward={reward:.5f} "
                  f"collision={info['collision']}", flush=True)
            if args.rewards:
                parts = info["reward_components"]
                print(f"  progress={info['path_progress']:.2%} delta={info['delta_progress']:+.2%}",
                      " ".join(f"{k}={v:+.5f}" for k, v in parts.items()), flush=True)
            if viewer is not None:
                viewer.sync()
                if args.depth:
                    cv2.imshow("PathNav Depth", depth_preview(obs["depth"][0] * MAX_DEPTH))
                    if cv2.waitKey(1) == 27:
                        break
                time.sleep(max(0, 0.2 - (time.perf_counter() - start)))
            if terminated or truncated:
                reason = "goal" if terminated else "timeout"
                break
        print(f"end={reason} steps={env.steps} reward={total:.5f} collision_steps={collisions}")


if __name__ == "__main__":
    main()
