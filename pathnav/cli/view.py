import argparse
import ctypes
import os
import random
import time

import mujoco
import mujoco.viewer
import numpy as np

from pathnav.env.planner import length, reference_path
from pathnav.env.scene import SCENE, build_maze, depth_preview, draw_path, drive, maze_centers, read_depth


def run_robot(model, show_depth=False, path=None, base=None, valid=None):
    user32 = ctypes.windll.user32
    user32.GetForegroundWindow.restype = ctypes.c_void_p
    user32.GetWindowThreadProcessId.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
    pid = ctypes.c_ulong()

    page_up, page_down, home = 0x21, 0x22, 0x24
    left, up, right, down = 0x25, 0x26, 0x27, 0x28

    def pressed(key):
        return bool(user32.GetAsyncKeyState(key) & 0x8000)

    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    if show_depth:
        import cv2

        title = "PathNav Depth 64 x 40"
        next_frame = 0
    with mujoco.viewer.launch_passive(model, data) as viewer:
        if path is not None:
            with viewer.lock():
                draw_path(viewer.user_scn, path, base, valid)
        previous = time.perf_counter()
        remaining = 0.0
        while viewer.is_running():
            now = time.perf_counter()
            remaining += min(now - previous, 0.05)
            previous = now
            vx = vy = wz = 0
            window = user32.GetForegroundWindow()
            if window:
                user32.GetWindowThreadProcessId(window, ctypes.byref(pid))
            if window and pid.value == os.getpid():
                vx = pressed(up) - pressed(down)
                vy = pressed(left) - pressed(right)
                wz = 1.5 * (pressed(page_up) - pressed(page_down))
                if pressed(home):
                    mujoco.mj_resetData(model, data)
                    vx = vy = wz = 0
            while remaining >= model.opt.timestep:
                drive(model, data, vx, vy, wz)
                remaining -= model.opt.timestep
            viewer.sync()
            if show_depth:
                if now >= next_frame:
                    mujoco.mj_forward(model, data)
                    cv2.imshow(title, depth_preview(read_depth(model, data)))
                    next_frame = now + 0.2
                key = cv2.waitKey(1)
                if key == 27 or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                    cv2.destroyAllWindows()
                    show_depth = False
            time.sleep(max(0, 1 / 60 - (time.perf_counter() - now)))
    if show_depth:
        cv2.destroyAllWindows()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Điều khiển tay robot và xem mê cung/đường đi trong MuJoCo.")
    parser.add_argument("--depth", action="store_true", help="Hiện ảnh độ sâu 5 Hz")
    parser.add_argument("--plan", nargs="?", const="astar",
                        choices=["astar", "detour", "noisy", "mixed"])
    parser.add_argument("--beta", type=float, default=0.4, help="GBFS goal weight [0,1]")
    parser.add_argument("--sigma", type=float, default=0.25, help="Noise std per axis (m)")
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--empty", action="store_true", help="Mở phòng trống")
    options.add_argument("--seed", type=int, help="Tái tạo mê cung theo seed")
    args = parser.parse_args(argv)
    path = base = valid = None
    if args.empty:
        if args.plan:
            parser.error("--plan cần mê cung có điểm đầu và đích, hãy bỏ --empty.")
        model = mujoco.MjModel.from_xml_path(str(SCENE))
    else:
        seed = args.seed if args.seed is not None else random.randrange(2**32)
        print(f"Seed: {seed}", flush=True)
        model = build_maze(seed)
        if args.plan:
            centers = maze_centers()
            try:
                base, path, valid, method = reference_path(
                    model, seed, centers, args.plan, args.beta, args.sigma)
            except ValueError as error:
                parser.error(str(error))
            shift = np.linalg.norm(path - base, axis=1).mean()
            print(f"{args.plan} ({method}): {len(path)} waypoints, {length(path):.2f} m | "
                  f"A*: {length(base):.2f} m | mean shift: {shift:.2f} m | "
                  f"clearance violations: {(~valid).sum()}/{len(valid)}", flush=True)
    run_robot(model, args.depth, path, base, valid)


if __name__ == "__main__":
    main()
