import math
import time

import mujoco
import numpy as np
import torch

from pathnav.env.pathnav_env import TrainingEnv
from pathnav.env.planner import length as path_length
from pathnav.env.scene import MAX_DEPTH, depth_preview, draw_path
from pathnav.models.actor_critic import ActorCritic


def render_overlay(viewer, env, trail, waypoint_idx):
    """Draw planned path, current target waypoint, and walked robot trajectory."""
    scene = viewer.user_scn
    draw_path(scene, env.path, env.base, env.valid)

    if scene.ngeom < scene.maxgeom and 0 <= waypoint_idx < len(env.base):
        mujoco.mjv_initGeom(
            scene.geoms[scene.ngeom],
            mujoco.mjtGeom.mjGEOM_SPHERE,
            np.full(3, 0.14),
            np.append(env.base[waypoint_idx], 0.10),
            np.eye(3).ravel(),
            np.array([0.1, 1.0, 0.3, 1.0], np.float32),
        )
        scene.ngeom += 1

    for a, b in zip(trail, trail[1:]):
        if scene.ngeom >= scene.maxgeom:
            break
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(
            geom,
            mujoco.mjtGeom.mjGEOM_CAPSULE,
            np.zeros(3),
            np.zeros(3),
            np.eye(3).ravel(),
            np.array([1.0, 0.45, 0.05, 1.0], np.float32),
        )
        mujoco.mjv_connector(
            geom,
            mujoco.mjtGeom.mjGEOM_CAPSULE,
            0.025,
            np.append(a, 0.08),
            np.append(b, 0.08),
        )
        scene.ngeom += 1


def configure_camera(viewer, model, camera_name):
    if camera_name == "free":
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        return
    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
    viewer.cam.fixedcamid = model.cam(camera_name).id


@torch.inference_mode()
def evaluate_episode(model, env, obs, *, deterministic=True, viewer=None,
                     speed=1.0, show_depth=False, log_every=0, zero_keys=()):
    """Run one episode in env and return metrics, optionally rendering in MuJoCo/OpenCV."""
    if show_depth:
        import cv2
        depth_title = "PathNav Depth (64x40)"
    else:
        cv2 = None
        depth_title = ""

    hidden = None
    trail = [env.data.body("robot").xpos[:2].copy()]
    totals = {}
    travel = turns = 0.0
    collisions = saturated = 0
    waypoint_idx = env.reward_fn.waypoint
    distance = float(np.linalg.norm(obs["goal"]))
    progress = env.reward_fn.progress
    arc_fraction = env.reward_fn.arc_fraction
    waypoints = 0
    opt_len = path_length(env.base)
    reason = "closed"

    while viewer is None or viewer.is_running():
        start = time.perf_counter()
        batch = {k: torch.from_numpy(v)[None] for k, v in obs.items()}
        for k in zero_keys:
            batch[k].zero_()
        out = model(batch, hidden, deterministic=deterministic)
        hidden = out.hidden
        action = out.action[0].numpy()

        saturated += int(abs(action[2]) > 1.49)
        yaw = env.data.qpos[2]
        obs, _, success, timeout, info = env.step(action)
        turns += abs(env.data.qpos[2] - yaw) / math.tau

        pos = env.data.body("robot").xpos[:2].copy()
        travel += float(np.linalg.norm(pos - trail[-1]))
        trail.append(pos)

        collisions += int(info["collision"])
        distance = info["distance"]
        progress = info["path_progress"]
        arc_fraction = info.get("arc_fraction", progress)
        waypoint_idx = info["waypoint"]
        waypoints = info["intermediate_waypoints"]
        for k, v in info["reward_components"].items():
            totals[k] = totals.get(k, 0.0) + v

        if viewer is not None:
            with viewer.lock():
                render_overlay(viewer, env, trail, waypoint_idx)
            viewer.sync()
            if cv2 is not None:
                cv2.imshow(depth_title, depth_preview(obs["depth"][0] * MAX_DEPTH))
                if cv2.waitKey(1) == 27:
                    cv2.destroyAllWindows()
                    cv2 = None
            dt = env.substeps * env.model.opt.timestep
            time.sleep(max(0.0, dt / speed - (time.perf_counter() - start)))

        if log_every and (env.steps % log_every == 0 or success or timeout):
            print(
                f"  step={env.steps:03d} act={action.round(2)} dist={distance:5.2f}m "
                f"wp={waypoints:2d} col={collisions:3d} "
                f"prog={totals.get('progress', 0):+5.2f} tot={totals.get('total', 0):+6.2f}",
                flush=True,
            )

        if success or timeout:
            reason = "goal" if success else "timeout"
            break

    if cv2 is not None:
        cv2.destroyAllWindows()

    won = int(reason == "goal")
    return {
        "reason": reason,
        "success": won,
        "spl": (opt_len / max(travel, opt_len)) if won else 0.0,
        "steps": env.steps,
        "distance": distance,
        "travel": travel,
        "opt_len": opt_len,
        "progress": progress,
        "arc_fraction": arc_fraction,
        "waypoints": waypoints,
        "collisions": collisions,
        "turns": turns,
        "yaw_sat": saturated / max(1, env.steps),
        "return": totals.get("total", 0.0),
        "components": totals,
    }


def evaluate_mode_seeds(model_state, privileged_dim, reward_config, mode, seeds):
    """Evaluate deterministic rollouts for one mode across a list of seeds."""
    model = ActorCritic(privileged_dim=privileged_dim)
    model.load_state_dict(model_state)
    model.eval()
    rows = []
    env = TrainingEnv(mode=mode, reward_config=reward_config)
    try:
        for seed in seeds:
            obs, reset_info = env.reset(seed=int(seed))
            res = evaluate_episode(model, env, obs, deterministic=True)
            rows.append([
                mode, reset_info["seed"], res["success"], res["spl"],
                res["steps"], res["return"], res["collisions"], res["distance"],
                res["progress"], res["arc_fraction"],
                res["turns"], res["waypoints"], res["yaw_sat"],
            ])
    finally:
        env.close()
    return rows
