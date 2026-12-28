import math
import random
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np


SCENE = Path(__file__).resolve().parents[1] / "assets" / "scene.xml"
GRID = 5
CELL = 10 / GRID
MAX_DEPTH = 10.0


def camera_rays():
    """Precompute normalized ray directions in the depth camera frame."""
    x = ((np.arange(64) + 0.5) / 32 - 1) * math.tan(math.radians(105 / 2))
    y = (1 - (np.arange(40) + 0.5) / 20) * math.tan(math.radians(78 / 2))
    u, v = np.meshgrid(x, y)
    rays = np.stack((u, v, -np.ones_like(u)), axis=-1).reshape(-1, 3)
    return rays / np.linalg.norm(rays, axis=1, keepdims=True)


RAYS = camera_rays()


def read_depth(model, data):
    """Return optical-axis depth in metres, shape (40, 64)."""
    camera = data.cam("depth")
    directions = RAYS @ camera.xmat.reshape(3, 3).T
    distances = np.empty(len(RAYS))
    ids = np.empty(len(RAYS), dtype=np.int32)
    mujoco.mj_multiRay(model, data, camera.xpos, directions.ravel(), None, True,
                       model.body("robot").id, ids, distances, None, len(RAYS),
                       MAX_DEPTH / (-RAYS[:, 2]).min())
    depth = np.where(ids < 0, MAX_DEPTH, distances * -RAYS[:, 2])
    return np.clip(depth, 0, MAX_DEPTH).reshape(40, 64).astype(np.float32)


def depth_preview(depth):
    """Render an enlarged grayscale OpenCV preview of a depth frame."""
    import cv2

    gray = ((1 - depth / MAX_DEPTH) * 255).astype(np.uint8)
    image = cv2.resize(gray, (640, 400), interpolation=cv2.INTER_NEAREST)
    center = depth[19:21, 31:33].mean()
    image = cv2.copyMakeBorder(image, 0, 36, 0, 0, cv2.BORDER_CONSTANT)
    cv2.putText(image, f"Center: {center:.2f} m    White: near    Black: 10 m+",
                (12, 425), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 255, 1, cv2.LINE_AA)
    return image


def maze_passages(seed):
    """Generate spanning-tree maze passages for a 5x5 grid."""
    rng = random.Random(seed)
    stack = [(0, 0)]
    visited = set(stack)
    passages = set()
    while stack:
        x, y = stack[-1]
        neighbors = [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]
        available = [(i, j) for i, j in neighbors
                     if 0 <= i < GRID and 0 <= j < GRID and (i, j) not in visited]
        if not available:
            stack.pop()
            continue
        target = rng.choice(available)
        passages.add(frozenset((stack[-1], target)))
        visited.add(target)
        stack.append(target)
    return passages


def build_maze(seed):
    """Build a seeded MuJoCo maze model with start and goal sites."""
    root = ET.parse(SCENE).getroot()
    world = root.find("worldbody")
    passages = maze_passages(seed)
    for i in range(GRID):
        for j in range(GRID):
            x = (i + 0.5) * CELL - 5
            y = (j + 0.5) * CELL - 5
            for dx, dy in [(1, 0), (0, 1)]:
                neighbor = (i + dx, j + dy)
                if GRID in neighbor or frozenset(((i, j), neighbor)) in passages:
                    continue
                px, py = x + dx * CELL / 2, y + dy * CELL / 2
                sx, sy = 0.1 + dy * CELL / 2, 0.1 + dx * CELL / 2
                ET.SubElement(world, "geom", pos=f"{px} {py} 1", size=f"{sx} {sy} 1")

    corner = 5 - CELL / 2
    world.find("body[@name='robot']").set("pos", f"{-corner} {-corner} 0.21")
    for name, p, color in [("start", -corner, "0.1 1 0.3 1"), ("goal", corner, "1 0.25 0.1 1")]:
        ET.SubElement(world, "site", name=name, type="cylinder", pos=f"{p} {p} 0.01",
                      size="0.38 0.01", rgba=color)
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def maze_centers():
    """Return 2D coordinates of all 5x5 maze cell centers."""
    axis = (np.arange(GRID) + 0.5) * CELL - 5
    return np.array([(x, y) for x in axis for y in axis])


def drive(model, data, vx, vy, wz):
    """Apply body-frame velocity command and advance one physics step."""
    yaw = data.qpos[2]
    c, s = math.cos(yaw), math.sin(yaw)
    data.ctrl[:] = (c * vx - s * vy, s * vx + c * vy, wz)
    mujoco.mj_step(model, data)


def draw_segments(scene, path, valid, width, color):
    """Append polyline capsules to a MuJoCo viewer scene."""
    for a, b, clear in zip(path, path[1:], valid):
        if scene.ngeom >= scene.maxgeom:
            break
        geom = scene.geoms[scene.ngeom]
        rgba = color if clear else [1, 0.08, 0.1, 1]
        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3),
                            np.zeros(3), np.eye(3).ravel(), np.array(rgba, np.float32))
        mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, width,
                             np.append(a, 0.05), np.append(b, 0.05))
        scene.ngeom += 1


def draw_path(scene, path, base=None, valid=None):
    """Render reference path waypoints and optional base A* route."""
    scene.ngeom = 0
    if base is not None and not np.array_equal(base, path):
        draw_segments(scene, base, np.ones(len(base) - 1, bool), 0.022, [1, 1, 1, 1])
    if valid is None:
        valid = np.ones(len(path) - 1, bool)
    draw_segments(scene, path, valid, 0.04, [0, 1, 1, 1])
    for point in path:
        if scene.ngeom >= scene.maxgeom:
            break
        mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                            np.full(3, 0.1), np.append(point, 0.08), np.eye(3).ravel(),
                            np.array([1, 0.8, 0, 1], np.float32))
        scene.ngeom += 1
