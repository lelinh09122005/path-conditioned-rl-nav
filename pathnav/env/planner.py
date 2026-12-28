import heapq

import numpy as np


def clear_segments(a, b, bounds):
    """Test each 2D segment against all expanded wall boxes."""
    low, high = bounds
    origin = a[:, None, :]
    delta = (b - a)[:, None, :]
    parallel = delta == 0
    divisor = np.where(parallel, 1, delta)
    t0 = (low - origin) / divisor
    t1 = (high - origin) / divisor
    outside = parallel & ((origin < low) | (origin > high))
    enter = np.where(parallel, -np.inf, np.minimum(t0, t1)).max(axis=2)
    leave = np.where(parallel, np.inf, np.maximum(t0, t1)).min(axis=2)
    hit = (np.maximum(enter, 0) <= np.minimum(leave, 1)) & ~outside.any(axis=2)
    return ~hit.any(axis=1)


def roadmap(model, seed, centers, wide=False):
    walls = (model.geom_bodyid == 0) & (model.geom_pos[:, 2] > 0)
    pos = model.geom_pos[walls, :2]
    size = model.geom_size[walls, :2] + model.geom("chassis").size[0] + 0.05
    bounds = pos - size, pos + size
    half = model.geom("floor").size[:2]
    samples = np.random.default_rng(seed % 2**32).uniform(-half, half, (400, 2))
    points = np.vstack((centers, samples))
    if wide:
        offsets = np.array([[x, y] for x in (-0.53, 0.53) for y in (-0.53, 0.53)])
        points = np.vstack((points, (centers[:, None] + offsets).reshape(-1, 2)))
    points = points[clear_segments(points, points, bounds)]
    start = model.site("start").pos[:2]
    goal = model.site("goal").pos[:2]
    points = points[((points != start).any(axis=1)) & ((points != goal).any(axis=1))]
    points = np.vstack((start, goal, points))
    graph = [[] for _ in points]
    i, j = np.triu_indices(len(points), 1)
    seg_length = np.linalg.norm(points[i] - points[j], axis=1)
    near = seg_length <= (14 if wide else 2.1)
    i, j, seg_length = i[near], j[near], seg_length[near]
    free = np.concatenate([clear_segments(points[u], points[v], bounds)
                           for u, v in zip(np.array_split(i, 16), np.array_split(j, 16))])
    for u, v, cost in zip(i[free], j[free], seg_length[free]):
        graph[u].append((v, cost))
        graph[v].append((u, cost))
    return points, graph, bounds


def astar(points, graph, turn_cost=0):
    heuristic = np.linalg.norm(points - points[1], axis=1)
    costs = np.full(len(points), np.inf)
    costs[0] = 0
    parent = {}
    queue = [(0, 0, 0)]
    while queue:
        _, cost, node = heapq.heappop(queue)
        if cost > costs[node]:
            continue
        if node == 1:
            path = [node]
            while path[-1] != 0:
                path.append(parent[path[-1]])
            return points[path[::-1]]
        for other, weight in graph[node]:
            new = cost + weight + turn_cost
            if new < costs[other]:
                costs[other] = new
                parent[other] = node
                heapq.heappush(queue, (new + heuristic[other], new, other))
    raise ValueError("Không có đường khả thi trên đồ thị PRM.")


def smooth_path(path, bounds):
    # Minimize the number of visible segments, breaking ties by total length.
    i, j = np.triu_indices(len(path), 1)
    free = clear_segments(path[i], path[j], bounds)
    best = [(0, 0, None)] + [(np.inf, np.inf, None)] * (len(path) - 1)
    for u, v in zip(i[free], j[free]):
        seg_length = np.linalg.norm(path[v] - path[u])
        best[v] = min(best[v], (best[u][0] + 1, best[u][1] + seg_length, u))
    indices = [len(path) - 1]
    while indices[-1]:
        indices.append(best[indices[-1]][2])
    return path[indices[::-1]]


def route(model, seed, centers, count):
    points, graph, bounds = roadmap(model, seed, centers)
    path = smooth_path(astar(points, graph), bounds)
    if len(path) > count:
        # Search longer lines of sight and prioritize fewer segments.
        points, graph, bounds = roadmap(model, seed, centers, wide=True)
        path = astar(points, graph, turn_cost=14 * count)
    if len(path) > count:
        raise ValueError(f"Cần ít nhất {len(path)} điểm để giữ các góc rẽ của tuyến này.")
    return resample(path, count), points, graph, bounds


def resample(path, count):
    lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
    parts = np.ones(len(lengths), dtype=int)
    for _ in range(count - len(path)):
        parts[np.argmax(lengths / parts)] += 1
    segments = [np.linspace(a, b, n, endpoint=False)
                for a, b, n in zip(path, path[1:], parts)]
    return np.vstack([*segments, path[-1]])


def plan(model, seed, centers, count=15):
    return route(model, seed, centers, count)[0]


def length(path):
    return np.linalg.norm(np.diff(path, axis=0), axis=1).sum()


def gbfs(points, graph, target, beta):
    h = (beta * np.linalg.norm(points - points[1], axis=1)
         + (1 - beta) * np.linalg.norm(points - target, axis=1))
    parent = {0: None}
    queue = [(h[0], 0)]
    while queue:
        _, node = heapq.heappop(queue)
        if node == 1:
            path = []
            while node is not None:
                path.append(node)
                node = parent[node]
            return points[path[::-1]]
        for other, _ in graph[node]:
            if other not in parent:
                parent[other] = node
                heapq.heappush(queue, (h[other], other))
    raise ValueError("GBFS: no route")


def detour(base, points, graph, bounds, rng, beta):
    minimum = length(base) + 1e-6
    for _ in range(10):
        target = points[rng.integers(2, len(points))]
        candidate = smooth_path(gbfs(points, graph, target, beta), bounds)
        if len(candidate) <= len(base) and length(candidate) > minimum:
            return resample(candidate, len(base)), "GBFS"

    # A single corridor can collapse all smoothed routes onto the same line.
    for i in rng.permutation(np.arange(1, len(base) - 1)):
        nearby = points[np.linalg.norm(points - base[i], axis=1) < 1.0]
        a, b = base[i - 1], base[i + 1]
        valid = clear_segments(nearby, a, bounds) & clear_segments(nearby, b, bounds)
        extra = (np.linalg.norm(nearby - a, axis=1) + np.linalg.norm(nearby - b, axis=1)
                 - length(base[i - 1:i + 2]))
        choices = nearby[valid & (extra > 0.05)]
        if len(choices):
            candidate = base.copy()
            candidate[i] = choices[rng.integers(len(choices))]
            return candidate, "PRM-local-fallback"
    raise ValueError("No longer feasible path found for this seed")


def reference_path(model, seed, centers, mode, beta=0.4, sigma=0.25):
    if not 0 <= beta <= 1 or not np.isfinite(sigma) or sigma < 0:
        raise ValueError("Expected 0 <= beta <= 1 and finite sigma >= 0")
    base, points, graph, bounds = route(model, seed, centers, 15)
    path, method = base, "A*"
    rng = np.random.default_rng([seed % 2**32, 1])
    if mode in ("detour", "mixed"):
        path, method = detour(base, points, graph, bounds, rng, beta)
    if mode in ("noisy", "mixed"):
        noise = np.random.default_rng([seed % 2**32, 2])
        path = path + noise.normal(0, sigma, path.shape)
    valid = clear_segments(path[:-1], path[1:], bounds)
    return base, path, valid, method
