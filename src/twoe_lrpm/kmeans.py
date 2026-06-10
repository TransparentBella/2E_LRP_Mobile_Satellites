from __future__ import annotations

import math
import random


def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def run_kmeans(
    points: list[tuple[float, float]],
    k: int,
    seed: int,
    max_iter: int = 50,
) -> list[tuple[float, float]]:
    if not points:
        return []
    k = max(1, min(k, len(points)))
    rng = random.Random(seed)
    centroids = list(rng.sample(points, k))
    for _ in range(max_iter):
        groups: list[list[tuple[float, float]]] = [[] for _ in range(k)]
        for point in points:
            idx = min(range(k), key=lambda i: _dist(point, centroids[i]))
            groups[idx].append(point)
        updated: list[tuple[float, float]] = []
        for idx, group in enumerate(groups):
            if not group:
                updated.append(centroids[idx])
                continue
            updated.append(
                (
                    sum(point[0] for point in group) / len(group),
                    sum(point[1] for point in group) / len(group),
                )
            )
        if all(_dist(a, b) < 1e-6 for a, b in zip(centroids, updated)):
            break
        centroids = updated
    return centroids
