"""
Trajectory distance metrics and distance-matrix construction.

Every metric works on plain point arrays of shape (T, 2) (x, y per time step), so nothing here
depends on CommonRoad types. ``distance_matrix`` is the only entry point the clusterer uses.
"""

from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
from typing import Callable, Dict, Optional, Sequence

import numpy as np
from frechetdist import frdist
from scipy.spatial.distance import cdist, directed_hausdorff

# Integer codes used by configurations/config_gt_planner.yaml (trajectory_clusterer.similarity_method).
METRIC_CODES = {
    1: "euclidean",
    2: "legacy_rmsd",
    3: "rmsd",
    4: "frechet_distance",
    5: "hausdorff_distance",
}


def euclidean_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def rmsd(a: np.ndarray, b: np.ndarray) -> float:
    """Root Mean Square Deviation between two equally long trajectories."""
    return float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=1))))


def frechet_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(frdist(a, b))


def hausdorff_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(max(directed_hausdorff(a, b)[0], directed_hausdorff(b, a)[0]))


# metric name -> pairwise function
PAIRWISE: Dict[str, Callable[[np.ndarray, np.ndarray], float]] = {
    "euclidean": euclidean_distance,
    "legacy_rmsd": rmsd,  # pairwise RMSD, kept as the reference implementation for timing comparisons
    "rmsd": rmsd,
    "frechet_distance": frechet_distance,
    "hausdorff_distance": hausdorff_distance,
}


def _rmsd_matrix_vectorized(points: np.ndarray) -> np.ndarray:
    n, length = points.shape[0], points.shape[1]
    flat = points.reshape(n, -1)
    return cdist(flat, flat, metric="euclidean") / np.sqrt(length)


# metric name -> vectorised whole-matrix implementation (needs equally long trajectories)
VECTORIZED: Dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "rmsd": _rmsd_matrix_vectorized,
}


def resolve_metric(metric) -> str:
    """Accepts a metric name or its legacy integer code and returns the metric name."""
    if isinstance(metric, str) and metric in PAIRWISE:
        return metric
    if metric in METRIC_CODES:
        return METRIC_CODES[metric]
    raise ValueError(
        f"Invalid similarity method {metric!r}; use one of {sorted(PAIRWISE)} or {METRIC_CODES}"
    )


def _pair(args):
    fn, a, b = args
    return fn(a, b)


def distance_matrix(
    points: Sequence[np.ndarray],
    metric: str,
    parallel: str = "none",
    workers: Optional[int] = None,
) -> np.ndarray:
    """
    Symmetric N x N distance matrix between trajectories.

    :param points: N trajectories, each an array of shape (T, 2); an (N, T, 2) array works as well
    :param metric: a metric name from ``PAIRWISE``
    :param parallel: "none", "processes" or "threads"; ignored by vectorised metrics
    :param workers: number of worker processes/threads (None = library default)
    """
    if metric in VECTORIZED:
        try:
            stacked = np.asarray(points, dtype=float)
        except ValueError as e:
            raise ValueError(
                f"Metric {metric!r} needs trajectories of equal length."
            ) from e
        return VECTORIZED[metric](stacked)

    fn = PAIRWISE[metric]
    n = len(points)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    jobs = [(fn, points[i], points[j]) for i, j in pairs]
    if parallel == "processes":
        with Pool(processes=workers) as pool:
            values = pool.map(_pair, jobs)
    elif parallel == "threads":
        with ThreadPoolExecutor(max_workers=workers) as executor:
            values = list(executor.map(_pair, jobs))
    elif parallel == "none":
        values = [_pair(job) for job in jobs]
    else:
        raise ValueError(f"Invalid parallel backend {parallel!r}")

    matrix = np.zeros((n, n), dtype=float)
    for (i, j), value in zip(pairs, values):
        matrix[i, j] = matrix[j, i] = value
    return matrix
