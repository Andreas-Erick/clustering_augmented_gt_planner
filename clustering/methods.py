"""
Clustering methods and representative selection.

The parameters for the clustering algorithms are provided by scikit-learn:
Scikit-learn: Machine Learning in Python, Pedregosa et al., JMLR 12, pp. 2825-2830, 2011.
API design for machine learning software: experiences from the scikit-learn project, Buitinck et al., 2013.

Link: https://scikit-learn.org/stable/api/sklearn.cluster.html

Each method is described once in ``METHODS``: how to build the sklearn estimator from its YAML
parameters, whether it clusters a precomputed distance matrix or raw point vectors, and the
minimum number of trajectories it needs. Every method yields representatives as trajectory
indices, ordered by the first appearance of each cluster label.
"""

from dataclasses import dataclass
from typing import Callable, Dict, List, Mapping

import numpy as np
from sklearn.cluster import DBSCAN, HDBSCAN, AgglomerativeClustering, KMeans

# Integer codes used by configurations/config_gt_planner.yaml (trajectory_clusterer.clustering_method).
METHOD_CODES = {
    1: "HDBSCAN",
    2: "KMeans",
    3: "Agglomerative",
    4: "Agglomerative_K",
    5: "DBSCAN",
}


def _none(value):
    """YAML configs spell a missing value as the string "None"."""
    return None if value == "None" else value


@dataclass(frozen=True)
class Method:
    build: Callable[[Mapping], object]
    precomputed: bool  # True: fit on the distance matrix; False: fit on flattened point vectors (centroids)
    min_trajectories: Callable[
        [Mapping], int
    ]  # clustering is skipped for fewer trajectories than this


METHODS: Dict[str, Method] = {
    "HDBSCAN": Method(
        build=lambda p: HDBSCAN(
            metric="precomputed",
            min_cluster_size=p["min_cluster_size"],
            min_samples=_none(p["min_samples"]),
        ),
        precomputed=True,
        min_trajectories=lambda p: 2,
    ),
    "DBSCAN": Method(
        build=lambda p: DBSCAN(
            metric="precomputed", eps=p["eps"], min_samples=p["min_samples"]
        ),
        precomputed=True,
        min_trajectories=lambda p: 2,
    ),
    "Agglomerative": Method(
        build=lambda p: AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=p["distance_threshold"],
            linkage=p["linkage"],
            metric="precomputed",
        ),
        precomputed=True,
        min_trajectories=lambda p: 2,
    ),
    "Agglomerative_K": Method(
        build=lambda p: AgglomerativeClustering(
            n_clusters=p["n_clusters"], linkage=p["linkage"], metric="precomputed"
        ),
        precomputed=True,
        min_trajectories=lambda p: p["n_clusters"] + 1,
    ),
    "KMeans": Method(
        build=lambda p: KMeans(
            n_clusters=p["n_clusters"],
            init=p["init"],
            n_init=p["n_init"],
            # float(): YAML 1.1 reads "1e-4" (no dot) as a string
            max_iter=p["max_iter"],
            tol=float(p["tol"]),
            verbose=p["verbose"],
            random_state=(
                None if _none(p["random_state"]) is None else int(p["random_state"])
            ),
            algorithm=p["algorithm"],
        ),
        precomputed=False,
        min_trajectories=lambda p: p["n_clusters"] + 1,
    ),
}


def resolve_method(method) -> str:
    """Accepts a method name or its legacy integer code and returns the method name."""
    if isinstance(method, str) and method in METHODS:
        return method
    if method in METHOD_CODES:
        return METHOD_CODES[method]
    raise ValueError(
        f"Invalid clustering method {method!r}; use one of {sorted(METHODS)} or {METHOD_CODES}"
    )


def _members_by_cluster(labels: np.ndarray) -> Dict[int, List[int]]:
    """cluster label -> member indices, in order of first appearance; noise (-1) is dropped."""
    members: Dict[int, List[int]] = {}
    for index, label in enumerate(labels):
        if label != -1:
            members.setdefault(label, []).append(index)
    return members


def medoids(distances: np.ndarray, labels: np.ndarray) -> List[int]:
    """Per cluster, the member with the smallest summed distance to the other members."""
    reps = []
    for indices in _members_by_cluster(labels).values():
        sub = distances[np.ix_(indices, indices)]
        reps.append(indices[int(np.argmin(sub.sum(axis=1)))])
    return reps


def closest_to_centroids(
    vectors: np.ndarray, labels: np.ndarray, centroids: np.ndarray
) -> List[int]:
    """Per cluster, the member closest (squared Euclidean) to the cluster centroid."""
    reps = []
    for label, indices in _members_by_cluster(labels).items():
        d = np.sum((centroids[label] - vectors[indices]) ** 2, axis=1)
        reps.append(indices[int(np.argmin(d))])
    return reps
