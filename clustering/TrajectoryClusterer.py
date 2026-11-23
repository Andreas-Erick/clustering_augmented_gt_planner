"""
Trajectory clustering framework for the planner.

Two entry points:

* ``cluster(points, spec)`` -- pure: N trajectories as (T, 2) point arrays in, cluster labels and
  representative indices out. No CommonRoad types, no I/O; this is what the unit tests exercise.
* ``TrajectoryClusterer`` -- built once from the YAML config. The trajectory sampler calls
  ``reduce(trajectories, stage)`` at each pipeline stage; the clusterer decides whether that stage
  is its configured one, clusters, and returns the representative ``TrajectorySample`` objects.
  Plotting is an optional observer (see ``ClusterPlotCreator``).
"""

import logging
import time
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Callable, List, Mapping, Optional, Sequence

import numpy as np

from .methods import METHODS, closest_to_centroids, medoids, resolve_method
from .metrics import distance_matrix, resolve_metric

logger = logging.getLogger(__name__)

RED = "\033[31m"
CYAN = "\033[36m"
RESET = "\033[0m"
COLOR_CODES = {
    "Red": RED,
    "Green": "\033[32m",
    "Blue": "\033[34m",
    "Magenta": "\033[35m",
    "Cyan": CYAN,
    "White": "\033[37m",
}


class Stage(IntEnum):
    """Where in the sampling pipeline the clustering is applied."""

    BEFORE_COLLISION_CHECK = 0
    AFTER_COLLISION_CHECK = 1

    @classmethod
    def from_config(cls, value) -> "Stage":
        # YAML `application_stage`: 0 = before collision checks, 1 = after.
        # (Older configs used 2 for "after" as well.)
        stages = {
            0: cls.BEFORE_COLLISION_CHECK,
            1: cls.AFTER_COLLISION_CHECK,
            2: cls.AFTER_COLLISION_CHECK,
        }
        if value not in stages:
            raise ValueError(
                f"Invalid application_stage {value!r}; use 0 (before) or 1 (after collision checks)"
            )
        return stages[value]


@dataclass
class ClusteringSpec:
    method: str  # key of methods.METHODS
    metric: str  # key of metrics.PAIRWISE; ignored by centroid methods (KMeans)
    params: Mapping = field(default_factory=dict)  # parameters of the chosen method
    skip_percentage: int = (
        0  # leading share of each trajectory's states ignored for clustering (all methods)
    )
    parallel: str = "none"  # distance-matrix backend: "none", "processes" or "threads"
    workers: Optional[int] = None


@dataclass
class ClusterResult:
    labels: np.ndarray  # cluster label per input trajectory (-1 = noise)
    representatives: List[int]  # indices into the input, one per cluster
    estimator: object = None  # the fitted sklearn estimator (None if skipped)
    skipped: bool = (
        False  # True if there were too few trajectories; then every index is a representative
    )
    nr_skipped_states: int = 0
    distance_seconds: float = 0.0


def trajectories_to_points(trajectories) -> List[np.ndarray]:
    """TrajectorySample objects -> list of (T, 2) cartesian point arrays."""
    return [np.stack([t.cartesian.x, t.cartesian.y], axis=1) for t in trajectories]


def cluster(points: Sequence[np.ndarray], spec: ClusteringSpec) -> ClusterResult:
    """
    Cluster N trajectories and pick one representative per cluster.

    :param points: N arrays of shape (T, 2), or an (N, T, 2) array
    :param spec: method, metric and parameters
    """
    n = len(points)
    method = METHODS[spec.method]
    if n < method.min_trajectories(spec.params):
        return ClusterResult(
            labels=np.arange(n), representatives=list(range(n)), skipped=True
        )

    nr_skip = (int(spec.skip_percentage) * len(points[0])) // 100
    used = [p[nr_skip:] for p in points]
    estimator = method.build(spec.params)

    if method.precomputed:
        start = time.perf_counter()
        distances = distance_matrix(used, spec.metric, spec.parallel, spec.workers)
        elapsed = time.perf_counter() - start
        labels = estimator.fit_predict(distances)
        representatives = medoids(distances, labels)
    else:
        elapsed = 0.0
        vectors = np.asarray(used, dtype=float).reshape(n, -1)
        labels = estimator.fit_predict(vectors)
        representatives = closest_to_centroids(
            vectors, labels, estimator.cluster_centers_
        )

    return ClusterResult(
        labels=labels,
        representatives=representatives,
        estimator=estimator,
        nr_skipped_states=nr_skip,
        distance_seconds=elapsed,
    )


# observer(result, points, method, metric, nr_before, nr_after) -- called after a successful clustering
Observer = Callable[[ClusterResult, List[np.ndarray], str, str, int, int], None]


class TrajectoryClusterer:
    """
    Reduces a set of candidate trajectories to one representative per cluster.
    """

    def __init__(
        self,
        spec: ClusteringSpec,
        stage: Stage = Stage.BEFORE_COLLISION_CHECK,
        enabled: bool = True,
        observer: Optional[Observer] = None,
        verbose_level: int = 0,
        color: str = "Green",
    ):
        self.spec = spec
        self.stage = stage
        self.enabled = enabled
        self.observer = observer
        self.verbose_level = verbose_level
        if color not in COLOR_CODES:
            raise ValueError(f"Invalid color for debugging info: {color!r}")
        self.color = COLOR_CODES[color]
        if enabled:
            self._print(self._description(), level=2, color=CYAN)

    @classmethod
    def from_config(cls, cluster_config, plot_config=None) -> "TrajectoryClusterer":
        """
        :param cluster_config: configuration.ClusteringConfiguration (YAML section `trajectory_clusterer`)
        :param plot_config: configuration.ClusterPlotCreatorConfiguration (YAML section `cluster_plot_creator`)
        """
        if not cluster_config.cluster:
            # disabled: the remaining clustering settings are neither read nor validated
            return cls(ClusteringSpec(method="", metric=""), enabled=False)
        method = resolve_method(cluster_config.clustering_method)
        if cluster_config.multiproc:
            parallel, workers = "processes", cluster_config.nr_processes
        elif cluster_config.multithreading:
            parallel, workers = "threads", cluster_config.nr_threads
        else:
            parallel, workers = "none", None
        spec = ClusteringSpec(
            method=method,
            metric=resolve_metric(cluster_config.similarity_method),
            params=getattr(cluster_config, method),
            skip_percentage=cluster_config.skip_percentage,
            parallel=parallel,
            workers=workers,
        )
        observer = None
        if plot_config is not None and plot_config.create_plots:
            from .ClusterPlotCreator import ClusterPlotCreator

            observer = ClusterPlotCreator(plot_config)
        return cls(
            spec,
            stage=Stage.from_config(cluster_config.application_stage),
            observer=observer,
            verbose_level=cluster_config.verbose_level,
            color=cluster_config.color,
        )

    def reduce(self, trajectories: list, stage: Stage) -> list:
        """
        Called by the sampler at every pipeline stage. Clusters only when enabled and `stage` is the
        configured one; otherwise returns `trajectories` unchanged.
        """
        if not self.enabled or stage != self.stage or not trajectories:
            return trajectories
        return self.cluster_trajectories(trajectories)

    def cluster_trajectories(self, trajectories: list) -> list:
        """Clusters unconditionally and returns the representative trajectories."""
        self._print(f"Number of trajectories to cluster: {len(trajectories)}", level=2)
        points = trajectories_to_points(trajectories)
        result = cluster(points, self.spec)

        if result.skipped:
            self._print(
                f"No clustering needed for {len(trajectories)} trajectories "
                f"({self.spec.method} needs at least "
                f"{METHODS[self.spec.method].min_trajectories(self.spec.params)}).",
                level=1,
            )
            return trajectories

        if result.nr_skipped_states:
            self._print(
                f"Number of states skipped: {result.nr_skipped_states} out of {len(points[0])} "
                f"({self.spec.skip_percentage}%)",
                level=2,
            )
        if METHODS[self.spec.method].precomputed:
            self._print(
                f"Computing the {self.spec.metric} distance matrix took: {result.distance_seconds:.4f} "
                f"seconds (backend: {self.spec.parallel})",
                level=2,
            )
        self._print(
            f"Clustering using {self.spec.method}; number of unique labels: {len(np.unique(result.labels))}",
            level=1,
        )

        final = [trajectories[i] for i in result.representatives]
        self._print(
            f"Remaining number of trajectories after clustering: {len(final)}\n",
            level=0,
        )
        if not final:
            self._print(
                "No remaining trajectories after clustering, continuing with the initial trajectories....",
                level=-1,
            )
            return trajectories
        if self.observer is not None:
            self.observer(
                result,
                points,
                self.spec.method,
                self.spec.metric,
                len(trajectories),
                len(final),
            )
        return final

    def _print(self, info, level: int, color: Optional[str] = None):
        """level -1 = warning (always logged); otherwise logged at INFO if verbose_level >= level.

        The colour is applied by the console formatter on a terminal only (see utils.logging_setup).
        """
        if level == -1:
            logger.warning("%s", info)
        elif self.verbose_level >= level:
            logger.info("%s", info, extra={"ansi_color": color or self.color})

    def _description(self) -> str:
        stage = "Before" if self.stage == Stage.BEFORE_COLLISION_CHECK else "After"
        return (
            f"Initialization Complete of Trajectory Clusterer\nMethod name: {self.spec.method}\n"
            f"Application stage: {int(self.stage)} ({stage} collision checks).\n"
            f"Measure for trajectory similarity: {self.spec.metric}\n"
            f"Verbose level: {self.verbose_level}\n"
            f"Create plots: {self.observer is not None}\n"
            f"Distance-matrix backend: {self.spec.parallel} (workers: {self.spec.workers})\n"
        )
