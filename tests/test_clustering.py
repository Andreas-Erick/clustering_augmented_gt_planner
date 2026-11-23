"""Unit tests for the trajectory clustering module (plain point arrays, no CommonRoad scenario)."""

from types import SimpleNamespace

import numpy as np
import pytest

from clustering.methods import resolve_method
from clustering.metrics import PAIRWISE, distance_matrix, resolve_metric
from clustering.TrajectoryClusterer import (
    ClusteringSpec,
    Stage,
    TrajectoryClusterer,
    cluster,
)

T = 20
AGGLOMERATIVE_K = {"n_clusters": 3, "linkage": "average"}
KMEANS = {
    "n_clusters": 3,
    "init": "k-means++",
    "n_init": 5,
    "max_iter": 300,
    "tol": "1e-4",
    "verbose": False,
    "random_state": 0,
    "algorithm": "lloyd",
}


def straight(lateral_offset):
    """A straight trajectory along x with a constant lateral offset, shape (T, 2)."""
    return np.stack([np.linspace(0, 30, T), np.full(T, float(lateral_offset))], axis=1)


def three_lanes():
    """Three well separated groups of 3 trajectories; index 1, 4, 7 are the middle (medoid) ones."""
    offsets = [-3.1, -3.0, -2.9, 0.0, 0.1, 0.2, 3.0, 3.1, 3.2]
    return [straight(o) for o in offsets]


def groups_of(representatives):
    return sorted(i // 3 for i in representatives)


def as_trajectory(points):
    return SimpleNamespace(cartesian=SimpleNamespace(x=points[:, 0], y=points[:, 1]))


@pytest.mark.parametrize("metric", sorted(PAIRWISE))
def test_one_medoid_per_group_for_every_metric(metric):
    result = cluster(
        three_lanes(), ClusteringSpec("Agglomerative_K", metric, AGGLOMERATIVE_K)
    )
    assert not result.skipped
    assert sorted(result.representatives) == [1, 4, 7]


def test_kmeans_picks_one_trajectory_per_group():
    result = cluster(three_lanes(), ClusteringSpec("KMeans", "rmsd", KMEANS))
    assert groups_of(result.representatives) == [0, 1, 2]


def test_too_few_trajectories_skips_clustering():
    points = three_lanes()[:3]  # Agglomerative_K with 3 clusters needs at least 4
    result = cluster(points, ClusteringSpec("Agglomerative_K", "rmsd", AGGLOMERATIVE_K))
    assert result.skipped
    assert result.representatives == [0, 1, 2]


def test_dbscan_noise_gets_no_representative():
    points = three_lanes()[:6] + [straight(20.0)]  # far outlier
    result = cluster(
        points, ClusteringSpec("DBSCAN", "rmsd", {"eps": 0.5, "min_samples": 2})
    )
    assert result.labels[-1] == -1
    assert 6 not in result.representatives
    assert groups_of(result.representatives) == [0, 1]


def test_skip_percentage_ignores_leading_states():
    # trajectories differ only in their first half
    points = []
    for offset in (-3.0, 0.0, 3.0, 6.0):
        p = straight(0.0)
        p[: T // 2, 1] = offset
        points.append(p)
    params = {"distance_threshold": 0.5, "linkage": "average"}
    assert (
        len(
            cluster(
                points, ClusteringSpec("Agglomerative", "rmsd", params)
            ).representatives
        )
        == 4
    )
    result = cluster(
        points, ClusteringSpec("Agglomerative", "rmsd", params, skip_percentage=50)
    )
    assert result.nr_skipped_states == T // 2
    assert len(result.representatives) == 1


def test_vectorized_rmsd_matches_pairwise_rmsd():
    points = three_lanes()
    np.testing.assert_allclose(
        distance_matrix(points, "rmsd"), distance_matrix(points, "legacy_rmsd")
    )


@pytest.mark.parametrize("parallel", ["threads", "processes"])
def test_parallel_backends_match_serial(parallel):
    points = three_lanes()
    np.testing.assert_allclose(
        distance_matrix(points, "hausdorff_distance", parallel, workers=2),
        distance_matrix(points, "hausdorff_distance"),
    )


def test_legacy_integer_codes_resolve():
    assert resolve_metric(3) == "rmsd"
    assert resolve_metric("frechet_distance") == "frechet_distance"
    assert resolve_method(4) == "Agglomerative_K"
    with pytest.raises(ValueError):
        resolve_method(9)


@pytest.mark.parametrize(
    "value, stage",
    [
        (0, Stage.BEFORE_COLLISION_CHECK),
        (1, Stage.AFTER_COLLISION_CHECK),
        (2, Stage.AFTER_COLLISION_CHECK),
    ],
)
def test_stage_from_config(value, stage):
    assert Stage.from_config(value) == stage


@pytest.mark.parametrize("value", [-1, 3])
def test_invalid_stage_is_rejected(value):
    with pytest.raises(ValueError):
        Stage.from_config(value)


def test_kmeans_honours_skip_percentage():
    result = cluster(
        three_lanes(), ClusteringSpec("KMeans", "rmsd", KMEANS, skip_percentage=50)
    )
    assert result.nr_skipped_states == T // 2
    assert groups_of(result.representatives) == [0, 1, 2]


def test_disabled_config_is_not_validated():
    stale = SimpleNamespace(
        cluster=False, clustering_method=99, similarity_method=99, color="Purple"
    )
    clusterer = TrajectoryClusterer.from_config(
        stale, SimpleNamespace(create_plots=True)
    )
    trajectories = [as_trajectory(p) for p in three_lanes()]
    assert clusterer.reduce(trajectories, Stage.BEFORE_COLLISION_CHECK) is trajectories


def make_clusterer(stage, enabled=True, observer=None):
    return TrajectoryClusterer(
        ClusteringSpec("Agglomerative_K", "rmsd", AGGLOMERATIVE_K),
        stage=stage,
        enabled=enabled,
        observer=observer,
    )


def test_reduce_clusters_only_at_its_stage():
    trajectories = [as_trajectory(p) for p in three_lanes()]
    clusterer = make_clusterer(Stage.AFTER_COLLISION_CHECK)
    assert clusterer.reduce(trajectories, Stage.BEFORE_COLLISION_CHECK) is trajectories
    reduced = clusterer.reduce(trajectories, Stage.AFTER_COLLISION_CHECK)
    assert reduced == [
        trajectories[i] for i in (1, 4, 7)
    ]  # ordered by first appearance of each cluster


def test_disabled_clusterer_is_a_no_op():
    trajectories = [as_trajectory(p) for p in three_lanes()]
    assert (
        make_clusterer(Stage.BEFORE_COLLISION_CHECK, enabled=False).reduce(
            trajectories, Stage.BEFORE_COLLISION_CHECK
        )
        is trajectories
    )


def test_observer_sees_each_clustering():
    calls = []
    clusterer = make_clusterer(
        Stage.BEFORE_COLLISION_CHECK, observer=lambda *args: calls.append(args)
    )
    clusterer.reduce(
        [as_trajectory(p) for p in three_lanes()], Stage.BEFORE_COLLISION_CHECK
    )
    ((result, points, method, metric, before, after),) = calls
    assert (method, metric, before, after) == ("Agglomerative_K", "rmsd", 9, 3)


def test_from_config_reads_yaml_sections():
    cfg = SimpleNamespace(
        cluster=True,
        application_stage=2,
        similarity_method=3,
        clustering_method=4,
        multiproc=False,
        multithreading=True,
        nr_processes=4,
        nr_threads=3,
        verbose_level=0,
        skip_percentage=10,
        color="Green",
        Agglomerative_K=AGGLOMERATIVE_K,
    )
    clusterer = TrajectoryClusterer.from_config(
        cfg, SimpleNamespace(create_plots=False)
    )
    assert clusterer.stage == Stage.AFTER_COLLISION_CHECK
    assert (clusterer.spec.method, clusterer.spec.metric) == ("Agglomerative_K", "rmsd")
    assert (
        clusterer.spec.parallel,
        clusterer.spec.workers,
        clusterer.spec.skip_percentage,
    ) == ("threads", 3, 10)
