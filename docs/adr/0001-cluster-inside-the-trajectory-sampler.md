# ADR-0001: Cluster inside the trajectory sampler

- Status: Accepted
- Date: 2026-11-24

## Context
The reactive planner samples a large bundle of ego trajectories per
sampling level. Each candidate is collision-checked and then
evaluated in a game, where the cost of a candidate includes the
predicted responses of the other players. Many samples are nearly
identical, so most of that work goes into candidates that do not
change the outcome. `driving_game/candidate_evaluation.py` also caps
the evaluated set at `MAX_EVALUATED_CANDIDATES = 30`; without
clustering, a large set is thinned by taking every second candidate,
which is arbitrary rather than diversity-preserving.

## Options considered
1. **Cluster in the game**, after the candidates are built. This
   keeps the sampler untouched but pays for every collision check
   first.
2. **Cluster inside the sampler** at a configurable stage, before
   or after the collision check, and hand only one representative
   per cluster to the game.
3. **Sample less** (coarser sampling levels). This is cheaper, but
   it loses coverage of the trajectory space evenly instead of
   only removing redundant trajectories.

## Decision
Option 2. `utils/trajectory.py` (`TrajectorySampler._sample_level`)
runs kinematic filter → `reduce(BEFORE)` → collision check →
`reduce(AFTER)`. `clustering.TrajectoryClusterer.reduce` acts only at
the configured `trajectory_clusterer.application_stage` (0 = before,
1 = after collision checks).

Defaults in `configurations/config_gt_planner.yaml`: `cluster: True`,
`application_stage: 0`, RMSD (`similarity_method: 3`),
Agglomerative with `n_clusters: 15` and average linkage
(`clustering_method: 4`), `skip_percentage: 0`.

Representatives are medoids for methods that fit on a distance
matrix, and the member closest to the centroid for KMeans. Noise
points (DBSCAN, HDBSCAN) never become representatives.

The clustering core is a pure function,
`cluster(points, ClusteringSpec)`, on `(T, 2)` point arrays, so it is
unit-tested in `tests/test_clustering.py` without the planner.

## Consequences
- Stage 0 makes collision checks much cheaper, but if a cluster's
  representative collides, the cluster's collision-free members are
  lost. There is no fallback to the unclustered set; the sampler
  moves on to the next sampling level.
- Stage 1 keeps every collision-free trajectory reachable but pays
  for all collision checks.
- With 15 clusters, every representative is evaluated in the game
  (below the cap of 30), so the clustering choice directly sets the
  game's candidate set.
- The planner's results depend on the clustering configuration;
  changing a default is a behaviour change and goes into
  `CHANGELOG.md`.
