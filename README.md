# Clustering-Augmented CommonRoad Game-Theoretic Planner

A game-theoretic motion planner for autonomous vehicles, extended
with a trajectory clustering stage that reduces the candidate set
the games have to evaluate.

[![CI](https://github.com/Andreas-Erick/clustering_augmented_gt_planner/actions/workflows/ci.yml/badge.svg)](https://github.com/Andreas-Erick/clustering_augmented_gt_planner/actions/workflows/ci.yml)
![Python 3.10](https://img.shields.io/badge/python-3.10-blue)
![Tested on Ubuntu 22.04](https://img.shields.io/badge/tested%20on-Ubuntu%2022.04-orange)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

This project builds upon a game-theoretic motion planner for
autonomous vehicles, extending its core functionality with a
trajectory clustering framework. The clustering framework supports
the following clustering algorithms: DBSCAN, HDBSCAN, K-Means and
Agglomerative Clustering, and the following distance metrics:
Euclidean distance, RMSD, Fréchet distance and Hausdorff distance.

The implementation of the game-theoretic motion planner is provided
by [4] and is described as follows:

> An autonomous vehicle decision-making framework that integrates
> Social Value Orientation (SVO) and dynamic game theory to enhance
> multi-vehicle coordination in complex traffic scenarios. By
> incorporating drivers' behavioral preferences through SVO, the
> framework enables trajectory planning that balances individual
> objectives with the utilities of other road users. Driving
> scenarios are modeled as Stackelberg games and Nash games. This
> game-theoretic planner is embedded into a Model Predictive Control
> (MPC) framework (MPC-IBR) for real-time decision-making under
> dynamic conditions while maintaining safety constraints.

## Goals and non-goals

**Goals**
- Fewer, more diverse ego candidates per planning step: one
  representative per cluster of similar sampled trajectories.
- Reproducible experiments: every behaviour change is listed in
  [`CHANGELOG.md`](CHANGELOG.md) and guarded by a regression test.
- Clustering that can be tried without the planner, on plain
  `(T, 2)` point arrays.

**Non-goals**
- Real-time or on-vehicle deployment; this is a research code base
  evaluated in CommonRoad and SUMO simulation.
- A general-purpose library API. Entry points are the scripts in
  `test_scripts/`.

## How a planning step works

```mermaid
flowchart TD
    A[Scenario state] --> B[Find interacting players]
    B --> C[Estimate their SVO<br/>particle filter]
    C --> D[Sample ego trajectories<br/>reactive planner]
    D --> E[Kinematic filter]
    E --> F{Cluster before<br/>collision check?}
    F -->|stage 0| G[Keep one per cluster]
    F -->|stage 1| H[Collision check]
    G --> H
    H -->|stage 1| I[Keep one per cluster]
    H -->|stage 0| J
    I --> J[Stackelberg or Nash game<br/>SVO-weighted cost]
    J --> K[Ego trajectory]
    J -.->|no feasible candidate| L[Fail-safe:<br/>constant velocity, then brake]
```

The solve mode is `game.solve_type` in
`configurations/config_gt_planner.yaml`
(`configurations.configuration.SolveMode`):

| Mode | Game | Ego planner |
|---|---|---|
| 1 | Stackelberg | samples |
| 2 | Nash (IBR) | QP |
| 3 | Nash (IBR) | samples |
| 4 | Nash, closed loop | samples |
| 5 | Stackelberg, closed loop | samples |
| 6 | Nash, closed loop | QP |

## Key design decisions

| ADR | Decision | Trade-off |
|---|---|---|
| [0001](docs/adr/0001-cluster-inside-the-trajectory-sampler.md) | Cluster inside the sampler, before collision checks by default | Fewer checks; a colliding representative drops its cluster |
| [0002](docs/adr/0002-game-solve-modes-and-fail-safe-chain.md) | Six solve modes behind one planner, with a fail-safe chain | Every planning step returns a trajectory; fallbacks can hide failures (logged as warnings) |
| [0003](docs/adr/0003-regression-test-on-recorded-ego-trajectories.md) | Regression test on recorded ego trajectories | Catches silent behaviour changes; must be re-recorded on purpose |

## Folder structure

```
.
├─ clustering/            # clustering framework
├─ configurations/        # scenario and planner configs
│  ├─ configuration.py    # builds config objects
│  └─ config_gt_planner.yaml
├─ docs/adr/              # architecture decision records
├─ driving_environment/   # road network, vehicles
├─ driving_game/
│  ├─ candidate_evaluation.py  # shared cost
│  │                           # and collision checks
│  ├─ stackelberg_game.py # leader-follower game
│  ├─ nash_game.py        # iterated best response
│  └─ player.py
├─ qp_planner/            # quadratic-programming planner
├─ scenarios/             # scenarios + editing notebooks
├─ interactive_scenarios/ # CommonRoad interactive scenarios
├─ sumocr_test/           # SUMO co-simulation
├─ test_scripts/          # experiments, smoke and
│                         # regression tests
├─ tests/                 # fast unit tests
└─ utils/                 # planner, sampler, cost, SVO
```

<details>
<summary><b>What is in <code>utils/</code></b></summary>

- `config_manager.py`: highway experiment setup (for
  `test_scripts/gt_planner_experiment.py` only)
- `cost_function.py`: cost function of the players
- `data_structure.py`: data structures used in the repository
- `fail_safe_trajectory.py`: fail-safe trajectory generator for the
  ego vehicle
- `find_players.py`: identifies the interaction relationship between
  the ego vehicle and obstacle vehicles
- `game_theoretical_planner.py`: MPC-GT planner
  (`GameTheoreticalPlanner.plan`), solve modes in
  `configuration.SolveMode`
- `generate_prediction.py`: generates predictions for other vehicles
- `logging_setup.py`: logging configuration (see [Logging](#logging))
- `particle_filter_opt.py`: online SVO estimation for other vehicles
- `route_assign_for_ego.py`: assigns a route to the ego vehicle
- `tdim_opt_predictor_with_qpplanner.py`: game-theoretic predictor
  for other vehicles with QP-based ego trajectory planning
- `trajectory.py`: multi-level reactive trajectory sampler with
  kinematic and collision filtering
- `utilities.py`: utilities for converting and processing
  trajectories, states and observations
- `vehicle_update.py`: vehicle update function
- `visualization.py`: scripts to make plots for the thesis

</details>

# Getting Started

## Requirements
- Python 3.10, tested on Ubuntu 22.04. The Python dependencies are
  listed in `pyproject.toml`.
- We suggest Anaconda (conda 25.5.1) for the Python installation and
  PyCharm as the IDE.

## Installation from source
1. Install the system dependencies:

   ```bash
   sudo apt-get update
   sudo apt-get install -y libgl1-mesa-glx \
     libsuitesparse-dev build-essential python3-dev
   ```

2. Create and activate a conda environment, and select it as the
   project interpreter in your IDE:

   ```bash
   conda create --name planner_env python=3.10
   conda activate planner_env
   ```

3. From the repository root, install the package with Poetry:

   ```bash
   pip install poetry
   poetry install --no-root
   ```

4. Install the packages for clustering:

   ```bash
   conda install scikit-learn=1.7.2 numpy=1.26.4 \
     numba=0.61.0 scipy=1.15.2
   pip install frechetdist==0.6 Polygon3==3.0.9.1
   ```

Steps 3 and 4 are also available as `make install` (pip only).

## Running the planner
The experiment scripts resolve scenario paths relative to
`test_scripts/`, so run them from there:

```bash
cd test_scripts
# highway experiment (C-ZAM_Highway-2_1_T-1)
PYTHONPATH=.. python gt_planner_experiment.py
# all interactive scenarios in SUMO
PYTHONPATH=.. python batch_simulation_for_sumo.py
```

or `make experiment` / `make sumo` from the root. The planner
settings, including clustering (`trajectory_clusterer`) and the solve
mode (`game.solve_type`), are in
`configurations/config_gt_planner.yaml`.

## Tests
From the repository root:

```bash
python -m pytest   # or: make test
make check         # lint + tests, as in CI
```

- `tests/`: fast unit tests (clustering on plain point arrays,
  candidate evaluation, import rules, logging).
- `test_scripts/test.py`: smoke tests that run solve modes 1-5 end to
  end on the highway scenario.
- `test_scripts/test_planner_regression.py`: compares the planned ego
  trajectories with a recorded reference. Re-record it only for an
  intended behaviour change:

  ```bash
  UPDATE_PLANNER_REFERENCE=1 python -m pytest \
    test_scripts/test_planner_regression.py
  ```

Install the git hooks (black, isort, ruff, unit tests) once with
`make hooks`. CI (`.github/workflows/ci.yml`) runs the hooks on all
files and the full test suite.

## Logging
Planner modules log through `logging.getLogger(__name__)`; the
scripts in `test_scripts/` call
`utils.logging_setup.configure_logging()` once. Output goes to stderr
and is controlled by environment variables:

- **`LOG_LEVEL`**: `DEBUG` (per-candidate and per-iteration detail),
  `INFO`, `WARNING`, ... Default `INFO`.
- **`LOG_FORMAT`**: `pretty` (one line per record) or `json`.
  Default `pretty`.
- **`LOG_FILE`**: path for an additional JSON-lines log (rotated at
  10 MB, 5 files). Default: none.

For example:

```bash
LOG_FILE=output/logs/batch.jsonl \
  python batch_simulation_for_sumo.py
```

Every record from the SUMO loop and the batch runners carries
`scenario`, `ego_id` and `step`; each run starts with a `run started`
record (git revision, Python, seed or configuration digest).
Fail-safe fallbacks are logged as warnings with the traceback of the
failure they recover from. In a notebook or your own script, call
`configure_logging()` first, otherwise only warnings and errors are
shown.

## Authors
- Junjie Wang
- Andreas-Erick Lazar

The game-theoretic planner is the work of [4]. Ego trajectories are
sampled with the CommonRoad Reactive Planner [5], which implements
the sampling-based approach of [6]. The clustering
framework builds on scikit-learn, NumPy and SciPy; see
[`clustering/README.md`](clustering/README.md) for its references.

## License
No license has been chosen yet, so all rights are reserved by the
authors. Please contact them before reusing the code.

## References
- [1] Zanardi A, Bolognani S, Censi A, et al. Game theoretical motion
  planning: Tutorial icra 2021[J]. 2021.
- [2] Schwarting W, Pierson A, Alonso-Mora J, et al. Social behavior
  for autonomous vehicles[J]. Proceedings of the National Academy of
  Sciences, 2019, 116(50): 24972-24978.
- [3] Wang Y, Lin Y, Althoff M. Interaction-aware trajectory repair in
  compliance with formalized traffic rules[C]//2024 IEEE 27th
  International Conference on Intelligent Transportation Systems
  (ITSC). IEEE, 2024: 1850-1857.
- [4] J. Wang. “Game-Theoretic Motion Planning for Autonomous
  Vehicles.” MA thesis. Technical University of Munich, 2025.
- [5] CommonRoad Reactive Planner, version 2024.1. Technical
  University of Munich.
  <https://github.com/CommonRoad/commonroad-reactive-planner>
- [6] Werling M, Ziegler J, Kammel S, et al. Optimal trajectory
  generation for dynamic street scenarios in a Frenét frame[C]//2010
  IEEE International Conference on Robotics and Automation (ICRA).
  IEEE, 2010: 987-993.
