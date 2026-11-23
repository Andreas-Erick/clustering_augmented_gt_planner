# Clustering-Augmented CommonRoad Game-Theoretic Planner
This project is build upon a game-theoretic motion planner for autonomous vehicles, extending its core functionality to include a trajectory clustering framework. The clustering framework currently supports the following clustering algorithms: DBSCAN, HDBSCAN, K-Means, and Agglomerative Clustering. The clustering framework currently supports the following distance metrics: Euclidean distance, RMSD, Fréchet distance, and Hausdorff distance.
The implementation of the game-theoretic motion planner is provided by [4] and is described as follows:

An autonomous vehicle decision-making framework that integrates Social Value Orientation (SVO) and dynamic game theory to enhance multi-vehicle coordination in complex traffic scenarios. By incorporating drivers' behavioral preferences through SVO, the framework enables trajectory planning that balances individual objectives with the utilities of other road users. Driving scenarios are modeled as Stackelberg games and Nash games. This game-theoretic planner is embedded into a Model Predictive Control (MPC) framework (MPC-IBR) for real-time decision-making under dynamic conditions while maintaining safety constraints.
## Folder structure
```
CommonRoad Game-Theoretic Planner
├─ clustering                           # clustering framework
├─ configurations                       # configurations for different scenarios
│  ├─ configuration.py                  # scripts to construct configurations
│  ├─ config_gt_planner.yaml            # configurations for gt planner
├─ driving_environment                  # driving environment for the planner
├─ driving_game                        
│  ├── candidate_evaluation.py          # shared candidate states, collision checks and SVO cost for both games
│  ├── stackelberg_game.py              # leader–follower Stackelberg equilibrium planner
│  ├── nash_game.py                     # iterative best-response Nash equilibrium planner
│  ├── player.py                        # player class for the game
├─ qp_planner                           # quadratic programming planner
├─ scenarios                            # CommonRoad scenarios and notebooks to edit the scenarios
├─ sumocr_test                          # simulation with SUMO
├─ test_scripts                         # test scripts used during development
├─ utils
│  ├─ config_manager.py                 # highway experiment setup (for test_scripts/gt_planner_experiment.py only)
│  ├─ cost_function.py                  # cost function of the players
│  ├─ data_structure.py                 # data structures used in the repository
│  ├─ fail_safe_trajectory.py           # fail-safe trajectory generator for ego vehicle
│  ├─ find_players.py                   # identify the interaction relationship between the ego vehicle and obstacle vehicle
│  ├─ game_theoretical_planner.py       # MPC-GT planner (GameTheoreticalPlanner.plan), solve modes in configuration.SolveMode
│  ├─ generate_prediction.py            # generate prediction for other vehicles
│  ├─ particle_filter_opt.py            # svo online estimation for other vehicles
│  ├─ route_assign_for_ego.py           # assign route for ego vehicle
│  ├─ tdim_opt_predictor_with_qpplanner.py # game-theoretic predictor for other vehicles with QP-based ego trajectory planning
│  ├─ trajectory.py                     # multi-level reactive trajectory sampler with kinematic and collision filtering
│  ├─ utilities.py                      # utilities for converting and processing trajectories, states, and observations
│  ├─ vehicle_update                    # vehicle update function
│  ├─ visualization.py                  # scripts to make plots for thesis
└─ README.md         
```
# Getting Started

## Requirements
- The software is  written in Python 3.10 and tested on Ubuntu 22.04. The required python dependencies are listed in pyproject.toml.

- For the python installation, we suggest the usage of Anaconda. We suggest conda 25.5.1.

- For the development IDE we suggest PyCharm.


## Installation from Source
1. Install system dependencies, 

```sudo apt-get update && sudo apt-get install -y libgl1-mesa-glx libsuitesparse-dev build-essential python3-dev```

2. Create a conda environment,

```conda create --name planner_env python=3.10```

```conda activate planner_env```

Set the environment to planner_env

3. Go to root directory and install the package:

Install Poetry: ```pip install poetry```

Install the package via poetry: ```poetry install --no-root```   

4. Install pacakges for clustering,

```conda install scikit-learn=1.7.2 numpy=1.26.4 numba=0.61.0 scipy=1.15.2```

```pip install frechetdist==0.6```

## Tests
From the repository root:

```python -m pytest```

`tests/` holds fast unit tests (clustering on plain point arrays, candidate evaluation, import rules); `test_scripts/test.py` runs every solve mode end to end on the highway scenario, and `test_scripts/test_planner_regression.py` compares the planned ego trajectories with a recorded reference.

Install the git hooks (black, isort, ruff, unit tests) once with `pip install pre-commit && pre-commit install`. CI (`.github/workflows/ci.yml`) runs the hooks on all files and the full test suite.

## Logging
Planner modules log through `logging.getLogger(__name__)`; the scripts in `test_scripts/` call
`utils.logging_setup.configure_logging()` once. Output goes to stderr and is controlled by environment variables:

| Variable | Values | Default |
|---|---|---|
| `LOG_LEVEL` | `DEBUG` (per-candidate and per-iteration detail), `INFO`, `WARNING`, ... | `INFO` |
| `LOG_FORMAT` | `pretty` (one line per record) or `json` | `pretty` |
| `LOG_FILE` | path for an additional JSON-lines log (rotated at 10 MB, 5 files) | none |

For example `LOG_FILE=output/logs/batch.jsonl python batch_simulation_for_sumo.py`. Every record from the SUMO loop and the
batch runners carries `scenario`, `ego_id` and `step`; each run starts with a `run started` record (git revision, Python, seed
or configuration digest). Fail-safe fallbacks are logged as warnings with the traceback of the failure they recover from.
In a notebook or your own script, call `configure_logging()` first, otherwise only warnings and errors are shown.


## References
- [1] Zanardi A, Bolognani S, Censi A, et al. Game theoretical motion planning: Tutorial icra 2021[J]. 2021.
- [2] Schwarting W, Pierson A, Alonso-Mora J, et al. Social behavior for autonomous vehicles[J]. Proceedings of the National Academy of Sciences, 2019, 116(50): 24972-24978.
- [3] Wang Y, Lin Y, Althoff M. Interaction-aware trajectory repair in compliance with formalized traffic rules[C]//2024 IEEE 27th International Conference on Intelligent Transportation Systems (ITSC). IEEE, 2024: 1850-1857.
- [4] J. Wang. “Game-Theoretic Motion Planning for Autonomous Vehicles.” MA thesis. Technical University of Munich, 2025.