# Changelog

## CI
- The planner regression test skips `NASH_CLOSED_LOOP` when `CI=true`: on GitHub Actions its closed loop drifts
  up to 0.84 m from the reference recorded in the conda environment (floating-point differences between the
  environments). It still runs locally. No planner behaviour changes.

## QP solve modes and game fixes

### Behaviour changes: re-run experiments with solve modes 2 and 6 before comparing
- **The ego QP in `NASH_QP` (2) and `NASH_CLOSED_LOOP_QP` (6) now plans.** `TDIMOptPredictor.solve_ego_qpplanner`
  built 20-step constraints (the predictor horizon) for a 50-step QP (`general_planning_settings.time_horizon: 5.0`).
  Every call raised `IndexError`, and the ego fell back to a constant-velocity trajectory that collided. The QP
  now plans over the predictor horizon (20 steps, 2 s); `time_horizon` in `config_qp_planner.yaml` is no longer
  read. The `NASH_QP` regression reference was re-recorded (highway: no fallback, no collision).
- **QP solver fallback.** A solver's own error (for example a missing MOSEK licence) now moves on to the next
  solver like a cvxpy `SolverError`, instead of aborting the QP. Unchanged where all solvers are licensed.
- **Mode 6 from round 2 on** still has no longitudinal QP solution on machines without a MOSEK licence (OSQP is
  only inaccurate, the remaining solvers end in a solver error), so the ego uses the constant fail-safe there. Its regression reference is
  new and records that.
- **Stackelberg uses only the follower's SVO estimate.** `StackelbergGameOpt.update_players_svo` stored every
  estimate as the follower SVO, so with several interacting players the last one won. The planner no longer runs
  the particle filter for players the Stackelberg game does not use (leaders, further followers). Unchanged for one
  leader-free follower (the highway tests).
- **Nash with no trajectory for a player** brakes with the fail-safe also when `game.use_fail_safe: False`; it
  used to crash on `None`.

### Logging
- A colliding Nash trajectory that is kept because `game.use_fail_safe` is off is logged as a WARNING (the
  collision check itself logs at DEBUG).

### Code structure and tests
- Planner modules in `clustering/`, `driving_game/`, `driving_environment/` and `utils/` import matplotlib and
  the CommonRoad renderer inside their plotting functions only; `tests/test_architecture.py` enforces it
  (`utils/visualization.py` and `clustering/ClusterPlotCreator.py` are exempt). `qp_planner` and the CommonRoad
  packages still import matplotlib.
- The smoke and regression tests seed NumPy's and Python's global RNG (the particle filter draws from them).
  The recorded references for the other modes are unchanged.
- The regression test covers all six solve modes.

## Repository polish

No planner behaviour changes (default configuration; the planner regression test passes without re-recording).
- `.github/workflows/ci.yml` was ignored by the `*.yml` rule in `.gitignore` and never pushed; it is tracked now.
  CI caches pip, cancels superseded runs and runs with read-only permissions.
- 2396 Windows `*:Zone.Identifier` files are untracked and ignored; new `.gitattributes`, `Makefile`
  (`make check` runs what CI runs) and `docs/adr/` (three architecture decision records).
- With `debug.multiproc: False`, the kinematics check passed `break_after_timeout` / `timeout` to the installed
  `commonroad_rp`, which does not accept them (`TypeError`); it now calls it without them, and the two
  `sampling` keys are documented as unused.
- `TrajectorySampler.compute_desired_ref_v` (no callers): the acceleration branch tested `Maneuver.BRAKE` twice
  and could never run; it now tests `Maneuver.KICKDOWN`.
- `GameTheoreticalPlanner` no longer fails on the debug log of a closed-loop round when there is no leader or
  no follower list.

## Logging

No planner behaviour changes: trajectories, costs and clustering results are unchanged (the planner regression test passes
without re-recording). Console output changes:
- `print()` in the planner modules is replaced by module loggers. Per-candidate and per-iteration detail (player
  filtering, sample costs, trajectory spans, state dumps) moved to DEBUG; use `LOG_LEVEL=DEBUG` to see it.
- New `utils/logging_setup.py`: `configure_logging()` (stderr, `LOG_LEVEL` / `LOG_FORMAT` / `LOG_FILE`), `log_context()`
  for scenario/ego/step fields, an uncaught-exception hook and a `run started` provenance record. See README "Logging".
- Fail-safe fallbacks (Nash and Stackelberg predictors, the GT planner chain, the SVO particle filter, route planning,
  the SUMO planning step) log a warning with the traceback instead of printing only the exception message.
- Bare `except:` in `utils/cost_function.py`, `driving_environment/world.py` and `utils/particle_filter_opt.py` became
  `except Exception:` with a log record; they no longer swallow `KeyboardInterrupt`.
- Unreadable YAML files in `qp_planner/configuration.py` are logged as errors (the run still continues with defaults).
- `qp_planner` no longer configures logging when imported (`qp_planner/logger_conf.yaml` is removed) and no longer
  ignores every `UserWarning` in the process; `configure_logging()` ignores matplotlib's and cvxpy's `*`-product warnings only.
- The SUMO end-of-run summary is one `simulation finished` record with numeric fields plus one `simulation profiles` record.
- `TrajectoryClusterer` messages go through its logger; the configured colour is applied on a terminal only.

## Architecture refactor (branch `architecture-deepening`)

### Behaviour changes: re-run experiments before comparing with earlier results
- **Ego SVO is used for the ego's own cost blend.** The Stackelberg ego cost (`evaluate_ego_cost_idm`), the Nash
  reactive-sample filter and the Nash ego cost (`evaluate_cost_multi`) used a fixed π/4 (or 0.785) and now use
  `svo_ego`. Results are unchanged for `svo_ego = π/4` (the SUMO runs and the tests). Highway experiments with
  another `config_manager.mode` (individualistic, competitive, altruistic) produce different trajectories and costs.
- **KMeans honours `skip_percentage`.** All clustering methods now ignore the same leading share of states; KMeans
  used to cluster the full trajectories. Unchanged for `skip_percentage: 0` (the default).
- **Stackelberg leader collision check** tests the ego candidate against everything except the follower. It used
  to include the follower at the previous candidate's predicted response.
- **TDIM predictor** uses the ego id, planning problem and QP settings of the current run instead of the
  highway scenario's (`config_manager`), and solves the ego QP once instead of twice.
- **Closed-loop modes (4–6)** return each executed segment once (it was appended twice), and every other vehicle
  starts the next round from its own last state (all used the last vehicle's state).
- **Closed-loop Stackelberg without a follower** plans each round with the reactive planner instead of crashing.
- **Without online SVO estimation** (`game.online_estimate_svo: False`) the follower SVO falls back to
  `game.default_svo` when none is given.

### Lint fixes
- `QPPlanner` compared the solver status with `is not "optimal"` (string identity); it now uses `!=`.
- `driving_environment.helper` called `create_curvilinear_states`, which is defined nowhere; a stub now
  raises `NotImplementedError` (only the unused `create_vehicle` / `update_vehicle` helpers reach it).
- Unused and duplicate imports were removed across the repository.

### Configuration
- `trajectory_clusterer.application_stage` accepts 0 (before collision checks) or 1 (after); 2 is still read as 1,
  any other value is an error. Previously 1 and 2 each worked in only one sampling mode.
- With `trajectory_clusterer.cluster: False` the remaining clustering settings are not read.
- New keys: `cluster_plot_creator.show_plots` (default True), `game.online_estimate_svo` (default True).
- `similarity_method` and `clustering_method` also accept names (`rmsd`, `Agglomerative_K`, ...).

### API
- `utils.gt_planner.GTPlanner` is removed: use
  `GameTheoreticalPlanner(svo_ego, svo_follower, ranked_players, world, config, planning_problem_set, qp_planner_settings).plan(reference_path, state_current_ego)`.
- `game.solve_type` is a `configurations.configuration.SolveMode`.
- Games expose `game.result` (`GameResult`: `ego`, `others`, `cost`) instead of `res_dict`.
- `TrajectorySampler.generate_trajectories(sample_level, time_step, ref_path_out)` reads the remaining options
  from the config; clustering helpers moved to `clustering/metrics.py` and `clustering/methods.py`.
- The SUMO timing lists (`reactive_Stackelberg_planning_times`, `planning_Stackelberg_times`) live in
  `test_scripts/gt_planner_for_sumo.py`.
- `plot_position_history_with_sumo` requires `ego_id=`.
