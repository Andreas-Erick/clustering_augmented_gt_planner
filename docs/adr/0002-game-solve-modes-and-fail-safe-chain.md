# ADR-0002: Six solve modes behind one planner, with a fail-safe chain

- Status: Accepted
- Date: 2026-11-24

## Context
The thesis compares Stackelberg (leader-follower) and Nash games,
open loop and closed loop (MPC-IBR), and two ways of planning the ego
best response: picking from reactive-planner samples or solving a QP.
All of them must run on the same scenarios, under the same SUMO
loop, and every planning step must return a drivable trajectory
even when a game or a predictor fails.

## Options considered
1. **One script per game variant.** Simple, but the scenario setup,
   player selection and SVO estimation would be duplicated six
   times and drift apart.
2. **One planner class with a mode switch** that builds the right
   game and shares everything else.
3. **A plugin registry of game classes.** More extensible, but the
   modes share closed-loop round logic and predictor wiring that a
   uniform plugin interface would not capture well.

## Decision
Option 2. `utils/game_theoretical_planner.py`
(`GameTheoreticalPlanner.plan`) reads `game.solve_type`, a
`configurations.configuration.SolveMode` (1-6), and builds the game.
Both games share the candidate evaluation in
`driving_game/candidate_evaluation.py`, whose cost blends the
player's own and the others' cost by SVO:
`cos(svo) * own + sin(svo) * others`.

Failure handling is a fixed chain:
- a predictor failure falls back to a constant-velocity prediction
  (`stackelberg_game.py`, `nash_game.py`);
- no feasible candidate falls back to braking;
- the reactive planner falls back to constant velocity, then brake.

Each fallback is logged as a warning with the traceback.

## Consequences
- Adding a solve mode touches the `SolveMode` enum, the dispatch in
  `plan()` and the game construction; it is not a one-file change.
- The Stackelberg game supports one leader and one follower, and
  only the follower's SVO is estimated and used.
- The SUMO loop never stops on a planner error, which keeps batch
  runs going but can hide failures. The warnings in the log (see
  README "Logging") are the record of how often a fallback ran.
- With `game.use_fail_safe: False` (the default), a colliding Nash
  plan is kept and logged as a warning; a player without any
  trajectory always brakes.
- The fallbacks hid a bug for a long time: the ego QP of modes 2
  and 6 failed on every call (see `CHANGELOG.md`). When a mode
  starts to fall back on every step, treat it as a bug.
