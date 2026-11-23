# ADR-0003: Regression test on recorded ego trajectories

- Status: Accepted
- Date: 2026-11-24

## Context
The code base was refactored heavily (see `CHANGELOG.md`,
"Architecture refactor") while thesis results had to stay
comparable. The smoke tests in `test_scripts/test.py` only check
that each solve mode returns a trajectory, so a refactor could
silently change what the planner does.

## Options considered
1. **Unit tests per module only.** Fast, but they do not show that
   the modules still produce the same plan together.
2. **Re-run the SUMO batch and compare pass rates.** Closest to the
   experiments, but it takes hours and a changed pass rate does not
   say which step changed.
3. **Golden-file test:** record the planned ego trajectory of each
   solve mode on the highway scenario and compare against it.

## Decision
Option 3, next to the unit tests.
`test_scripts/test_planner_regression.py` compares the ego positions
of each solve mode with `test_scripts/data/planner_ego_reference.json`
within `ATOL = 1e-3` m. After an intended behaviour change the
reference is re-recorded with

```bash
UPDATE_PLANNER_REFERENCE=1 python -m pytest \
  test_scripts/test_planner_regression.py
```

and the change is listed in `CHANGELOG.md`. CI runs the test on
every push and pull request.

## Consequences
- Only the ego trajectory is compared. The tests seed the global
  RNG that the particle-filter SVO estimate draws from.
- All six solve modes are covered. The mode 6 reference includes
  fail-safe steps on machines without a MOSEK licence, so it may
  differ on a machine with one.
- A reference can pin a broken result: the `NASH_QP` reference
  recorded the fail-safe fallback of a crashing QP until it was
  fixed. Check the log for fallback warnings before re-recording.
- The tolerance absorbs solver round-off across machines; a change
  smaller than 1 mm is not detected.
- The closed loop can amplify floating-point differences between
  environments: on GitHub Actions (pip) `NASH_CLOSED_LOOP` drifts by
  up to 0.84 m from the reference recorded in the conda environment.
  CI skips that mode (`MACHINE_DEPENDENT` in the test); run the full
  test locally before re-recording or merging planner changes.
- Re-recording is a deliberate step, so it cannot be done by
  accident, but a careless re-record would also accept a bug.
