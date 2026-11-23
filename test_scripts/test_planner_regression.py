"""
Behavioural regression test: the ego trajectory each solve mode plans on the highway scenario must
match the recorded reference in data/planner_ego_reference.json.

Only the ego trajectory is compared. The smoke-test setUp seeds the global RNG that the
particle-filter SVO estimate draws from. After an intended behaviour change, re-record the reference with

    UPDATE_PLANNER_REFERENCE=1 python -m pytest test_scripts/test_planner_regression.py

and note the change in CHANGELOG.md.
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from configurations.configuration import SolveMode
from test_scripts import (
    test as smoke,  # module import keeps pytest from collecting the smoke tests twice
)

REFERENCE = Path(__file__).resolve().parent / "data" / "planner_ego_reference.json"
UPDATE = os.environ.get("UPDATE_PLANNER_REFERENCE") == "1"
ATOL = 1e-3  # metres; allows for solver round-off across machines
# Modes whose closed loop amplifies floating-point differences between the conda environment the
# reference was recorded in and CI's pip environment: a near-tied candidate flips and the trajectory
# drifts (NASH_CLOSED_LOOP: up to 0.84 m on GitHub Actions). They run locally only.
MACHINE_DEPENDENT = {"NASH_CLOSED_LOOP"}
IN_CI = os.environ.get("CI") == "true"  # set by GitHub Actions


def ego_positions(ego):
    """open loop: one Trajectory -> [[x, y], ...]; closed loop: list of state-list segments -> list of those"""
    if hasattr(ego, "state_list"):
        return [np.asarray(s.position, dtype=float).tolist() for s in ego.state_list]
    return [
        [np.asarray(s.position, dtype=float).tolist() for s in segment]
        for segment in ego
    ]


def plan(mode: SolveMode):
    case = smoke.GTPlannerTest("test_open_loop_Stackelberg_game_planner")
    case.setUp()
    ego, _ = case.plan(mode, time_steps_computation=50 if mode.is_closed_loop else None)
    return ego_positions(ego)


MODES = [
    SolveMode.STACKELBERG,
    SolveMode.NASH_QP,
    SolveMode.NASH_REACTIVE,
    SolveMode.NASH_CLOSED_LOOP,
    SolveMode.STACKELBERG_CLOSED_LOOP,
    # from round 2 on the ego QP has no solution without a MOSEK licence and the ego falls back
    # to the constant fail-safe; the reference records that (see CHANGELOG.md)
    SolveMode.NASH_CLOSED_LOOP_QP,
]


@pytest.mark.parametrize("mode", MODES, ids=lambda m: m.name)
def test_ego_trajectory_matches_reference(mode):
    if IN_CI and mode.name in MACHINE_DEPENDENT:
        pytest.skip(f"{mode.name} depends on the numeric environment; run it locally")
    actual = plan(mode)
    if UPDATE:
        reference = json.loads(REFERENCE.read_text()) if REFERENCE.exists() else {}
        reference[mode.name] = actual
        REFERENCE.parent.mkdir(exist_ok=True)
        REFERENCE.write_text(json.dumps(reference, indent=1))
        pytest.skip("reference updated")
    expected = json.loads(REFERENCE.read_text())[mode.name]
    np.testing.assert_allclose(np.array(actual), np.array(expected), atol=ATOL)
