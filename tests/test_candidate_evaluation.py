"""Tests for the candidate-evaluation helpers shared by the Stackelberg and Nash games."""

import copy
import math
from pathlib import Path

import numpy as np
import pytest
from commonroad.common.file_reader import CommonRoadFileReader

from configurations.configuration import SolveMode
from driving_game.candidate_evaluation import (
    collides,
    collision_checker,
    evaluated_candidates,
    svo_weighted_cost,
    without_obstacles,
)

SCENARIO = (
    Path(__file__).resolve().parents[1] / "scenarios" / "C-ZAM_Highway-2_1_T-1.xml"
)
DT = 0.1


@pytest.mark.parametrize(
    "svo, expected", [(0.0, 3.0), (math.pi / 2, 5.0), (math.pi / 4, 8.0 / math.sqrt(2))]
)
def test_svo_weighted_cost(svo, expected):
    assert svo_weighted_cost(svo, own_cost=3.0, others_cost=5.0) == pytest.approx(
        expected
    )


def test_all_candidates_evaluated_up_to_the_limit():
    assert evaluated_candidates(list("abc"), limit=3) == [(0, "a"), (1, "b"), (2, "c")]


def test_above_the_limit_only_odd_indices_are_evaluated():
    assert [i for i, _ in evaluated_candidates(list(range(7)), limit=5)] == [1, 3, 5]


def test_solve_mode_properties():
    assert (
        SolveMode(1).is_stackelberg
        and SolveMode(5).is_stackelberg
        and not SolveMode(2).is_stackelberg
    )
    assert {m for m in SolveMode if m.is_closed_loop} == {
        SolveMode(4),
        SolveMode(5),
        SolveMode(6),
    }
    assert {m for m in SolveMode if m.ego_uses_reactive_samples} == {
        SolveMode(3),
        SolveMode(4),
    }


@pytest.fixture(scope="module")
def scenario():
    scenario, _ = CommonRoadFileReader(str(SCENARIO)).open(lanelet_assignment=True)
    return scenario


def obstacle_states(obstacle):
    return copy.deepcopy(obstacle.prediction.trajectory.state_list)


def test_candidate_on_an_obstacles_path_collides(scenario):
    obstacle = scenario.dynamic_obstacles[0]
    checker = collision_checker(copy.deepcopy(scenario))
    assert collides(checker, obstacle_states(obstacle), obstacle.obstacle_shape, DT)


def test_far_away_candidate_does_not_collide(scenario):
    obstacle = scenario.dynamic_obstacles[0]
    states = obstacle_states(obstacle)
    for state in states:
        state.position = np.asarray(state.position) + np.array([0.0, 1000.0])
    assert not collides(
        collision_checker(copy.deepcopy(scenario)), states, obstacle.obstacle_shape, DT
    )


def test_checker_without_an_obstacle_ignores_it(scenario):
    """The Stackelberg leader check leaves out the follower, whose response is not known yet."""
    follower = scenario.obstacle_by_id(
        201
    )  # in this scenario only 201's own path touches 201
    states = obstacle_states(follower)
    assert collides(
        collision_checker(copy.deepcopy(scenario)), states, follower.obstacle_shape, DT
    )
    checker = collision_checker(without_obstacles(scenario, [follower.obstacle_id]))
    assert not collides(checker, states, follower.obstacle_shape, DT)
    assert (
        scenario.obstacle_by_id(follower.obstacle_id) is not None
    )  # the input scenario is untouched
