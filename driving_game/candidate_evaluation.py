"""
Shared steps for evaluating an ego candidate trajectory in the Stackelberg and Nash games:
turning a sampled trajectory into states, placing it in the world, collision checking it,
and blending egoistic and courteous costs by social value orientation (SVO).
"""

import copy
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from commonroad.scenario.scenario import Scenario
from commonroad.scenario.trajectory import Trajectory
from commonroad_dc.collision.collision_detection.pycrcc_collision_dispatch import (
    create_collision_checker,
    create_collision_object,
)

from utils.utilities import (
    convert_sample_to_state_list,
    convert_sample_to_state_list_with_sumo,
    update_prediction,
)
from utils.vehicle_update import transfer_state_list_to_prediction, update_ego_vehicle

# above this many ego candidates, only every second one (odd indices) is evaluated
MAX_EVALUATED_CANDIDATES = 30


@dataclass
class GameResult:
    """Outcome of one game solve. `ego` is None if no candidate was feasible."""

    ego: Optional[Trajectory] = None
    others: Dict[int, Trajectory] = field(
        default_factory=dict
    )  # obstacle id -> predicted trajectory
    cost: Optional[float] = None


def svo_weighted_cost(svo: float, own_cost: float, others_cost: float) -> float:
    """cos(svo) * egoistic cost + sin(svo) * courteous cost (svo = pi/4: cooperative)."""
    return math.cos(svo) * own_cost + math.sin(svo) * others_cost


def evaluated_candidates(
    traj_set: Sequence, limit: int = MAX_EVALUATED_CANDIDATES
) -> List[Tuple[int, object]]:
    """(index, trajectory) pairs to evaluate; above `limit` candidates even indices are skipped."""
    if len(traj_set) > limit:
        return [(i, t) for i, t in enumerate(traj_set) if i % 2 == 1]
    return list(enumerate(traj_set))


def candidate_states(trajectory, player, config, state_current_ego) -> list:
    """Sampled trajectory -> state list starting at the player's sample start time."""
    if config.game.with_sumo:
        return convert_sample_to_state_list_with_sumo(
            trajectory=trajectory,
            config=config,
            initial_time_step=player.sample_start_time,
            x0_yaw_rate=state_current_ego.yaw_rate,
            dt=config.planning.dt,
        )
    return convert_sample_to_state_list(
        trajectory,
        player.wheelbase,
        initial_timestep=player.sample_start_time,
        original_traj=[],
    )


def place_in_world(world, vehicle_id, states, dt):
    """Make `states` the trajectory of `vehicle_id` in the world (used by the cost functions)."""
    update_ego_vehicle(
        world.road_network, world.vehicle_by_id(vehicle_id), states, 0, dt
    )


def without_obstacles(scenario: Scenario, obstacle_ids) -> Scenario:
    """Copy of `scenario` with the given obstacles removed (missing ids are ignored)."""
    reduced = copy.deepcopy(scenario)
    for obstacle_id in obstacle_ids:
        obstacle = reduced.obstacle_by_id(obstacle_id)
        if obstacle is not None:
            reduced.remove_obstacle(obstacle)
    return reduced


def collision_checker(
    scenario: Scenario, predictions: Optional[Dict[int, list]] = None
):
    """
    Collision checker for `scenario` after replacing the predictions of the given obstacles.
    Note: the obstacles in `scenario` are updated in place, and `update_prediction` prepends the
    first state to each passed state list.
    """
    for obstacle_id, states in (predictions or {}).items():
        if states is not None:
            update_prediction(obstacle_id, scenario, states)
    return create_collision_checker(scenario)


def collides(checker, ego_states, ego_shape, dt) -> bool:
    """True if the ego state list collides with anything in `checker`."""
    return checker.collide(
        create_collision_object(
            transfer_state_list_to_prediction(ego_states, ego_shape, dt)
        )
    )
