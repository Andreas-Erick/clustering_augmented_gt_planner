import math

from commonroad.geometry.shape import Rectangle
from commonroad.scenario.obstacle import DynamicObstacle, ObstacleType

from scenarios.edit_scenario import add_dynamic_obstacle
from utils.generate_prediction import generate_prediction


def pp_to_dynamic_obstacle(
    scenario,
    planning_problem,
    obstacle_id,
    config=None,
    shape=None,
):
    """
    Convert a planning problem to a dynamic obstacle.
    """
    for obs in scenario.dynamic_obstacles:
        if obs.obstacle_id == obstacle_id:
            return
    if shape is None:
        shape = Rectangle(width=1.8, length=4.3)
    init_state = planning_problem.initial_state

    dynamic_obstacle = DynamicObstacle(
        obstacle_id=obstacle_id,
        obstacle_shape=shape,
        initial_state=init_state,
        obstacle_type=ObstacleType.CAR,
        prediction=None,
    )
    scenario._dynamic_obstacles[dynamic_obstacle.obstacle_id] = dynamic_obstacle
    scenario.assign_obstacles_to_lanelets()
    scenario._id_set.add(dynamic_obstacle.obstacle_id)
