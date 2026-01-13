import numpy as np
from commonroad.geometry.shape import Rectangle
from commonroad.prediction.prediction import TrajectoryPrediction
from commonroad.scenario.scenario import Scenario
from commonroad.scenario.state import CustomState
from commonroad.scenario.trajectory import Trajectory

from configurations.configuration import Configuration
from utils.utilities import update_lanelet_assignment


def generate_prediction(obs, scenario: Scenario, config: Configuration):
    """
    Generate prediction for all vehicles in the scenario.
    :param scenario: given scenario
    :param config: configuration
    :return:
    """
    if obs is None:
        return
    if obs.prediction is not None:
        return

    dt = config.planning.dt if config.planning.dt is not None else 0.1
    horizon_steps = config.planning.time_steps_computation

    init_state = obs.initial_state
    x0, y0 = init_state.position
    o0 = init_state.orientation
    v0 = init_state.velocity
    a0 = init_state.acceleration

    state_list = []
    first_state = CustomState(
        position=np.array([x0, y0]),
        orientation=o0,
        velocity=v0,
        acceleration=a0,
        time_step=0,
    )
    state_list.append(first_state)

    cur_x, cur_y = x0, y0
    cur_v = v0
    cur_a = a0
    cur_ori = o0
    # predict the future states with constant acceleration model
    for i in range(1, horizon_steps + 1):
        new_v = cur_v + cur_a * dt
        new_x = cur_x + cur_v * dt * np.cos(cur_ori)
        new_y = cur_y + cur_v * dt * np.sin(cur_ori)
        if new_v < 0.0:
            new_v = 0.0

        new_state = CustomState(
            position=np.array([new_x, new_y]),
            orientation=cur_ori,
            velocity=new_v,
            acceleration=cur_a,
            time_step=i,
        )
        state_list.append(new_state)

        cur_x, cur_y = new_x, new_y
        cur_v = new_v

        generated_trajectory = Trajectory(0, state_list)

        shape = obs.obstacle_shape
        if shape is None:
            shape = Rectangle(width=1.8, length=4.3)

        # update the lanelet assignment
        center_assign, shape_assign = update_lanelet_assignment(
            state_list, scenario, shape
        )
        new_prediction = TrajectoryPrediction(
            trajectory=generated_trajectory,
            shape=shape,
            center_lanelet_assignment=center_assign,
            shape_lanelet_assignment=shape_assign,
        )
        obs.prediction = new_prediction
        scenario.assign_obstacles_to_lanelets(
            time_steps=range(0, horizon_steps + 1), obstacle_ids={obs.obstacle_id}
        )
