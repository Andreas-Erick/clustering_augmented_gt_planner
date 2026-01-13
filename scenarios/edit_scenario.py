import glob
import math
import multiprocessing
import os
import sys
import time
from copy import deepcopy
from multiprocessing.context import Process

import commonroad_dc.pycrcc as pycrcc

# third party
import numpy as np

# commonroad-io
from commonroad.common.file_reader import CommonRoadFileReader
from commonroad.common.file_writer import CommonRoadFileWriter, OverwriteExistingFile
from commonroad.common.util import AngleInterval, Interval
from commonroad.geometry.shape import Rectangle
from commonroad.planning.goal import GoalRegion
from commonroad.planning.planning_problem import PlanningProblem
from commonroad.prediction.prediction import TrajectoryPrediction
from commonroad.scenario.obstacle import ObstacleType
from commonroad.scenario.scenario import DynamicObstacle, Scenario, Tag
from commonroad.scenario.state import (
    CustomState,
    ExtendedPMState,
    InitialState,
    KSState,
)
from commonroad.scenario.trajectory import State, Trajectory
from commonroad.visualization.mp_renderer import MPRenderer
from commonroad_dc.geometry.util import (
    compute_curvature_from_polyline,
    compute_orientation_from_polyline,
    compute_pathlength_from_polyline,
)
from commonroad_dc.pycrccosy import CurvilinearCoordinateSystem

# commonroad-route-planner
from commonroad_route_planner.route_planner import RoutePlanner
from matplotlib import pyplot as plt

from utils.data_structure import CartesianState
from utils.utilities import update_lanelet_assignment


def generate_planning_problem(
    scenario: Scenario,
    curv_sys,
    vehicle_id,
    curv_goal_center,
    problem_id,
    goal_size,
    end_time,
):
    vehicle = scenario.obstacle_by_id(vehicle_id)
    goal_center = curv_sys.convert_to_cartesian_coords(
        curv_goal_center[0], curv_goal_center[1]
    )
    goal_pos = Rectangle(goal_size[0], goal_size[1], center=goal_center, orientation=0)
    goal_state = KSState(
        time_step=Interval(0, end_time),
        position=goal_pos,
        orientation=AngleInterval(-np.pi / 10, np.pi / 10),
        velocity=Interval(0, 30),
    )
    initial_position = vehicle.initial_state.position
    initial_orientation = vehicle.initial_state.orientation
    ini_state = InitialState(
        position=initial_position,
        velocity=vehicle.initial_state.velocity,
        acceleration=0,
        orientation=initial_orientation,
        yaw_rate=0,
        time_step=0,
        slip_angle=0,
    )
    Goal_region = GoalRegion([goal_state])
    planning_problem = PlanningProblem(problem_id, ini_state, Goal_region)
    return planning_problem


def add_dynamic_obstacle(
    curv_sys: CurvilinearCoordinateSystem,
    scenario: Scenario,
    velocity,
    position: np.ndarray,
    reference,
    prediction_length,
    id,
):
    orientations = compute_orientation_from_polyline(reference)
    ref_pos = compute_pathlength_from_polyline(reference)
    ini_orientation = find_orientation_by_position(
        position, orientations, ref_pos, curv_sys
    )
    dynamic_obstacle_first_state = CustomState(
        position=position,
        velocity=velocity,
        orientation=ini_orientation,
        time_step=0,
        acceleration=0,
    )
    dynamic_obstacle_initial_state = InitialState(
        position=position,
        velocity=velocity,
        orientation=ini_orientation,
        time_step=0,
        acceleration=0,
    )
    ini_curve_position = curv_sys.convert_to_curvilinear_coords(
        position[0], position[1]
    )
    state_list = [dynamic_obstacle_first_state]
    for i in range(1, prediction_length + 1):
        # compute new position
        new_position = curv_sys.convert_to_cartesian_coords(
            ini_curve_position[0] + scenario.dt * i * velocity, ini_curve_position[1]
        )
        new_orientation = find_orientation_by_position(
            new_position, orientations, ref_pos, curv_sys
        )
        # create new state

        new_state = CustomState(
            position=new_position,
            velocity=velocity,
            orientation=new_orientation,
            time_step=i,
            acceleration=0,
        )
        # add new state to state_list
        state_list.append(new_state)
    # create the trajectory of the obstacle, starting at time step 1
    dynamic_obstacle_trajectory = Trajectory(0, state_list)
    # create the prediction using the trajectory and the shape of the obstacle
    dynamic_obstacle_shape = Rectangle(width=1.8, length=4.3)
    center_assign, shape_assign = update_lanelet_assignment(
        state_list, scenario, dynamic_obstacle_shape
    )
    ini_center_assign, ini_shape_assign = update_lanelet_assignment(
        [dynamic_obstacle_first_state], scenario, dynamic_obstacle_shape
    )
    dynamic_obstacle_prediction = TrajectoryPrediction(
        dynamic_obstacle_trajectory,
        dynamic_obstacle_shape,
        center_lanelet_assignment=center_assign,
        shape_lanelet_assignment=shape_assign,
    )
    # generate the dynamic obstacle according to the specification
    dynamic_obstacle_id = id
    dynamic_obstacle_type = ObstacleType.CAR
    dynamic_obstacle = DynamicObstacle(
        dynamic_obstacle_id,
        dynamic_obstacle_type,
        dynamic_obstacle_shape,
        dynamic_obstacle_initial_state,
        dynamic_obstacle_prediction,
        initial_center_lanelet_ids=ini_center_assign[0],
        initial_shape_lanelet_ids=ini_shape_assign[0],
        ini_shape_assign=ini_shape_assign[0],
    )
    # add dynamic obstacle to the scenario
    scenario.add_objects(dynamic_obstacle)


def add_dynamic_obstacle_PM(
    curv_sys: CurvilinearCoordinateSystem,
    scenario: Scenario,
    velocity,
    position: np.ndarray,
    reference,
    prediction_length,
    id,
):
    orientations = compute_orientation_from_polyline(reference)
    ref_pos = compute_pathlength_from_polyline(reference)
    ini_orientation = find_orientation_by_position(
        position, orientations, ref_pos, curv_sys
    )
    dynamic_obstacle_first_state = CustomState(
        position=position,
        velocity=velocity,
        orientation=ini_orientation,
        time_step=0,
        acceleration=0,
    )
    dynamic_obstacle_initial_state = InitialState(
        position=position,
        velocity=velocity,
        orientation=ini_orientation,
        time_step=0,
        acceleration=0,
    )
    ini_curve_position = curv_sys.convert_to_curvilinear_coords(
        position[0], position[1]
    )
    state_list = [dynamic_obstacle_first_state]
    for i in range(1, prediction_length + 1):
        # compute new position
        new_position = curv_sys.convert_to_cartesian_coords(
            ini_curve_position[0] + scenario.dt * i * velocity, ini_curve_position[1]
        )
        new_orientation = find_orientation_by_position(
            new_position, orientations, ref_pos, curv_sys
        )
        # create new state

        new_state = ExtendedPMState(
            position=new_position,
            velocity=velocity,
            orientation=new_orientation,
            time_step=i,
            acceleration=0,
        )
        # add new state to state_list
        state_list.append(new_state)
    # create the trajectory of the obstacle, starting at time step 1
    dynamic_obstacle_trajectory = Trajectory(0, state_list)
    # create the prediction using the trajectory and the shape of the obstacle
    dynamic_obstacle_shape = Rectangle(width=1.8, length=4.3)
    center_assign, shape_assign = update_lanelet_assignment(
        state_list, scenario, dynamic_obstacle_shape
    )
    ini_center_assign, ini_shape_assign = update_lanelet_assignment(
        [dynamic_obstacle_first_state], scenario, dynamic_obstacle_shape
    )
    dynamic_obstacle_prediction = TrajectoryPrediction(
        dynamic_obstacle_trajectory,
        dynamic_obstacle_shape,
        center_lanelet_assignment=center_assign,
        shape_lanelet_assignment=shape_assign,
    )
    # generate the dynamic obstacle according to the specification
    dynamic_obstacle_id = id
    dynamic_obstacle_type = ObstacleType.CAR
    dynamic_obstacle = DynamicObstacle(
        dynamic_obstacle_id,
        dynamic_obstacle_type,
        dynamic_obstacle_shape,
        dynamic_obstacle_initial_state,
        dynamic_obstacle_prediction,
        initial_center_lanelet_ids=ini_center_assign[0],
        initial_shape_lanelet_ids=ini_shape_assign[0],
        ini_shape_assign=ini_shape_assign[0],
    )
    # add dynamic obstacle to the scenario
    scenario.add_objects(dynamic_obstacle)


def find_orientation_by_position(position, orientations, ref_pos, curv_sys):
    s = curv_sys.convert_to_curvilinear_coords(position[0], position[1])[0]
    orientation = np.interp(s, ref_pos, orientations)
    return orientation
