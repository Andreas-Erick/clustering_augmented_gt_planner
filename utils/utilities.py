import copy
import math
import warnings
from typing import List, Tuple, Union

import commonroad_rp.trajectories as trajectories
import numpy as np
from commonroad.geometry.shape import Rectangle
from commonroad.scenario.obstacle import ObstacleType, TrajectoryPrediction
from commonroad.scenario.scenario import DynamicObstacle, Scenario
from commonroad.scenario.state import PMState
from commonroad.scenario.trajectory import State, Trajectory
from commonroad_crime.measure import TTR
from commonroad_dc.geometry.util import (
    compute_orientation_from_polyline,
    compute_pathlength_from_polyline,
)
from commonroad_dc.pycrccosy import CurvilinearCoordinateSystem
from commonroad_rp.state import ReactivePlannerState
from commonroad_rp.trajectories import TrajectorySample
from scipy import interpolate

from driving_environment.vehicle import Vehicle
from driving_environment.world import World
from utils.data_structure import CartesianState, CurvState, Observation

###########################
# class planner
###########################


def calculate_safe_distance(v_follow, v_lead, a_min_lead, a_min_follow, t_react_follow):
    d_safe = (
        (v_lead**2) / (-2 * np.abs(a_min_lead))
        - (v_follow**2) / (-2 * np.abs(a_min_follow))
        + v_follow * t_react_follow
    )

    return max(d_safe, 2.0)


def convert_sample_to_trajectory(
    sample: trajectories.TrajectorySample,
    wheelbase,
    initial_timestep=0,
    initial_yaw_rate=0,
    dt=0.1,
    original_traj=None,
) -> Trajectory:
    cart_list = convert_sample_to_state_list(
        sample,
        wheelbase,
        initial_timestep=initial_timestep,
        initial_yaw_rate=initial_yaw_rate,
        dt=dt,
        original_traj=original_traj,
    )
    # make Cartesian Trajectory
    cartTraj = Trajectory(cart_list[0].time_step, cart_list)
    shift_orientation(cartTraj)
    return cartTraj


def shift_orientation(
    trajectory: Trajectory, interval_start=-np.pi, interval_end=np.pi
):
    for state in trajectory.state_list:
        while state.orientation < interval_start:
            state.orientation += 2 * np.pi
        while state.orientation > interval_end:
            state.orientation -= 2 * np.pi
    return trajectory


def min_cost_dict(input_list, key):
    """
    A function to select the result dictionary with the minimum cost.
    :param input_list: list of result dictionaries
    :param key: the entry the comparison based on
    :return: the best result dictionary
    """
    if not input_list:
        return None
    min_score = input_list[0][key]
    min_score_dict = input_list[0]
    for item in input_list:
        score = item.get(key, 0)
        if score < min_score:
            min_score = score
            min_score_dict = item
    return min_score_dict


def convert_traj_to_ego_vehicle(
    shape,
    initial_state,
    cr_trajectory: Trajectory,
    vehicle_id,
    center_lanelet_assignment: dict,
    shape_lanelet_assignment: dict,
) -> DynamicObstacle:
    """
    Converts trajectory object to CommonRoad obstacle with specified width and length
    :param width: The width of the ego vehicle
    :param length: The length of the ego vehicle
    :param vehicle_id: ID of ego vehicle
    :return: The CommonRoad DynamicObstacle object containing the current trajectory
    """
    # get trajectory
    pred = TrajectoryPrediction(cr_trajectory, shape)
    pred.shape_lanelet_assignment = shape_lanelet_assignment
    pred.center_lanelet_assignment = center_lanelet_assignment
    # create new object
    ego = DynamicObstacle(
        obstacle_id=vehicle_id,
        obstacle_type=ObstacleType.CAR,
        prediction=pred,
        obstacle_shape=shape,
        initial_state=initial_state,
    )
    return ego


def convert_sample_to_state_list(
    sample: trajectories.TrajectorySample,
    wheelbase,
    maneuver=None,
    initial_timestep=0,
    initial_yaw_rate=0,
    dt=0.1,
    original_traj=None,
) -> List[State]:
    """
    convert a trajectory sample to list of states.
    """
    if initial_timestep > 0:
        if original_traj is None:
            raise ValueError("Initial time step is not 0, need original trajectory")
        cart_list = [
            CartesianState(
                position=state.position,
                velocity=state.velocity,
                time_step=state.time_step,
                acceleration=state.acceleration,
                orientation=state.orientation,
                yaw_rate=0,
                steering_angle=0,
            )
            for state in original_traj[0:initial_timestep]
        ]

    else:
        cart_list = []

    prev_acc = None
    for i in range(sample.length()):
        # create Cartesian state
        cart_states = dict()
        cart_states["time_step"] = initial_timestep + i
        cart_states["position"] = np.array(
            [sample.cartesian.x[i], sample.cartesian.y[i]]
        )
        cart_states["velocity"] = sample.cartesian.v[i]
        cart_states["acceleration"] = sample.cartesian.a[i]
        cart_states["orientation"] = sample.cartesian.theta[i]
        if i > 0:
            cart_states["yaw_rate"] = (
                sample.cartesian.theta[i] - sample.cartesian.theta[i - 1]
            ) / dt
        else:
            cart_states["yaw_rate"] = initial_yaw_rate
        cart_states["steering_angle"] = np.arctan2(
            wheelbase * cart_states["yaw_rate"], cart_states["velocity"]
        )

        # if i == 0:
        #     jerk_val = 0.0
        # else:
        #     jerk_val = (cart_states["acceleration"] - prev_acc) / dt

        # prev_acc = cart_states["acceleration"]

        new_state = CartesianState(**cart_states)
        # new_state.jerk = jerk_val

        cart_list.append(new_state)
    return cart_list


def find_target_lane(scenario: Scenario, initial_state, direction=None):
    """
    Construct Road_Bounds, reference path and create a curvilinear coordinate system;
    """
    init_lanelet_id = scenario.lanelet_network.find_lanelet_by_position(
        [initial_state.position]
    )[0][-1]
    init_lanelet = scenario.lanelet_network.find_lanelet_by_id(init_lanelet_id)
    target_lanelet_ids = []
    if direction == "left":
        # print("ini id is: ", init_lanelet_id)
        if (
            scenario.lanelet_network.find_lanelet_by_id(
                init_lanelet_id
            ).adj_left_same_direction
            and scenario.lanelet_network.find_lanelet_by_id(init_lanelet_id).adj_left
        ):
            target_lanelet_id = scenario.lanelet_network.find_lanelet_by_id(
                init_lanelet_id
            ).adj_left
            target_lanelet = scenario.lanelet_network.find_lanelet_by_id(
                target_lanelet_id
            )

        else:
            warnings.warn("lane change is impossible, stay in current lane")
            target_lanelet_id = init_lanelet_id
            target_lanelet = init_lanelet

    elif direction == "right":
        if (
            scenario.lanelet_network.find_lanelet_by_id(
                init_lanelet_id
            ).adj_right_same_direction
            and scenario.lanelet_network.find_lanelet_by_id(init_lanelet_id).adj_right
        ):
            target_lanelet_id = scenario.lanelet_network.find_lanelet_by_id(
                init_lanelet_id
            ).adj_right
            target_lanelet = scenario.lanelet_network.find_lanelet_by_id(
                target_lanelet_id
            )
        else:
            warnings.warn("lane change is impossible, stay in current lane")
            target_lanelet_id = init_lanelet_id
            target_lanelet = init_lanelet
    else:
        target_lanelet_id = init_lanelet_id
        target_lanelet = init_lanelet
    assert target_lanelet is not None, "cannot find target lane"
    target_lanelet_ids.append(target_lanelet_id)
    while target_lanelet.predecessor:
        target_lanelet = scenario.lanelet_network.find_lanelet_by_id(
            target_lanelet.predecessor[0]
        )
    # Use center lane as target lane
    ref_path = target_lanelet.center_vertices
    while target_lanelet.successor:
        lanelet_id = target_lanelet.successor[0]
        target_lanelet_ids.append(lanelet_id)
        target_lanelet = scenario.lanelet_network.find_lanelet_by_id(lanelet_id)
        ref_path = np.vstack((ref_path, target_lanelet.center_vertices[1:]))

    ref_path = interpolate_curve(ref_path, 300)

    # ref_path[:, 1] += 0.5
    return ref_path, target_lanelet_ids


def interpolate_curve(reference, N):
    x_values, y_values = reference[:, 0], reference[:, 1]
    x_interp = np.linspace(x_values[0], x_values[-1], N)
    y_interp = np.interp(x_interp, x_values, y_values)
    reference = np.column_stack((x_interp, y_interp))
    return reference


def repair_ref_path(ref_path, tolerance=1):
    """
    Fix the reference path by interpolation. To solve "projection out of domain" error.
    """
    m = len(ref_path) - 1
    for i in range(m):
        if np.absolute(ref_path[i + 1][0] - ref_path[i][0]) > tolerance:
            x = np.array([ref_path[i][0], ref_path[i + 1][0]])
            y = np.array([ref_path[i][1], ref_path[i + 1][1]])
            f = interpolate.interp1d(x, y)
            x_new = np.arange(ref_path[i][0], ref_path[i + 1][0], tolerance)
            y_new = f(x_new)
            points_new = np.vstack((x_new.T, y_new.T)).T
            ref_path = np.vstack((ref_path, points_new[1:]))
    ref_path.sort(0)
    return ref_path


def build_curv_coordinate(vehicle_id: int, scenario: Scenario):
    # build curve coordinate
    vehicle = scenario.obstacle_by_id(vehicle_id)
    initial_lanlet_id = list(vehicle.initial_center_lanelet_ids)[0]
    reference_lanelet = scenario.lanelet_network.find_lanelet_by_id(initial_lanlet_id)
    reference = scenario.lanelet_network.find_lanelet_by_id(
        initial_lanlet_id
    ).center_vertices
    while reference_lanelet.successor:
        lanelet_id = reference_lanelet.successor[0]
        reference_lanelet = scenario.lanelet_network.find_lanelet_by_id(lanelet_id)
        reference = np.vstack((reference, reference_lanelet.center_vertices[1:]))
    return CurvilinearCoordinateSystem(reference, 50, 0.1, 0.1)


def find_merged_lanelet_timestep(
    scenario, vehicle: Union[Vehicle, DynamicObstacle], state: State
):
    if isinstance(vehicle, Vehicle):
        shape = vehicle.shape
    elif isinstance(vehicle, DynamicObstacle):
        shape = vehicle.obstacle_shape
    else:
        shape = None
    cur_shape = Rectangle(shape.length, shape.width, state.position, state.orientation)
    cur_lanlets = scenario.lanelet_network.find_lanelet_by_shape(cur_shape)
    merged_lanlets = cur_lanlets
    for l in cur_lanlets:
        lanelet = scenario.lanelet_network.find_lanelet_by_id(l)
        successors = lanelet.find_lanelet_successors_in_range(
            scenario.lanelet_network, 200
        )
        if not successors:
            continue
        else:
            merged_lanlets += successors[0]
    return list(set(merged_lanlets))


def convert_to_curv_state(
    state: CartesianState, curv_sys: CurvilinearCoordinateSystem
) -> CurvState:
    curv_state = CurvState()
    orientation_ref = compute_orientation_from_polyline(
        np.array(curv_sys.reference_path())
    )
    length_ref = compute_pathlength_from_polyline(np.array(curv_sys.reference_path()))
    x, y = state.position
    o = state.orientation
    v = state.velocity
    a = state.acceleration
    curv_state.s, curv_state.d = curv_sys.convert_to_curvilinear_coords(x, y)
    o_ref = np.interp(curv_state.s, length_ref, orientation_ref)
    curv_state.o_ref = o_ref
    curv_state.s_dot = v * np.cos(o - o_ref)
    curv_state.d_dot = v * np.sin(o - o_ref)
    curv_state.d_dot_dot = a * np.sin(o - o_ref)
    curv_state.s_dot_dot = a * np.cos(o - o_ref)
    curv_state.time_step = state.time_step
    return curv_state


def convert_to_cart_state(
    curv_state: CurvState, curv_sys: CurvilinearCoordinateSystem
) -> CartesianState:
    # generate cartesian state list
    v_cart = np.sqrt(curv_state.s_dot**2 + curv_state.d_dot**2)
    # new position in Cartesian coordinate system
    x_cart, y_cart = curv_sys.convert_to_cartesian_coords(curv_state.s, curv_state.d)
    position_cart = np.array([x_cart, y_cart])
    o_cart = np.arctan(curv_state.d_dot / curv_state.s_dot)
    a_cart = curv_state.s_dot_dot / np.cos(o_cart - curv_state.o_ref)
    # steers towards the centerline
    cart_state = CartesianState(
        position=position_cart,
        orientation=o_cart,
        velocity=v_cart,
        acceleration=a_cart,
        time_step=curv_state.time_step,
    )
    return cart_state


def create_real_obs(obs_id, scenario: Scenario, new_states, initial_state=None):
    if new_states[0].time_step == 0:
        initial_state = new_states[0]
    else:
        assert initial_state is not None, "initial state is needed"
        new_states.insert(0, initial_state)
    obs = scenario.obstacle_by_id(obs_id)
    obs_shape = obs.obstacle_shape
    new_traj = shift_orientation(Trajectory(0, new_states))
    center_assignment, shape_assignment = update_lanelet_assignment(
        new_states, scenario, obs.obstacle_shape
    )
    new_obs = convert_traj_to_ego_vehicle(
        obs_shape, initial_state, new_traj, obs_id, center_assignment, shape_assignment
    )
    new_obs.initial_center_lanelet_ids = center_assignment[0]
    new_obs.initial_shape_lanelet_ids = shape_assignment[0]
    return new_obs


def check_state_list(state_list):
    """make sure all states in state list has same attribute"""
    new_list = []
    for state in state_list:
        if not isinstance(state, CartesianState):
            new_list.append(
                CartesianState(
                    position=state.position,
                    orientation=state.orientation,
                    velocity=state.velocity,
                    acceleration=state.acceleration,
                    time_step=state.time_step,
                )
            )
        else:
            new_list.append(state)
    return new_list


def update_prediction(obs_id, scenario: Scenario, new_states, initial_state=None):
    # make sure predicted trajectory starts from time step 0
    initial_state = new_states[0]
    new_states.insert(0, initial_state)
    # if new_states[0].time_step == 0:
    #     initial_state = new_states[0]
    # else:
    #     assert (initial_state is not None), "initial state is needed"
    #     new_states.insert(0, initial_state)
    obs = scenario.obstacle_by_id(obs_id)
    scenario.remove_obstacle(obs)
    obs_shape = obs.obstacle_shape
    new_traj = shift_orientation(Trajectory(new_states[0].time_step, new_states))
    center_assignment, shape_assignment = update_lanelet_assignment(
        new_states, scenario, obs.obstacle_shape
    )
    new_obs = convert_traj_to_ego_vehicle(
        obs_shape,
        obs.initial_state,
        new_traj,
        obs_id,
        center_assignment,
        shape_assignment,
    )
    # 47238
    new_obs.initial_center_lanelet_ids = center_assignment[0]
    new_obs.initial_shape_lanelet_ids = shape_assignment[0]
    scenario.add_objects(new_obs)


def add_fake_states(world: World, n):
    for vehicle in world.vehicles:
        end_time = vehicle.end_time
        for i in range(n):
            fake_state = copy.deepcopy(vehicle.states_cr[end_time])
            fake_state.time_step = end_time + i + 1
            vehicle.states_cr[end_time + i + 1] = fake_state
            vehicle.lanelet_assignment[end_time + i + 1] = vehicle.lanelet_assignment[
                end_time
            ]


def update_TTR(
    config,
    scenario,
    time_step,
    curv_sys,
    visualize=False,
    real_obs=None,
    check_rule=False,
):
    config.update(sce=scenario)
    evaluator = TTR(config, curv_sys)
    ttr = evaluator.compute(time_step)

    repaired_sl = None
    if visualize:

        evaluator.visualize(figsize=(15, 10))
    if -np.inf < ttr < np.inf:
        repaired_sl = evaluator.selected_state_list  # starts from t=0
        for t, state in enumerate(repaired_sl):
            if isinstance(state, PMState):
                repaired_sl[t] = PM_to_Cartesian(state)
                repaired_sl[t - 1].acceleration = (
                    repaired_sl[t].velocity - repaired_sl[t - 1].velocity
                ) / scenario.dt

            if isinstance(state, CartesianState):
                # todo: acc is wrong
                repaired_sl[t] = CartesianState(
                    position=state.position,
                    orientation=state.orientation,
                    velocity=state.velocity,
                    time_step=state.time_step,
                    acceleration=0,
                    yaw_rate=0,
                )
            if t == len(repaired_sl) - 1:
                repaired_sl[t].acceleration = repaired_sl[t - 1].acceleration

    return repaired_sl


def PM_to_Cartesian(pm_state: PMState):
    position_cart = pm_state.position
    v_cart = np.sqrt(pm_state.velocity**2 + pm_state.velocity_y**2)
    o_cart = np.arctan(pm_state.velocity_y / pm_state.velocity)

    cart_state = CartesianState(
        position=position_cart,
        orientation=o_cart,
        velocity=v_cart,
        time_step=pm_state.time_step,
        acceleration=0,
        yaw_rate=0,
    )
    return cart_state


def convert_to_PM_state_list(state_list):
    new_list = []
    for state in state_list:
        if isinstance(state, PMState):
            velocity_y = state.velocity_y
            velocity = state.velocity
        else:
            velocity = state.velocity * math.cos(state.orientation)
            velocity_y = state.velocity * math.sin(state.orientation)
        pm_state = PMState(
            time_step=state.time_step,
            position=state.position,
            velocity=velocity,
            velocity_y=velocity_y,
        )
        new_list.append(pm_state)
    return new_list


def update_lanelet_assignment(state_list, scenario, shape):
    shape_lanelet_assignment = {}
    center_lanelet_assignment = {}
    for time_step in range(len(state_list)):
        state = state_list[time_step]
        center_lanelet_assignment[time_step] = set(
            scenario.lanelet_network.find_lanelet_by_position([state.position])[0]
        )
        cur_shape_obs = Rectangle(
            shape.length, shape.width, state.position, state.orientation
        )
        shape_lanelet_assignment[time_step] = set(
            scenario.lanelet_network.find_lanelet_by_shape(cur_shape_obs)
        )
    return center_lanelet_assignment, shape_lanelet_assignment


def get_curv_sys(scenario: Scenario, id):
    initial_pos = scenario.obstacle_by_id(id).initial_state.position
    initial_lanlet_id = scenario.lanelet_network.find_lanelet_by_position(
        [initial_pos]
    )[0][0]
    reference_lanelet = scenario.lanelet_network.find_lanelet_by_id(initial_lanlet_id)
    reference = scenario.lanelet_network.find_lanelet_by_id(
        initial_lanlet_id
    ).center_vertices
    while reference_lanelet.successor:
        lanelet_id = reference_lanelet.successor[0]
        reference_lanelet = scenario.lanelet_network.find_lanelet_by_id(lanelet_id)
        reference = np.vstack((reference, reference_lanelet.center_vertices[1:]))
    return CurvilinearCoordinateSystem(reference, 50, 0.1, 0.1)


def create_observation(ego_state, time_step, predictor) -> Observation:
    # curv_sys: curv_sys of ego vehicle
    s, d = predictor.curv_sys.convert_to_curvilinear_coords(
        ego_state.position[0], ego_state.position[1]
    )
    v = ego_state.velocity
    s_A, v_A, s_B, v_B = None, None, None, None
    if predictor.lane_leader is not None:
        state_l = predictor.lane_leader.vehicle.state_at_time(time_step)
        s_A, _ = predictor.curv_sys.convert_to_curvilinear_coords(
            state_l.position[0], state_l.position[1]
        )
        v_A = state_l.velocity
    if predictor.virtual_leader is not None:
        state_vl = predictor.virtual_leader.vehicle.state_at_time(time_step)
        v_B = state_vl.velocity
        if predictor.virtual_leader.interaction_type == "cut_in":
            s_B, _ = predictor.curv_sys.convert_to_curvilinear_coords(
                state_vl.position[0], state_vl.position[1]
            )
            o_ref = np.interp(s_B, predictor.length_ref, predictor.orientation_ref)
            v_B = v_B * math.cos(state_vl.orientation - o_ref)
        elif predictor.virtual_leader.interaction_type == "intersect":
            s_leader = predictor.virtual_leader.curv_sys.convert_to_curvilinear_coords(
                state_vl.position[0], state_vl.position[1]
            )[0]
            dist_to_p_intersect = predictor.virtual_leader.s_leader_intersect - s_leader
            # projected lon. position on ego vehicle' lane
            s_B = predictor.s_ego_intersect - dist_to_p_intersect
    observation = Observation(s, v, s_A, v_A, s_B, v_B)
    return observation


def calculate_min_clearance(
    ego_obs: DynamicObstacle,
    other_obs: DynamicObstacle,
    curv_sys: CurvilinearCoordinateSystem,
):
    min_dist = math.inf
    total_dist = 0
    num = 0
    list_ego = ego_obs.prediction.trajectory.state_list
    list_other = other_obs.prediction.trajectory.state_list
    for i in range(len(list_ego)):
        ego_lanelet = ego_obs.prediction.shape_lanelet_assignment[i]
        other_lanelet = other_obs.prediction.shape_lanelet_assignment[i]
        if not ego_lanelet & other_lanelet:
            continue
        s1 = curv_sys.convert_to_curvilinear_coords(
            list_ego[i].position[0], list_ego[i].position[1]
        )[0]
        s2 = curv_sys.convert_to_curvilinear_coords(
            list_other[i].position[0], list_other[i].position[1]
        )[0]
        min_dist = min(min_dist, abs(s1 - s2))
        total_dist += abs(s1 - s2)
        num += 1
    return (
        min_dist
        - ego_obs.obstacle_shape.length / 2
        - other_obs.obstacle_shape.length / 2,
        total_dist / num,
    )


def convert_sample_to_trajectory_with_sumo(
    trajectory: TrajectorySample,
    config,
    initial_time_step: int,
    x0_orientation: float,
    x0_yaw_rate: float,
    dt: float,
) -> Trajectory:
    # go along state list
    cart_list = list()

    scaling_factor = config.planning.factor
    for i in range(len(trajectory.cartesian.x)):
        # create Cartesian state
        cart_states = dict()
        cart_states["time_step"] = initial_time_step + scaling_factor * i
        cart_states["position"] = np.array(
            [trajectory.cartesian.x[i], trajectory.cartesian.y[i]]
        )
        cart_states["orientation"] = trajectory.cartesian.theta[i]
        cart_states["velocity"] = trajectory.cartesian.v[i]
        cart_states["acceleration"] = trajectory.cartesian.a[i]
        if i > 0:
            cart_states["yaw_rate"] = (
                trajectory.cartesian.theta[i] - trajectory.cartesian.theta[i - 1]
            ) / dt
        else:
            cart_states["yaw_rate"] = x0_yaw_rate
        cart_states["steering_angle"] = np.arctan2(
            config.vehicle.wheelbase * trajectory.cartesian.kappa[i], 1.0
        )
        cart_list.append(ReactivePlannerState(**cart_states))

    # make Cartesian and Curvilinear Trajectory
    cartTraj = Trajectory(initial_time_step, cart_list)

    # correct orientations of cartesian output trajectory
    cartTraj_corrected = shift_orientation(
        cartTraj,
        interval_start=x0_orientation - np.pi,
        interval_end=x0_orientation + np.pi,
    )

    return cartTraj_corrected


def convert_sample_to_state_list_with_sumo(
    trajectory: TrajectorySample,
    config,
    initial_time_step: int,
    x0_yaw_rate: float,
    dt: float,
):
    # go along state list
    cart_list = list()

    scaling_factor = config.planning.factor
    for i in range(len(trajectory.cartesian.x)):
        # create Cartesian state
        cart_states = dict()
        cart_states["time_step"] = initial_time_step + scaling_factor * i
        cart_states["position"] = np.array(
            [trajectory.cartesian.x[i], trajectory.cartesian.y[i]]
        )
        cart_states["orientation"] = trajectory.cartesian.theta[i]
        cart_states["velocity"] = trajectory.cartesian.v[i]
        cart_states["acceleration"] = trajectory.cartesian.a[i]
        if i > 0:
            cart_states["yaw_rate"] = (
                trajectory.cartesian.theta[i] - trajectory.cartesian.theta[i - 1]
            ) / dt
        else:
            cart_states["yaw_rate"] = x0_yaw_rate
        cart_states["steering_angle"] = np.arctan2(
            config.vehicle.wheelbase * trajectory.cartesian.kappa[i], 1.0
        )
        cart_list.append(ReactivePlannerState(**cart_states))

    return cart_list
