import copy
import logging
import warnings

import commonroad_route_planner.utility.polyline_operations.polyline_operations as pops
import numpy as np

# from utils.utils_experiment import plot_scenario_with_traj_simplified, get_state_list
from commonroad.scenario.trajectory import Trajectory
from commonroad_route_planner.route_planner import RoutePlanner
from matplotlib import pyplot as plt

from driving_environment.vehicle import STORE_ROUTE_BY_ID
from utils.config_manager import (
    config,
    ego_id,
    fig_size,
    id_scenario,
    mode,
    planning_problem,
    planning_problem_set,
    qp_planner_settings,
    road_network_config,
    scenario,
    svo_ego,
    svo_follower,
    svo_state,
)
from utils.find_players import FindPlayers
from utils.game_theoretical_planner import GameTheoreticalPlanner
from utils.logging_setup import config_digest, configure_logging, log_run_provenance
from utils.route_assign_for_ego import assign_route_to_ego_vehicle
from utils.utilities import update_prediction
from utils.visualization import (
    plot_ego_obs_computation_times_scatter,
    plot_MPC_IBR_computation_times_boxplot,
    plot_scenario_with_traj,
)

plt.rcParams["text.usetex"] = True
warnings.filterwarnings("ignore")

logger = logging.getLogger(__name__)


def gt_planner_run_experiment():

    # path planning, provide a reference path for reactive planner
    route_planner = RoutePlanner(scenario.lanelet_network, planning_problem)
    route = route_planner.plan_routes().retrieve_first_route()
    reference_path = route.reference_path
    reference_lanelet = scenario.lanelet_network.find_lanelet_by_id(
        route.lanelet_ids[-1]
    )
    new_lanelets = list(route.lanelet_ids)
    # plot_reference_path(reference_path)
    while reference_lanelet.successor:
        suc_id = reference_lanelet.successor[0]
        reference_lanelet = scenario.lanelet_network.find_lanelet_by_id(suc_id)
        new_lanelets.append(suc_id)
        resample_step: float = route.average_interpoint_distance
        centerline_resampled = pops.sample_polyline(
            reference_lanelet.center_vertices, resample_step
        )
        reference_path = np.vstack((reference_path, centerline_resampled[1:]))

    center_vertices = scenario.lanelet_network.find_lanelet_by_id(
        route.lanelet_ids[0]
    ).center_vertices
    left_vertices = scenario.lanelet_network.find_lanelet_by_id(
        route.lanelet_ids[0]
    ).left_vertices
    right_vertices = scenario.lanelet_network.find_lanelet_by_id(
        route.lanelet_ids[0]
    ).right_vertices
    for lanelet_id in route.lanelet_ids[1:]:
        lanelet = scenario.lanelet_network.find_lanelet_by_id(lanelet_id)
        center_vertices = np.append(center_vertices, lanelet.center_vertices, axis=0)
        left_vertices = np.append(left_vertices, lanelet.left_vertices, axis=0)
        right_vertices = np.append(right_vertices, lanelet.right_vertices, axis=0)
    # store route information
    STORE_ROUTE_BY_ID[ego_id] = {
        "lanelets": route.lanelet_ids,
        "goal": route.goal_region,
        "center": center_vertices,
        "left": left_vertices,
        "right": right_vertices,
    }

    # choose Stackelberg or nash, 1 for Stackelberg, 2 for offline IBR Nash with qp planner, 3 for offline IBR Nash with reactive planner
    # 4 for MPC-IBR Nash with reactive planner, 5 for MPC-LF Stackelberg, 6 for MPC-IBR Nash with qp planner
    config.game.solve_type = 1

    # construct driving_game, find leader/followers
    findplayers = FindPlayers(
        scenario,
        ego_id,
        config=road_network_config,
        config_idm=config,
        planning_problem_dict=planning_problem_set.planning_problem_dict,
        rs_evaluator=None,
    )

    # assign route to ego vehicle
    assign_route_to_ego_vehicle(
        findplayers=findplayers, scenario=scenario, route=route, ego_id=ego_id
    )

    ia_scenario = copy.deepcopy(scenario)

    # build game theory planner
    gt_planner = GameTheoreticalPlanner(
        svo_ego,
        svo_follower,
        findplayers.ranked_players,
        findplayers.world,
        config,
        planning_problem_set,
        qp_planner_settings,
        global_time_step=0,
    )
    traj_ego, traj_obs = gt_planner.plan(reference_path, state_current_ego=None)

    obs_cr_trajectory_dic = {}
    # if receding horizon (close-loop)
    solve_type = gt_planner.solve_mode
    if solve_type == 4 or solve_type == 5 or solve_type == 6:
        flat_ego_states = [
            state for part_ego_traj in traj_ego for state in part_ego_traj
        ]
        # build a cr trajectory for ego
        ego_cr_trajectory = Trajectory(
            initial_time_step=flat_ego_states[0].time_step, state_list=flat_ego_states
        )

        # build a cr trajectory for obs
        for obs_id, o_traj in traj_obs.items():
            flat_obs_states = [
                state for part_obs_traj in o_traj for state in part_obs_traj
            ]

            obs_cr_trajectory = Trajectory(
                initial_time_step=flat_obs_states[0].time_step,
                state_list=flat_obs_states,
            )
            if obs_id not in obs_cr_trajectory_dic:
                obs_cr_trajectory_dic[obs_id] = []
            obs_cr_trajectory_dic[obs_id].append(obs_cr_trajectory)
    elif solve_type == 2:
        ego_cr_trajectory = traj_ego
        if traj_obs is not None:
            obs_cr_trajectory_dic = {
                obs_id: [traj] for obs_id, traj in traj_obs.items()
            }
    else:
        ego_cr_trajectory = traj_ego
        obs_cr_trajectory = traj_obs

    # update the planned trajectory of ego
    update_prediction(ego_id, ia_scenario, ego_cr_trajectory.state_list)
    # update the predicted trajectory of the obstacle
    if solve_type == 1:
        if len(findplayers.ego_followers) > 1:
            obs_id = findplayers.ego_followers[0].id
            update_prediction(obs_id, ia_scenario, obs_cr_trajectory.state_list)
    else:
        if obs_cr_trajectory_dic is not None:
            for obs_id, o_traj_list in obs_cr_trajectory_dic.items():
                merged_states = []
                for partial_traj in o_traj_list:
                    merged_states.extend(partial_traj.state_list)
                update_prediction(obs_id, ia_scenario, merged_states)
    # plot result
    # plot_scenario_with_traj_simplified(ia_scenario, list(config.debug.plot_limits))
    plot_limits = list(config.debug.plot_limits)
    plot_scenario_with_traj(
        scenario=ia_scenario,
        plot_limits=None if id_scenario != "C-ZAM_Highway-2_1_T-1" else plot_limits,
        fig_size=fig_size,
        title=svo_state,
        save_plot=False,
        mode=mode,
    )

    # return round_times, ego_times, obs_times


def gt_planner_run_experiment_iterations():
    num_runs = 10
    execution_times = []
    ego_execution_times = []
    obs_execution_times = []

    for i in range(num_runs):
        logger.info("experiment run %d/%d", i + 1, num_runs)

        round_times, ego_times, obs_times = gt_planner_run_experiment()

        execution_times.append(round_times)
        ego_execution_times.append(ego_times)
        obs_execution_times.append(obs_times)

    rounds_num = 5
    round_times_by_round = [[] for _ in range(rounds_num)]
    ego_times_by_round = [[] for _ in range(rounds_num)]
    obs_times_by_round = [[] for _ in range(rounds_num)]
    logger.info(
        "execution times",
        extra={
            "round_times": execution_times,
            "ego_times": ego_execution_times,
            "obs_times": obs_execution_times,
        },
    )
    for i in range(num_runs):
        for r in range(rounds_num):
            round_times_by_round[r].append(execution_times[i][r])
            ego_times_by_round[r].append(ego_execution_times[i][r])
            obs_times_by_round[r].append(obs_execution_times[i][r])

    execution_times = {
        "round": round_times_by_round,
        "ego": ego_times_by_round,
        "obs": obs_times_by_round,
    }
    plot_MPC_IBR_computation_times_boxplot(execution_times, save_plot=True)
    plot_ego_obs_computation_times_scatter(execution_times, save_plot=True)


if __name__ == "__main__":
    configure_logging()
    log_run_provenance(
        logger,
        scenario=str(id_scenario),
        mode=str(mode),
        svo_ego=svo_ego,
        config_digest=config_digest(config),
    )

    gt_planner_run_experiment()

    # gt_planner_run_experiment_iterations()
