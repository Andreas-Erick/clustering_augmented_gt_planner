import copy
import os
from enum import Enum
from itertools import cycle
from pathlib import Path
from typing import List, Tuple

import matplotlib
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import seaborn as sns
from commonroad.planning.planning_problem import PlanningProblem
from commonroad.scenario.obstacle import DynamicObstacle

# commonroad
from commonroad.scenario.scenario import Scenario
from commonroad.visualization.mp_renderer import (
    DynamicObstacleParams,
    MPRenderer,
    OccupancyParams,
)
from commonroad_dc.pycrccosy import CurvilinearCoordinateSystem
from matplotlib.lines import Line2D
from shapely.geometry import Polygon

from driving_environment.world import World
from utils.config_manager import config, ego_id
from utils.data_structure import CartesianState
from utils.trajectory import SampleResult
from utils.utilities import calculate_safe_distance


class TUMcolor(Enum):
    TUMblue = [0, 101 / 255, 189 / 255]
    TUMgreen = [162 / 255, 173 / 255, 0]
    TUMgray = [156 / 255, 157 / 255, 159 / 255]
    TUMdarkgray = [88 / 255, 88 / 255, 99 / 255]
    TUMorange = [227 / 255, 114 / 255, 34 / 255]
    TUMdarkblue = [0, 82 / 255, 147 / 255]
    TUMwhite = [1, 1, 1]
    TUMblack = [0, 0, 0]
    TUMlightgray = [217 / 255, 218 / 255, 219 / 255]


"""
plt.rcParams.update({
    'text.usetex': True,
    'font.family': 'serif',  # Set the default font family to serif
    'font.size': 12,          # Set the default font size to match your paper
})
"""
plt.rcParams.update(
    {
        "text.usetex": True,
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "text.latex.preamble": r"""
        \usepackage{amsmath}
        \usepackage{amssymb}
        \usepackage{bm}
        """,
        "font.size": 16,
        "axes.titlesize": 18,
        "axes.labelsize": 16,
    }
)


# TODO Interesting
def visualize_sample_result(
        scenario: Scenario,
        timestep: int,
        config,
        sample_result_list: List[SampleResult],
        fig_size,
        rnd: MPRenderer = None,
        choosed_sample=None,
        plot_limits=None,
        obs_id=None,
        save_path="output",
        adjust=False,
        method=None,
):
    """
    Function to visualize planning result from the reactive planner for a given time step
    :param scenario: CommonRoad scenario object
    :param planning_problem CommonRoad Planning problem object
    :param ego: Ego vehicle as CommonRoad DynamicObstacle object
    :param pos: positions of planned trajectory [(nx2) np.ndarray]
    :param timestep: current time step of scenario to plot
    :param config: Configuration object for plot/save settings
    :param traj_set: List of sampled trajectories (optional)
    :param ref_path: Reference path for planner as polyline [(nx2) np.ndarray] (optional)
    :param rnd: MPRenderer object (optional: if none is passed, the function creates a new renderer object; otherwise it
    will visualize on the existing object)
    :param save_path: Path to save plot as .png (optional)
    """
    from utils.trajectory import SampleResult

    # create renderer object (if no existing renderer is passed)
    # plot_limits = [1218975, 1219050, 6376550, 6376600]
    if rnd is None:
        rnd = MPRenderer(figsize=fig_size, plot_limits=plot_limits)
    # visualize scenario
    rnd.draw_params.time_begin = timestep
    rnd.draw_params.dynamic_obstacle.draw_icon = config.debug.draw_icons
    rnd.draw_params.dynamic_obstacle.vehicle_shape.occupancy.shape.facecolor = (
        TUMcolor.TUMgreen.value
    )
    rnd.draw_params.dynamic_obstacle.vehicle_shape.occupancy.shape.edgecolor = "#000000"
    rnd.draw_params.lanelet_network.lanelet.fill_lanelet = True
    scenario.draw(rnd)
    if obs_id:
        draw_vehicle(
            scenario.obstacle_by_id(obs_id), 0, 0, TUMcolor.TUMorange.value, rnd
        )
    for sample_result in sample_result_list:
        # visualize planning problem
        rnd.draw_params.planning_problem.initial_state.state.draw_arrow = False
        rnd.draw_params.planning_problem.initial_state.state.radius = 0.5
        sample_result.planning_problem.draw(rnd)
        # visualize ego vehicle
        rnd.draw_params.time_begin = timestep
        rnd.draw_params.dynamic_obstacle.trajectory.draw_trajectory = False
        rnd.draw_params.dynamic_obstacle.vehicle_shape.occupancy.shape.facecolor = (
            "#0065bd"
        )
        rnd.draw_params.dynamic_obstacle.vehicle_shape.occupancy.shape.edgecolor = (
            "#000000"
        )
        rnd.draw_params.dynamic_obstacle.vehicle_shape.occupancy.shape.zorder = 120
        rnd.draw_params.dynamic_obstacle.vehicle_shape.occupancy.shape.opacity = 1

        ego_params = DynamicObstacleParams()
        ego_params.time_begin = timestep
        ego_params.draw_icon = config.debug.draw_icons
        ego_params.vehicle_shape.occupancy.shape.facecolor = "#0065bd"
        ego_params.vehicle_shape.occupancy.shape.edgecolor = "#000000"
        ego_params.vehicle_shape.occupancy.shape.zorder = 50
        ego_params.vehicle_shape.occupancy.shape.opacity = 1

        sample_result.ego.draw(rnd, draw_params=ego_params)
        # # render scenario and ego vehicle
        # rnd.render()
    rnd.render()
    for sample_result in sample_result_list:
        step = 1  # draw every trajectory (step=2 would draw every second trajectory)
        if sample_result.traj_set is not None:
            for i in range(0, len(sample_result.traj_set), step):
                plt.plot(
                    sample_result.traj_set[i].cartesian.x,
                    sample_result.traj_set[i].cartesian.y,
                    color="dodgerblue",
                    zorder=120,
                    linewidth=0.8,

                    label="Sampled Trajectories",
                )
            # TODO Change width
        # # visualize reference path
        # if sample_result.ref_path is not None:
        #     rnd.ax.plot(
        #         sample_result.ref_path[:, 0],
        #         sample_result.ref_path[:, 1],
        #         color="#db2414",
        #         marker=".",
        #         markersize=1,
        #         zorder=100,
        #         linewidth=0.5,
        #         label="Reference Path",
        #     )

    if choosed_sample:
        if adjust:
            n = 1
            adj = [n, -n]
            color = "#e37222"
            for i, sample in enumerate(choosed_sample):
                plt.plot(
                    sample.cartesian.x + adj[i],
                    sample.cartesian.y,
                    color=color,
                    zorder=30,
                    linewidth=0.3,
                    alpha=1.0,
                    marker="o",
                    markersize=5,
                    label="Chosen Sample" if i == 0 else "",
                )
        else:
            color = "#e37222"
            for sample in choosed_sample:
                plt.plot(
                    sample.cartesian.x,
                    sample.cartesian.y,
                    color=color,
                    zorder=30,
                    linewidth=0.3,
                    alpha=1.0,
                    marker="o",
                    markersize=6,
                    label="Chosen Sample" if i == 0 else "",
                )

    goal_patch = mpatches.Patch(color="#FFA500", label="Goal Region")
    handles, labels = plt.gca().get_legend_handles_labels()
    handles.append(goal_patch)
    labels.append("Goal Region")
    by_label = dict(zip(labels, handles))
    plt.legend(by_label.values(), by_label.keys())
    plt.axis("off")
    if save_path is not None:
        if not os.path.exists(save_path):
            # Create a new directory because it does not exist
            os.makedirs(save_path)
        name = f"{method}_sample" if method is not None else "sample"

        plt.savefig(
            f"{save_path}/{name}.pdf", format="pdf", dpi=300, bbox_inches="tight"
        )
    else:
        plt.show(block=True)


def visualize_sample_result_demo(
        scenario: Scenario,
        timestep: int,
        config,
        sample_result_list: List[SampleResult],
        rnd: MPRenderer = None,
        choosed_sample=None,
        plot_limits=None,
        obs_id=None,
        save_path=None,
        adjust=False,
):
    """
    Function to visualize planning result from the reactive planner for a given time step
    :param scenario: CommonRoad scenario object
    :param planning_problem CommonRoad Planning problem object
    :param ego: Ego vehicle as CommonRoad DynamicObstacle object
    :param pos: positions of planned trajectory [(nx2) np.ndarray]
    :param timestep: current time step of scenario to plot
    :param config: Configuration object for plot/save settings
    :param traj_set: List of sampled trajectories (optional)
    :param ref_path: Reference path for planner as polyline [(nx2) np.ndarray] (optional)
    :param rnd: MPRenderer object (optional: if none is passed, the function creates a new renderer object; otherwise it
    will visualize on the existing object)
    :param save_path: Path to save plot as .png (optional)
    """
    # create renderer object (if no existing renderer is passed)
    if rnd is None:
        rnd = MPRenderer(figsize=(12, 6), plot_limits=plot_limits)
    rnd.draw_params.axis_visible = False
    # visualize scenario
    rnd.draw_params.time_begin = timestep
    rnd.draw_params.dynamic_obstacle.draw_icon = config.debug.draw_icons
    rnd.draw_params.dynamic_obstacle.vehicle_shape.occupancy.shape.facecolor = (
        TUMcolor.TUMorange.value
    )
    rnd.draw_params.dynamic_obstacle.vehicle_shape.occupancy.shape.edgecolor = "#000000"
    rnd.draw_params.lanelet_network.lanelet.fill_lanelet = True
    rnd.draw_params.dynamic_obstacle.trajectory.draw_trajectory = False
    scenario.draw(rnd)
    if obs_id:
        draw_vehicle(
            scenario.obstacle_by_id(obs_id), 0, 0, TUMcolor.TUMorange.value, rnd
        )
    for sample_result in sample_result_list:
        # visualize planning problem
        rnd.draw_params.planning_problem.initial_state.state.draw_arrow = False
        rnd.draw_params.planning_problem.initial_state.state.radius = 0.5
        sample_result.planning_problem.draw(rnd)
        # visualize ego vehicle
        rnd.draw_params.time_begin = timestep
        rnd.draw_params.dynamic_obstacle.trajectory.draw_trajectory = False
        rnd.draw_params.dynamic_obstacle.vehicle_shape.occupancy.shape.facecolor = (
            "#0065bd"
        )
        rnd.draw_params.dynamic_obstacle.vehicle_shape.occupancy.shape.edgecolor = (
            "#000000"
        )
        rnd.draw_params.dynamic_obstacle.vehicle_shape.occupancy.shape.zorder = 50
        rnd.draw_params.dynamic_obstacle.vehicle_shape.occupancy.shape.opacity = 1

        ego_params = DynamicObstacleParams()
        ego_params.time_begin = timestep
        ego_params.draw_icon = config.debug.draw_icons
        ego_params.vehicle_shape.occupancy.shape.facecolor = "#0065bd"
        ego_params.vehicle_shape.occupancy.shape.edgecolor = "#000000"
        ego_params.vehicle_shape.occupancy.shape.zorder = 50
        ego_params.vehicle_shape.occupancy.shape.opacity = 1
        ego_params.trajectory.draw_trajectory = False

        sample_result.ego.draw(rnd, draw_params=ego_params)
        # # render scenario and ego vehicle
        # rnd.render()
    rnd.render()
    for sample_result in sample_result_list:
        step = 1  # draw every trajectory (step=2 would draw every second trajectory)
        if sample_result.traj_set is not None:
            for i in range(0, len(sample_result.traj_set), step):
                color = "#0065bd"
                plt.plot(
                    sample_result.traj_set[i].cartesian.x,
                    sample_result.traj_set[i].cartesian.y,
                    color="#0065bd",
                    zorder=30,
                    linewidth=0.5,
                    alpha=1,
                )

        # # visualize reference path
        if sample_result.ref_path is not None:
            rnd.ax.plot(
                sample_result.ref_path[:, 0],
                sample_result.ref_path[:, 1],
                color="#a2ad00",
                marker=".",
                markersize=1,
                zorder=19,
                linewidth=1.5,
                label="reference path",
            )

    if choosed_sample:
        if adjust:
            n = 1
            adj = [n, -n]
            color = "#e37222"
            for i, sample in enumerate(choosed_sample):
                plt.plot(
                    sample.cartesian.x + adj[i],
                    sample.cartesian.y,
                    color=color,
                    zorder=30,
                    linewidth=0.3,
                    alpha=1.0,
                    marker="o",
                    markersize=5,
                )
        else:
            color = "#e37222"
            for sample in choosed_sample:
                plt.plot(
                    sample.cartesian.x,
                    sample.cartesian.y,
                    color=color,
                    zorder=30,
                    linewidth=0.3,
                    alpha=1.0,
                    marker="o",
                    markersize=6,
                )

    if save_path is not None:
        if not os.path.exists(save_path):
            # Create a new directory because it does not exist
            os.makedirs(save_path)
        plt.savefig(
            f"{save_path}/sample.pdf", format="pdf", dpi=300, bbox_inches="tight"
        )
    else:
        plt.show(block=True)


def draw_safety_distance(
        ego_vehicle: DynamicObstacle,
        tar_vehicle,
        time_step,
        world: World,
        rnd,
        curv_sys: CurvilinearCoordinateSystem,
):
    ego_veh_state = ego_vehicle.state_at_time(time_step)
    tar_veh_state = tar_vehicle.state_at_time(time_step)
    s_ego = curv_sys.convert_to_curvilinear_coords(
        ego_veh_state.position[0], ego_veh_state.position[1]
    )[0]
    s_tar = curv_sys.convert_to_curvilinear_coords(
        tar_veh_state.position[0], tar_veh_state.position[1]
    )[0]
    tar_veh_lane = world.road_network.find_lane_by_lanelet(
        world.scenario.lanelet_network.find_lanelet_by_position(
            [tar_veh_state.position]
        )[0][0]
    )

    if s_ego < s_tar:
        front = tar_vehicle
        rear = ego_vehicle
        tar = "front"
    else:
        front = ego_vehicle
        rear = tar_vehicle
        tar = "rear"

    unsafe_poly, draw = compute_unsafe_polygon(
        rear.state_at_time(time_step),
        world.vehicle_by_id(rear.obstacle_id).vehicle_param.get("a_min"),
        front.state_at_time(time_step),
        world.vehicle_by_id(front.obstacle_id).vehicle_param.get("a_min"),
        front,
        tar_veh_lane,
        world.vehicle_by_id(rear.obstacle_id).vehicle_param.get("t_react"),
        tar=tar,
    )
    if draw:
        rnd.ax.fill(
            *unsafe_poly.exterior.xy,
            zorder=30,
            alpha=0.6,
            facecolor="yellow",
            edgecolor=None,
        )


def visualize_planning_result_lane_change(
        scenario: Scenario,
        ego_initial: DynamicObstacle,
        ego_repaired: DynamicObstacle,
        obstacle_initial: DynamicObstacle,
        obstacle_repaired: DynamicObstacle,
        leading_vehicle: DynamicObstacle,
        time_step: int = None,
        save_path: str = None,
        plot_limits=None,
        end_time=None,
        tc=None,
        tv=None,
        target_veh=None,
        world: World = None,
        curv_sys: CurvilinearCoordinateSystem = None,
        compare=True,
        fail_safe_traj=None,
        fail_safe_time=None,
        planning_problem: PlanningProblem = None,
):
    """
    Function to visualize the repairing result given time step
    :param scenario: CommonRoad scenario object
    :param ego_initial: initially-planned trajectory
    :param ego_repaired: repaired ego vehicle
    :param time_step: current time step
    :param save_path: Path to save plot as .png/.svg (optional)
    :param plot_limits: plot limits of the scenario
    :param end_time: ending time step
    :param tc: time-to-comply
    :param tv: time-to-violation
    :param target_veh: target vehicle for repairing
    :param world: world state
    """
    if compare:
        fig, ax_list = plt.subplots(2, 1, figsize=(12, 6))
        rnd_0 = MPRenderer(ax=ax_list[0], plot_limits=plot_limits)
        rnd_1 = MPRenderer(ax=ax_list[1], plot_limits=plot_limits)
        rnd_list = [rnd_0, rnd_1]
    else:
        fig, ax = plt.subplots(1, 1, figsize=(12, 6))
        ax_list = [ax]
        rnd_1 = MPRenderer(ax=ax, plot_limits=plot_limits)
        rnd_list = [rnd_1]

    # visualize scenario
    for rnd in rnd_list:
        rnd.draw_params.time_begin = time_step
        if end_time:
            rnd.draw_params.time_end = end_time
        rnd.draw_params.trajectory.draw_trajectory = True
        rnd.draw_params.lanelet_network.lanelet.fill_lanelet = False
        rnd.draw_params.occupancy.draw_occupancies = False

        rnd.draw_params.dynamic_obstacle.vehicle_shape.occupancy.shape.facecolor = (
            TUMcolor.TUMblack.value
        )
        rnd.draw_params.dynamic_obstacle.vehicle_shape.occupancy.shape.edgecolor = (
            TUMcolor.TUMblack.value
        )
        rnd.draw_params.dynamic_obstacle.draw_icon = True
        scenario.draw(rnd)

    if planning_problem is not None:
        rnd_1.draw_params.goal_region.draw_occupancies = True
        rnd_1.draw_params.goal_region.shape.facecolor = "#FED702"
        rnd_1.draw_params.goal_region.shape.opacity = 1
        planning_problem.goal.draw(rnd_1)

    if time_step >= tv:
        ego_color = "red"
    else:
        ego_color = TUMcolor.TUMblue.value
    obstacle_color = TUMcolor.TUMorange.value
    if compare:
        draw_vehicle(ego_initial, time_step, end_time, ego_color, rnd_0)
        draw_vehicle(obstacle_initial, time_step, end_time, obstacle_color, rnd_0)
        rnd_0.render()

    draw_vehicle(
        ego_repaired, time_step, end_time, TUMcolor.TUMblue.value, rnd_1, tc=tc
    )
    draw_vehicle(obstacle_repaired, time_step, end_time, obstacle_color, rnd_1)
    if fail_safe_traj:
        draw_fail_safe(fail_safe_traj, rnd_1, fail_safe_time)
    rnd_1.render()
    if compare:
        draw_safety_distance(
            ego_repaired, obstacle_repaired, time_step, world, rnd_1, curv_sys
        )
        draw_safety_distance(
            ego_initial, leading_vehicle, time_step, world, rnd_0, curv_sys
        )
        draw_safety_distance(
            ego_repaired, leading_vehicle, time_step, world, rnd_1, curv_sys
        )
        ax_list[0].set_title("Initial scenario")
        ax_list[1].set_title("Repaired with interaction-awareness")
    else:
        if time_step > 1000:
            draw_safety_distance(
                ego_repaired, obstacle_repaired, time_step, world, rnd_1, curv_sys
            )
        if time_step < 50:
            draw_safety_distance(
                ego_repaired, leading_vehicle, time_step, world, rnd_1, curv_sys
            )
        # ax_list[0].set_title('Initial scenario')

    # show plot
    for ax in ax_list:
        if plot_limits:
            ax.set_xlim([plot_limits[0], plot_limits[1]])
            ax.set_ylim([plot_limits[2], plot_limits[3]])

    # save as .svg file
    if save_path is not None:
        if not os.path.exists(save_path):
            # Create a new directory because it does not exist
            os.makedirs(save_path)
        if time_step < 10:
            plt.savefig(
                f"{save_path}/{0}{time_step}.png",
                format="png",
                dpi=300,
                bbox_inches="tight",
            )
        else:
            plt.savefig(
                f"{save_path}/{time_step}.png",
                format="png",
                dpi=300,
                bbox_inches="tight",
            )
    else:
        plt.show(block=True)


def visualize_planning_result_intersection(
        scenario: Scenario,
        ego_initial: DynamicObstacle,
        ego_repaired: DynamicObstacle,
        obstacle_initial: DynamicObstacle,
        obstacle_repaired: DynamicObstacle,
        time_step: int = None,
        save_path: str = None,
        plot_limits=None,
        end_time=None,
        tc=None,
        tv=None,
        fail_safe_traj=None,
        fail_safe_time=None,
        compare=True,
        planning_problem: PlanningProblem = None,
):
    """
    Function to visualize the repairing result given time step, for intersection scenario
    :param scenario: CommonRoad scenario object
    :param ego_initial: initially-planned trajectory
    :param ego_repaired: repaired ego vehicle
    :param time_step: current time step
    :param save_path: Path to save plot as .png/.svg (optional)
    :param plot_limits: plot limits of the scenario
    :param end_time: ending time step
    :param tc: time-to-comply
    :param tv: time-to-violation
    :param target_veh: target vehicle for repairing
    :param world: world state
    """
    if compare:
        fig, ax_list = plt.subplots(1, 2, figsize=(12, 6))
        rnd_0 = MPRenderer(ax=ax_list[0], plot_limits=plot_limits)
        rnd_1 = MPRenderer(ax=ax_list[1], plot_limits=plot_limits)
        rnd_list = [rnd_0, rnd_1]
    else:
        fig, ax = plt.subplots(1, 1, figsize=(12, 6))
        ax_list = [ax]
        rnd_1 = MPRenderer(ax=ax, plot_limits=plot_limits)
        rnd_list = [rnd_1]

    blank_scenario = copy.deepcopy(scenario)
    for obs in blank_scenario.dynamic_obstacles:
        blank_scenario.remove_obstacle(obs)

    # visualize scenario
    for rnd in rnd_list:
        rnd.draw_params.time_begin = time_step
        if end_time:
            rnd.draw_params.time_end = end_time

        rnd.draw_params.lanelet_network.lanelet.fill_lanelet = False
        rnd.draw_params.occupancy.draw_occupancies = False
        rnd.draw_params.dynamic_obstacle.vehicle_shape.occupancy.draw_occupancies = (
            False
        )
        blank_scenario.draw(rnd)

    if time_step >= tv:
        ego_color = "red"
    else:
        ego_color = TUMcolor.TUMblue.value
    obstacle_color = TUMcolor.TUMorange.value
    if compare:
        draw_vehicle(ego_initial, time_step, end_time, ego_color, rnd_0)
        draw_vehicle(obstacle_initial, time_step, end_time, obstacle_color, rnd_0)
        rnd_0.render()
    if planning_problem is not None:
        rnd_1.draw_params.goal_region.draw_occupancies = True
        rnd_1.draw_params.goal_region.shape.facecolor = "#FED702"
        rnd_1.draw_params.goal_region.shape.opacity = 1
        planning_problem.goal.draw(rnd_1)

    draw_vehicle(
        ego_repaired, time_step, end_time, TUMcolor.TUMblue.value, rnd_1, tc=tc
    )
    draw_vehicle(obstacle_repaired, time_step, end_time, obstacle_color, rnd_1)
    if fail_safe_traj:
        draw_fail_safe(fail_safe_traj, rnd_1, fail_safe_time)
    rnd_1.render()

    if compare:
        ax_list[0].set_title("Initial scenario")
        ax_list[1].set_title("Repaired with interaction-awareness")

    # show plot
    for ax in ax_list:
        if plot_limits:
            ax.set_xlim([plot_limits[0], plot_limits[1]])
            ax.set_ylim([plot_limits[2], plot_limits[3]])

    # save as .svg file
    if save_path is not None:
        if not os.path.exists(save_path):
            # Create a new directory because it does not exist
            os.makedirs(save_path)
        if time_step < 10:
            plt.savefig(
                f"{save_path}/{0}{time_step}.png",
                format="png",
                dpi=300,
                bbox_inches="tight",
            )
        else:
            plt.savefig(
                f"{save_path}/{time_step}.png",
                format="png",
                dpi=300,
                bbox_inches="tight",
            )
    else:
        plt.show(block=True)


def draw_fail_safe(traj, rnd, t_cut):
    rnd.draw_params.state.radius = 0.3
    for state in traj:
        rnd.draw_params.state.facecolor = "#005293"
        if state.time_step > t_cut:
            rnd.draw_params.state.facecolor = "#e37222"
        state.draw(rnd)


def compute_unsafe_polygon(
        rear_veh_state,
        a_min_rear,
        front_veh_state,
        a_min_front,
        target_veh,
        tar_veh_lane,
        t_react,
        tar="front",
):
    flag_draw = True
    safe_distance = calculate_safe_distance(
        rear_veh_state.velocity,
        front_veh_state.velocity,
        a_min_front,
        a_min_rear,
        t_react,
    )
    vertices_total = None
    if tar == "front":
        tar_pos_rear_CART = [
            front_veh_state.position[0] - target_veh.obstacle_shape.length / 2,
            front_veh_state.position[1],
        ]
        tar_pos_rear_CVLN = tar_veh_lane.clcs.convert_to_curvilinear_coords(
            tar_pos_rear_CART[0], tar_pos_rear_CART[1]
        )
        safe_pos_CVLN = tar_pos_rear_CVLN - [safe_distance, 0.0]
        safe_pos_CART = tar_veh_lane.clcs.convert_to_cartesian_coords(
            safe_pos_CVLN[0], safe_pos_CVLN[1]
        )

        # left vertices
        tar_pos_rear_left_CART = tar_veh_lane.clcs_left.convert_to_cartesian_coords(
            tar_pos_rear_CVLN[0], 0.0
        )
        safe_pos_left_CART = tar_veh_lane.clcs_left.convert_to_cartesian_coords(
            safe_pos_CVLN[0], 0.0
        )
        ref_left = np.vstack(tar_veh_lane.clcs_left.reference_path())
        vertices_left = ref_left[
            (ref_left[:, 0] > safe_pos_left_CART[0])
            & (ref_left[:, 0] < tar_pos_rear_left_CART[0]),
            :,
        ]
        vertices_left = np.concatenate(
            ([safe_pos_left_CART], vertices_left, [tar_pos_rear_left_CART])
        )

        # right vertices
        tar_pos_rear_right_CART = tar_veh_lane.clcs_right.convert_to_cartesian_coords(
            tar_pos_rear_CVLN[0], 0.0
        )
        safe_pos_right_CART = tar_veh_lane.clcs_right.convert_to_cartesian_coords(
            safe_pos_CVLN[0], 0.0
        )
        ref_right = np.vstack(tar_veh_lane.clcs_right.reference_path())
        vertices_right = ref_right[
            (ref_right[:, 0] > safe_pos_right_CART[0])
            & (ref_right[:, 0] < tar_pos_rear_right_CART[0]),
            :,
        ]
        vertices_right = np.concatenate(
            ([safe_pos_right_CART], vertices_right, [tar_pos_rear_right_CART])
        )

        # the polygon vertices
        vertices_total = np.concatenate(
            (
                [safe_pos_CART],
                vertices_left,
                [tar_pos_rear_CART],
                np.flip(vertices_right, 0),
                [safe_pos_CART],
            )
        ).tolist()
    elif tar == "rear":
        tar_pos_front_CART = [
            rear_veh_state.position[0] + target_veh.obstacle_shape.length / 2,
            rear_veh_state.position[1],
        ]
        tar_pos_front_CVLN = tar_veh_lane.clcs.convert_to_curvilinear_coords(
            tar_pos_front_CART[0], tar_pos_front_CART[1]
        )
        safe_pos_CVLN = tar_pos_front_CVLN + [safe_distance, 0.0]
        safe_pos_CART = tar_veh_lane.clcs.convert_to_cartesian_coords(
            safe_pos_CVLN[0], safe_pos_CVLN[1]
        )

        # left vertices
        tar_pos_front_left_CART = tar_veh_lane.clcs_left.convert_to_cartesian_coords(
            tar_pos_front_CVLN[0], 0.0
        )
        safe_pos_left_CART = tar_veh_lane.clcs_left.convert_to_cartesian_coords(
            safe_pos_CVLN[0], 0.0
        )
        ref_left = np.vstack(tar_veh_lane.clcs_left.reference_path())
        vertices_left = ref_left[
            (ref_left[:, 0] < safe_pos_left_CART[0])
            & (ref_left[:, 0] > tar_pos_front_left_CART[0]),
            :,
        ]
        vertices_left = np.concatenate(
            ([safe_pos_left_CART], vertices_left, [tar_pos_front_left_CART])
        )

        # right vertices
        tar_pos_front_right_CART = tar_veh_lane.clcs_right.convert_to_cartesian_coords(
            tar_pos_front_CVLN[0], 0.0
        )
        safe_pos_right_CART = tar_veh_lane.clcs_right.convert_to_cartesian_coords(
            safe_pos_CVLN[0], 0.0
        )
        ref_right = np.vstack(tar_veh_lane.clcs_right.reference_path())
        vertices_right = ref_right[
            (ref_right[:, 0] < safe_pos_right_CART[0])
            & (ref_right[:, 0] > tar_pos_front_right_CART[0]),
            :,
        ]
        vertices_right = np.concatenate(
            ([safe_pos_right_CART], vertices_right, [tar_pos_front_right_CART])
        )

        # the polygon vertices
        vertices_total = np.concatenate(
            (
                [safe_pos_CART],
                vertices_left,
                [tar_pos_front_CART],
                np.flip(vertices_right, 0),
                [safe_pos_CART],
            )
        ).tolist()
    p = Polygon(vertices_total)
    return p, flag_draw


def draw_vehicle(
        vehicle: DynamicObstacle,
        time_step,
        end_time,
        color,
        rnd: MPRenderer,
        draw_pred=True,
        tc=None,
        gap=1,
        opacity=0.2,
):
    rnd.draw_params.dynamic_obstacle.vehicle_shape.occupancy.shape.opacity = 1
    rnd.draw_params.time_begin = time_step
    rnd.draw_params.time_end = end_time
    rnd.draw_params.trajectory.draw_trajectory = False
    rnd.draw_params.occupancy.draw_occupancies = 1
    rnd.draw_params.dynamic_obstacle.vehicle_shape.occupancy.shape.edgecolor = (
        TUMcolor.TUMblack.value
    )
    rnd.draw_params.dynamic_obstacle.vehicle_shape.occupancy.shape.facecolor = color
    rnd.draw_params.dynamic_obstacle.draw_icon = True
    vehicle.draw(rnd)
    rnd.draw_params.dynamic_obstacle.vehicle_shape.occupancy.shape.opacity = opacity
    rnd.draw_params.dynamic_obstacle.draw_icon = False
    rnd.draw_params.dynamic_obstacle.draw_bounding_box = True
    rnd.draw_params.dynamic_obstacle.draw_shape = True
    rnd.draw_params.dynamic_obstacle.occupancy.shape.edgecolor = "#000000"
    if tc == np.inf:
        return
    if draw_pred and time_step < end_time:
        for t in range(time_step + 1, end_time + 1):
            if t % gap == 0:
                rnd.draw_params.time_begin = t
                if tc and t > tc:
                    color = TUMcolor.TUMgreen.value
                rnd.draw_params.dynamic_obstacle.vehicle_shape.occupancy.shape.edgecolor = (
                    "#000000"
                )
                rnd.draw_params.dynamic_obstacle.vehicle_shape.occupancy.shape.facecolor = (
                    color
                )
                vehicle.draw(rnd)


def visualize_compare_with_unaware(
        scenario: Scenario,
        ego_initial: DynamicObstacle,
        ego_repaired: DynamicObstacle,
        obstacle_initial: DynamicObstacle,
        obstacle_repaired: DynamicObstacle,
        leading_vehicle: DynamicObstacle,
        time_step: int = None,
        save_path: str = None,
        plot_limits=None,
        end_time=None,
        tc=None,
        tv=None,
        world: World = None,
        curv_sys: CurvilinearCoordinateSystem = None,
):
    """
    Function to visualize the repairing result given time step
    :param scenario: CommonRoad scenario object
    :param ego_initial: initially-planned trajectory
    :param ego_repaired: repaired ego vehicle
    :param time_step: current time step
    :param save_path: Path to save plot as .png/.svg (optional)
    :param plot_limits: plot limits of the scenario
    :param end_time: ending time step
    :param tc: time-to-comply
    :param tv: time-to-violation
    :param target_veh: target vehicle for repairing
    :param world: world state
    """
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(12, 6))
    rnd_0 = MPRenderer(ax=ax0, plot_limits=plot_limits)
    rnd_1 = MPRenderer(ax=ax1, plot_limits=plot_limits)

    # visualize scenario
    for rnd in (rnd_0, rnd_1):
        rnd.draw_params.time_begin = time_step
        if end_time:
            rnd.draw_params.time_end = end_time
        rnd.draw_params.trajectory.draw_trajectory = True
        rnd.draw_params.lanelet_network.lanelet.fill_lanelet = False
        rnd.draw_params.occupancy.draw_occupancies = False
        rnd.draw_params.dynamic_obstacle.vehicle_shape.occupancy.draw_occupancies = (
            False
        )
        rnd.draw_params.dynamic_obstacle.vehicle_shape.occupancy.shape.facecolor = (
            TUMcolor.TUMblack.value
        )
        rnd.draw_params.dynamic_obstacle.vehicle_shape.occupancy.shape.edgecolor = (
            TUMcolor.TUMblack.value
        )
        rnd.draw_params.dynamic_obstacle.draw_icon = True
        scenario.draw(rnd)

    if time_step >= tv:
        ego_color = "red"
    else:
        ego_color = TUMcolor.TUMblue.value
    obstacle_color = TUMcolor.TUMorange.value
    draw_vehicle(ego_initial, time_step, end_time, ego_color, rnd_0)
    draw_vehicle(obstacle_initial, time_step, end_time, obstacle_color, rnd_0)
    rnd_0.render()

    draw_vehicle(
        ego_repaired, time_step, end_time, TUMcolor.TUMblue.value, rnd_1, tc=tc
    )
    draw_vehicle(obstacle_repaired, time_step, end_time, obstacle_color, rnd_1)
    rnd_1.render()
    draw_safety_distance(
        ego_repaired, obstacle_repaired, time_step, world, rnd_1, curv_sys
    )
    draw_safety_distance(
        ego_initial, leading_vehicle, time_step, world, rnd_0, curv_sys
    )
    draw_safety_distance(
        ego_repaired, leading_vehicle, time_step, world, rnd_1, curv_sys
    )
    ax0.set_title("No interaction")
    ax1.set_title("Interaction-aware")

    # show plot
    for ax in (ax0, ax1):
        ax.set_xticks([])
        ax.set_yticks([])
        if plot_limits:
            ax.set_xlim([plot_limits[0], plot_limits[1]])
            ax.set_ylim([plot_limits[2], plot_limits[3]])

    # save as .svg file
    if save_path is not None:
        if time_step < 10:
            plt.savefig(
                f"{save_path}/{0}{time_step}.png",
                format="png",
                dpi=300,
                bbox_inches="tight",
            )
        else:
            plt.savefig(
                f"{save_path}/{time_step}.png",
                format="png",
                dpi=300,
                bbox_inches="tight",
            )
    else:
        plt.show(block=True)


# def plot_reachable_sets_with_timestep(reach_interface: ReachableSetInterface, time_step, figsize: Tuple = None,
#                                       step_start: int = 0, step_end: int = 0, steps: List[int] = None,
#                                       plot_limits: List = None, path_output: str = None,
#                                       duration: float = None):
#     """
#     Plots scenario with computed reachable sets.
#     """
#     config: Configuration = reach_interface.config
#     scenario = config.scenario
#
#     path_output = path_output or config.general.path_output
#     Path(path_output).mkdir(parents=True, exist_ok=True)
#
#     figsize = figsize if figsize else (25, 15)
#     plot_limits = plot_limits or compute_plot_limits_from_reachable_sets(reach_interface)
#     palette = sns.color_palette("GnBu_d", 3)
#     edge_color = (palette[0][0] * 0.75, palette[0][1] * 0.75, palette[0][2] * 0.75)
#
#     # generate default drawing parameters
#     draw_params = generate_default_drawing_parameters(config)
#     draw_params.shape.facecolor = palette[0]
#     draw_params.shape.edgecolor = edge_color
#
#     step_start = step_start or reach_interface.step_start
#     step_end = step_end or reach_interface.step_end
#     if steps:
#         steps = [step for step in steps if step <= step_end + 1]
#     else:
#         # add additional step_start for dirty fixing an issue in plotting the traffic signs
#         steps = [step_start] + list(range(step_start, step_end + 1))
#
#     mapper = ColorMapper(reach_interface, steps)
#     # create new figure
#     plt.figure(figsize=figsize)
#     renderer = MPRenderer(plot_limits=plot_limits, figsize=figsize)
#
#     # plot scenario and planning problem
#     draw_params.time_begin = time_step
#     scenario.draw(renderer, draw_params)
#
#     dict_nodes_reach = reach_interface.reachable_set_at_step(time_step, merge=False)
#     draw_reachable_sets(dict_nodes_reach, config, renderer, draw_params, mapper)
#
#     # settings and adjustments
#     plt.rc("axes", axisbelow=True)
#     ax = plt.gca()
#     ax.set_aspect("equal")
#     ax.set_title(f"$t = {time_step / 10.0:.1f}$ [s]", fontsize=28)
#     ax.set_xlabel(f"$s$ [m]", fontsize=28)
#     ax.set_ylabel("$d$ [m]", fontsize=28)
#     plt.margins(0, 0)
#     renderer.render()
#     plt.show()


def visualize_prediction_result(
        scenario: Scenario, time_step: int = None, plot_limits=None, end_time=None
):
    """
    Function to visualize the repairing result given time step
    :param scenario: CommonRoad scenario object
    :param ego_initial: initially-planned trajectory
    :param ego_repaired: repaired ego vehicle
    :param time_step: current time step
    :param save_path: Path to save plot as .png/.svg (optional)
    :param plot_limits: plot limits of the scenario
    :param end_time: ending time step
    :param tc: time-to-comply
    :param tv: time-to-violation
    :param target_veh: target vehicle for repairing
    :param world: world state
    """
    rnd = MPRenderer(plot_limits=plot_limits)
    # visualize scenario
    rnd.draw_params.time_begin = time_step
    rnd.draw_params.time_end = end_time
    rnd.draw_params.trajectory.draw_trajectory = True
    rnd.draw_params.lanelet_network.lanelet.fill_lanelet = False
    rnd.draw_params.occupancy.draw_occupancies = True
    rnd.draw_params.dynamic_obstacle.vehicle_shape.occupancy.draw_occupancies = False
    rnd.draw_params.dynamic_obstacle.vehicle_shape.occupancy.shape.facecolor = (
        TUMcolor.TUMblack.value
    )
    rnd.draw_params.dynamic_obstacle.vehicle_shape.occupancy.shape.edgecolor = (
        TUMcolor.TUMblack.value
    )
    scenario.draw(rnd)
    ego_color = TUMcolor.TUMblue.value
    for obs in scenario.dynamic_obstacles:
        color = TUMcolor.TUMorange.value if obs.obstacle_id == 201 else ego_color
        draw_vehicle(obs, time_step, end_time, color, rnd)
    rnd.render()
    plt.show()


def plot_repair_lc(
        scenario: Scenario,
        time_step: int = None,
        save_path: str = None,
        plot_limits=None,
        end_time=None,
        repairing_results=None,
        prediction_results=None,
        ego_id=None,
        name=None,
        t_start=0,
        figsize=(6, 3),
):
    fig, ax = plt.subplots(1, 1, figsize=figsize)
    rnd = MPRenderer(ax=ax, plot_limits=plot_limits)
    # visualize scenario
    rnd.draw_params.time_begin = t_start
    if end_time:
        rnd.draw_params.time_end = end_time
    rnd.draw_params.lanelet_network.lanelet.fill_lanelet = False
    rnd.draw_params.dynamic_obstacle.draw_icon = True
    rnd.draw_params.dynamic_obstacle.trajectory.draw_trajectory = False
    rnd.draw_params.lanelet_network.lanelet.draw_start_and_direction = False
    scenario.draw(rnd)
    for obs in scenario.dynamic_obstacles:
        color = (
            TUMcolor.TUMblue.value
            if obs.obstacle_id == ego_id
            else TUMcolor.TUMorange.value
        )
        rnd.draw_params.dynamic_obstacle.draw_icon = True
        rnd.draw_params.dynamic_obstacle.vehicle_shape.occupancy.shape.edgecolor = (
            "#000000"
        )
        rnd.draw_params.dynamic_obstacle.vehicle_shape.occupancy.shape.facecolor = color
        obs.draw(rnd)
    obstacle_color = TUMcolor.TUMorange.value
    rnd.render()
    if repairing_results is not None:
        for res in repairing_results:
            draw_repairing_result(res, ax, t_start)
    if prediction_results is not None:
        for res in prediction_results:
            draw_prediction_result(res, ax, t_start)
    # show plot
    ax.set_xlim([plot_limits[0], plot_limits[1]])
    ax.set_ylim([plot_limits[2], plot_limits[3]])

    # save as .svg file
    if save_path is not None:
        if not os.path.exists(save_path):
            # Create a new directory because it does not exist
            os.makedirs(save_path)
        plt.savefig(f"{save_path}/" + name, dpi=300, bbox_inches="tight")
    else:
        plt.show(block=True)


markersize = 26


def draw_repairing_result(res: dict, ax: matplotlib.axes._axes.Axes, t_start: float):
    repaired_trajectory: List[CartesianState] = res["trajectory"]
    tc = res["tc"]
    color = TUMcolor.TUMblue.value
    marker = "o"
    repair_color = res["color"]
    if "offset" in res.keys():
        offset = res["offset"]
    else:
        offset = 0
    if "initial_trajectory" in res.keys():
        initial_trajectory = res["initial_trajectory"]
        for state in initial_trajectory[t_start:]:
            ax.scatter(
                state.position[0] + offset,
                state.position[1],
                edgecolor=TUMcolor.TUMblue.value,
                marker="o",
                facecolor="none",
                s=markersize,
                zorder=50,
            )
    for state in repaired_trajectory[t_start:]:
        if state.time_step > tc:
            color = repair_color
            marker = res["marker"]
        ax.scatter(
            state.position[0] - offset,
            state.position[1],
            s=markersize,
            edgecolor=color,
            marker=marker,
            facecolor=color if marker == "x" else "none",
            zorder=50,
        )


def draw_prediction_result(res: dict, ax: matplotlib.axes._axes.Axes, t_start):
    predicted_traj: List[CartesianState] = res["trajectory"]
    y_adjustment = res["offset"]
    color = res["color"]
    marker = res["marker"]

    for state in predicted_traj[t_start:]:
        ax.scatter(
            state.position[0],
            state.position[1] + y_adjustment,
            edgecolor=color,
            marker=marker,
            facecolor=color if marker == "x" else "none",
            s=markersize,
            zorder=50,
        )


def plot_mpc_ibr_profiles(
        ego_speed_profiles,
        obs_speed_profiles,
        ego_acc_profiles,
        obs_acc_profiles,
        save_plot=None,
):
    ego_speed = np.concatenate(ego_speed_profiles)
    obs_speed = np.concatenate(obs_speed_profiles)
    ego_acc = np.concatenate(ego_acc_profiles)
    obs_acc = np.concatenate(obs_acc_profiles)
    save_dir = Path("./output/figures")
    marker_style = ["o", "x", "*", "s", "2"]

    total_steps = len(ego_speed)
    time_steps = np.arange(total_steps)

    # for speed
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.plot(
        time_steps + 1,
        ego_speed,
        label=r"$V_{\textbf{ego}}$ Speed",
        linestyle="-",
        marker="o",
        color="DodgerBlue",
    )
    ax.plot(
        time_steps + 1,
        obs_speed,
        label=r"$V_1$ Speed",
        linestyle="-",
        marker="o",
        color="#E94F37",
    )
    ax.set_title(r"$\textbf{Speed Profile Over Rounds}$")
    ax.set_xlabel("Time Step")
    ax.set_ylabel(r"Speed $(m/s)$")
    # ax.grid(True)
    ax.legend(loc="lower left", fontsize=14)
    for boundary in range(0, total_steps + 10, 10):
        ax.axvline(boundary, color="gray", linestyle="--", linewidth=1)
    plt.tight_layout()
    if save_plot:
        filename = save_dir / "Speed Profile.pdf"
        fig.savefig(filename, dpi=300, bbox_inches="tight", format="pdf")
        print(f"saved: {filename}")
    plt.show()

    # for acceleration
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.plot(
        time_steps + 1,
        ego_acc,
        label=r"$V_{\textbf{ego}}$ Acceleration",
        linestyle="-",
        marker="o",
        color="DodgerBlue",
    )
    ax.plot(
        time_steps + 1,
        obs_acc,
        label=r"$V_1$ Acceleration",
        linestyle="-",
        marker="o",
        color="#E94F37",
    )
    ax.set_title(r"$\textbf{Acceleration Profile Over Rounds}$")
    ax.set_xlabel("Time Step")
    ax.set_ylabel(r"Acceleration ($m/s^2$)")
    # ax.grid(True)
    ax.legend(
        loc="lower left", fontsize=14, frameon=True, shadow=True, edgecolor="#FFFFFF"
    )
    for boundary in range(0, total_steps + 10, 10):
        ax.axvline(boundary, color="gray", linestyle="--", linewidth=1)
    plt.tight_layout()
    if save_plot:
        filename = save_dir / "Acceleration Profile.pdf"
        fig.savefig(filename, dpi=300, bbox_inches="tight", format="pdf")
        print(f"saved: {filename}")
    plt.show()


# TODO Interesting
def plot_scenario_with_traj(
        scenario, plot_limits, fig_size, title=None, save_plot=None, mode=None, passed_ego_id=None
):
    fig_size = (12, 8)
    # plot_limits = [1290525, 1290630, 6609680, 6609760] # for jena-16-3
    # plot_limits = [1209300, 1209430, 6170975, 6171080] # for aus-19-8
    # plot_limits = [1208990, 1209090, 6171040, 6171140] # for aus-11-3
    fig = plt.figure(figsize=fig_size)
    ax = fig.add_subplot(111)
    rnd = MPRenderer(ax=ax, plot_limits=plot_limits)
    # scenario.draw(rnd)
    scenario.lanelet_network.draw(rnd)

    rnd.draw_params.dynamic_obstacle.draw_icon = True
    text_infos = []
    for obs in scenario.dynamic_obstacles:
        color = "DodgerBlue" if obs.obstacle_id == passed_ego_id else "#E94F37"

        draw_params_dobs = DynamicObstacleParams()
        # draw_params_dobs.time_begin = 26
        if obs.obstacle_id == passed_ego_id:
            draw_params_dobs.draw_icon = True
        draw_params_dobs.draw_direction = True
        draw_params_dobs.facecolor = color
        draw_params_dobs.radius = 1.8
        draw_params_dobs.zorder = 2.0
        draw_params_dobs.opacity = 1.0
        obs.draw(rnd, draw_params=draw_params_dobs)

        pos = obs.initial_state.position
        if obs.obstacle_id == passed_ego_id:
            label = r"$V_{\textbf{ego}}$"
            # else:
            #    label = rf"$V_{{{obs.obstacle_id}}}$"
            text_infos.append((pos, label))

        if obs.prediction is not None:
            for occupancy in obs.prediction.occupancy_set:
                # print(f"[DEBUG]   Occupancy obs_id={obs.obstacle_id}, "
                #       f"time_step={occupancy.time_step}, center={occupancy.shape.center}")

                # if occupancy.time_step == obs.initial_state.time_step:
                #   continue
                draw_params_occ = OccupancyParams()
                draw_params_occ.shape.facecolor = color
                draw_params_occ.shape.opacity = 0.2
                draw_params_occ.shape.zorder = 1.0
                if obs.obstacle_id == passed_ego_id:
                    occupancy.draw(rnd, draw_params=draw_params_occ)

    rnd.render()
    """
    ax.plot(
        1209083.41936701,
        6169993.62123827,
        marker="*",
        color="orange",
        markersize=12,
        zorder=200,
    )
    """
    for pos, label in text_infos:
        if label == r"$V_{\textbf{ego}}$":
            ax.text(
                pos[0],
                pos[1] + 2.0,
                r"$\mathbf{%s}$" % label.replace("$", ""),
                fontsize=16,
                color="black",
                usetex=True,
                zorder=100,
                clip_on=False,
            )
        else:
            ax.text(
                pos[0],
                pos[1],
                r"$\mathbf{%s}$" % label.replace("$", ""),
                fontsize=13,
                color="black",
                usetex=True,
                zorder=100,
                clip_on=False,
            )

    colors = {"background": "#F6F7EB"}
    ax.set_facecolor(colors["background"])
    """
    if config.game.solve_type == 1:
        ax.set_title(r"Multi-Lane Merging and Overtaking Scenario", fontsize=18)
    elif config.game.solve_type == 2 or config.game.solve_type == 3:
        ax.set_title(r"$\mathbf{Nash \; Game}$", fontsize=18)
    else:
        ax.set_title(title, fontsize=18)
    ax.set_xlabel(r"x [$m$]", fontsize=18)
    ax.set_ylabel(r"y [$m$]", fontsize=18)
    """
    plt.tight_layout()
    fig.subplots_adjust(top=0.92, bottom=0.08, left=0.05, right=0.98)

    if save_plot:
        # save_dir = Path("./output/figures")
        # save_dir.mkdir(parents=True, exist_ok=True)
        # for fmt in ["pdf"]:
        #     filename = save_dir / f"{str(mode).replace(' ', '_')}.{fmt}"
        #     save_args = {"dpi": 300, "bbox_inches": "tight", "format": fmt}
        #     if fmt == "svg":
        #         save_args.update(
        #             {"facecolor": "none", "edgecolor": "none", "transparent": True}
        #         )
        #     fig.savefig(filename, **save_args)
        #     print("save", f"{fmt}", "file success!")
        cwd = Path.cwd()
        save_dir = cwd / "scenario_visualizations"
        save_dir.mkdir(parents=True, exist_ok=True)
        for fmt in ["pdf", "svg"]:
            filename = save_dir / f"{title}.{fmt}"
            save_args = {"dpi": 300, "bbox_inches": "tight", "format": fmt}
            if fmt == "svg":
                save_args.update(
                    {"facecolor": "none", "edgecolor": "none", "transparent": True}
                )
            fig.savefig(filename, **save_args)
            print("save", f"{fmt}", "file success!")
    plt.show()


def normalize_minmax(data):
    return (data - np.min(data)) / (np.max(data) - np.min(data))


def plot_cost_history(cost_history_ego, cost_history_obs, save_plot=None):
    iterations = list(range(1, len(cost_history_ego) + 1))
    cost_history_ego_norm = normalize_minmax(np.array(cost_history_ego))
    cost_history_obs_norm = normalize_minmax(np.array(cost_history_obs))

    plt.figure(figsize=(8, 5))
    plt.plot(
        iterations, cost_history_ego_norm, marker="o", label=r"$V_{\textbf{ego}}$ Cost"
    )
    plt.plot(iterations, cost_history_obs_norm, marker="s", label=r"$V_1$ Cost")

    plt.xlabel("Planning Cycle Number")
    plt.ylabel("Cost")

    step = len(cost_history_ego) // 5
    ticks_positions = 1 + np.array([i * step for i in range(5)])
    ticks_labels = np.linspace(1, 5, 5, dtype=int)
    plt.xticks(ticks_positions, ticks_labels)
    plt.title("Cost Evolution per Planning Cycle")
    plt.legend(loc="best", fontsize=14, framealpha=0.8)
    for boundary in ticks_positions:
        plt.axvline(boundary, color="gray", linestyle="--", linewidth=1)
    plt.tight_layout()
    save_dir = Path("./output/figures")
    if save_plot:
        filename = save_dir / "Cost Evolution per Planning Cycle.pdf"
        plt.savefig(filename, dpi=300, bbox_inches="tight", format="pdf")
        print(f"saved: {filename}")

    plt.show()


def plot_cost_diff_per_iteration_ego(cost_history_rounds, save_plot=None):
    # normalized_costs = [normalize_minmax(cost_list) for cost_list in cost_history_rounds]

    plt.figure(figsize=(8, 5))
    for round_idx, cost_list in enumerate(cost_history_rounds):
        iterations = np.arange(1, len(cost_list) + 1)
        plt.plot(iterations, cost_list, marker="o", label=f"Round {round_idx + 1}")
    plt.xlabel("Iteration")
    plt.xticks(iterations)
    plt.ylabel("Cost")
    plt.title(r"$V_{\textbf{ego}}$ Cost Difference per Iteration")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    save_dir = Path("./output/figures")
    if save_plot:
        filename = save_dir / "Cost Difference per Iteration EGO.pdf"
        plt.savefig(filename, dpi=300, bbox_inches="tight", format="pdf")
        print(f"saved: {filename}")

    plt.show()


def plot_cost_diff_per_iteration_obs(cost_history_rounds, save_plot=None):
    plt.figure(figsize=(8, 5))
    for round_idx, cost_list in enumerate(cost_history_rounds):
        iterations = np.arange(1, len(cost_list) + 1)
        plt.plot(iterations, cost_list, marker="o", label=f"Round {round_idx + 1}")
    plt.xlabel("Iteration")
    plt.xticks(iterations[::1])
    plt.ylabel("Cost")
    plt.title(r"$V_1$ Cost Difference per Iteration")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    save_dir = Path("./output/figures")
    if save_plot:
        filename = save_dir / "Cost Difference per Iteration OBS.pdf"
        plt.savefig(filename, dpi=300, bbox_inches="tight", format="pdf")
        print(f"saved: {filename}")

    plt.show()


def plot_MPC_IBR_computation_times(rounds_times, save_plot=None):
    rounds = list(range(1, len(rounds_times) + 1))

    plt.figure(figsize=(8, 5))
    plt.plot(rounds, rounds_times, marker="o", linestyle="-")
    plt.xlabel("Planning Cycle Number")
    plt.xticks(rounds[::1])
    plt.ylabel("Computation Time (s)")
    plt.title("Computation Time per Planning Cycle")
    # plt.grid(True)

    for boundary in range(1, len(rounds_times) + 1, 1):
        plt.axvline(boundary, color="gray", linestyle="--", linewidth=1)
    plt.tight_layout()
    save_dir = Path("./output/figures")
    if save_plot:
        filename = save_dir / "round_computation_times.pdf"
        plt.savefig(filename, dpi=300, bbox_inches="tight", format="pdf")
        print(f"saved: {filename}")
    plt.show()


def plot_MPC_IBR_computation_times_boxplot(execution_times, save_plot=None):
    plt.figure(figsize=(6, 8))
    rounds = range(1, len(execution_times["round"]) + 1)
    plt.boxplot(
        execution_times["round"],
        vert=True,
        patch_artist=True,
        boxprops=dict(facecolor="skyblue", color="blue"),
        medianprops=dict(color="red"),
        whiskerprops=dict(color="blue"),
        capprops=dict(color="blue"),
        flierprops=dict(color="red", markeredgecolor="red"),
    )
    plt.title("Computation Time per Planning Cycle")
    plt.ylabel("Computation Time (s)")
    plt.xlabel("Planning Cycle Number")
    plt.xticks(rounds)
    save_dir = Path("./output/figures")
    if save_plot:
        filename = save_dir / "round_computation_times_boxplot.pdf"
        plt.savefig(filename, dpi=300, bbox_inches="tight", format="pdf")
        print(f"saved: {filename}")
    plt.show()


def plot_ego_obs_computation_times_scatter(execution_times, save_plot=None):
    plt.figure(figsize=(8, 5))
    rounds = range(1, len(execution_times["ego"]) + 1)
    for i, r in enumerate(rounds):
        ego_times = execution_times["ego"][i]
        x_ego = [r] * len(ego_times)
        plt.scatter(
            x_ego,
            ego_times,
            color="DodgerBlue",
            label=r"$V_{\textbf{ego}}$" if i == 0 else "",
            alpha=0.5,
        )

        obs_times = execution_times["obs"][i]
        x_obs = [r] * len(obs_times)
        plt.scatter(
            x_obs,
            obs_times,
            color="#E94F37",
            label=r"$V_1$" if i == 0 else "",
            alpha=0.5,
        )
    plt.title(r"Computation Times for $V_{\textbf{ego}}$ and $V_1$")
    plt.xlabel("Planning Cycle Number")
    plt.ylabel("Computation Time (s)")
    plt.xticks(rounds)
    legend_patches = [
        mpatches.Patch(color="DodgerBlue", label=r"$V_{\textbf{ego}}$"),
        mpatches.Patch(color="#E94F37", label=r"$V_1$"),
    ]
    plt.legend(handles=legend_patches, loc="best")

    if save_plot:
        save_dir = Path("./output/figures")
        save_dir.mkdir(parents=True, exist_ok=True)
        filename = save_dir / "round_computation_times_scatter.pdf"
        plt.savefig(filename, dpi=300, bbox_inches="tight", format="pdf")
        print(f"saved: {filename}")

    plt.show()


def plot_svo_evolution(svo_list, save_plot=None):
    plt.figure(figsize=(8, 5))
    rounds = range(1, len(svo_list) + 1)
    plt.plot(rounds, svo_list, marker="o", linestyle="-")
    plt.title("Obstacle's SVO Evolution per Planning Cycle")
    plt.xlabel("Planning Cycle Number")
    plt.ylabel("SVO")
    plt.xticks(rounds)
    plt.tight_layout()
    save_dir = Path("./output/figures")
    if save_plot:
        filename = save_dir / "Obstacle's SVO Evolution per Planning Cycle.pdf"
        plt.savefig(filename, dpi=300, bbox_inches="tight", format="pdf")
        print(f"saved: {filename}")
    plt.show()


def plot_reference_path(reference_path):
    x = reference_path[:, 0]
    y = reference_path[:, 1]

    plt.figure(figsize=(10, 6))
    plt.plot(x, y, marker="o", linestyle="None", markersize=2, linewidth=1)
    plt.title("Reference Path Trajectory")
    plt.xlabel("X Coordinate")
    plt.ylabel("Y Coordinate")
    plt.axis("equal")
    plt.grid(True)
    plt.show()


def plot_clcs_domain(domain):
    plt.figure(figsize=(8, 6))
    points = np.array(domain)
    plt.scatter(points[:, 0], points[:, 1], c="red", s=3, label="Projection Domain")
    plt.title("CLCS Projection Domain")
    plt.axis("equal")
    plt.legend()
    plt.show()


def min_max_normalize(data):
    data = np.array(data)
    return (data - data.min()) / (data.max() - data.min())


def plot_cost_history_with_sumo(
        cost_egoism, cost_courtesy, cost_total, solve_type, save_plot=None, scenario_name=None
):
    plt.figure(figsize=(9, 5))
    if len(cost_total) == 0:
        return

    steps = np.arange(0, len(cost_total))

    cost_history_ego_norm = min_max_normalize(np.array(cost_egoism))
    cost_history_courtesy_norm = min_max_normalize(np.array(cost_courtesy))
    cost_history_total_norm = min_max_normalize(np.array(cost_total))
    plt.plot(
        steps, cost_history_ego_norm, linestyle="-", label="egoism", color="DodgerBlue"
    )
    plt.plot(
        steps,
        cost_history_courtesy_norm,
        linestyle="-",
        label="courtesy",
        color="#E94F37",
    )
    plt.plot(
        steps, cost_history_total_norm, linestyle="-", label="total", color="#00a15c"
    )

    plt.xlabel("Time Step",fontsize=20)
    plt.ylabel("Cost",fontsize=20)

    # if solve_type == 1:
    #     plt.title(
    #         r"$\textbf{Stackelberg Game Cost Evolution per Time-Step}$", fontsize=18
    #     )
    # elif solve_type == 3:
    #     plt.title(r"$\textbf{Nash Game Cost Evolution per Time-Step}$", fontsize=18)
    # elif solve_type == 7:
    #     plt.title(
    #         r"$\textbf{Reactive Planner Cost Evolution per Time-Step}$", fontsize=18
    #     )
    plt.legend(loc="best", fontsize=20, framealpha=0.8)
    plt.tight_layout()
    save_dir = Path("./output/figures")
    save_dir.mkdir(parents=True, exist_ok=True)
    if save_plot:
        if solve_type == 1:
            filename = save_dir / f"{scenario_name}_cost_evolution_no.pdf"
        elif solve_type == 3:
            filename = save_dir / "Nash Game Cost Evolution per Time-Step.pdf"
        elif solve_type == 7:
            filename = save_dir / "Reactive Planner Cost Evolution per Time-Step.pdf"
        plt.savefig(filename, dpi=300, bbox_inches="tight", format="pdf")
        print(f"saved: {filename}")

    plt.show()


def plot_cost_history_with_sumo_log(
        cost_egoism, cost_courtesy, cost_total, solve_type, save_plot=None
):
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(
        cost_egoism,
        label="ego",
        color="DodgerBlue",
        linestyle="-",
        markersize=4,
        alpha=0.8,
    )
    ax.plot(
        cost_courtesy,
        label="courtesy",
        color="#E94F37",
        linestyle="-",
        markersize=4,
        alpha=0.8,
    )
    ax.plot(
        cost_total,
        label="total",
        color="#00a15c",
        linestyle="-",
        markersize=4,
        alpha=0.8,
    )

    ax.set_yscale("symlog", linthresh=1)
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Cost")

    if solve_type == 1:
        plt.title(
            r"$\textbf{Stackelberg Game Cost Evolution per Time-Step}$", fontsize=18
        )
    elif solve_type == 3:
        plt.title(r"$\textbf{Nash Game Cost Evolution per Time-Step}$", fontsize=18)
    elif solve_type == 7:
        plt.title(
            r"$\textbf{Reactive Planner Cost Evolution per Time-Step}$", fontsize=18
        )
    plt.legend(loc="best", fontsize=14, framealpha=0.8)
    plt.tight_layout()
    save_dir = Path("./output/figures")
    save_dir.mkdir(parents=True, exist_ok=True)
    if save_plot:
        if solve_type == 1:
            filename = save_dir / "Stackelberg Game Cost Evolution per Time-Step.pdf"
        elif solve_type == 3:
            filename = save_dir / "Nash Game Cost Evolution per Time-Step.pdf"
        elif solve_type == 7:
            filename = save_dir / "Reactive Planner Cost Evolution per Time-Step.pdf"
        plt.savefig(filename, dpi=300, bbox_inches="tight", format="pdf")
        print(f"saved: {filename}")

    plt.show()


def plot_profile_history_with_sumo(speed, acceleration, solve_type, save_plot=None, scenario_name=None):
    if len(speed) == 0:
        return
    steps = np.arange(0, len(speed))

    # plot speed
    plt.figure(figsize=(9, 5))
    plt.plot(steps, speed, linestyle="-", color="DodgerBlue", label="speed")

    plt.ylabel(r"Speed ($m/s$)",fontsize=20)
    plt.xlabel("Time Step",fontsize=20)

    # if solve_type == 1:
    #     plt.title(
    #         r"$\textbf{Stackelberg Game Speed Profile per Time-Step}$", fontsize=18
    #     )
    # elif solve_type == 3:
    #     plt.title(r"$\textbf{Nash Game Speed Profile per Time-Step}$", fontsize=18)
    # elif solve_type == 7:
    #     plt.title(
    #         r"$\textbf{Reactive Planner Speed Profile per Time-Step}$", fontsize=18
    #     )
    #plt.legend(loc="best", fontsize=18, framealpha=0.8)
    plt.tight_layout()
    save_dir = Path("./output/figures")
    if save_plot:
        if solve_type == 1:
            filename = save_dir / f"{scenario_name}_Speed_Profile_no.pdf"
        elif solve_type == 3:
            filename = save_dir / "Nash Game Speed Profile per Time-Step.pdf"
        elif solve_type == 7:
            filename = save_dir / "Reactive Planner Speed Profile per Time-Step.pdf"
        plt.savefig(filename, dpi=300, bbox_inches="tight", format="pdf")
        print(f"saved: {filename}")

    # plot acceleration
    plt.figure(figsize=(9, 5))
    plt.plot(steps, acceleration, linestyle="-", color="#E94F37", label="acceleration")

    plt.ylabel(r"Acceleration ($m/s^2$)",fontsize=20)
    plt.xlabel("Time Step",fontsize=20)
    # if solve_type == 1:
    #     plt.title(
    #         r"$\textbf{Stackelberg Game Acceleration Profile per Time-Step}$",
    #         fontsize=18,
    #     )
    # elif solve_type == 3:
    #     plt.title(
    #         r"$\textbf{Nash Game Acceleration Profile per Time-Step}$", fontsize=18
    #     )
    # elif solve_type == 7:
    #     plt.title(
    #         r"$\textbf{Reactive Planner Acceleration Profile per Time-Step}$",
    #         fontsize=18,
    #     )
    #plt.legend(loc="best", fontsize=18, framealpha=0.8)
    plt.tight_layout()
    save_dir = Path("./output/figures")
    if save_plot:
        if solve_type == 1:
            filename = (
                    save_dir / f"{scenario_name}_Acceleration_Profile_no.pdf"
            )
        elif solve_type == 3:
            filename = save_dir / "Nash Game Acceleration Profile per Time-Step.pdf"
        elif solve_type == 7:
            filename = (
                    save_dir / "Reactive Planner Acceleration Profile per Time-Step.pdf"
            )
        plt.savefig(filename, dpi=300, bbox_inches="tight", format="pdf")
        print(f"saved: {filename}")

    plt.show()


def plot_position_history_with_sumo(
        scenario, ego_pos, obs_pos, solve_type, save_plot=None, show_time=None
):
    step = np.arange(len(ego_pos))
    ego_pos = np.asarray(ego_pos)
    # plot_limits = [1209300, 1209430, 6170975, 6171080]  # for Ausburg-19-8
    # plot_limits = [1219070, 1219170, 6375875, 6375940]  # for Erlangen-5-1
    plot_limits = [1290525, 1290630, 6609680, 6609760]  # for jena-16-3
    # plot_limits = [1208990, 1209090, 6171040, 6171140]  # for ausburg-11-3
    fig, ax = plt.subplots(figsize=(12, 8))

    # plot_limits = [10, 85, -8, 5] # for ZAW scenario
    # fig, ax = plt.subplots(figsize=(12, 5))

    rnd = MPRenderer(ax=ax, plot_limits=plot_limits)
    scenario.lanelet_network.draw(rnd)
    text_infos = []
    ego_start = ego_pos[0]
    text_infos.append((ego_start, r"$V_{\textbf{ego}}$"))
    i = 0
    # obs_ids = [201, 202] # for ZAW scenario
    obs_ids = [3004, 3002, 3003]  # for jena-16-3 scenario
    # obs_ids = [3003, 3004, 3005, 3006]  # for ausburg-19-8
    # obs_ids = [3001, 3003, 3005, 3006]  # for erlangen-5-1
    # obs_ids = [3001, 3002, 3003, 3005]  # for ausburg-11-3
    obs_colors = ["#FFF0F5", "#708090", "#8B7765", "#000000"]
    oid_to_color = {oid: color for oid, color in zip(obs_ids, obs_colors)}
    for i, oid in enumerate(obs_ids):
        if oid in obs_pos and len(obs_pos[oid]) > 0:
            obs_start = np.asarray(obs_pos[oid])[0]
            label = rf"$V_{{{i}}}$"
            text_infos.append((obs_start, label))

    rnd.draw_params.dynamic_obstacle.draw_icon = True
    for obs in scenario.dynamic_obstacles:
        color = "DodgerBlue" if obs.obstacle_id == ego_id else "#E94F37"
        if obs.obstacle_id == ego_id:
            draw_params_dobs = DynamicObstacleParams()
            draw_params_dobs.draw_icon = True
            draw_params_dobs.draw_direction = True
            draw_params_dobs.facecolor = color
            draw_params_dobs.radius = 1.8
            draw_params_dobs.zorder = 10000
            draw_params_dobs.opacity = 1.0
            obs.draw(rnd, draw_params=draw_params_dobs)

    rnd.render()

    for pos, label in text_infos:
        # for jena-16-3 scenario
        if pos[0] < 1290525 or pos[0] > 1290630 or pos[1] < 6609680 or pos[1] > 6609760:
            # for ausburg-19-8
            # if pos[0] < 1209300 or pos[0] > 1209430 or pos[1] < 6170975 or pos[1] > 6171080:
            # for erlangen-5-1
            # if pos[0] < 1219070 or pos[0] > 1219170 or pos[1] < 6375875 or pos[1] > 6375940:
            # for ausburg-11-3
            # if pos[0] < 1208990 or pos[0] > 1209090 or pos[1] < 6171040 or pos[1] > 6171140:
            continue
        if label == r"$V_{\textbf{ego}}$":
            ax.text(
                pos[0] + 1,
                pos[1] + 1,
                r"$\mathbf{%s}$" % label.replace("$", ""),
                fontsize=14,
                color="black",
                usetex=True,
                zorder=1000,
                clip_on=False,
            )
        else:
            ax.text(
                pos[0] + 1,
                pos[1] + 1,
                r"$\mathbf{%s}$" % label.replace("$", ""),
                fontsize=14,
                color="black",
                usetex=True,
                zorder=1000,
                clip_on=False,
            )

    ax.set_facecolor("#F6F7EB")

    # plot position

    if show_time:
        sc = ax.scatter(
            ego_pos[:, 0],
            ego_pos[:, 1],
            c=step,
            cmap="jet",
            s=30,
            label="ego",
            zorder=1000,
        )
        # for ZAW scenario
        # cbar = plt.colorbar(sc, ax=ax, aspect=25, pad=0.15, orientation="horizontal")
        # for augsburg-19-8
        cbar = plt.colorbar(sc, ax=ax, aspect=25, pad=0.01)
        # for erlangen-5-1
        # cbar = plt.colorbar(sc, ax=ax, aspect=25, pad=0.01, shrink = 0.8)
        cbar.set_label("time step")
    else:
        ax.plot(
            ego_pos[:, 0],
            ego_pos[:, 1],
            "-",
            lw=2,
            color="DodgerBlue",
            label="ego",
            zorder=1000,
        )

    for oid, traj in obs_pos.items():
        traj = np.asarray(traj)
        if oid in oid_to_color:
            ax.plot(
                traj[:, 0],
                traj[:, 1],
                "-",
                color=oid_to_color[oid],
                lw=10,
                label=f"obs {oid}",
                zorder=900,
            )
    ego_color = "DodgerBlue"
    legend_elems = []
    j = 0
    legend_elems.append(
        Line2D(
            [0],
            [0],
            color=ego_color,
            lw=2,
            marker="o",
            markersize=6,
            label=r"$V_{\textbf{ego}}$",
        )
    )
    for i, oid in enumerate(obs_ids):
        if oid in oid_to_color:
            legend_elems.append(
                Line2D(
                    [0],
                    [0],
                    color=oid_to_color[oid],
                    lw=5,
                    linestyle="-",
                    label=rf"$V_{{\textbf{{{i}}}}}$",
                )
            )
    ax.legend(handles=legend_elems, loc="best", framealpha=0.8, fontsize=12)

    ax.set_aspect("equal", adjustable="box")
    ax.set_facecolor("#F6F7EB")
    plt.tight_layout()
    save_dir = Path("./output/figures")
    if save_plot:
        if solve_type == 1:
            filename = save_dir / "Stackelberg Game Position Profile per Time-Step.pdf"
        elif solve_type == 3:
            filename = save_dir / "Nash Game Position Profile per Time-Step.pdf"
        elif solve_type == 7:
            filename = save_dir / "Reactive Planner Position Profile per Time-Step.pdf"
        plt.savefig(filename, dpi=300, bbox_inches="tight", format="pdf")
        print(f"saved: {filename}")

    plt.show()


def flatten_and_compute_jerk(acc_profiles):
    # acc_flat = np.array(acc_profiles).flatten()
    jerk = np.diff(acc_profiles)
    return jerk


def plot_jerk_history_with_sumo(
        acc_stackelberg, acc_nash, acc_reactive, acc_reactive_failed, save_plot=None
):
    jerk_stackelberg = flatten_and_compute_jerk(acc_stackelberg)
    jerk_nash = flatten_and_compute_jerk(acc_nash)
    jerk_reactive = flatten_and_compute_jerk(acc_reactive)
    jerk_reactive_failed = flatten_and_compute_jerk(acc_reactive_failed)
    steps = np.arange(1, len(jerk_stackelberg) + 1)
    # plot jerk
    plt.figure(figsize=(9, 5))
    plt.plot(
        steps, jerk_stackelberg, label="Stackelberg", linestyle="-", color="DodgerBlue"
    )
    plt.plot(steps, jerk_nash, label="Nash", linestyle="-", color="#E94F37")
    plt.plot(steps, jerk_reactive, label="Reactive", linestyle="-", color="#00a15c")
    plt.plot(
        steps,
        jerk_reactive_failed,
        label="Reactive failed",
        linestyle="-.",
        color="#000000",
    )
    plt.ylabel(r"Jerk ($m/s^3$)")
    plt.xlabel("Time Step")
    # plt.title(r"$\textbf{Jerk Comparison of Different Planners}$", fontsize=18)
    plt.legend(loc="best", fontsize=18, framealpha=0.8)
    plt.tight_layout()
    save_dir = Path("./output/figures")
    if save_plot:
        filename = save_dir / "Jerk Profile per Time-Step.pdf"

        plt.savefig(filename, dpi=300, bbox_inches="tight", format="pdf")
        print(f"saved: {filename}")

    plt.show()


def plot_acc_history_with_sumo(
        acc_stackelberg, acc_nash, acc_reactive, acc_reactive_failed, save_plot=None
):
    steps = np.arange(1, len(acc_stackelberg) + 1)
    # plot jerk
    plt.figure(figsize=(9, 5))
    plt.plot(
        steps, acc_stackelberg, label="Stackelberg", linestyle="-", color="DodgerBlue"
    )
    plt.plot(steps, acc_nash, label="Nash", linestyle="-", color="#E94F37")
    plt.plot(steps, acc_reactive, label="Reactive", linestyle="-", color="#00a15c")
    plt.plot(
        steps,
        acc_reactive_failed,
        label="Reactive failed",
        linestyle="-.",
        color="#000000",
    )
    plt.ylabel(r"Acceleration ($m/s^2$)")
    plt.xlabel("Time Step")
    # plt.title(r"$\textbf{Jerk Comparison of Different Planners}$", fontsize=18)
    plt.legend(loc="best", fontsize=18, framealpha=0.8)
    plt.tight_layout()
    save_dir = Path("./output/figures")
    if save_plot:
        filename = save_dir / "Acceleration Profile per Time-Step.pdf"

        plt.savefig(filename, dpi=300, bbox_inches="tight", format="pdf")
        print(f"saved: {filename}")

    plt.show()


def plot_vel_history_with_sumo(
        vel_stackelberg, vel_nash, vel_reactive, vel_reactive_failed, save_plot=None
):
    steps = np.arange(1, len(vel_stackelberg) + 1)
    # plot jerk
    plt.figure(figsize=(9, 5))
    plt.plot(
        steps, vel_stackelberg, label="Stackelberg", linestyle="-", color="DodgerBlue"
    )
    plt.plot(steps, vel_nash, label="Nash", linestyle="-", color="#E94F37")
    plt.plot(steps, vel_reactive, label="Reactive", linestyle="-", color="#00a15c")
    plt.plot(
        steps,
        vel_reactive_failed,
        label="Reactive failed",
        linestyle="-.",
        color="#000000",
    )
    plt.ylabel(r"Speed ($m/s$)")
    plt.xlabel("Time Step")
    # plt.title(r"$\textbf{Jerk Comparison of Different Planners}$", fontsize=18)
    plt.legend(loc="best", fontsize=18, framealpha=0.8)
    plt.tight_layout()
    save_dir = Path("./output/figures")
    if save_plot:
        filename = save_dir / "Speed Profile per Time-Step.pdf"

        plt.savefig(filename, dpi=300, bbox_inches="tight", format="pdf")
        print(f"saved: {filename}")

    plt.show()


def plot_svo_history_with_sumo(svo_history, save_plot=None):
    # plot jerk
    plt.figure(figsize=(9, 5))
    for pid, hist in svo_history.items():
        y = [float(np.asarray(v)) for v in hist]
        x = range(len(y))
        plt.plot(x, y, label=f"{pid}")
    plt.ylabel(r"SVO")
    yticks = [0, np.pi / 6, np.pi / 4, np.pi / 3, np.pi / 2]
    ylabels = [
        r"0",
        r"$\frac{\pi}{6}$",
        r"$\frac{\pi}{4}$",
        r"$\frac{\pi}{3}$",
        r"$\frac{\pi}{2}$",
    ]
    plt.yticks(yticks, ylabels)
    plt.xlabel("Time Step")
    plt.legend(loc="best", fontsize=18, framealpha=0.8)
    plt.tight_layout()
    save_dir = Path("./output/figures")
    if save_plot:
        filename = save_dir / "SVO Evolution of Different Players.pdf"

        plt.savefig(filename, dpi=300, bbox_inches="tight", format="pdf")
        print(f"saved: {filename}")

    plt.show()


def plot_solve_time_from_scenarios(
        st_data_1, st_data_2, st_data_3, nash_data_1, nash_data_2, nash_data_3
):
    def flatten_data(data):
        arr = np.array(data)
        if arr.ndim == 2 and arr.shape[1] == 1:
            arr = arr.flatten()
        return arr

    st_data = np.column_stack(
        [flatten_data(st_data_1), flatten_data(st_data_2), flatten_data(st_data_3)]
    )
    nash_data = np.column_stack(
        [
            flatten_data(nash_data_1),
            flatten_data(nash_data_2),
            flatten_data(nash_data_3),
        ]
    )

    time_steps = np.arange(90)

    st_mean = np.mean(st_data, axis=1)
    st_std = np.std(st_data, axis=1)

    nash_mean = np.mean(nash_data, axis=1)
    nash_std = np.std(nash_data, axis=1)

    plt.figure(figsize=(9, 5))
    plt.plot(time_steps, st_mean, label="ST (mean)", color="DodgerBlue")
    plt.fill_between(
        time_steps,
        np.maximum(st_mean - st_std, 0),
        st_mean + st_std,
        color="DodgerBlue",
        alpha=0.3,
    )

    plt.plot(time_steps, nash_mean, label="Nash (mean)", color="#E94F37")
    plt.fill_between(
        time_steps,
        np.maximum(nash_mean - nash_std, 0),
        nash_mean + nash_std,
        color="#E94F37",
        alpha=0.3,
    )
    plt.xlabel("Time Step")
    plt.ylabel("Solve Time (s)")
    plt.title(r"$\textbf{Solve Time Comparison}$", fontsize=18)
    plt.legend(loc="best", fontsize=18, framealpha=0.8)
    plt.grid(True)
    plt.tight_layout()
    st_all = st_data.flatten()
    nash_all = nash_data.flatten()

    print("ST Solve Time (Total {} values):".format(len(st_all)))
    print("Mean   :", np.mean(st_all))
    print("Median :", np.median(st_all))
    print("Max    :", np.max(st_all))
    print()
    print("Nash Solve Time (Total {} values):".format(len(nash_all)))
    print("Mean   :", np.mean(nash_all))
    print("Median :", np.median(nash_all))
    print("Max    :", np.max(nash_all))
    save_plot = True
    save_dir = Path("./output/figures")
    if save_plot:
        filename = save_dir / "Solve Time Comparison.pdf"

        plt.savefig(filename, dpi=300, bbox_inches="tight", format="pdf")
        print(f"saved: {filename}")

    plt.show()
