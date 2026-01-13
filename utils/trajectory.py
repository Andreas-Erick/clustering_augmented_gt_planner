import copy
import logging
import math
import multiprocessing
from copy import deepcopy
from multiprocessing.context import Process
from typing import List, Optional

import commonroad_dc.pycrcc as pycrcc
import numpy as np
from commonroad.planning.planning_problem import PlanningProblem
from commonroad.scenario.obstacle import DynamicObstacle
from commonroad.scenario.scenario import Scenario
from commonroad_crime.utility.simulation import Maneuver
from commonroad_route_planner.route_planner import RoutePlanner
from commonroad_rp.cost_function import DefaultCostFunction
from commonroad_rp.reactive_planner import ReactivePlanner
from commonroad_rp.trajectories import TrajectorySample
from commonroad_rp.utility.config import ReactivePlannerConfiguration
from commonroad_rp.utility.utils_coordinate_system import CoordinateSystem

from clustering.TrajectoryClusterer import TrajectoryClusterer
from configurations.configuration import Configuration
from utils.utilities import find_target_lane

LOGGER_PRINT = False
if LOGGER_PRINT:
    logger = logging.getLogger("RP_LOGGER")
    logger.setLevel(logging.ERROR)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.DEBUG)

    formatter = logging.Formatter("[%(levelname)s] %(name)s: %(message)s")
    console_handler.setFormatter(formatter)

    if not logger.handlers:
        logger.addHandler(console_handler)


class SampleResult(object):
    """
    class represents the sample result with regard to a reference path
    """

    def __init__(
            self,
            planning_problem: PlanningProblem,
            ego: DynamicObstacle,
            traj_set: List[TrajectorySample],
            t_start,
            ref_path: np.ndarray = None,
            desired_v: float = None,
    ):
        self.planning_problem = planning_problem
        self.ego = ego
        self.traj_set = traj_set
        self.ref_path = ref_path
        self.desired_v = desired_v
        self.t_start = t_start
        self.traj_set = traj_set

    def sort(self):
        """
        Sorts the trajectory samples in ascending order of their cost.
        """
        cost_function = DefaultCostFunction(desired_speed=self.desired_v)
        for traj in self.traj_set:
            traj._cost = cost_function.evaluate(traj)

        self.traj_set.sort(key=lambda traj: traj._cost)


class TrajectorySampler:
    """
    class of trajectory generator
    """

    def __init__(
            self,
            scenario: Scenario,
            planning_problem: PlanningProblem,
            config: ReactivePlannerConfiguration,
            # config: Configuration,
            ego_id: int,
            follower_id: int = None,
    ):
        self.scenario = scenario
        self.config = config
        self.config.scenario = scenario
        self.config.planning_problem = planning_problem
        self.config.planning_problem.initial_state.slip_angle = 0.0   #Added line for bug fix
        # initialize reactive planner
        self.planner = ReactivePlanner(self.config)
        # owner of the trajectories
        self.ego_id = ego_id
        self.follower_id = follower_id
        self.ego_vehicle = self.scenario.obstacle_by_id(self.ego_id)
        self.planning_problem = planning_problem
        self.a_range = [-8, 8]

        self.planner.x_0 = self.ego_vehicle.initial_state
        if not hasattr(self.planner.x_0, "steering_angle"):
            self.planner.x_0.steering_angle = 0

    def update_collision_checker(self):
        # remove ego vehicle itself and its follower.
        scenario_cc = deepcopy(self.scenario)
        scenario_cc.remove_obstacle(scenario_cc.obstacle_by_id(self.ego_id))
        if self.follower_id:
            scenario_cc.remove_obstacle(scenario_cc.obstacle_by_id(self.follower_id))
        self.planner.set_collision_checker(scenario_cc)

    def compute_desired_ref_v(self, action: Maneuver, time_step):
        """
        find the target center lane and the desired velocity of the ego vehicle
        :param action: maneuver
        """
        # initialize desired v with initial velocity
        desired_v = self.ego_vehicle.prediction.trajectory.state_at_time_step(
            time_step
        ).velocity
        a = 0
        j = 1
        # compute reference path
        print([attr for attr in dir(Maneuver) if not attr.startswith("_")])

        if action in [Maneuver.STEERRIGHT]:
            ref_path, target_lanelet_ids = find_target_lane(
                self.scenario, self.planning_problem.initial_state, direction="right"
            )
        elif action in [Maneuver.STEERLEFT]:
            ref_path, target_lanelet_ids = find_target_lane(
                self.scenario, self.planning_problem.initial_state, direction="left"
            )
        else:
            # no target lane, use route planner
            route_planner = RoutePlanner(
                self.scenario.lanelet_network, self.planning_problem
            )
            ref_path = route_planner.plan_routes().retrieve_first_route().reference_path
            _, target_lanelet_ids = find_target_lane(
                self.scenario, self.planning_problem.initial_state
            )
        # compute reference velocity
        if action in [Maneuver.BRAKE]:
            a = -self.config.vehicle.a_max
            j = self.config.vehicle.j_min
        elif action in [Maneuver.BRAKE]:
            a = self.config.vehicle.a_max
            j = self.config.vehicle.j_max
        # limit acceleration. avoid too large/small terminal velocity that results in no sample
        a = np.clip(a, self.a_range[0], self.a_range[1])
        # consider constraint of maximum jerk
        desired_v = np.clip(
            desired_v + a / j * a * 0.5 + a * (self.planner.horizon - a / j),
            0,
            self.config.vehicle.v_max,
        )
        return self.adjust_columns(ref_path), desired_v, target_lanelet_ids

    @staticmethod
    def adjust_columns(matrix):
        # eliminate small deviations of reference path,
        # which will lead to large change in kappa and can't pass kinematic check
        rows, cols = matrix.shape
        for col in range(cols):
            for row in range(rows - 1):
                if abs(matrix[row, col] - matrix[row + 1, col]) < 1e-5:
                    matrix[row + 1, col] = matrix[row, col]
        return matrix

    def merge_sample_results(self, results: List[SampleResult]):
        """
        merge sample results from different maneuvers to one object
        """
        ego = results[0].ego
        planning_problem = results[0].planning_problem
        t_start = results[0].t_start
        traj_set = []
        maneuvers = []
        for res in results:
            assert (
                    res.ego == ego
                    and res.planning_problem == planning_problem
                    and res.t_start == t_start
            ), "Only merge results with the same ego and planning problem"
            traj_set += res.traj_set
            maneuvers.append(res.maneuver)
        # ref_path is the same as the first sample result
        return SampleResult(
            planning_problem, ego, traj_set, maneuvers, t_start, results[0].ref_path
        )

    def generate_trajectories(self, sample_level, time_step=0, ref_path_out=None,
                              incresing_sampling_level=True, fixed_sampling_level=4,
                              break_after_timeout=None, timeout=None, cluster_config=None, plot_config=None):
        """
        generate a trajectory set according to reference line by reactive planner
        :param sample_level: 1-4, for reactive planner
        :param time_step: starting time step of the samples
        :param ref_path_out: possible to define reference path by input
        :param break_after_timeout: if the kinematics check should end after a certain time
        :param timeout:  after how much time the kinematics check should timeout
        :param cluster_config: configuration for clustering
        :param plot_config: configuration for plotting
        :return: sample result
        """
        print(f"[ReactivePlanner] sampling trajectories for vehicle {self.ego_id}")
        # set collision checker
        self.update_collision_checker()
        # *************************************
        # Init and Goal State
        # *************************************
        # define initial state

        self.planner.set_reference_path(ref_path_out)
        v_cur = self.ego_vehicle.initial_state.velocity
        desired_velocity = v_cur
        if self.config.game.need_step_vel_control:
            if desired_velocity > 20.0:
                desired_velocity = 15.0
            elif desired_velocity > 15.0:
                desired_velocity = 8.0
            elif desired_velocity > 5.0:
                desired_velocity = 5.0
        print(
            f"[ReactivePlanner] desired velocity is too high, set to {desired_velocity} m/s"
        )

        self.planner.set_desired_velocity(desired_velocity)

        self.planner.reset(
            self.config,
            collision_checker=self.planner.collision_checker,
            coordinate_system=CoordinateSystem(ref_path_out),
        )

        # get curvilinear initial states
        x_0_lon, x_0_lat = self.planner.x_0_cl

        self.planner._low_vel_mode = (
            True
            if self.planner.x_0.velocity < self.config.planning.low_vel_mode_threshold
            else False
        )
        if LOGGER_PRINT:
            logger.info(
                "==============================================================="
            )
            logger.info(
                "=================== Starting Planning Cycle ==================="
            )
            logger.info(f"==== Initial state Cartesian ====")
            logger.info(f"time_step={self.planner.x_0.time_step}")
            logger.info(
                f"position={self.planner.x_0.position}, steering_angle={self.planner.x_0.steering_angle}, velocity={self.planner.x_0.velocity}"
            )
            logger.info(
                f"orientation={self.planner.x_0.orientation}, acceleration={self.planner.x_0.acceleration}, yaw_rate={self.planner.x_0.yaw_rate}"
            )
            logger.info(f"==== Initial state Curvilinear ====")
            logger.info(f"longitudinal state = {x_0_lon}")
            logger.info(f"lateral state = {x_0_lat}")
            logger.info(f"==== Target states ====")
            logger.info(
                f"longitudinal driving mode: {self.config.sampling.longitudinal_mode}"
            )
            logger.info(f"desired velocity: {self.planner._desired_speed} m/s")
            logger.info(
                f"desired longitudinal position: {self.planner._desired_lon_position} m"
            )
        if incresing_sampling_level:
            for level in range(2, sample_level + 1):    #TODO Do not forget
                # concatenate bundles from different maneuver together
                trajectory_bundle = self.planner._create_trajectory_bundle(
                    x_0_lon, x_0_lat, samp_level=level
                )

                # Filter trajectories backwards if the car is in the goal region
                if self.config.sampling.longitudinal_mode == "stopping":
                    trajectory_bundle.filter_goals_behind()

                # reset statistics
                infeasible_count_collision = 0

                # ==== Kinematic checking
                #  kinematics of each trajectory
                # divide trajectory_bundle.trajectories into chunks
                if self.config.debug.multiproc:
                    chunk_size = math.ceil(
                        len(trajectory_bundle.trajectories) / self.config.debug.num_workers
                    )
                    chunks = [
                        trajectory_bundle.trajectories[
                            ii
                            * chunk_size: min(
                                len(trajectory_bundle.trajectories), (ii + 1) * chunk_size
                            )
                        ]
                        for ii in range(0, self.config.debug.num_workers)
                    ]
                    # initialize list of Processes and Queues
                    list_processes = []
                    feasible_trajectories = []
                    queue_1 = multiprocessing.Queue()
                    infeasible_trajectories = []
                    queue_2 = multiprocessing.Queue()
                    for chunk in chunks:
                        p = Process(
                            target=self.planner._check_kinematics,
                            args=(chunk, queue_1, queue_2),
                        )
                        list_processes.append(p)
                        p.start()
                    # get return values from queue
                    for p in list_processes:
                        feasible_trajectories.extend(queue_1.get())
                        if self.planner._draw_traj_set:
                            infeasible_trajectories.extend(queue_2.get())
                    # wait for all processes to finish
                    for p in list_processes:
                        p.join()
                else:
                    # without multiprocessing
                    feasible_trajectories, infeasible_trajectories = (
                        self.planner._check_kinematics(trajectory_bundle.trajectories,
                                                       break_after_timeout=break_after_timeout, timeout=timeout)
                    )

                # update number of infeasible trajectories
                infeasible_count_kinematics = len(trajectory_bundle.trajectories) - len(
                    feasible_trajectories
                )
                print(
                    "[ReactivePlanner] delete {} kinematic infeasible trajectories".format(
                        infeasible_count_kinematics
                    )
                )

                # set kinematic feasible trajectories in bundle
                trajectory_bundle.trajectories = feasible_trajectories

                # ==== Collision checking
                nc_trajectories = []
                if cluster_config.cluster and cluster_config.application_stage == 0:
                    trajectory_clusterer = TrajectoryClusterer(cluster_config=cluster_config,
                                                               plot_config=plot_config)
                    clustered_trajectories = trajectory_clusterer.cluster_trajectories(trajectories=trajectory_bundle.trajectories)
                    trajectory_bundle.trajectories = clustered_trajectories
                for traj in trajectory_bundle.trajectories:
                    temp_bundle = copy.deepcopy(trajectory_bundle)
                    temp_bundle.trajectories = [traj]
                    free_traj = self.planner._check_collisions(temp_bundle)
                    if free_traj is not None:
                        nc_trajectories.append(traj)
                infeasible_count_collision = self.planner._infeasible_count_collision
                print(
                    "[ReactivePlanner] delete {} collision trajectories".format(
                        infeasible_count_collision
                    )
                )
                trajectory_bundle.trajectories = nc_trajectories
                print(
                    "[ReactivePlanner] remain {} trajectories".format(
                        len(trajectory_bundle.trajectories)
                    )
                )
                if len(nc_trajectories) > 0:
                    if cluster_config.cluster and cluster_config.application_stage == 2:
                        trajectory_clusterer = TrajectoryClusterer(cluster_config=cluster_config,
                                                                   plot_config=plot_config)
                        clustered_trajectories = trajectory_clusterer.cluster_trajectories(trajectories=nc_trajectories)

                        return SampleResult(
                            self.planning_problem,
                            self.scenario.obstacle_by_id(self.ego_id),
                            clustered_trajectories,
                            time_step,
                            ref_path=ref_path_out,
                            desired_v=desired_velocity
                        )
                    return SampleResult(
                        self.planning_problem,
                        self.scenario.obstacle_by_id(self.ego_id),
                        nc_trajectories,
                        time_step,
                        ref_path=ref_path_out,
                        desired_v=desired_velocity,
                    )
                else:
                    print(
                        f"[ReactivePlanner] No valid trajectories at level {level}, trying next..."
                    )
        else:
            trajectory_bundle = self.planner._create_trajectory_bundle(
                x_0_lon, x_0_lat, samp_level=fixed_sampling_level
            )

            # Filter trajectories backwards if the car is in the goal region
            if self.config.sampling.longitudinal_mode == "stopping":
                trajectory_bundle.filter_goals_behind()

            # reset statistics
            infeasible_count_collision = 0

            # ==== Kinematic checking
            #  kinematics of each trajectory
            # divide trajectory_bundle.trajectories into chunks
            if self.config.debug.multiproc:
                chunk_size = math.ceil(
                    len(trajectory_bundle.trajectories) / self.config.debug.num_workers
                )
                chunks = [
                    trajectory_bundle.trajectories[
                        ii
                        * chunk_size: min(
                            len(trajectory_bundle.trajectories), (ii + 1) * chunk_size
                        )
                    ]
                    for ii in range(0, self.config.debug.num_workers)
                ]
                # initialize list of Processes and Queues
                list_processes = []
                feasible_trajectories = []
                queue_1 = multiprocessing.Queue()
                infeasible_trajectories = []
                queue_2 = multiprocessing.Queue()
                for chunk in chunks:
                    p = Process(
                        target=self.planner._check_kinematics,
                        args=(chunk, queue_1, queue_2),
                    )
                    list_processes.append(p)
                    p.start()
                # get return values from queue
                for p in list_processes:
                    feasible_trajectories.extend(queue_1.get())
                    if self.planner._draw_traj_set:
                        infeasible_trajectories.extend(queue_2.get())
                # wait for all processes to finish
                for p in list_processes:
                    p.join()
            else:
                # without multiprocessing
                feasible_trajectories, infeasible_trajectories = (
                    self.planner._check_kinematics(trajectory_bundle.trajectories,
                                                   break_after_timeout=break_after_timeout, timeout=timeout)
                )

            # update number of infeasible trajectories
            infeasible_count_kinematics = len(trajectory_bundle.trajectories) - len(
                feasible_trajectories
            )
            print(
                "[ReactivePlanner] delete {} kinematic infeasible trajectories".format(
                    infeasible_count_kinematics
                )
            )

            # set kinematic feasible trajectories in bundle
            trajectory_bundle.trajectories = feasible_trajectories

            # ==== Collision checking
            nc_trajectories = []
            if cluster_config.cluster and cluster_config.application_stage == 0:
                trajectory_clusterer = TrajectoryClusterer(cluster_config=cluster_config,
                                                           plot_config=plot_config)
                clustered_trajectories = trajectory_clusterer.cluster_trajectories(trajectories=trajectory_bundle.trajectories)
                trajectory_bundle.trajectories = clustered_trajectories
            for traj in trajectory_bundle.trajectories:
                temp_bundle = copy.deepcopy(trajectory_bundle)
                temp_bundle.trajectories = [traj]
                free_traj = self.planner._check_collisions(temp_bundle)
                if free_traj is not None:
                    nc_trajectories.append(traj)
            infeasible_count_collision = self.planner._infeasible_count_collision
            print(
                "[ReactivePlanner] delete {} collision trajectories".format(
                    infeasible_count_collision
                )
            )
            trajectory_bundle.trajectories = nc_trajectories
            print(
                "[ReactivePlanner] remain {} trajectories".format(
                    len(trajectory_bundle.trajectories)
                )
            )
            if len(nc_trajectories) > 0:
                if cluster_config.cluster and cluster_config.application_stage == 1:
                    trajectory_clusterer = TrajectoryClusterer(cluster_config=cluster_config, plot_config=plot_config)
                    clustered_trajectories = trajectory_clusterer.cluster_trajectories(trajectories=nc_trajectories)
                    return SampleResult(
                        self.planning_problem,
                        self.scenario.obstacle_by_id(self.ego_id),
                        clustered_trajectories,
                        time_step,
                        ref_path=ref_path_out,
                        desired_v=desired_velocity
                    )
                return SampleResult(
                    self.planning_problem,
                    self.scenario.obstacle_by_id(self.ego_id),
                    nc_trajectories,
                    time_step,
                    ref_path=ref_path_out,
                    desired_v=desired_velocity,
                )
