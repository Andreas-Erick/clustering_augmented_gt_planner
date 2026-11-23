import copy
import logging
import math
import multiprocessing
from copy import deepcopy
from multiprocessing.context import Process
from typing import List, Optional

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

from clustering.TrajectoryClusterer import Stage, TrajectoryClusterer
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
        clusterer: Optional[TrajectoryClusterer] = None,
    ):
        """
        :param clusterer: reduces the candidate trajectories; built from config.clustering /
            config.plotting if not given
        """
        self.scenario = scenario
        self.clusterer = clusterer or TrajectoryClusterer.from_config(
            config.clustering, config.plotting
        )
        self.config = config
        self.config.scenario = scenario
        self.config.planning_problem = planning_problem
        self.config.planning_problem.initial_state.slip_angle = (
            0.0  # Added line for bug fix
        )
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

    def generate_trajectories(
        self, sample_level, time_step=0, ref_path_out=None
    ) -> Optional[SampleResult]:
        """
        generate a trajectory set according to reference line by reactive planner.

        With `config.game.increasing_sampling_level`, sampling levels 2..sample_level are tried in turn
        and the first level with collision-free trajectories wins; otherwise only
        `config.game.fixed_sampling_level` is sampled. The kinematics-check timeout comes from
        `config.sampling`; clustering is applied by `self.clusterer` at its configured stage.
        :param sample_level: 1-4, highest level for reactive planner (increasing mode)
        :param time_step: starting time step of the samples
        :param ref_path_out: possible to define reference path by input
        :return: sample result, or None if no level produced a collision-free trajectory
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
            logger.info("==== Initial state Cartesian ====")
            logger.info(f"time_step={self.planner.x_0.time_step}")
            logger.info(
                f"position={self.planner.x_0.position}, steering_angle={self.planner.x_0.steering_angle}, velocity={self.planner.x_0.velocity}"
            )
            logger.info(
                f"orientation={self.planner.x_0.orientation}, acceleration={self.planner.x_0.acceleration}, yaw_rate={self.planner.x_0.yaw_rate}"
            )
            logger.info("==== Initial state Curvilinear ====")
            logger.info(f"longitudinal state = {x_0_lon}")
            logger.info(f"lateral state = {x_0_lat}")
            logger.info("==== Target states ====")
            logger.info(
                f"longitudinal driving mode: {self.config.sampling.longitudinal_mode}"
            )
            logger.info(f"desired velocity: {self.planner._desired_speed} m/s")
            logger.info(
                f"desired longitudinal position: {self.planner._desired_lon_position} m"
            )
        if self.config.game.increasing_sampling_level:
            levels = range(2, sample_level + 1)
        else:
            levels = [self.config.game.fixed_sampling_level]
        for level in levels:
            nc_trajectories = self._sample_level(x_0_lon, x_0_lat, level)
            if nc_trajectories:
                return SampleResult(
                    self.planning_problem,
                    self.scenario.obstacle_by_id(self.ego_id),
                    nc_trajectories,
                    time_step,
                    ref_path=ref_path_out,
                    desired_v=desired_velocity,
                )
            print(
                f"[ReactivePlanner] No valid trajectories at level {level}, trying next..."
            )
        return None

    def _sample_level(self, x_0_lon, x_0_lat, level) -> List[TrajectorySample]:
        """
        One sampling level: trajectory bundle -> kinematic filter -> clustering (before collision
        checks) -> collision filter -> clustering (after collision checks).
        """
        trajectory_bundle = self.planner._create_trajectory_bundle(
            x_0_lon, x_0_lat, samp_level=level
        )

        # Filter trajectories backwards if the car is in the goal region
        if self.config.sampling.longitudinal_mode == "stopping":
            trajectory_bundle.filter_goals_behind()

        feasible_trajectories = self._kinematically_feasible(
            trajectory_bundle.trajectories
        )
        print(
            "[ReactivePlanner] delete {} kinematic infeasible trajectories".format(
                len(trajectory_bundle.trajectories) - len(feasible_trajectories)
            )
        )

        candidates = self.clusterer.reduce(
            feasible_trajectories, Stage.BEFORE_COLLISION_CHECK
        )

        nc_trajectories = []
        for traj in candidates:
            # the collision check sorts the bundle and labels trajectories, so check a private copy
            temp_bundle = copy.copy(trajectory_bundle)
            temp_bundle.trajectories = [copy.deepcopy(traj)]
            if self.planner._check_collisions(temp_bundle) is not None:
                nc_trajectories.append(traj)
        print(
            "[ReactivePlanner] delete {} collision trajectories".format(
                len(candidates) - len(nc_trajectories)
            )
        )
        print("[ReactivePlanner] remain {} trajectories".format(len(nc_trajectories)))

        return self.clusterer.reduce(nc_trajectories, Stage.AFTER_COLLISION_CHECK)

    def _kinematically_feasible(
        self, trajectories: List[TrajectorySample]
    ) -> List[TrajectorySample]:
        if not self.config.debug.multiproc:
            feasible, _ = self.planner._check_kinematics(
                trajectories,
                break_after_timeout=self.config.sampling.break_after_timeout,
                timeout=self.config.sampling.timeout,
            )
            return feasible

        # divide the trajectories into one chunk per worker
        num_workers = self.config.debug.num_workers
        chunk_size = math.ceil(len(trajectories) / num_workers)
        chunks = [
            trajectories[
                ii * chunk_size : min(len(trajectories), (ii + 1) * chunk_size)
            ]
            for ii in range(num_workers)
        ]
        queue_feasible, queue_infeasible = (
            multiprocessing.Queue(),
            multiprocessing.Queue(),
        )
        processes = []
        for chunk in chunks:
            p = Process(
                target=self.planner._check_kinematics,
                args=(chunk, queue_feasible, queue_infeasible),
            )
            processes.append(p)
            p.start()
        feasible = []
        for _ in processes:
            feasible.extend(queue_feasible.get())
            if self.planner._draw_traj_set:
                queue_infeasible.get()
        for p in processes:
            p.join()
        return feasible
