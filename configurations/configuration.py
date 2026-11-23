import os
import warnings
from dataclasses import field
from enum import IntEnum
from pathlib import Path
from typing import List, Optional, Union

import numpy as np

# commonroad-io
from commonroad.common.solution import VehicleType
from commonroad.planning.planning_problem import PlanningProblem
from commonroad.scenario.scenario import Scenario

# commonroad-dc
from commonroad_dc.feasibility.vehicle_dynamics import VehicleParameterMapping
from omegaconf import DictConfig, ListConfig, OmegaConf
from ruamel.yaml import YAML
from vehiclemodels.vehicle_parameters import VehicleParameters


class Configuration:
    def __init__(self, config: Union[ListConfig, DictConfig]):
        # initialize subclasses
        self.planning: PlanningConfiguration = PlanningConfiguration(config.planning)
        self.vehicle: VehicleConfiguration = VehicleConfiguration(config.vehicle)
        self.obstacle: VehicleConfiguration = VehicleConfiguration(config.obstacle)
        self.sampling: SamplingConfiguration = SamplingConfiguration(config.sampling)
        self.clustering: ClusteringConfiguration = ClusteringConfiguration(config.trajectory_clusterer)
        self.plotting: ClusterPlotCreatorConfiguration = ClusterPlotCreatorConfiguration(config.cluster_plot_creator)
        self.debug: DebugConfiguration = DebugConfiguration(config.debug)
        self.idm: IDMConfiguration = IDMConfiguration(config.idm)
        self.game: GameConfiguration = GameConfiguration(config.game)



class PlanningConfiguration:
    # continuous collision checking
    continuous_collision_check: bool = False
    constraints_to_check: List[str] = [
        "velocity",
        "acceleration",
        "kappa",
        "kappa_dot",
        "yaw_rate",
    ]
    """Class to store all planning configurations"""

    def __init__(self, config: Union[ListConfig, DictConfig]):
        self.dt = config.dt
        self.planning_horizon = config.planning_horizon
        self.time_steps_computation = config.time_steps_computation
        self.replanning_frequency = config.replanning_frequency
        self.low_vel_mode_threshold = config.low_vel_mode_threshold
        self.factor = config.factor
        self.standstill_lookahead = config.standstill_lookahead





class ClusteringConfiguration:
    def __init__(self, config: Union[ListConfig, DictConfig]):
        self.cluster = config.cluster
        self.application_stage = config.application_stage
        self.similarity_method = config.similarity_method
        self.clustering_method = config.clustering_method
        self.multiproc = config.multiproc
        self.multithreading = config.multithreading
        self.nr_processes = config.nr_processes
        self.nr_threads = config.nr_threads
        self.verbose_level = config.verbose_level
        self.skip_percentage = config.skip_percentage
        self.color = config.color

        self.DBSCAN = config.DBSCAN
        self.HDBSCAN = config.HDBSCAN
        self.KMeans = config.KMeans
        self.Agglomerative = config.Agglomerative
        self.Agglomerative_K = config.Agglomerative_K


class ClusterPlotCreatorConfiguration:
    def __init__(self, config: Union[ListConfig, DictConfig]):
        self.create_plots = config.create_plots
        self.figure_size = config.figure_size
        self.colored_traj_based_on_cluster = config.colored_traj_based_on_cluster
        self.use_grid = config.use_grid
        self.bar_chart_cluster_sizes = config.bar_chart_cluster_sizes
        self.bar_chart_figure_size = config.bar_chart_figure_size
        self.scenario_name = config.scenario_name
        self.show_plots = config.get("show_plots", True)

class IDMConfiguration:
    """Class to store all idm configurations"""

    def __init__(self, config: Union[ListConfig, DictConfig]):
        self.dist_min = config.dist_min
        self.time_headway = config.time_headway
        self.a_lon_comfort = config.a_lon_comfort
        self.coef = config.coef
        self.tti_lim = config.tti_lim
        self.sigma = config.sigma
        self.a_long_max = config.a_long_max
        self.a_long_min = config.a_long_min
        self.awareness = config.awareness
        self.w_indicator = config.w_indicator


class SolveMode(IntEnum):
    """`game.solve_type` in the YAML config."""

    STACKELBERG = 1  # open-loop Stackelberg game
    NASH_QP = 2  # open-loop IBR Nash game, QP planner for the ego vehicle
    NASH_REACTIVE = 3  # open-loop IBR Nash game, reactive-planner samples for the ego vehicle
    NASH_CLOSED_LOOP = 4  # closed-loop (MPC-IBR) Nash game, reactive-planner samples for the ego vehicle
    STACKELBERG_CLOSED_LOOP = 5  # closed-loop Stackelberg game
    NASH_CLOSED_LOOP_QP = 6  # closed-loop Nash game, QP planner for the ego vehicle

    @property
    def is_stackelberg(self) -> bool:
        return self in (SolveMode.STACKELBERG, SolveMode.STACKELBERG_CLOSED_LOOP)

    @property
    def is_closed_loop(self) -> bool:
        return self in (SolveMode.NASH_CLOSED_LOOP, SolveMode.STACKELBERG_CLOSED_LOOP, SolveMode.NASH_CLOSED_LOOP_QP)

    @property
    def ego_uses_reactive_samples(self) -> bool:
        """Nash modes in which the ego best response is picked from reactive-planner samples"""
        return self in (SolveMode.NASH_REACTIVE, SolveMode.NASH_CLOSED_LOOP)


class GameConfiguration:
    """Class to store all game configurations"""

    def __init__(self, config: Union[ListConfig, DictConfig]):
        self.ego_sample_level = config.ego_sample_level
        self.increasing_sampling_level = config.increasing_sampling_level
        self.fixed_sampling_level = config.fixed_sampling_level
        self.obs_sample_level = config.obs_sample_level
        self.max_follower_cost_increase = config.max_follower_cost_increase
        self.safety_threshold = config.safety_threshold
        self.game_type = config.game_type
        self.ego_gamma = config.ego_gamma
        self.leader_follower_threshold = config.leader_follower_threshold
        self.interaction_aware = config.interaction_aware
        self.other_gamma = config.other_gamma
        self.w_R = config.w_R
        self.mu_lim = config.mu_lim
        self.solve_type = SolveMode(config.solve_type)
        # estimate the SVO of the other players online with a particle filter (else: use svo_follower)
        self.online_estimate_svo = config.get("online_estimate_svo", True)
        self.tolerance = config.tolerance
        self.max_iterations = config.max_iterations
        self.lateral_safe_distance = config.lateral_safe_distance
        self.range_threshold = config.range_threshold
        self.player_score_threshold = config.player_score_threshold
        self.default_svo = config.default_svo
        self.use_fail_safe = config.use_fail_safe
        self.with_sumo = config.with_sumo
        self.use_crawl_mode = config.use_crawl_mode
        self.need_step_vel_control = config.need_step_vel_control


class VehicleConfiguration:
    """Class to store vehicle configurations"""

    def __init__(self, config: Union[ListConfig, DictConfig]):
        self.cr_vehicle_id = config.cr_vehicle_id

        id_type_vehicle: int = 2
        # get vehicle parameters from CommonRoad vehicle models given cr_vehicle_id
        vehicle_parameters: VehicleParameters = (
            VehicleParameterMapping.from_vehicle_type(VehicleType(id_type_vehicle))
        )
        self.vehicle_parameters = vehicle_parameters
        # get dimensions from given vehicle ID
        self.length = vehicle_parameters.l
        self.width = vehicle_parameters.w
        self.wheelbase = vehicle_parameters.a + vehicle_parameters.b

        # get constraints from given vehicle ID
        self.v_max = vehicle_parameters.longitudinal.v_max
        self.a_max = vehicle_parameters.longitudinal.a_max
        self.v_switch = vehicle_parameters.longitudinal.v_switch
        self.delta_min = vehicle_parameters.steering.min
        self.delta_max = vehicle_parameters.steering.max
        self.v_delta_min = vehicle_parameters.steering.v_min
        self.v_delta_max = vehicle_parameters.steering.v_max
        # self.j_max = config.j_max
        # self.j_min = config.j_min
        self.kappa_max = np.tan(self.delta_max) / self.wheelbase
        # overwrite parameters given by vehicle ID if they are explicitly provided in the *.yaml file
        for key, value in config.items():
            if value is not None:
                setattr(self, key, value)


class SamplingConfiguration:
    """Class to store sampling configurations"""

    def __init__(self, config: Union[ListConfig, DictConfig]):
        self.t_min = config.t_min
        self.v_min = config.v_min
        self.v_max = config.v_max
        self.d_min = config.d_min
        self.d_max = config.d_max
        self.s_min = config.s_min
        self.s_max = config.s_max
        self.sampling_method = config.sampling_method
        self.longitudinal_mode = config.longitudinal_mode
        self.num_sampling_levels = config.num_sampling_levels
        self.break_after_timeout = config.break_after_timeout
        self.timeout = config.timeout


class DebugConfiguration:
    """Class to store debug configurations"""

    def __init__(self, config: Union[ListConfig, DictConfig]):
        self.show_plots = config.show_plots
        self.save_plots = config.save_plots
        self.draw_icons = config.draw_icons
        self.draw_traj_set = config.draw_traj_set
        self.debug_mode = config.debug_mode
        self.game_search = config.game_search
        self.num_workers = config.num_workers
        self.replan = config.replan
        self.replan_interval = config.replan_interval
        self.interaction_unaware = config.interaction_unaware
        self.draw_simulation = config.draw_simulation
        self.contigent = config.contigent
        self.indicator = config.indicator
        self.type = config.type
        self.num_workers_game = config.num_workers_game
        self.repair_multi_process = config.repair_multi_process
        self.obs_id = config.obs_id
        self.plot_limits = config.plot_limits
        self.maneuver_select_verbose = config.maneuver_select_verbose
        self.draw_filter = config.draw_filter
        self.fig_size = config.fig_size
        self.multiproc = config.multiproc


def build_configuration(
        name_scenario: str = None, dir_config: str = "configurations"
) -> Configuration:
    """
    Builds configuration object by merging default, scenario-specific and commandline (CLI) configurations.
    :param name_scenario
    :param dir_config
    """
    conf_default = OmegaConf.load(dir_config + "/default.yaml")

    path_scenario_config = dir_config + f"/{name_scenario}.yaml"
    if os.path.exists(path_scenario_config):
        conf_scenario = OmegaConf.load(path_scenario_config)
    else:
        conf_scenario = OmegaConf.create()
        print(
            "No scenario-specific config file provided ... Using Default Configuration"
        )
    conf_cli = OmegaConf.from_cli()
    config_merged = OmegaConf.merge(conf_default, conf_scenario, conf_cli)
    return Configuration(config_merged)
