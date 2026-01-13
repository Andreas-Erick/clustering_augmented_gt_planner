import math
from abc import ABC
from typing import List

from commonroad.scenario.scenario import DynamicObstacle
from commonroad.scenario.trajectory import Trajectory

from configurations.configuration import Configuration
from driving_environment.world import World
from driving_game.player import Player

# from run_planner import scenario
from utils.game_theoretical_planner import GameTheorecialPlanner


class Trajectory_(ABC):
    """
    Abstract base class for a trajectory repairer.
    Contains basic methods and properties every repairer has to offer.
    """

    def __init__(
        self,
        initial_trajectory: Trajectory,
    ):
        self._initial_trajectory = initial_trajectory

    @property
    def initial_trajectory(self) -> Trajectory:
        return self._initial_trajectory

    @initial_trajectory.setter
    def initial_trajectory(self, initial_trajectory: Trajectory):
        raise Exception(
            "You are not allowed to change the initial trajectory of the repairer!"
        )


class GTPlanner(Trajectory_, ABC):
    """
    Game-theoretic planner.
    """

    def __init__(
        self,
        world: World,
        ego_id,
        svo_ego,
        svo_follower,
        scenario,
        ego_vehicle: DynamicObstacle,
        config: Configuration,
        ranked_players: List[Player],
        planning_problem_set,
        qp_planner_setting,
        global_time_step=0,
    ):
        if ego_vehicle.prediction is None:
            dummy_traj = Trajectory(
                ego_vehicle.initial_state.time_step, [ego_vehicle.initial_state]
            )
            super().__init__(dummy_traj)
        else:
            super().__init__(ego_vehicle.prediction.trajectory)

        self.config = config
        self._model = None
        self._tc = -math.inf
        self._tv = -math.inf
        self.scenario = scenario
        self.world = world
        self.planning_problem = planning_problem_set.planning_problem_dict[ego_id]
        self.game_planner = GameTheorecialPlanner(
            svo_ego,
            svo_follower,
            ranked_players,
            self.world,
            self.config,
            planning_problem_set,
            qp_planner_setting,
            global_time_step=global_time_step,
        )

    def get_solve_type(self):
        return self.config.game.solve_type

    def planner(self, reference_path, state_current_ego):

        tc = 0

        time_step, traj_ego, traj_follower = self.game_planner.planner(
            reference_path, tc, state_current_ego
        )

        return traj_ego, traj_follower
