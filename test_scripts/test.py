import math
import os
import random
import unittest

import numpy as np
from commonroad.common.file_reader import CommonRoadFileReader
from commonroad_route_planner.route_planner import RoutePlanner
from matplotlib import pyplot as plt

from configurations.configuration import SolveMode, build_configuration
from driving_environment.helper import load_yaml
from utils.find_players import FindPlayers
from utils.game_theoretical_planner import GameTheoreticalPlanner

plt.rcParams["text.usetex"] = True


class GTPlannerTest(unittest.TestCase):
    """
    Test gt_planner
    """

    def setUp(self):
        # the particle-filter SVO estimate draws from the global NumPy RNG
        np.random.seed(0)
        random.seed(0)
        # configuration
        config_name = "config_gt_planner"
        id_scenario = "C-ZAM_Highway-2_1_T-1"
        qp_planner_config_name = "config_qp_planner"

        base_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.abspath(os.path.join(base_dir, ".."))
        dir_config = os.path.join(project_root, "configurations")
        config = build_configuration(config_name, dir_config=dir_config)

        # initialize road network
        road_network_config = load_yaml(os.path.join(dir_config, config_name + ".yaml"))

        # load qp_planner config
        qp_planner_config_path = os.path.join(
            dir_config, qp_planner_config_name + ".yaml"
        )
        qp_planner_settings = load_yaml(qp_planner_config_path)

        # load scenario
        path_scenario = os.path.join(project_root, "scenarios/")
        # read in scenario and planning problem set, lanelet_assignment needs to be True
        scenario, planning_problem_set = CommonRoadFileReader(
            path_scenario + id_scenario + ".xml"
        ).open(lanelet_assignment=True)
        # get problem id from planning problem set
        ego_id = list(planning_problem_set.planning_problem_dict.keys())[0]

        self.svo_ego = math.pi / 4
        self.svo_follower = None
        # config for svo
        self.svo_ego = math.pi / 4
        self.svo_follower = None
        self.scenario = scenario
        self.ego_id = ego_id
        self.planning_problem_set = planning_problem_set
        self.config = config
        self.road_network_config = road_network_config
        self.qp_planner_settings = qp_planner_settings
        self.config.game.with_sumo = False
        planning_problem = planning_problem_set.planning_problem_dict[ego_id]
        self.qp_planner_settings["vehicle_settings"]["default"][
            "reference_point"
        ] = "center"
        # path planning, provide a reference path for reactive planner
        route_planner = RoutePlanner(scenario.lanelet_network, planning_problem)
        route = route_planner.plan_routes().retrieve_first_route()
        self.reference_path = route.reference_path
        reference_lanelet = scenario.lanelet_network.find_lanelet_by_id(
            route.lanelet_ids[-1]
        )
        while reference_lanelet.successor:
            lanelet_id = reference_lanelet.successor[0]
            reference_lanelet = scenario.lanelet_network.find_lanelet_by_id(lanelet_id)
            self.reference_path = np.vstack(
                (self.reference_path, reference_lanelet.center_vertices[1:])
            )

        # construct driving_game, find leader/followers
        self.config.game.range_threshold = 30
        self.config.game.player_score_threshold = 55
        self.find_players = FindPlayers(
            self.scenario,
            self.ego_id,
            config=self.road_network_config,
            config_idm=self.config,
            planning_problem_dict=self.planning_problem_set.planning_problem_dict,
            rs_evaluator=None,
        )

    def plan(self, solve_type, time_steps_computation=None):
        """build the planner for `solve_type` and plan from the scenario's initial state"""
        self.config.game.solve_type = solve_type
        if time_steps_computation is not None:
            self.config.planning.time_steps_computation = time_steps_computation
        planner = GameTheoreticalPlanner(
            svo_ego=self.svo_ego,
            svo_follower=self.svo_follower,
            ranked_players=self.find_players.ranked_players,
            world=self.find_players.world,
            config=self.config,
            planning_problem_set=self.planning_problem_set,
            qp_planner_settings=self.qp_planner_settings,
            global_time_step=0,
        )
        return planner.plan(self.reference_path, state_current_ego=None)

    def test_open_loop_Stackelberg_game_planner(self):
        """
        Test if the planner generates a non-None path for Stackelberg Game.
        """
        traj_ego, traj_follower = self.plan(SolveMode.STACKELBERG)
        self.assertIsNotNone(traj_ego, "The planned ego trajectory should not be None.")

    def test_open_loop_Nash_game_planner_with_qp_planner(self):
        """
        Test if the planner generates a non-None path for open-loop Nash Game.
        """
        traj_ego, traj_others = self.plan(SolveMode.NASH_QP)
        self.assertIsNotNone(traj_ego, "The planned ego trajectory should not be None.")

    def test_open_loop_Nash_game_planner_with_reactive_planner(self):
        """
        Test if the planner generates a non-None path for open-loop Nash Game with reactive planner.
        """
        traj_ego, traj_others = self.plan(SolveMode.NASH_REACTIVE)
        self.assertIsNotNone(traj_ego, "The planned ego trajectory should not be None.")

    def test_closed_loop_Nash_game_planner_with_reactive_planner(self):
        """
        Test if the planner generates a non-None path for closed-loop Nash Game.
        """
        segments_ego, segments_others = self.plan(
            SolveMode.NASH_CLOSED_LOOP, time_steps_computation=50
        )
        self.assertTrue(segments_ego, "The planned ego trajectory should not be empty.")

    def test_closed_loop_Stackelberg_game_planner_with_reactive_planner(self):
        """
        Test if the planner generates a non-None path for closed-loop Stackelberg Game.
        """
        segments_ego, segments_others = self.plan(
            SolveMode.STACKELBERG_CLOSED_LOOP, time_steps_computation=50
        )
        self.assertTrue(segments_ego, "The planned ego trajectory should not be empty.")

    def test_nash_without_online_svo_estimation_or_follower_svo(self):
        """
        Without online estimation and without a given follower SVO the configured default is used.
        """
        self.config.game.online_estimate_svo = False
        self.svo_follower = None
        traj_ego, traj_others = self.plan(SolveMode.NASH_QP)
        self.assertIsNotNone(traj_ego, "The planned ego trajectory should not be None.")

    def test_closed_loop_Stackelberg_without_follower(self):
        """
        Closed-loop Stackelberg in a scene without a follower plans each round with the reactive planner.
        """
        leaders, ego, _ = self.find_players.ranked_players
        self.find_players.ranked_players = [leaders, ego, []]
        segments_ego, segments_others = self.plan(
            SolveMode.STACKELBERG_CLOSED_LOOP, time_steps_computation=50
        )
        self.assertTrue(segments_ego, "The planned ego trajectory should not be empty.")
        self.assertEqual(segments_others, {})

    def test_Stackelberg_fail_safe_when_every_candidate_hits_the_leader(self):
        """
        If every ego candidate collides with the leader, the fail-safe braking trajectory is returned
        together with a fresh follower prediction (not the follower's recorded trajectory).
        """
        from unittest import mock

        from driving_game.stackelberg_game import StackelbergGameOpt

        self.config.game.use_fail_safe = True
        predict = StackelbergGameOpt.opt_prediction_follower
        with mock.patch.object(
            StackelbergGameOpt, "collides_with_leader", return_value=True
        ), mock.patch.object(
            StackelbergGameOpt,
            "opt_prediction_follower",
            autospec=True,
            side_effect=predict,
        ) as prediction:
            traj_ego, traj_follower = self.plan(SolveMode.STACKELBERG)
        self.assertIsNotNone(
            traj_ego, "The fail-safe ego trajectory should not be None."
        )
        self.assertIsNotNone(
            traj_follower, "The follower prediction should not be None."
        )
        self.assertEqual(
            prediction.call_count,
            1,
            "The follower should be predicted once for the fail-safe plan.",
        )


if __name__ == "__main__":
    from utils.logging_setup import configure_logging

    configure_logging()
    unittest.main()
