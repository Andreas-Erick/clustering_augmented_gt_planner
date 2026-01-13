import copy
import math
import time
from typing import List, Union

import numpy as np
from commonroad.geometry.shape import Rectangle
from commonroad.scenario.scenario import Scenario
from commonroad.scenario.trajectory import Trajectory
from commonroad_dc.collision.collision_detection.pycrcc_collision_dispatch import (
    create_collision_checker,
    create_collision_object,
)

from configurations.configuration import Configuration
from driving_environment.world import World
from driving_game.player import Player
from utils.fail_safe_trajectory import fail_safe

# from utils.opt_predictor import OptPredictor
from utils.tdim_opt_predictor_with_qpplanner import TDIMOptPredictor
from utils.utilities import (
    convert_sample_to_state_list,
    convert_sample_to_state_list_with_sumo,
    convert_sample_to_trajectory,
    shift_orientation,
    update_prediction,
)
from utils.vehicle_update import transfer_state_list_to_prediction, update_ego_vehicle

# stackelberg driving_game


class Game:
    def __init__(self, config, scenario):
        self.config = config
        self.scenario = scenario


class StackelbergGame(Game):
    """
    A class that solve the Stackelberg driving_game from the cut-off state.
    Optimal response prediction model.
    """

    def __init__(
        self,
        world: World,
        players: List[Union[Player, List[Player]]],
        scenario: Scenario = None,
        config: Configuration = None,
    ):
        super().__init__(config, scenario)
        self.players = players
        ego_leaders, self.ego_player, ego_followers = (
            self.players
        )  # players are already ranked
        self.ego_id = self.ego_player.id
        # todo: only support one leader and one follower
        self.ego_leader, self.ego_follower = None, None
        if ego_leaders:
            self.ego_leader = ego_leaders[0]
        if ego_followers:
            self.ego_follower = ego_followers[0]
        self.world = world
        self.horizon = self.ego_player.vehicle.end_time + 1
        # compute initial follower cost to monitor cost change
        self.max_follower_cost_increase = (
            self.config.game.max_follower_cost_increase
        )  # * self.ego.gamma
        # create a scenario without the ego vehicle for collision check
        self.cc_scenario = copy.deepcopy(self.scenario)
        self.cc_scenario.remove_obstacle(self.cc_scenario.obstacle_by_id(self.ego_id))
        self.cut_off_time = 0
        self.cost_map = {}
        self.res_dict = {}

        self.cost_log_egoism = []
        self.cost_log_courtesy = []
        self.cost_log_total = []
        self.solve_time = []

    def parse_ego_traj_set(self):
        """
        delete all trajectory samples conflict with leader
        """
        i = 0
        num = 0
        if self.ego_leader is None:
            return
        while i < len(self.ego_player.traj_set):
            traj = self.ego_player.traj_set[i]
            self.ego_player.temp_act = convert_sample_to_state_list(
                traj, self.ego_player.wheelbase
            )
            update_ego_vehicle(
                self.world.road_network,
                self.world.vehicle_by_id(self.ego_id),
                self.ego_player.temp_act,
                0,
                self.scenario.dt,
            )
            if self.compute_robustness_cost(self.ego_player, self.ego_leader) == np.inf:
                del self.ego_player.traj_set[i]
                num += 1
            else:
                i += 1

    def determine_initial_cost(self):
        """
        calculate the initial egoistic cost of players
        """
        for player in self.players[0]:
            player.initial_cost = player.cost_function.evaluate_egoismus_states(
                player, self.cut_off_time
            )
        self.ego_player.initial_cost = (
            self.ego_player.cost_function.evaluate_egoismus_states(
                self.ego_player, self.cut_off_time
            )
        )
        for player in self.players[2]:
            player.initial_cost = player.cost_function.evaluate_egoismus_states(
                player, self.cut_off_time
            )

    def evaluate_total_cost(self, ego_id, follower_id):
        """
        evaluate total cost for ego vehicle in a leader-follower pair
        """
        cost_ego = self.cost_map[self.ego_player.id][ego_id]
        cost_court = self.cost_map[self.ego_follower.id][follower_id]
        # todo: implement for more than one follower
        cost = (
            self.ego_player.gamma * cost_court + (1 - self.ego_player.gamma) * cost_ego
        )
        return cost, cost_ego, cost_court

    def best_response_follower(self, leader_traj_id: int):
        """
        optimal response prediction model.
        """
        min_cost = np.inf
        best_trajectory = None
        best_id = None
        best_state_list = None
        for id, trajectory in enumerate(self.ego_follower.traj_set):
            self.ego_follower.temp_act = convert_sample_to_state_list(
                trajectory, self.ego_follower.wheelbase
            )
            # check rule robustness
            cost_robustness = self.compute_robustness_cost(
                self.ego_player, self.ego_follower
            )
            if cost_robustness == np.inf:
                # leave entry in follower cost map as inf, return
                continue
            cur_ego_cost = self.cost_map[self.ego_follower.id][id]
            # storage egoistic cost in cost_map
            cur_court_cost = self.cost_map[self.ego_player.id][leader_traj_id]
            cur_cost = (
                1 - self.ego_follower.gamma
            ) * cur_ego_cost + self.ego_follower.gamma * cur_court_cost
            if cur_cost < min_cost:
                min_cost = cur_cost
                best_trajectory = trajectory
                best_state_list = self.ego_follower.temp_act
                best_id = id
        return best_id, min_cost, best_trajectory, best_state_list

    def compute_robustness_cost(
        self, player_1: Player, player_2: Player, verbose=False
    ):
        """
        return 0 if no collision, return inf if collision.
        """
        cost = 0

        if self.ego_follower is None:   #If there is no follower, no collision is possible
            return cost
        # collision check
        update_prediction(
            self.ego_follower.id, self.cc_scenario, self.ego_follower.temp_act
        )
        cc = create_collision_checker(self.cc_scenario)
        traj_pred_ego = transfer_state_list_to_prediction(
            self.ego_player.temp_act,
            self.ego_player.vehicle.shape,
            self.config.planning.dt,
        )
        # create a collision object using the trajectory prediction of the ego vehicle
        co = create_collision_object(traj_pred_ego)
        if cc.collide(co):
            return math.inf
        return cost

    def evaluate_intersection(self):
        ego_state_list = self.ego_player.temp_act
        t_i = 10
        t_ego_enter = None
        t_obs_enter = None
        t_ego_left = None
        ego_conflict_lane_id = 4
        obs_conflict_lane_id = 14
        d_br = 15
        a_br = -1
        tv = None
        cost = 0
        for t, state in enumerate(ego_state_list):
            # check if ego in 3, obs in 14
            if (
                ego_conflict_lane_id
                in self.world.vehicle_by_id(self.ego_player.id).lanelet_assignment[t]
                and t_ego_enter is None
            ):
                t_ego_enter = t
                if t_obs_enter is not None and t - t_obs_enter <= t_i:
                    # obs enterred first
                    return math.inf
            if (
                obs_conflict_lane_id
                in self.world.vehicle_by_id(self.ego_follower.id).lanelet_assignment[t]
                and t_obs_enter is None
            ):
                t_obs_enter = t
                if t_ego_enter is not None and t - t_ego_enter <= t_i:
                    # ego enters first
                    return math.inf
            if (
                (t_ego_enter is not None)
                and (
                    ego_conflict_lane_id
                    not in self.world.vehicle_by_id(
                        self.ego_player.id
                    ).lanelet_assignment[t]
                )
                and (t_ego_left is None)
            ):
                t_ego_left = t
                # check cause breaking intersection
                for time_step in range(t_ego_enter, t_ego_left + 1):
                    rear_ego_s = self.world.vehicle_by_id(self.ego_player.id).rear_s(
                        time_step,
                        self.world.vehicle_by_id(self.ego_follower.id).ref_path_lane,
                    )
                    # frontmost point of the p-th vehicle along the reference lane of p-th one
                    front_obs_s = self.world.vehicle_by_id(
                        self.ego_follower.id
                    ).front_s(
                        time_step,
                        self.world.vehicle_by_id(self.ego_follower.id).ref_path_lane,
                    )
                    # if the k-th vehicle is far away from the reference lane of the p-th vehicle, return -1
                    if rear_ego_s is None:
                        return math.inf
                    distance_vehicle = rear_ego_s - front_obs_s
                    # calculate the longitudinal acceleration of the p-th vehicle
                    a_p = (
                        self.world.vehicle_by_id(self.ego_follower.id)
                        .get_lon_state(
                            time_step,
                            self.world.vehicle_by_id(
                                self.ego_follower.id
                            ).ref_path_lane,
                        )
                        .a
                    )
                    if (0 <= distance_vehicle <= d_br) and (a_p <= a_br):
                        tv = time_step
                        return math.inf
        return cost

    def find_front_rear(self, player_1: Player, player_2: Player, time_step):
        """
        check if two vehicles are in the same lane. If in the same lane, return front-rear relationship.
        """
        state_1 = player_1.temp_act[time_step]
        state_2 = player_2.temp_act[time_step]
        pos_1 = state_1.position
        pos_2 = state_2.position
        ego_lanelet = list(
            self.world.vehicle_by_id(player_1.id).lanelet_assignment[time_step]
        )
        ego_lanlets = []
        for l in ego_lanelet:
            ego_lanlets += list(
                self.world.road_network.find_lane_by_lanelet(l).contained_lanelets
            )
        cur_shape_obs = Rectangle(
            player_2.vehicle.shape.length,
            player_2.vehicle.shape.width,
            pos_2,
            state_2.orientation,
        )
        obs_lanlets = self.scenario.lanelet_network.find_lanelet_by_shape(cur_shape_obs)
        same_lane = bool(set(ego_lanlets) & set(obs_lanlets))
        if same_lane:
            if (
                player_1.curv_sys.convert_to_curvilinear_coords(pos_1[0], pos_1[1])[0]
                > player_2.curv_sys.convert_to_curvilinear_coords(pos_2[0], pos_2[1])[0]
            ):
                return same_lane, player_1, player_2
            else:
                return same_lane, player_2, player_1
        else:
            return same_lane, None, None

    def best_action_ego(self):
        """
        select the best trajectory sample for the ego vehicle in the trajectory set.
        """
        min_cost = np.inf
        best_sample_ego = None
        best_sample_follower = None
        follower_cost = None
        best_ego_id = None
        for id, trajectory in enumerate(self.ego_player.traj_set):
            # change sample to state list
            self.ego_player.temp_act = convert_sample_to_state_list(
                trajectory,
                self.ego_player.wheelbase,
                initial_timestep=self.ego_player.sample_start_time,
                original_traj=self.ego_player.initial_traj,
            )
            # update in rule monitor
            update_ego_vehicle(
                self.world.road_network,
                self.world.vehicle_by_id(self.ego_id),
                self.ego_player.temp_act,
                0,
                self.scenario.dt,
            )
            # predict follower behavior
            (
                cur_follower_id,
                cur_follower_cost,
                follower_trajectory,
                best_follower_list,
            ) = self.best_response_follower(id)
            if cur_follower_id is None:
                continue
            self.ego_follower.temp_act = best_follower_list
            cur_cost, _, _ = self.evaluate_total_cost(id, cur_follower_id)
            if cur_cost < min_cost:
                min_cost = cur_cost
                best_sample_ego = trajectory
                best_ego_id = id
                best_sample_follower = follower_trajectory
                follower_cost = cur_follower_cost
        if min_cost == np.inf:
            print("<StackelbergGame>: No solution is robust enough.")
            return None, None, None
        best_trajectory_leader = convert_sample_to_trajectory(
            best_sample_ego,
            self.ego_player.wheelbase,
            initial_timestep=self.ego_player.sample_start_time,
            original_traj=self.ego_player.initial_traj,
        )
        best_trajectory_follower = convert_sample_to_trajectory(
            best_sample_follower,
            self.ego_follower.wheelbase,
            original_traj=[],
        )
        # storage results
        self.res_dict["min_cost"] = min_cost
        self.res_dict["best_sample_ego"] = best_sample_ego
        self.res_dict["best_sample_follower"] = best_sample_follower
        self.res_dict["follower_cost"] = follower_cost
        self.res_dict["best_ego_id"] = best_ego_id
        self.res_dict["best_trajectory_ego"] = best_trajectory_leader
        self.res_dict["best_trajectory_follower"] = best_trajectory_follower

    def compute_player_cost_map(self, player: Player):
        """
        :return: a dictionary with {traj_id: egoistic cost}
        """
        cost_map = {}
        for idx, traj in enumerate(player.traj_set):
            player.temp_act = convert_sample_to_state_list(
                traj,
                self.ego_player.wheelbase,
                initial_timestep=self.ego_player.sample_start_time,
                original_traj=self.ego_player.initial_traj,
            )
            cost_map[idx] = player.cost_function.evaluate_egoismus_states(player)
        return cost_map

    def construct_cost_map(self):
        self.cost_map = {}
        self.cost_map[self.ego_player.id] = self.compute_player_cost_map(
            self.ego_player
        )
        self.cost_map[self.ego_follower.id] = self.compute_player_cost_map(
            self.ego_follower
        )

    def play_game(self):
        # start from TC
        self.cut_off_time = self.ego_player.sample_start_time
        self.determine_initial_cost()
        self.parse_ego_traj_set()
        self.construct_cost_map()
        self.best_action_ego()


class StackelbergGameOpt(StackelbergGame):
    """
    A class that solve the Stackelberg driving_game from the cut-off state.
    one-dimensional prediction for prediction.
    """

    def __init__(
        self,
        svo_ego,
        svo_follower,
        qp_planner_settings,
        planning_problem_set,
        world: World,
        game_planner,
        players: List[Player],
        scenario: Scenario = None,
        config: Configuration = None,
    ):
        self.world = world
        self.game_planner = game_planner
        self.planning_problem_set = planning_problem_set
        self.svo_follower = svo_follower
        self.qp_planner_settings = qp_planner_settings
        self.svo_ego = svo_ego
        self.global_time_step = 0
        super().__init__(world, players, scenario, config)

    def update_players_svo(self, player_id, new_svo):
        self.svo_follower = new_svo
        print(f"[OnlineEstimateSVO] Player {player_id} => SVO updated => {new_svo}")

    def opt_prediction_follower(self, initial_state):
        self.predictor = TDIMOptPredictor(
            self.svo_ego,
            self.svo_follower,
            main_vehicle=self.ego_follower,
            ref_vehicle=self.ego_player,
            planning_problem_set=self.planning_problem_set,
            qp_planner_settings=self.qp_planner_settings,
            scenario=self.scenario,
            config=self.config,
            initial_state=initial_state,
        )
        try:
            self.predictor.construct_problem()
            state_list = self.predictor.solve()
        except Exception as e:
            print("[BestResponsePlayer] follower predictor failed, use observation")
            print("[BestResponsePlayer]", e)
            time_step, safe_traj, fail_safe_cost = fail_safe(
                self.config,
                current_state=self.ego_follower.initial_state,
                fail_safe_player=self.ego_follower,
                fail_mode="constant",
            )
            state_list = safe_traj
        return state_list

    def play_game(self, global_time_step=0, state_current_ego=None):
        self.global_time_step = global_time_step
        self.cut_off_time = self.ego_player.sample_start_time
        self.determine_initial_cost()
        t1 = time.time()
        self.best_action_ego(state_current_ego)
        t2 = time.time()
        solve_time = t2 - t1
        print(f"[StackelbergGame]: Stackelberg solve time: {solve_time:.2f} seconds")
        self.solve_time.append(t2 - t1)

    def best_action_ego(self, state_current_ego, print_distance=False):
        min_cost = np.inf
        follower_cost = None
        best_sample_ego = None
        best_ego_id = None
        follower_lbd_dict = None
        best_states_follower = None
        best_states_leader = None
        for id, trajectory in enumerate(self.ego_player.traj_set):
            if len(self.ego_player.traj_set) > 30:
                if id % 2 == 0:
                    continue
            # change to state list
            self.ego_player.temp_traj = trajectory
            if self.config.game.with_sumo:
                self.ego_player.temp_act = convert_sample_to_state_list_with_sumo(
                    trajectory=trajectory,
                    config=self.config,
                    initial_time_step=self.ego_player.sample_start_time,
                    x0_yaw_rate=state_current_ego.yaw_rate,
                    dt=self.config.planning.dt,
                )
            else:
                self.ego_player.temp_act = convert_sample_to_state_list(
                    trajectory,
                    self.ego_player.wheelbase,
                    initial_timestep=self.ego_player.sample_start_time,
                    original_traj=[],
                )
            update_ego_vehicle(
                self.world.road_network,
                self.world.vehicle_by_id(self.ego_id),
                self.ego_player.temp_act,
                0,
                self.scenario.dt,
            )
            self.ego_player.vehicle = self.world.vehicle_by_id(self.ego_player.id)
            # calculate distance between ego and follower
            if print_distance:
                ego_vehicle = self.world.vehicle_by_id(self.ego_player.id)
                follower_vehicle = self.world.vehicle_by_id(self.ego_follower.id)

                ego_state = ego_vehicle.state_list_cr[self.horizon - 1]
                follower_state = follower_vehicle.state_list_cr[self.horizon - 1]

                ego_position = ego_state.position
                follower_position = follower_state.position

                distance = np.sqrt(
                    (ego_position[0] - follower_position[0]) ** 2
                    + (ego_position[1] - follower_position[1]) ** 2
                )
                print(
                    f"distance between ego and follower before rule check: {distance:.2f} m"
                )
                print("ego position:", ego_position[0], ego_position[1])
                print("follower position:", follower_position[0], follower_position[1])
                print("velocity:", ego_state.velocity)
            # check collision
            if self.ego_leader is not None:
                rob_leader = self.compute_robustness_cost(
                    self.ego_player, self.ego_leader, verbose=False
                )
                if rob_leader == np.inf:
                    continue
            # predict follower
            init_folower_state = self.ego_follower.observations[self.global_time_step]
            self.ego_follower.temp_act = self.opt_prediction_follower(
                init_folower_state
            )

            # calculate distance between ego and follower
            ego_vehicle = self.world.vehicle_by_id(self.ego_player.id)
            follower_vehicle = self.world.vehicle_by_id(self.ego_follower.id)

            ego_state = ego_vehicle.state_list_cr[self.horizon - 1]
            follower_state = follower_vehicle.state_list_cr[self.horizon - 1]

            ego_position = ego_state.position
            follower_position = follower_state.position

            distance = np.sqrt(
                (ego_position[0] - follower_position[0]) ** 2
                + (ego_position[1] - follower_position[1]) ** 2
            )
            # print(f"distance between ego and follower: {distance:.2f} m")

            # cost calculate
            cur_cost, ego_cost, cur_follower_cost = self.evaluate_ego_cost_idm()
            if cur_cost < min_cost:
                min_cost = cur_cost
                best_sample_ego = trajectory
                best_states_leader = self.ego_player.temp_act
                best_states_follower = self.ego_follower.temp_act
                follower_cost = cur_follower_cost
                best_ego_id = id
        if min_cost == np.inf:
            print("[StackelbergGame]: No solution is robust enough for ego.")
            if self.config.game.use_fail_safe:
                time_step, safe_traj, fail_safe_cost = fail_safe(
                    self.config,
                    current_state=self.ego_player.initial_state,
                    fail_safe_player=self.ego_player,
                    fail_mode="brake",
                )
                best_trajectory_ego = shift_orientation(
                    Trajectory(safe_traj[0].time_step, safe_traj)
                )
                best_sample_ego = safe_traj
                best_states_leader = best_trajectory_ego.state_list
                min_cost = fail_safe_cost

                update_ego_vehicle(
                    self.world.road_network,
                    self.world.vehicle_by_id(self.ego_follower.id),
                    self.ego_follower.temp_act,
                    0,
                    self.scenario.dt,
                )
                best_states_follower = self.ego_follower.temp_act

        best_trajectory_ego = shift_orientation(
            Trajectory(best_states_leader[0].time_step, best_states_leader)
        )
        best_trajectory_follower = shift_orientation(
            Trajectory(best_states_follower[0].time_step, best_states_follower)
        )

        best_trajectories_others = {}
        best_trajectories_others[self.ego_follower.id] = best_trajectory_follower

        if best_trajectory_ego.state_list:
            first_state = best_trajectory_ego.state_list[0]
            print(
                f"First: time_step={first_state.time_step}, position={first_state.position}"
            )
            last_state = best_trajectory_ego.state_list[-1]
            print(
                f"Last: time_step={last_state.time_step}, position={last_state.position}"
            )
        # storage results
        self.res_dict["min_cost"] = min_cost
        self.res_dict["best_sample_ego"] = best_sample_ego
        self.res_dict["best_states_leader"] = best_states_leader
        self.res_dict["best_states_follower"] = best_states_follower
        self.res_dict["follower_cost"] = follower_cost
        self.res_dict["best_ego_id"] = best_ego_id
        self.res_dict["best_trajectory_ego"] = best_trajectory_ego
        self.res_dict["best_trajectory_follower"] = best_trajectory_follower
        self.res_dict["follower_lbd_dict"] = follower_lbd_dict
        self.res_dict["best_trajectories_others"] = best_trajectories_others

    def evaluate_ego_cost_idm(self):
        """
        evaluate total cost for ego vehicle in a leader-follower pair
        """
        ego_svo = math.pi / 4
        # check rule compliance
        cost_robustness = self.compute_robustness_cost(
            self.ego_player, self.ego_follower
        )
        if cost_robustness == np.inf:
            return np.inf, None, None
        # initialize cost
        cost_courtesy, cost_robustness, cost_egoismus = 0, 0, 0
        # egoistic cost
        cost_egoismus = self.ego_player.cost_function.evaluate_egoismus_states(
            self.ego_player
        )
        # courteous cost
        other_egoismus = self.ego_follower.cost_function.evaluate_egoismus_states(
            self.ego_follower
        )
        # limit the increase of follower cost
        # if (
        #    other_egoismus - self.ego_follower.initial_cost
        #    > self.max_follower_cost_increase
        # ):
        #   return np.inf, None, None
        cost_courtesy += other_egoismus
        # total cost
        cost = math.sin(ego_svo) * cost_courtesy + math.cos(ego_svo) * cost_egoismus
        print(
            "[EvaluateCostMulti] ego Cost: cost_ego: ",
            cost_egoismus,
            "cost_courtesy: ",
            cost_courtesy,
            "cost_total: ",
            cost,
        )
        self.cost_log_egoism.append(cost_egoismus)
        self.cost_log_courtesy.append(cost_courtesy)
        self.cost_log_total.append(cost)
        return cost, cost_egoismus, cost_courtesy
