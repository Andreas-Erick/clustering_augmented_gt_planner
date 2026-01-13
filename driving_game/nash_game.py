import copy
import math
import time
from collections import defaultdict
from typing import List

from commonroad.scenario.scenario import Scenario
from commonroad.scenario.trajectory import Trajectory
from commonroad_dc.collision.collision_detection.pycrcc_collision_dispatch import (
    create_collision_checker,
    create_collision_object,
)

from configurations.configuration import Configuration
from driving_environment.world import World
from driving_game.player import Player
from driving_game.stackelberg_game import Game
from utils.config_manager import fig_size
from utils.fail_safe_trajectory import fail_safe
from utils.tdim_opt_predictor_with_qpplanner import TDIMOptPredictor
from utils.trajectory import TrajectorySampler
from utils.utilities import (
    convert_sample_to_state_list,
    convert_sample_to_state_list_with_sumo,
    shift_orientation,
    update_prediction,
)
from utils.vehicle_update import transfer_state_list_to_prediction, update_ego_vehicle
from utils.visualization import visualize_sample_result


def find_critical_opponent(ego_player: Player, other_players: List[Player]):
    """
    find the closest opponent to ego vehicle for solving qp planner
    """
    ego_pos = ego_player.temp_act[0].position
    min_dist = float("inf")
    best_opponent = None

    for opponent in other_players:
        opp_pos = opponent.initial_state.position
        dist = math.sqrt(
            (ego_pos[0] - opp_pos[0]) ** 2 + (ego_pos[1] - opp_pos[1]) ** 2
        )
        if dist < min_dist:
            min_dist = dist
            best_opponent = opponent

    return best_opponent


class NashGameIBR(Game):
    def __init__(
        self,
        svo_ego,
        svo_follower,
        qp_planner_settings,
        planning_problem_set,
        game_planner,
        players: List[Player],
        scenario: Scenario = None,
        config: Configuration = None,
        traj_sampler: TrajectorySampler = None,
    ):
        self.traj_sampler = traj_sampler
        self.game_planner = game_planner
        self.planning_problem_set = planning_problem_set
        self.qp_planner_settings = qp_planner_settings
        self.svo_follower = svo_follower
        self.svo_ego = svo_ego
        super().__init__(config, scenario)

        self.ego_leader = players[0]
        self.ego_player = players[1]
        self.ego_follower = players[2]
        self.ego_id = self.ego_player.id
        self.all_players = self.ego_leader + [self.ego_player] + self.ego_follower
        self.player_svo_map = {}

        # create a scenario without the ego vehicle for collision check
        self.cc_scenario = copy.deepcopy(self.scenario)
        self.cc_scenario.remove_obstacle(self.cc_scenario.obstacle_by_id(self.ego_id))
        self.cut_off_time = 0
        self.cost_map = {}
        self.res_dict = {}

        self.global_time_step = 0
        self.tolerance = config.game.tolerance
        self.max_iterations = config.game.max_iterations
        self.world = World.create_from_scenario(scenario)
        self.horizon = self.ego_player.vehicle.end_time + 1
        # compute initial follower cost to monitor cost change
        self.max_follower_cost_increase = self.config.game.max_follower_cost_increase

        self.cost_log_egoism = []
        self.cost_log_courtesy = []
        self.cost_log_total = []
        self.solve_time = []
        self.svo_history = defaultdict(list)

    def update_players_svo(self, player_id, new_svo):
        self.player_svo_map[player_id] = new_svo
        print(f"[OnlineEstimateSVO] Player {player_id} => SVO updated => {new_svo}")
        self.svo_history[player_id].append(new_svo)

    def determine_initial_cost(self):
        """
        calculate the initial egoistic cost of players
        """
        for player in self.all_players:
            player.initial_cost = player.cost_function.evaluate_egoismus_states(
                player, self.cut_off_time
            )

    def evaluate_cost_multi(self):
        """
        evaluate total cost for ego vehicle and other obstacle vehicle
        """
        costs_map = {}

        for player in self.all_players:
            player_svo = self.player_svo_map.get(player.id, 0.785)

            # egoistic cost, this player as ego in main perspective
            # cost_ego = self.ego_player.cost_function.evaluate_egoismus_states(
            #    self.ego_player
            # )
            # egoistic cost, self player as ego in main perspective
            cost_self = player.cost_function.evaluate_egoismus_states(player)
            # courteous cost
            total_cost_other = 0.0
            for other in self.all_players:
                if other.id == player.id:
                    continue
                total_cost_other += other.cost_function.evaluate_egoismus_states(other)

            # calculate the total cost
            total_cost_player = (
                math.cos(player_svo) * cost_self
                + math.sin(player_svo) * total_cost_other
            )

            costs_map[player.id] = total_cost_player

            if player.id == self.ego_player.id:
                print(
                    "[EvaluateCostMulti] ego Cost: cost_ego: ",
                    cost_self,
                    "cost_courtesy: ",
                    total_cost_other,
                    "cost_total: ",
                    total_cost_player,
                )
                self.cost_log_egoism.append(cost_self)
                self.cost_log_courtesy.append(total_cost_other)
                self.cost_log_total.append(total_cost_player)

        for player_id, cost in costs_map.items():
            print(f"[EvaluateCostMulti] Player {player_id}: Cost = {cost}")

        return costs_map

    def compute_robustness_cost(
        self, ego_player: Player, other_players: List[Player], verbose=False
    ):
        """
        only check the collision between ego vehicle and other vehicles
        return 0 if no collision, return inf if collision.
        """
        cost = 0
        # update other vehicles
        for player in other_players:
            if player.temp_act is not None:
                update_prediction(player.id, self.cc_scenario, player.temp_act)
        # build the collision checker
        cc = create_collision_checker(self.cc_scenario)

        traj_pred_ego = transfer_state_list_to_prediction(
            ego_player.temp_act,
            ego_player.vehicle.shape,
            self.config.planning.dt,
        )
        # create a collision object using the trajectory prediction of the ego vehicle
        co = create_collision_object(traj_pred_ego)
        for occupancy in traj_pred_ego.occupancy_set:
            if cc.collide(co):
                print(f"collision in  time_step {occupancy.time_step}")
                return math.inf

        if cc.collide(co):
            print("collision")
            return math.inf
        return cost

    #TODO CLUSTER ERROR
    def ego_traj_sampler_filter(self, state_current_ego, ref_path, verbose=False):
        sample_ego = self.traj_sampler.generate_trajectories(
            sample_level=self.config.game.ego_sample_level,
            time_step=self.global_time_step,
            ref_path_out=ref_path,
            cluster_config=self.config.clustering,
            plot_config=self.config.plotting,
            timeout=self.config.sampling.timeout,
            break_after_timeout=self.config.sampling.break_after_timeout,
            incresing_sampling_level=self.config.game.increasing_sampling_level,
            fixed_sampling_level=self.config.game.fixed_sampling_level
        )
        if verbose:
            visualize_sample_result(
                self.scenario,
                0,
                self.config,
                [sample_ego],
                plot_limits=None,
                fig_size=fig_size,
            )
        # sample_ego.sort()
        self.ego_player.sample_update(sample_ego)
        best_cost, best_states = math.inf, None
        svo_ego = math.pi / 4

        for id, trajectory in enumerate(sample_ego.traj_set):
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
            # initialize cost
            cost_courtesy, cost_egoismus = 0, 0
            # egoistic cost
            cost_egoismus = self.ego_player.cost_function.evaluate_egoismus_states(
                self.ego_player
            )
            # courteous cost
            for other_player in self.ego_leader + self.ego_follower:
                cost = other_player.cost_function.evaluate_egoismus_states(other_player)
                cost_courtesy += cost
            # total cost
            cost = math.sin(svo_ego) * cost_courtesy + math.cos(svo_ego) * cost_egoismus
            print(
                "[ReactivePlanner] ego_egoismus_cost: ",
                cost_egoismus,
                "obs_egoismus_cost: ",
                cost_courtesy,
                "total_cost: ",
                cost,
            )
            if cost < best_cost:
                best_cost, best_states = cost, self.ego_player.temp_act
        return best_states

    def solve_player_trajectory(
        self, state_current_ego, ref_path, player: Player, player_svo
    ):
        # use sample trajectory as ego vehicle trajectory
        if (
            (self.config.game.solve_type == 3 or self.config.game.solve_type == 4)
            and player == self.ego_player
            and self.traj_sampler is not None
        ):
            state_list = self.ego_traj_sampler_filter(state_current_ego, ref_path)
            if state_list is not None:
                print(
                    f"[BestResponsePlayer] use sample trajectory as ego vehicle trajectory"
                )
                first_state = state_list[0]
                print(
                    f"[BestResponsePlayer] First: time_step={first_state.time_step}, position={first_state.position}"
                )
                last_state = state_list[-1]
                print(
                    f"[BestResponsePlayer] Last: time_step={last_state.time_step}, position={last_state.position}"
                )
                return state_list

        # use qp planner to solve the trajectory
        if player == self.ego_player:
            print("[BestResponsePlayer] use qp planner to solve ego vehicle trajectory")
            other_players = self.all_players.copy()
            other_players.remove(player)
            # in ego perspective, choose the closest opponent as the reference vehicle
            critical_opponent = find_critical_opponent(player, other_players)
            svo_follower = 0.785
        else:
            # in other players perspective, choose the ego vehicle as the reference vehicle
            critical_opponent = self.ego_player
            svo_follower = player_svo
        # construct the problem
        predictor_player = TDIMOptPredictor(
            svo_ego=self.svo_ego,
            svo_follower=svo_follower,
            main_vehicle=player,
            ref_vehicle=critical_opponent,
            planning_problem_set=self.planning_problem_set,
            qp_planner_settings=self.qp_planner_settings,
            scenario=self.scenario,
            config=self.config,
            initial_state=player.initial_state,
            world=self.world,
        )

        try:
            predictor_player.construct_problem()
            state_list = predictor_player.solve()
        except Exception as e:
            print("[BestResponsePlayer]", e)
            print(
                f"[BestResponsePlayer] {player.id} predictor failed, use fail-safe constant trajectory"
            )
            time_step, safe_traj, fail_safe_cost = fail_safe(
                self.config,
                current_state=player.initial_state,
                fail_safe_player=player,
                fail_mode="constant",
            )
            state_list = safe_traj

        if state_list:
            first_state = state_list[0]
            print(
                f"[BestResponsePlayer] First: time_step={first_state.time_step}, position={first_state.position}"
            )
            last_state = state_list[-1]
            print(
                f"[BestResponsePlayer] Last: time_step={last_state.time_step}, position={last_state.position}"
            )
        return state_list

    def play_game(self, state_current_ego, ref_path, global_time_step=0):
        iteration = 0
        converged = False
        self.global_time_step = global_time_step
        self.determine_initial_cost()

        prev_costs = {}
        for player in self.all_players:
            prev_costs[player.id] = player.initial_cost
        t1 = time.time()
        while not converged and iteration < self.max_iterations:
            print()
            print("=============================")
            print(f"[NashGameIBR] Iteration: {iteration}")
            print("=============================")
            print()
            # update ego and players trajectory
            for player in self.all_players:
                self.best_response_player(
                    state_current_ego=state_current_ego,
                    ref_path=ref_path,
                    player=player,
                )

            # calculate cost
            costs_map = self.evaluate_cost_multi()
            cost_diffs = []
            # check convergence
            for player in self.all_players:
                cost_diffs.append(abs(costs_map[player.id] - prev_costs[player.id]))
            max_diff = max(cost_diffs)
            if max_diff < self.tolerance:
                print("[NashGameIBR] Converged!")
                converged = True

            for player in self.all_players:
                prev_costs[player.id] = costs_map[player.id]

            iteration += 1

        # ego trajectory
        best_states_ego = self.ego_player.temp_act
        best_trajectory_ego = shift_orientation(
            Trajectory(self.ego_player.temp_act[0].time_step, best_states_ego)
        )
        self.ego_player.temp_act = best_states_ego

        # other players trajectory (leader + followers)
        best_trajectories_others = {}
        for l in self.ego_leader:
            if l.temp_act:
                best_trajectories_others[l.id] = shift_orientation(
                    Trajectory(l.temp_act[0].time_step, l.temp_act)
                )
        for f in self.ego_follower:
            if f.temp_act:
                best_trajectories_others[f.id] = shift_orientation(
                    Trajectory(f.temp_act[0].time_step, f.temp_act)
                )
        self.res_dict["best_trajectory_ego"] = best_trajectory_ego
        self.res_dict["best_trajectories_others"] = best_trajectories_others
        t2 = time.time()
        solve_time = t2 - t1
        print(f"[NashGameIBR] Nash solve time: {solve_time:.2f} seconds")
        self.solve_time.append(solve_time)

    def best_response_player(self, state_current_ego, ref_path, player: Player):
        cost_rob = 0
        use_fail_safe = self.config.game.use_fail_safe
        print("----------------------------------------------------------------")
        print(f"[BestResponsePlayer] best_response_player => player {player.id}")

        # get the player SVO
        player_svo = self.player_svo_map.get(player.id, self.config.game.default_svo)
        print(f"player {player.id} SVO: {player_svo}")
        print(
            f"player {player.id} initial_state before prediction: time step:",
            player.initial_state.time_step,
            "; pos =",
            player.initial_state.position,
            "; v =",
            player.initial_state.velocity,
            "; a =",
            player.initial_state.acceleration,
        )

        player.temp_act = self.solve_player_trajectory(
            state_current_ego, ref_path, player, player_svo
        )
        if use_fail_safe:
            if player.temp_act is None:
                print("[BestResponsePlayer] solve failed => call fail_safe")
                time_step, safe_traj, fail_safe_cost = fail_safe(
                    self.config,
                    current_state=player.initial_state,
                    fail_safe_player=player,
                    fail_mode="brake",
                )
                player.temp_act = safe_traj
        # update the player trajectory
        if player == self.ego_player:
            update_ego_vehicle(
                self.world.road_network,
                self.world.vehicle_by_id(player.id),
                player.temp_act,
                0,
                self.scenario.dt,
            )
        # collision check
        if player == self.ego_player:
            others = self.ego_leader + self.ego_follower
            if others and others[-1].temp_act is not None:
                cost_rob = self.compute_robustness_cost(player, others)

        if cost_rob == math.inf:
            if use_fail_safe:
                print("[BestResponsePlayer] collision => call fail_safe")
                time_step, safe_traj, fail_safe_cost = fail_safe(
                    self.config,
                    current_state=player.initial_state,
                    fail_safe_player=player,
                    fail_mode="brake",
                )
                player.temp_act = safe_traj

        for st in player.temp_act:
            if not hasattr(st, "steering_angle"):
                st.steering_angle = 0.0

        # update_prediction(player.id, self.scenario, player.temp_act)
        print(
            f"player {player.id} state after prediction: time step:",
            player.temp_act[-1].time_step,
            "; pos =",
            player.temp_act[-1].position,
            "; v =",
            player.temp_act[-1].velocity,
            "; a =",
            player.temp_act[-1].acceleration,
        )
        print(f"[BestResponsePlayer] get a best solution for player {player.id}")
        print("----------------------------------------------------------------")
        print()
