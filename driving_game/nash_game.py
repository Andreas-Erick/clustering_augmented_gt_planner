import logging
import math
import time
from collections import defaultdict
from typing import List

from commonroad.scenario.scenario import Scenario
from commonroad.scenario.trajectory import Trajectory

from configurations.configuration import Configuration, SolveMode
from driving_environment.world import World
from driving_game.candidate_evaluation import (
    GameResult,
    candidate_states,
    collides,
    collision_checker,
    evaluated_candidates,
    place_in_world,
    svo_weighted_cost,
)
from driving_game.player import Player
from driving_game.stackelberg_game import Game
from utils.fail_safe_trajectory import fail_safe
from utils.tdim_opt_predictor_with_qpplanner import TDIMOptPredictor
from utils.trajectory import TrajectorySampler
from utils.utilities import shift_orientation

logger = logging.getLogger(__name__)


def _log_trajectory_span(player_id, state_list):
    first, last = state_list[0], state_list[-1]
    logger.debug(
        "player %s trajectory: time step %s at %s -> time step %s at %s",
        player_id,
        first.time_step,
        first.position,
        last.time_step,
        last.position,
    )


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
        super().__init__(config, scenario, players[1], svo_ego)
        self.traj_sampler = traj_sampler
        self.game_planner = game_planner
        self.planning_problem_set = planning_problem_set
        self.qp_planner_settings = qp_planner_settings
        self.svo_follower = svo_follower

        self.ego_leader = players[0]
        self.ego_follower = players[2]
        self.all_players = self.ego_leader + [self.ego_player] + self.ego_follower
        self.player_svo_map = {}
        self.cut_off_time = 0

        self.global_time_step = 0
        self.tolerance = config.game.tolerance
        self.max_iterations = config.game.max_iterations
        self.world = World.create_from_scenario(scenario)
        self.horizon = self.ego_player.vehicle.end_time + 1
        self.svo_history = defaultdict(list)

    def player_svo(self, player: Player):
        """estimated SVO of a player; the ego vehicle uses its own SVO"""
        if player.id == self.ego_id:
            return self.svo_ego
        return self.player_svo_map.get(player.id, self.config.game.default_svo)

    def update_players_svo(self, player_id, new_svo):
        self.player_svo_map[player_id] = new_svo
        logger.info("player %s: SVO estimate updated to %s", player_id, new_svo)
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
            # egoistic cost, self player as ego in main perspective
            cost_self = player.cost_function.evaluate_egoismus_states(player)
            # courteous cost
            total_cost_other = 0.0
            for other in self.all_players:
                if other.id == player.id:
                    continue
                total_cost_other += other.cost_function.evaluate_egoismus_states(other)

            total_cost_player = svo_weighted_cost(
                self.player_svo(player), cost_self, total_cost_other
            )
            costs_map[player.id] = total_cost_player

            if player.id == self.ego_player.id:
                logger.info(
                    "ego cost: egoistic %s, courtesy %s, total %s",
                    cost_self,
                    total_cost_other,
                    total_cost_player,
                )
                self.log_costs(cost_self, total_cost_other, total_cost_player)

        for player_id, cost in costs_map.items():
            logger.debug("player %s: total cost %s", player_id, cost)

        return costs_map

    def collides_with_others(
        self, ego_player: Player, other_players: List[Player]
    ) -> bool:
        """ego (ego_player.temp_act) vs everything, with the other players at their current temp_act"""
        checker = collision_checker(
            self.cc_scenario, {p.id: p.temp_act for p in other_players}
        )
        if collides(
            checker,
            ego_player.temp_act,
            ego_player.vehicle.shape,
            self.config.planning.dt,
        ):
            logger.debug(
                "ego %s trajectory collides with another player", ego_player.id
            )
            return True
        return False

    def ego_traj_sampler_filter(self, state_current_ego, ref_path, verbose=False):
        sample_ego = self.traj_sampler.generate_trajectories(
            sample_level=self.config.game.ego_sample_level,
            time_step=self.global_time_step,
            ref_path_out=ref_path,
        )
        if verbose:
            from utils.visualization import visualize_sample_result  # plotting only

            visualize_sample_result(
                self.scenario,
                0,
                self.config,
                [sample_ego],
                plot_limits=None,
                fig_size=self.config.debug.fig_size,
            )
        self.ego_player.sample_update(sample_ego)
        best_cost, best_states = math.inf, None

        for _, trajectory in evaluated_candidates(sample_ego.traj_set):
            self.ego_player.temp_traj = trajectory
            self.ego_player.temp_act = candidate_states(
                trajectory, self.ego_player, self.config, state_current_ego
            )
            place_in_world(
                self.world, self.ego_id, self.ego_player.temp_act, self.scenario.dt
            )
            cost_egoismus = self.ego_player.cost_function.evaluate_egoismus_states(
                self.ego_player
            )
            cost_courtesy = 0
            for other_player in self.ego_leader + self.ego_follower:
                cost_courtesy += other_player.cost_function.evaluate_egoismus_states(
                    other_player
                )
            cost = svo_weighted_cost(self.svo_ego, cost_egoismus, cost_courtesy)
            logger.debug(
                "ego sample cost: egoistic %s, others %s, total %s",
                cost_egoismus,
                cost_courtesy,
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
            SolveMode(self.config.game.solve_type).ego_uses_reactive_samples
            and player == self.ego_player
            and self.traj_sampler is not None
        ):
            state_list = self.ego_traj_sampler_filter(state_current_ego, ref_path)
            if state_list is not None:
                logger.debug("ego uses the best reactive sample")
                _log_trajectory_span(player.id, state_list)
                return state_list

        # use qp planner to solve the trajectory
        if player == self.ego_player:
            logger.debug("ego trajectory from the QP planner")
            other_players = self.all_players.copy()
            other_players.remove(player)
            # in ego perspective, choose the closest opponent as the reference vehicle
            critical_opponent = find_critical_opponent(player, other_players)
            svo_follower = self.config.game.default_svo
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
            ego_id=self.ego_id,
        )

        try:
            predictor_player.construct_problem()
            state_list = predictor_player.solve()
        except Exception:
            logger.warning(
                "player %s: predictor failed, using fail-safe constant trajectory",
                player.id,
                exc_info=True,
            )
            time_step, safe_traj, fail_safe_cost = fail_safe(
                self.config,
                current_state=player.initial_state,
                fail_safe_player=player,
                fail_mode="constant",
            )
            state_list = safe_traj

        if state_list:
            _log_trajectory_span(player.id, state_list)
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
            logger.info("Nash IBR iteration %d", iteration)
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
                logger.info(
                    "Nash IBR converged after %d iterations (max cost change %s)",
                    iteration + 1,
                    max_diff,
                )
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
        self.result = GameResult(
            ego=best_trajectory_ego, others=best_trajectories_others
        )
        t2 = time.time()
        solve_time = t2 - t1
        logger.info(
            "Nash game solved in %.2f s",
            solve_time,
            extra={
                "duration_ms": round(solve_time * 1000, 1),
                "iterations": iteration,
                "converged": converged,
            },
        )
        self.solve_time.append(solve_time)

    def best_response_player(self, state_current_ego, ref_path, player: Player):
        collision = False
        use_fail_safe = self.config.game.use_fail_safe
        # get the player SVO
        player_svo = self.player_svo(player)
        logger.debug(
            "best response for player %s (SVO %s) from time step %s: pos=%s v=%s a=%s",
            player.id,
            player_svo,
            player.initial_state.time_step,
            player.initial_state.position,
            player.initial_state.velocity,
            player.initial_state.acceleration,
        )

        player.temp_act = self.solve_player_trajectory(
            state_current_ego, ref_path, player, player_svo
        )
        # without any trajectory the game cannot continue, so brake regardless of use_fail_safe
        if player.temp_act is None:
            logger.warning(
                "player %s: no trajectory found, using fail-safe brake trajectory",
                player.id,
            )
            time_step, safe_traj, fail_safe_cost = fail_safe(
                self.config,
                current_state=player.initial_state,
                fail_safe_player=player,
                fail_mode="brake",
            )
            player.temp_act = safe_traj
        # update the player trajectory
        if player == self.ego_player:
            place_in_world(self.world, player.id, player.temp_act, self.scenario.dt)
            # collision check
            others = self.ego_leader + self.ego_follower
            if others and others[-1].temp_act is not None:
                collision = self.collides_with_others(player, others)

        if collision:
            if use_fail_safe:
                logger.warning(
                    "player %s: trajectory collides, using fail-safe brake trajectory",
                    player.id,
                )
                time_step, safe_traj, fail_safe_cost = fail_safe(
                    self.config,
                    current_state=player.initial_state,
                    fail_safe_player=player,
                    fail_mode="brake",
                )
                player.temp_act = safe_traj
            else:
                logger.warning(
                    "player %s: trajectory collides; keeping it because game.use_fail_safe is off",
                    player.id,
                )

        for st in player.temp_act:
            if not hasattr(st, "steering_angle"):
                st.steering_angle = 0.0

        # update_prediction(player.id, self.scenario, player.temp_act)
        last = player.temp_act[-1]
        logger.debug(
            "player %s best response ends at time step %s: pos=%s v=%s a=%s",
            player.id,
            last.time_step,
            last.position,
            last.velocity,
            last.acceleration,
        )
