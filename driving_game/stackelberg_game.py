import logging
import time
from typing import List, Union

import numpy as np
from commonroad.scenario.scenario import Scenario
from commonroad.scenario.trajectory import Trajectory

from configurations.configuration import Configuration
from driving_environment.world import World
from driving_game.candidate_evaluation import (
    GameResult,
    candidate_states,
    collides,
    collision_checker,
    evaluated_candidates,
    place_in_world,
    svo_weighted_cost,
    without_obstacles,
)
from driving_game.player import Player
from utils.fail_safe_trajectory import fail_safe
from utils.tdim_opt_predictor_with_qpplanner import TDIMOptPredictor
from utils.utilities import shift_orientation

logger = logging.getLogger(__name__)


class Game:
    """
    State shared by the Stackelberg and Nash games: the scenario without the ego vehicle (for
    collision checks), the ego player, its SVO, the result of the last solve and the cost logs.
    """

    def __init__(
        self,
        config: Configuration,
        scenario: Scenario,
        ego_player: Player,
        svo_ego,
        ego_id=None,
    ):
        self.config = config
        self.scenario = scenario
        self.ego_player = ego_player
        self.ego_id = ego_player.id if ego_id is None else ego_id
        self.svo_ego = svo_ego
        # scenario without the ego vehicle for collision checks
        self.cc_scenario = without_obstacles(scenario, [self.ego_id])
        self.result = GameResult()
        self.cost_log_egoism = []
        self.cost_log_courtesy = []
        self.cost_log_total = []
        self.solve_time = []

    def log_costs(self, cost_egoism, cost_courtesy, cost_total):
        self.cost_log_egoism.append(cost_egoism)
        self.cost_log_courtesy.append(cost_courtesy)
        self.cost_log_total.append(cost_total)


class StackelbergGameOpt(Game):
    """
    Stackelberg game from the cut-off state: the ego vehicle leads, the follower's response to each
    ego candidate is predicted with the optimisation-based predictor (TDIMOptPredictor).
    Only one leader and one follower are supported.
    """

    def __init__(
        self,
        svo_ego,
        svo_follower,
        qp_planner_settings,
        planning_problem_set,
        world: World,
        game_planner,
        players: List[Union[Player, List[Player]]],
        scenario: Scenario = None,
        config: Configuration = None,
    ):
        ego_leaders, ego_player, ego_followers = players  # players are already ranked
        super().__init__(config, scenario, ego_player, svo_ego)
        self.players = players
        self.world = world
        self.game_planner = game_planner
        self.planning_problem_set = planning_problem_set
        self.qp_planner_settings = qp_planner_settings
        self.svo_follower = svo_follower
        self.global_time_step = 0
        self.ego_leader = ego_leaders[0] if ego_leaders else None
        self.ego_follower = ego_followers[0] if ego_followers else None
        self.horizon = self.ego_player.vehicle.end_time + 1
        self.cut_off_time = 0
        # the leader check must not see the follower: its response to the candidate is not known yet
        self._leader_checker = None
        if self.ego_leader is not None:
            ignored = [self.ego_follower.id] if self.ego_follower is not None else []
            self._leader_checker = collision_checker(
                without_obstacles(self.cc_scenario, ignored)
            )

    def update_players_svo(self, player_id, new_svo):
        # only the follower's SVO enters the game (its predicted response to the ego candidate)
        if self.ego_follower is None or player_id != self.ego_follower.id:
            logger.debug(
                "player %s is not the follower; SVO estimate %s not used",
                player_id,
                new_svo,
            )
            return
        self.svo_follower = new_svo
        logger.info("player %s: SVO estimate updated to %s", player_id, new_svo)

    def determine_initial_cost(self):
        """
        calculate the initial egoistic cost of players
        """
        for player in self.players[0] + [self.ego_player] + self.players[2]:
            player.initial_cost = player.cost_function.evaluate_egoismus_states(
                player, self.cut_off_time
            )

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
            ego_id=self.ego_id,
        )
        try:
            self.predictor.construct_problem()
            state_list = self.predictor.solve()
        except Exception:
            logger.warning(
                "follower %s: predictor failed, using fail-safe constant trajectory",
                self.ego_follower.id,
                exc_info=True,
            )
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
        self.result = self.best_action_ego(state_current_ego)
        t2 = time.time()
        logger.info(
            "Stackelberg game solved in %.2f s",
            t2 - t1,
            extra={"duration_ms": round((t2 - t1) * 1000, 1)},
        )
        self.solve_time.append(t2 - t1)

    def collides_with_leader(self) -> bool:
        """ego candidate (ego_player.temp_act) vs everything except the follower"""
        if self._leader_checker is None:
            return False
        return collides(
            self._leader_checker,
            self.ego_player.temp_act,
            self.ego_player.vehicle.shape,
            self.config.planning.dt,
        )

    def collides_with_follower(self) -> bool:
        """ego candidate vs everything, with the follower at its predicted response (ego_follower.temp_act)"""
        if self.ego_follower is None:
            return False
        checker = collision_checker(
            self.cc_scenario, {self.ego_follower.id: self.ego_follower.temp_act}
        )
        return collides(
            checker,
            self.ego_player.temp_act,
            self.ego_player.vehicle.shape,
            self.config.planning.dt,
        )

    def best_action_ego(self, state_current_ego) -> GameResult:
        min_cost = np.inf
        best_states_follower = None
        best_states_leader = None
        follower_predicted = False
        for _, trajectory in evaluated_candidates(self.ego_player.traj_set):
            self.ego_player.temp_traj = trajectory
            self.ego_player.temp_act = candidate_states(
                trajectory, self.ego_player, self.config, state_current_ego
            )
            place_in_world(
                self.world, self.ego_id, self.ego_player.temp_act, self.scenario.dt
            )
            self.ego_player.vehicle = self.world.vehicle_by_id(self.ego_player.id)
            if self.collides_with_leader():
                continue
            # predict follower
            init_follower_state = self.ego_follower.observations[self.global_time_step]
            self.ego_follower.temp_act = self.opt_prediction_follower(
                init_follower_state
            )
            follower_predicted = True

            cur_cost = self.evaluate_ego_cost_idm()
            if cur_cost < min_cost:
                min_cost = cur_cost
                best_states_leader = self.ego_player.temp_act
                best_states_follower = self.ego_follower.temp_act

        if min_cost == np.inf:
            logger.warning(
                "no ego candidate is robust to the follower's response%s",
                (
                    ", using fail-safe brake trajectory"
                    if self.config.game.use_fail_safe
                    else ""
                ),
            )
            if not self.config.game.use_fail_safe:
                return GameResult()
            time_step, safe_traj, fail_safe_cost = fail_safe(
                self.config,
                current_state=self.ego_player.initial_state,
                fail_safe_player=self.ego_player,
                fail_mode="brake",
            )
            best_states_leader = shift_orientation(
                Trajectory(safe_traj[0].time_step, safe_traj)
            ).state_list
            min_cost = fail_safe_cost
            if not follower_predicted:
                # every candidate collided with the leader, so the follower was never predicted in this solve
                self.ego_follower.temp_act = self.opt_prediction_follower(
                    self.ego_follower.observations[self.global_time_step]
                )
            place_in_world(
                self.world,
                self.ego_follower.id,
                self.ego_follower.temp_act,
                self.scenario.dt,
            )
            best_states_follower = self.ego_follower.temp_act

        best_trajectory_ego = shift_orientation(
            Trajectory(best_states_leader[0].time_step, best_states_leader)
        )
        best_trajectory_follower = shift_orientation(
            Trajectory(best_states_follower[0].time_step, best_states_follower)
        )
        if best_trajectory_ego.state_list:
            first_state = best_trajectory_ego.state_list[0]
            last_state = best_trajectory_ego.state_list[-1]
            logger.debug(
                "ego trajectory: time step %s at %s -> time step %s at %s",
                first_state.time_step,
                first_state.position,
                last_state.time_step,
                last_state.position,
            )
        return GameResult(
            ego=best_trajectory_ego,
            others={self.ego_follower.id: best_trajectory_follower},
            cost=min_cost,
        )

    def evaluate_ego_cost_idm(self) -> float:
        """
        total cost of the current ego candidate given the follower's predicted response (inf on collision)
        """
        if self.collides_with_follower():
            return np.inf
        cost_egoismus = self.ego_player.cost_function.evaluate_egoismus_states(
            self.ego_player
        )
        cost_courtesy = self.ego_follower.cost_function.evaluate_egoismus_states(
            self.ego_follower
        )
        cost = svo_weighted_cost(self.svo_ego, cost_egoismus, cost_courtesy)
        logger.debug(
            "ego candidate cost: egoistic %s, courtesy %s, total %s",
            cost_egoismus,
            cost_courtesy,
            cost,
        )
        self.log_costs(cost_egoismus, cost_courtesy, cost)
        return cost
