import logging
from typing import List

import numpy as np
from commonroad.scenario.scenario import Scenario

from configurations.configuration import Configuration
from driving_environment.world import World
from driving_game.player import Player
from utils.generate_prediction import generate_prediction

logger = logging.getLogger(__name__)


class FindPlayers:
    """
    A class to update prediction of all dyn obstacles based on initial state with interaction awareness.
    and to find leaders and followers of ego vehicle.
    """

    EGO_LANELETS_CACHE = {}

    def __init__(
        self,
        scenario: Scenario,
        ego_id,
        config=None,
        planning_problem_dict=None,
        rs_evaluator=None,
        config_idm: Configuration = None,
    ):
        self.scenario = scenario
        self.config = config
        self.planning_problem_dict = planning_problem_dict
        self.rs_evaluator = rs_evaluator
        self.config_idm = config_idm
        self._world: World = World.create_from_scenario(self.scenario, config=config)
        self.ego_id = ego_id
        self.horizon = self.config["planning"]["time_steps_computation"]
        self.ego_player = Player(
            self._world.vehicle_by_id(self.ego_id),
            gamma=config_idm.game.ego_gamma,
            planning_problem=self.planning_problem_dict[self.ego_id],
            lanelet_network=self.scenario.lanelet_network,
        )
        self.curv_sys = self.ego_player.curv_sys
        self.ego_leaders = []
        self.ego_followers = []
        self.ranked_players: List[Player] = []
        self.crawl_needed: bool = False
        self.rank_players()

    def rank_players(self):
        """
        identify leader and follower in the scenario and make interaction aware prediction
        :return: [[ego_leaders], ego, [ego_followers]]
        """
        # get initial position in world and curvilinear coordinates of ego vehicle
        ego_init_pos = self.ego_player.initial_state.position
        s_ego_init, d_ego_init = self.ego_player.curv_sys.convert_to_curvilinear_coords(
            ego_init_pos[0], ego_init_pos[1]
        )
        ego_velocity = self.ego_player.initial_state.velocity

        # get lanelet id of ego vehicle
        if self.ego_id not in self.EGO_LANELETS_CACHE:
            lanelets_ego = self.ego_player.vehicle.lanelet_assignment[0]
            potential_lanelets_ego = set(lanelets_ego)
            while True:
                new_found = set()
                for ln_id in potential_lanelets_ego:
                    lane = self.scenario.lanelet_network.find_lanelet_by_id(ln_id)
                    if lane.successor:
                        for succ_id in lane.successor:
                            if succ_id not in potential_lanelets_ego:
                                new_found.add(succ_id)
                if not new_found:
                    break
                potential_lanelets_ego.update(new_found)
            FindPlayers.EGO_LANELETS_CACHE[self.ego_id] = potential_lanelets_ego
        else:
            potential_lanelets_ego = FindPlayers.EGO_LANELETS_CACHE[self.ego_id]

        best_score = float("inf")
        best_follower = None

        range_threshold = self.config_idm.game.range_threshold

        # find players in the scenario
        for obs in self.scenario.dynamic_obstacles:
            if (
                len(
                    self.scenario.lanelet_network.find_lanelet_by_position(
                        [obs.initial_state.position]
                    )[0]
                )
                == 0
            ):
                continue
            if obs.obstacle_id == self.ego_id:
                continue
            else:
                player = Player(
                    self._world.vehicle_by_id(obs.obstacle_id),
                    gamma=self.config_idm.game.other_gamma,
                    planning_problem=self.planning_problem_dict[self.ego_id],
                    lanelet_network=self.scenario.lanelet_network,
                )
                # get initial position in world and curvilinear coordinates of player vehicle
                obs_init_pos = player.initial_state.position
                s_obs_init, d_obs_init = player.curv_sys.convert_to_curvilinear_coords(
                    obs_init_pos[0], obs_init_pos[1]
                )
                # 1. distance filter, if the distance between ego and player is larger than threshold
                # do not consider them in Game Theory framework
                distance = np.sqrt(
                    (obs_init_pos[0] - ego_init_pos[0]) ** 2
                    + (obs_init_pos[1] - ego_init_pos[1]) ** 2
                )
                if distance > range_threshold:
                    logger.debug(
                        "player %s skipped: distance %.1f m", player.id, distance
                    )
                    continue

                # 2. check if the player is in the adjacency or same lanelet of ego
                lanelets_other = player.vehicle.lanelet_assignment[0]
                # find player in adj lane
                left_lane = self._world.road_network.find_lane_by_lanelet(
                    list(potential_lanelets_ego)[0]
                ).adj_left
                right_lane = self._world.road_network.find_lane_by_lanelet(
                    list(potential_lanelets_ego)[0]
                ).adj_right
                left_lanelets = left_lane.contained_lanelets if left_lane else set()
                right_lanelets = right_lane.contained_lanelets if right_lane else set()
                # if player is not in same, left or right lanelet of ego, not considered
                if (
                    not (set(potential_lanelets_ego) & set(lanelets_other))
                    and list(lanelets_other)[0] not in left_lanelets | right_lanelets
                ):
                    logger.debug(
                        "player %s skipped: not in the ego lane or an adjacent lane",
                        player.id,
                    )
                    continue

                # 3. calculate the time to collision (TTC)
                rel_speed = (
                    self.ego_player.initial_state.velocity
                    - player.initial_state.velocity
                )
                if rel_speed < 1e-3:
                    ttc = distance
                else:
                    ttc = distance / rel_speed

                score = 1.0 * distance + 1.0 * ttc
                if score > self.config_idm.game.player_score_threshold:
                    logger.debug("player %s skipped: score %.1f", player.id, score)
                    continue

                logger.debug(
                    "player %s: score %.1f, distance %.1f m, ttc %.1f",
                    player.id,
                    score,
                    distance,
                    ttc,
                )

                # 4. find the best leader and follower
                if self.config_idm.game.solve_type == 1:
                    if ego_velocity >= 0:
                        if s_obs_init < s_ego_init:
                            if score < best_score:
                                best_score = score
                                best_follower = player
                            self.ego_followers.append(best_follower)
                    else:
                        # if ego is going backward
                        if s_obs_init > s_ego_init:
                            if score < best_score:
                                best_score = score
                                best_follower = player
                            self.ego_followers.append(best_follower)
                else:
                    if ego_velocity >= 0:
                        if s_obs_init > s_ego_init:
                            self.ego_leaders.append(player)
                        else:
                            self.ego_followers.append(player)
                    else:
                        # if ego is going backward
                        if s_obs_init < s_ego_init:
                            self.ego_leaders.append(player)
                        else:
                            self.ego_followers.append(player)
                if self.config_idm.game.use_crawl_mode:
                    if s_obs_init > s_ego_init:
                        if distance < 15:
                            self.crawl_needed = True
                            logger.info(
                                "leader %s is %.1f m ahead, crawl needed",
                                player.id,
                                distance,
                            )

        logger.info(
            "interacting players: leaders [%s], followers [%s]",
            ", ".join(str(player.vehicle.id) for player in self.ego_leaders),
            ", ".join(str(player.vehicle.id) for player in self.ego_followers),
        )

        self.ranked_players = [self.ego_leaders, self.ego_player, self.ego_followers]
        # generate prediction for players
        self.generate_prediction_for_player()

    def generate_prediction_for_player(self):
        """
        generate prediction for players in the scenario
        :return: None
        """
        for player in self.ego_leaders + self.ego_followers:
            player = self.scenario.obstacle_by_id(player.id)
            if player.prediction is None:
                generate_prediction(
                    player,
                    scenario=self.scenario,
                    config=self.config_idm,
                )

    @property
    def world(self):
        return self._world
