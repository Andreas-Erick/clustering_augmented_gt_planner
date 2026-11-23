import copy
import logging
import math
import time
from pathlib import Path
from typing import List, Union

from commonroad.scenario.trajectory import Trajectory

from configurations.configuration import Configuration, SolveMode
from driving_game.candidate_evaluation import candidate_states, place_in_world
from driving_game.nash_game import NashGameIBR
from driving_game.player import Player
from driving_game.stackelberg_game import StackelbergGameOpt
from utils.fail_safe_trajectory import fail_safe
from utils.particle_filter_opt import ParticleFilterOpt
from utils.trajectory import SampleResult, TrajectorySampler
from utils.utilities import (
    convert_sample_to_trajectory,
    convert_sample_to_trajectory_with_sumo,
    shift_orientation,
)

logger = logging.getLogger(__name__)


class GameTheoreticalPlanner:
    """
    MPC-GT planner: plans the ego trajectory by playing a Stackelberg or Nash game with the ranked
    players (see `configuration.SolveMode`), falling back to the single-vehicle reactive planner
    when there is nobody to interact with.

    Usage: ``ego, others = GameTheoreticalPlanner(...).plan(reference_path, state_current_ego)``
    """

    def __init__(
        self,
        svo_ego,
        svo_follower,
        ranked_players: List[Union[List[Player], Player]],
        world,
        config: Configuration,
        planning_problem_set,
        qp_planner_settings,
        global_time_step=0,
    ):
        """
        :param ranked_players: [leaders, ego player, followers] as found by FindPlayers
        :param world: driving environment world of the current scenario
        :param planning_problem_set: planning problems of the current run (must contain the ego's)
        :param qp_planner_settings: QP planner settings of the current run
        """
        self.svo_ego = svo_ego
        self.svo_follower = svo_follower
        self.config = config
        self.ranked_players = ranked_players
        self.ego_leader = self.ranked_players[0]
        self.ego_player = self.ranked_players[1]
        self.ego_follower = self.ranked_players[2]
        self.world = world
        self.scenario = world.scenario
        self.ego_level = self.config.game.ego_sample_level
        self.planning_problem_dict = planning_problem_set.planning_problem_dict
        self.planning_problem_set = planning_problem_set
        self.qp_planner_settings = qp_planner_settings
        self.global_time_step = global_time_step
        if len(self.ranked_players) > 2 and len(self.ranked_players[2]) > 0:
            follower_id = self.ranked_players[2][0].id
        else:
            follower_id = None
        self.traj_sampler = TrajectorySampler(
            scenario=self.scenario,
            planning_problem=self.planning_problem_dict[self.ego_player.id],
            config=self.config,
            ego_id=self.ego_player.id,
            follower_id=follower_id,
        )
        # logs of the single-vehicle fallback (the games keep their own)
        self.cost_log_egoism = []
        self.cost_log_courtesy = []
        self.cost_log_total = []
        self.solve_time = []
        # timing records: (reactive planner time, Stackelberg planner time), -1 = not used
        self.reactive_stackelberg_times = []
        self.stackelberg_game_times = []
        self.game = self._create_game()

    @property
    def solve_mode(self) -> SolveMode:
        return SolveMode(self.config.game.solve_type)

    def _create_game(self):
        if self.solve_mode.is_stackelberg:
            return StackelbergGameOpt(
                self.svo_ego,
                self.svo_follower,
                self.qp_planner_settings,
                self.planning_problem_set,
                world=self.world,
                game_planner=self,
                players=self.ranked_players,
                scenario=self.scenario,
                config=self.config,
            )
        return NashGameIBR(
            self.svo_ego,
            self.svo_follower,
            self.qp_planner_settings,
            self.planning_problem_set,
            game_planner=self,
            players=self.ranked_players,
            scenario=self.scenario,
            config=self.config,
            traj_sampler=self.traj_sampler,
        )

    def plan(self, reference_path, state_current_ego):
        """
        :return: (ego result, others result). Open-loop modes return the ego Trajectory and the
            follower Trajectory (Stackelberg) or {obstacle id: Trajectory} (Nash); closed-loop modes
            return the executed ego state-list segments and {obstacle id: list of segments}.
        """
        mode = self.solve_mode
        logger.info("planning with %s", mode.name)
        if mode == SolveMode.STACKELBERG:
            return self.stackelberg_solve(reference_path, 0, state_current_ego)
        if mode in (SolveMode.NASH_QP, SolveMode.NASH_REACTIVE):
            return self.nash_solve(reference_path, 0, state_current_ego)
        return self.run_closed_loop_receding_horizon(
            ref_path=reference_path,
            state_current_ego=state_current_ego,
            total_rounds=5,
            steps_per_round=10,
            stackelberg_mode=mode == SolveMode.STACKELBERG_CLOSED_LOOP,
        )

    # online estimate the SVO of the players
    def update_players_svo(self):
        """estimates/sets the SVO of the other players; returns {player id: svo}"""
        estimates = {}
        if self.config.game.online_estimate_svo:
            logger.debug("estimating the other players' SVO with the particle filter")
            if self.solve_mode.is_stackelberg:
                # the Stackelberg game only uses the SVO of its single follower
                players = (self.ego_follower or [])[:1]
            else:
                players = (self.ego_leader or []) + (self.ego_follower or [])
            for player in players:
                estimates[player.id] = self.estimate_svo_by_PF(player)
        else:
            # without online estimation the follower SVO is the given one, else the configured default
            svo = (
                self.svo_follower
                if self.svo_follower is not None
                else self.config.game.default_svo
            )
            logger.debug("follower SVO (no online estimation): %s", svo)
            # todo: add svo estimation for leader
            for follower in self.ego_follower or []:
                self.game.update_players_svo(follower.id, svo)
                estimates[follower.id] = svo
        return estimates

    def estimate_svo_by_PF(self, player):
        particle_filter = ParticleFilterOpt(
            [math.pi / 4],
            planning_problem_dict=self.planning_problem_dict,
            ego_player=self.ego_player,
            ego_follower=player,
            N=50,
            dt=self.config.planning.dt,
            vehicle=player.vehicle,
            config=self.config,
            players=self.ranked_players,
            scenario=self.scenario,
            initial_state=player.initial_state,
            svo_ego=self.svo_ego,
            planning_problem_set=self.planning_problem_set,
            qp_planner_settings=self.qp_planner_settings,
        )
        particle_filter.init()
        predicted_svo = particle_filter.estimate_one_step(player.initial_state)
        self.game.update_players_svo(player.id, predicted_svo)
        return predicted_svo

    def generate_traj_bundle(
        self,
        sample_level,
        time_step=0,
        ref_path=None,
    ) -> SampleResult:
        # the reactive planner reads its horizon from the config
        self.config.planning.planning_horizon = (
            self.ego_player.vehicle.state_list_cr[-1].time_step - time_step
        ) * self.config.planning.dt
        return self.traj_sampler.generate_trajectories(
            sample_level=sample_level,
            time_step=time_step,
            ref_path_out=ref_path,
        )

    def _visualize_samples(self, sample_ego, method):
        from utils.visualization import visualize_sample_result  # plotting only

        visualize_sample_result(
            self.scenario,
            0,
            self.config,
            [sample_ego],
            plot_limits=None,
            fig_size=self.config.debug.fig_size,
            save_path=Path.cwd() / "output" / "figures",
            method=method,
        )

    def stackelberg_solve(
        self, ref_path, start_time: int, state_current_ego, verbose=False
    ):
        # if no follower, do not use game theoretical planner
        if not self.ego_follower or len(self.ego_follower) == 0:
            best_trajectory_ego = self.single_vehicle_reactive_planner(
                ref_path,
                start_time,
                state_current_ego,
                verbose=verbose,
            )
            return best_trajectory_ego, None

        start = time.time()
        self.update_players_svo()
        # play driving_game, search if available trajectory exist
        sample_ego = self.generate_traj_bundle(
            sample_level=self.ego_level,
            time_step=start_time,
            ref_path=ref_path,
        )
        if verbose:
            self._visualize_samples(sample_ego, "Stackelberg")
        start_stackelberg = time.time()
        self.game.ego_player.sample_update(sample_ego)
        self.game.play_game(self.global_time_step, state_current_ego)
        result = self.game.result
        best_trajectory_follower = result.others.get(self.game.ego_follower.id)
        if result.ego is None or best_trajectory_follower is None:
            logger.warning("Stackelberg game found no feasible trajectory")
            return None, None
        stop = time.time()
        self.stackelberg_game_times.append(stop - start_stackelberg)
        self.reactive_stackelberg_times.append((-1, stop - start))
        return result.ego, best_trajectory_follower

    def nash_solve(self, ref_path, start_time: int, state_current_ego, verbose=False):
        if (not self.ego_follower or len(self.ego_follower) == 0) and (
            not self.ego_leader or len(self.ego_leader) == 0
        ):
            best_trajectory_ego = self.single_vehicle_reactive_planner(
                ref_path, start_time, state_current_ego, verbose=verbose
            )
            return best_trajectory_ego, None

        # estimate obstacle's SVO online
        self.update_players_svo()
        self.game.play_game(
            state_current_ego=state_current_ego,
            ref_path=ref_path,
            global_time_step=self.global_time_step,
        )
        result = self.game.result
        if result.ego is None:
            logger.warning("Nash game found no feasible trajectory")
            return None, None
        return result.ego, result.others

    def _reactive_ego_round(self, sample_ego, state_current_ego):
        """
        closed-loop Stackelberg round with the reactive planner only (no game): the cheapest ego
        sample, plus the follower's predicted response if there is a follower
        """
        sample_ego.sort()
        trajectory = sample_ego.traj_set[0]
        self.game.cost_log_egoism.append(trajectory.cost)
        self.ego_player.temp_act = candidate_states(
            trajectory, self.ego_player, self.config, state_current_ego
        )
        place_in_world(
            self.world, self.ego_player.id, self.ego_player.temp_act, self.scenario.dt
        )
        best_trajectory_ego = shift_orientation(
            Trajectory(self.ego_player.temp_act[0].time_step, self.ego_player.temp_act)
        )
        if not self.ego_follower:
            return best_trajectory_ego, {}
        follower = self.ego_follower[0]
        follower.temp_act = self.game.opt_prediction_follower(
            follower.observations[self.global_time_step]
        )
        best_trajectory_follower = shift_orientation(
            Trajectory(follower.temp_act[0].time_step, follower.temp_act)
        )
        return best_trajectory_ego, {follower.id: best_trajectory_follower}

    def run_closed_loop_receding_horizon(
        self,
        ref_path,
        state_current_ego,
        total_rounds=5,
        steps_per_round=10,
        stackelberg_mode=False,
        reactive_planner_mode=False,
    ):
        """
        MPC loop: each round solves the game, executes the first `steps_per_round` steps and
        re-plans from there.
        :return: (list of executed ego state-list segments, {obstacle id: list of segments})
        """
        all_traj_ego = []
        all_traj_others = {}
        ego_speed_profiles = []
        ego_acc_profiles = []
        ego_pos_profiles = []
        cost_hist_ego, cost_hist_court, cost_hist_total = [], [], []

        round_times = []
        t_total_start = time.time()

        svo_history = []

        for r in range(total_rounds):
            logger.info("receding-horizon round %d/%d", r + 1, total_rounds)

            # estimate obstacle's SVO online
            svo_history.append(self.update_players_svo())

            t_start = time.time()

            self.traj_sampler.planner.x_0 = copy.deepcopy(self.ego_player.initial_state)
            if not hasattr(self.traj_sampler.planner.x_0, "steering_angle"):
                self.traj_sampler.planner.x_0.steering_angle = 0
            state_current_ego = self.ego_player.initial_state
            if stackelberg_mode:
                sample_ego = self.generate_traj_bundle(
                    sample_level=self.ego_level,
                    time_step=self.global_time_step,
                    ref_path=ref_path,
                )
                if sample_ego is None:
                    logger.warning(
                        "round %d: no collision-free ego sample, stopping", r + 1
                    )
                    break
                self.game.ego_player.sample_update(sample_ego)
                if reactive_planner_mode or not self.ego_follower:
                    # without a follower there is no game to play
                    best_trajectory_ego, best_trajectories_others = (
                        self._reactive_ego_round(sample_ego, state_current_ego)
                    )
                else:
                    self.game.play_game(self.global_time_step, state_current_ego)
                    best_trajectory_ego, best_trajectories_others = (
                        self.game.result.ego,
                        self.game.result.others,
                    )
            else:
                self.game.play_game(
                    state_current_ego=state_current_ego,
                    ref_path=ref_path,
                    global_time_step=self.global_time_step,
                )
                best_trajectory_ego, best_trajectories_others = (
                    self.game.result.ego,
                    self.game.result.others,
                )

            if best_trajectory_ego is None:
                logger.warning("round %d: no feasible ego solution, stopping", r + 1)
                break
            for st in best_trajectory_ego.state_list:
                st.time_step += self.global_time_step
            # extract the partial trajectory of ego and splice it
            ego_states = best_trajectory_ego.state_list
            actual_steps_1 = min(steps_per_round, len(ego_states))
            part_traj_ego_state = ego_states[:actual_steps_1]
            self.ego_player.initial_traj = None
            for obs_id, traj_obs in best_trajectories_others.items():
                obs_states = traj_obs.state_list
                all_traj_others.setdefault(obs_id, []).append(
                    obs_states[: min(steps_per_round, len(obs_states))]
                )

            # store trajectory, v, a
            all_traj_ego.append(part_traj_ego_state)
            ego_speed_profiles.append([state.velocity for state in part_traj_ego_state])
            ego_acc_profiles.append(
                [state.acceleration for state in part_traj_ego_state]
            )
            ego_pos_profiles.append([state.position for state in part_traj_ego_state])
            game = self.game
            if game.cost_log_egoism and game.cost_log_courtesy and game.cost_log_total:
                cost_hist_ego.append(game.cost_log_egoism[-1])
                cost_hist_court.append(game.cost_log_courtesy[-1])
                cost_hist_total.append(game.cost_log_total[-1])
            else:
                cost_hist_ego.append(
                    game.cost_log_egoism[-1] if game.cost_log_egoism else 0
                )
                cost_hist_court.append(0)
                cost_hist_total.append(0)

            # update initial states for the next round
            self.ego_player.initial_state = part_traj_ego_state[-1]
            for obs_id, segments in all_traj_others.items():
                found_player = self.find_player_by_id(obs_id)
                if found_player is not None and segments[-1]:
                    found_player.initial_state = segments[-1][-1]

            self.global_time_step += actual_steps_1

            round_time = time.time() - t_start
            round_times.append(round_time)

            logger.info(
                "round %d: executed %d steps in %.3f s; ego %s at %s, v=%.2f",
                r + 1,
                actual_steps_1,
                round_time,
                self.ego_player.id,
                self.ego_player.initial_state.position,
                self.ego_player.initial_state.velocity,
            )
            for player in (self.ego_follower or []) + (self.ego_leader or []):
                logger.debug(
                    "round %d: player %s at %s, v=%.2f",
                    r + 1,
                    player.id,
                    player.initial_state.position,
                    player.initial_state.velocity,
                )

        total_time = time.time() - t_total_start
        logger.info(
            "receding-horizon planning finished: %d rounds in %.3f s",
            len(round_times),
            total_time,
            extra={"duration_ms": round(total_time * 1000, 1)},
        )
        logger.debug(
            "closed-loop profiles",
            extra={
                "ego_positions": ego_pos_profiles,
                "ego_speeds": ego_speed_profiles,
                "ego_accelerations": ego_acc_profiles,
                "cost_ego": cost_hist_ego,
                "cost_courtesy": cost_hist_court,
                "cost_total": cost_hist_total,
            },
        )
        return all_traj_ego, all_traj_others

    def find_player_by_id(self, player_id):
        if self.ego_player.id == player_id:
            return self.ego_player
        for player in (self.ego_leader or []) + (self.ego_follower or []):
            if player.id == player_id:
                return player
        return None

    def single_vehicle_reactive_planner(
        self,
        ref_path,
        start_time: int,
        state_current_ego,
        verbose=False,
    ):
        """
        best reactive-planner sample for the ego vehicle; with `game.use_fail_safe` a failure falls
        back to a constant (then braking) fail-safe trajectory instead of raising.
        """
        logger.info("no interacting players, using the single-vehicle reactive planner")
        start = time.time()
        try:
            best_trajectory_ego = self._best_sampled_trajectory(
                ref_path, start_time, state_current_ego, verbose
            )
        except Exception:
            if not self.config.game.use_fail_safe:
                raise
            logger.warning(
                "reactive planner failed, using fail-safe constant trajectory",
                exc_info=True,
            )
            best_trajectory_ego = self._fail_safe_ego_trajectory()
        self.reactive_stackelberg_times.append((time.time() - start, -1))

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
        return best_trajectory_ego

    def _best_sampled_trajectory(
        self, ref_path, start_time, state_current_ego, verbose
    ):
        sample_ego = self.generate_traj_bundle(
            sample_level=self.ego_level, time_step=start_time, ref_path=ref_path
        )
        if (
            verbose
            and not (
                Path.cwd()
                / "output"
                / "figures"
                / "Single_vehicle_reactive_planner_sample.pdf"
            ).exists()
        ):
            self._visualize_samples(sample_ego, "Single_vehicle_reactive_planner")

        sample_ego.sort()
        best_trajectory_sample = sample_ego.traj_set[0]
        cost_ego = best_trajectory_sample.cost
        logger.info("single-vehicle planner: best sample cost %s", cost_ego)
        self.cost_log_egoism.append(cost_ego)
        self.cost_log_courtesy.append(0)
        self.cost_log_total.append(0)
        self.solve_time.append(0)
        if self.config.game.with_sumo:
            return convert_sample_to_trajectory_with_sumo(
                trajectory=best_trajectory_sample,
                config=self.config,
                initial_time_step=state_current_ego.time_step,
                x0_orientation=state_current_ego.orientation,
                x0_yaw_rate=state_current_ego.yaw_rate,
                dt=self.config.planning.dt,
            )
        return convert_sample_to_trajectory(
            best_trajectory_sample,
            self.ego_player.wheelbase,
            initial_timestep=start_time,
        )

    def _fail_safe_ego_trajectory(self):
        try:
            time_step, safe_traj, fail_safe_cost = fail_safe(
                self.config,
                current_state=self.ego_player.initial_state,
                fail_safe_player=self.ego_player,
                fail_mode="constant",
            )
        except Exception:
            logger.warning(
                "fail-safe constant trajectory failed too, using brake trajectory",
                exc_info=True,
            )
            time_step, safe_traj, fail_safe_cost = fail_safe(
                self.config,
                current_state=self.ego_player.initial_state,
                fail_safe_player=self.ego_player,
                fail_mode="brake",
            )
        return shift_orientation(Trajectory(safe_traj[0].time_step, safe_traj))
