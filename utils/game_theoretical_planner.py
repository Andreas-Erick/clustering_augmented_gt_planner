import copy
import math
import time
from collections import defaultdict
from typing import List, Union
from pathlib import Path
from commonroad.scenario.trajectory import Trajectory

from configurations.configuration import Configuration
from driving_game.nash_game import NashGameIBR
from driving_game.player import Player
from driving_game.stackelberg_game import StackelbergGameOpt
from utils.config_manager import fig_size, online_estimate_svo
from utils.fail_safe_trajectory import fail_safe
from utils.particle_filter_opt import ParticleFilterOpt
from utils.trajectory import SampleResult, TrajectorySampler
from utils.utilities import (
    convert_sample_to_state_list,
    convert_sample_to_trajectory,
    convert_sample_to_trajectory_with_sumo,
    shift_orientation,
)
from utils.vehicle_update import update_ego_vehicle
from utils.visualization import (
    plot_cost_diff_per_iteration_ego,
    plot_cost_diff_per_iteration_obs,
    plot_cost_history,
    plot_MPC_IBR_computation_times,
    plot_mpc_ibr_profiles,
    plot_svo_evolution,
    visualize_sample_result,
)

cost_hist_ego, cost_hist_court, cost_hist_total = [], [], []

reactive_Stackelberg_planning_times = []
planning_Stackelberg_times = []
class GameTheorecialPlanner:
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
        self.cost_log_egoism = []
        self.cost_log_courtesy = []
        self.cost_log_total = []
        self.solve_time = []
        self.initialize_game()

    def initialize_game(self):
        if self.config.game.solve_type == 1 or self.config.game.solve_type == 5:
            self.game = StackelbergGameOpt(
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
        else:
            self.game = NashGameIBR(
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

    # online estimate the SVO of the players
    def update_players_svo(self):
        if online_estimate_svo:
            print("[OnlineEstimateSVO] Estimate svo of obs by Particle Filter")
            if self.ego_leader is not None:
                for leader_player in self.ego_leader:
                    self.estimate_svo_by_PF(leader_player)
            if self.ego_follower is not None:
                for follower_player in self.ego_follower:
                    self.estimate_svo_by_PF(follower_player)
        else:
            predicted_svo = self.svo_follower
            print(f"predicted SVO for follower: {predicted_svo}")
            # todo: add svo estimation for leader
            self.game.update_players_svo(self.ego_follower.id, predicted_svo)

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
        )
        particle_filter.init()
        predicted_svo = particle_filter.estimate_one_step(player.initial_state)
        self.game.update_players_svo(player.id, predicted_svo)

    def generate_traj_bundle(
            self,
            sample_level,
            time_step=0,
            ref_path=None,
    ) -> SampleResult:
        self.config.planning.planning_horizon = (
                                                        self.ego_player.vehicle.state_list_cr[-1].time_step - time_step
                                                ) * self.config.planning.dt

        return self.traj_sampler.generate_trajectories(
            sample_level=sample_level, time_step=time_step, ref_path_out=ref_path,
            break_after_timeout=self.config.sampling.break_after_timeout,
            timeout=self.config.sampling.timeout,
            incresing_sampling_level=self.config.game.increasing_sampling_level,
            fixed_sampling_level=self.config.game.fixed_sampling_level,
            cluster_config=self.config.clustering,
            plot_config=self.config.plotting
        )

    def stackelberg_solve(
            self, ref_path, start_time: int, state_current_ego, verbose=False
    ):
        # if no follower, do not ues game theoretical planner
        if not self.ego_follower or len(self.ego_follower) == 0:
            best_trajectory_ego = self.single_vehicle_reactive_planner(
                ref_path, start_time, state_current_ego, verbose=verbose,
            )
            return best_trajectory_ego, None
        else:  #TODO Interesting for time measurement
            # estimate obstacle's SVO online
            start = time.time()
            self.update_players_svo()
            # play driving_game, search if available trajectory exist
            sample_ego = self.generate_traj_bundle(
                sample_level=self.ego_level, time_step=start_time, ref_path=ref_path,
            )
            if verbose:
                path = Path.cwd()/"output"/"figures"
                visualize_sample_result(
                    self.scenario,
                    0,
                    self.config,
                    [sample_ego],
                    plot_limits=None,
                    fig_size=fig_size,
                    save_path=path,
                    method="Stackelberg"
                )
            start_Stackelberg = time.time()
            self.game.ego_player.sample_update(sample_ego)
            self.game.play_game(self.global_time_step, state_current_ego)
            best_trajectory_ego = self.game.res_dict.get("best_trajectory_ego")
            best_trajectory_follower = self.game.res_dict.get(
                "best_trajectory_follower"
            )
            if best_trajectory_ego is None or best_trajectory_follower is None:
                print("<GameTheoreticalPlanner>: No feasible trajectory found.")
                return None, None
            end_Stackelberg = time.time()
            stop = time.time()
            planning_time = stop - start
            planning_Stackelberg = end_Stackelberg - start_Stackelberg
            planning_Stackelberg_times.append(planning_Stackelberg)
            reactive_Stackelberg_planning_times.append((-1,planning_time))
            return best_trajectory_ego, best_trajectory_follower
            # return self.game.res_dict['best_trajectory_ego'], self.game.res_dict['best_trajectory_follower']

    def nash_solve(self, ref_path, start_time: int, state_current_ego, verbose=False):
        # estimate obstacle's SVO online
        if (not self.ego_follower or len(self.ego_follower) == 0) and (
                not self.ego_leader or len(self.ego_leader) == 0
        ):
            best_trajectory_ego = self.single_vehicle_reactive_planner(
                ref_path, start_time, state_current_ego, verbose=verbose
            )
            return best_trajectory_ego, None

        self.update_players_svo()
        self.game.play_game(
            state_current_ego=state_current_ego,
            ref_path=ref_path,
            global_time_step=self.global_time_step,
        )

        best_trajectory_ego = self.game.res_dict.get("best_trajectory_ego")
        best_trajectories_others = self.game.res_dict.get("best_trajectories_others")
        if best_trajectory_ego is None or best_trajectories_others is None:
            print("<GameTheoreticalPlanner>: No feasible trajectory found.")
            return None, None
        return best_trajectory_ego, best_trajectories_others

    def run_closed_loop_receding_horizon(
            self,
            ref_path,
            state_current_ego,
            total_rounds=5,
            steps_per_round=10,
            stackelberg_mode=False,
            reactive_planner_mode=False,
    ):

        all_traj_ego = []
        all_traj_others = {}
        ego_speed_profiles = []
        ego_acc_profiles = []
        ego_pos_profiles = []

        round_times = []
        t_total_start = time.time()

        svo_follower_history = []

        for r in range(total_rounds):
            print()
            print(
                "*********************************************************************************"
            )
            print(f"[Round {r + 1}/{total_rounds}] Receding horizon planning ...")
            print(
                "*********************************************************************************"
            )
            print()

            # estimate obstacle's SVO online
            predicted_svo = self.update_players_svo()
            svo_follower_history.append(predicted_svo)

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
                self.game.ego_player.sample_update(sample_ego)
                # use reactive planner, not gt planner
                if reactive_planner_mode:
                    sample_ego.sort()
                    trajectory = sample_ego.traj_set[0]
                    cost_rp = trajectory.cost
                    self.game.cost_log_egoism.append(cost_rp)
                    self.ego_player.temp_act = convert_sample_to_state_list(
                        trajectory,
                        self.ego_player.wheelbase,
                        initial_timestep=self.ego_player.sample_start_time,
                        original_traj=[],
                    )
                    update_ego_vehicle(
                        self.world.road_network,
                        self.world.vehicle_by_id(200),
                        self.ego_player.temp_act,
                        0,
                        self.scenario.dt,
                    )
                    best_trajectory_ego = shift_orientation(
                        Trajectory(
                            self.ego_player.temp_act[0].time_step,
                            self.ego_player.temp_act,
                        )
                    )

                    init_folower_state = self.ego_follower[0].observations[
                        self.global_time_step
                    ]
                    self.ego_follower[0].temp_act = self.game.opt_prediction_follower(
                        init_folower_state
                    )
                    best_states_follower = self.ego_follower[0].temp_act
                    best_trajectory_follower = shift_orientation(
                        Trajectory(
                            best_states_follower[0].time_step, best_states_follower
                        )
                    )

                    best_trajectories_others = {}
                    best_trajectories_others[self.ego_follower[0].id] = (
                        best_trajectory_follower
                    )
                else:
                    self.game.play_game(self.global_time_step, state_current_ego)
                    best_trajectory_ego = self.game.res_dict.get("best_trajectory_ego")
                    best_trajectories_others = self.game.res_dict.get(
                        "best_trajectories_others"
                    )
            else:
                self.game.play_game(
                    state_current_ego=state_current_ego,
                    ref_path=ref_path,
                    global_time_step=self.global_time_step,
                )
                best_trajectory_ego = self.game.res_dict.get("best_trajectory_ego")
                best_trajectories_others = self.game.res_dict.get(
                    "best_trajectories_others", {}
                )

            if best_trajectory_ego is not None:
                for st in best_trajectory_ego.state_list:
                    st.time_step += self.global_time_step
            if best_trajectory_ego is None:
                print("No feasible ego solution in this round")
                break
            if best_trajectories_others is None:
                print("No feasible obs solution in this round")
                break
            # extract the partial trajectory of ego and splice it
            ego_states = best_trajectory_ego.state_list
            actual_steps_1 = min(steps_per_round, len(ego_states))
            part_traj_ego_state = ego_states[:actual_steps_1]
            all_traj_ego.append(part_traj_ego_state)
            self.ego_player.initial_traj = None
            obs_speed_profiles = defaultdict(list)
            obs_acc_profiles = defaultdict(list)
            obs_pos_profiles = defaultdict(list)
            for obs_id, traj_obs in best_trajectories_others.items():
                obs_states = traj_obs.state_list
                actual_steps_2 = min(steps_per_round, len(obs_states))
                part_traj_obs_state = obs_states[:actual_steps_2]

                if obs_id not in all_traj_others:
                    all_traj_others[obs_id] = []
                all_traj_others[obs_id].append(part_traj_obs_state)

                obs_speed_profiles[obs_id].append(
                    [s.velocity for s in part_traj_obs_state]
                )
                obs_acc_profiles[obs_id].append(
                    [s.acceleration for s in part_traj_obs_state]
                )
                obs_pos_profiles[obs_id].append(
                    [s.position for s in part_traj_obs_state]
                )

            # store trajectory, v, a
            all_traj_ego.append(part_traj_ego_state)
            ego_speed_profiles.append([state.velocity for state in part_traj_ego_state])
            ego_acc_profiles.append(
                [state.acceleration for state in part_traj_ego_state]
            )
            ego_pos_profiles.append([state.position for state in part_traj_ego_state])
            game = self.game
            if (
                    game.cost_log_egoism is not None
                    and len(game.cost_log_egoism) > 0
                    and game.cost_log_courtesy is not None
                    and len(game.cost_log_courtesy) > 0
                    and game.cost_log_total is not None
                    and len(game.cost_log_total) > 0
            ):
                cost_hist_ego.append(game.cost_log_egoism[-1])
                cost_hist_court.append(game.cost_log_courtesy[-1])
                cost_hist_total.append(game.cost_log_total[-1])
            else:
                cost_hist_ego.append(self.game.cost_log_egoism[-1])
                cost_hist_court.append(0)
                cost_hist_total.append(0)

            # update initial state
            self.ego_player.initial_state = part_traj_ego_state[-1]
            for obs_id, states_list in all_traj_others.items():
                if len(states_list) > 0:
                    found_player = self.find_player_by_id(obs_id)
                    if found_player is not None:
                        found_player.initial_state = part_traj_obs_state[-1]

            self.global_time_step += actual_steps_1

            t_end = time.time()
            round_time = t_end - t_start
            round_times.append(round_time)

            print(f"Round {r + 1} time: {round_time:.4f} sec")
            print(
                f"  => Round {r + 1}: executed {actual_steps_1} steps out of the horizon."
            )
            print(
                f"     new ego_state (id={self.ego_player.id}) = (pos={self.ego_player.initial_state.position}, v={self.ego_player.initial_state.velocity:.2f})"
            )
            for follower in self.ego_follower:
                print(
                    f"     new obs_state (id={follower.id}) = (pos={follower.initial_state.position}, v={follower.initial_state.velocity:.2f})"
                )
            for leader in self.ego_leader:
                print(
                    f"     new obs_state (id={leader.id}) = (pos={leader.initial_state.position}, v={leader.initial_state.velocity:.2f})"
                )
            print(
                "*********************************************************************************"
            )
            print()
        # For
        print("pos_profiles:", ego_pos_profiles)
        print("ego_speed_profiles:", ego_speed_profiles)
        print("ego_acc_profiles:", ego_acc_profiles)
        # plot cost

        print("cost_hist_ego:", cost_hist_ego)
        print("cost_hist_court:", cost_hist_court)
        print("cost_hist_total:", cost_hist_total)
        # plot_mpc_ibr_profiles(ego_speed_profiles, obs_speed_profiles, ego_acc_profiles, obs_acc_profiles, save_plot=True)
        # plot_MPC_IBR_computation_times(round_times, save_plot=False)
        # plot_cost_history(all_cost_history_ego, all_cost_history_obs, save_plot=True)
        # print("All Ego Cost History:", all_cost_history_ego)
        # print("All Obs Cost History:", all_cost_history_obs)
        # print("cost diff ego", cost_history_diff_per_iteration_ego)
        # print("cost diff obs", cost_history_diff_per_iteration_obs)
        # plot_cost_diff_per_iteration_ego(cost_history_diff_per_iteration_ego, save_plot = True)
        # plot_cost_diff_per_iteration_obs(cost_history_diff_per_iteration_obs, save_plot = True)
        # plot_svo_evolution(svo_follower_history, save_plot=False)
        t_total_end = time.time()
        total_time = t_total_end - t_total_start
        print("[run_closed_loop_receding_horizon] completed.")
        print(f"Total MPC-IBR time: {total_time:.4f} sec")

        # return all_traj_ego, all_traj_obs, round_times, ego_times, obs_times
        return all_traj_ego, all_traj_others

    def find_player_by_id(self, player_id):
        if self.ego_player.id == player_id:
            return self.ego_player
        if self.ego_leader:
            for l in self.ego_leader:
                if l.id == player_id:
                    return l
        if self.ego_follower:
            for f in self.ego_follower:
                if f.id == player_id:
                    return f
        return None

    def planner(self, ref_path, tc: int, state_current_ego):   #Run Options
        # replan the trajectory from TC
        time_step = tc
        if self.config.game.solve_type == 1:
            print("[GTPlanner] Solving using Optimal Stackelberg Game")
            traj_ego, traj_obs = self.stackelberg_solve(
                ref_path, time_step, state_current_ego
            )
            return time_step, traj_ego, traj_obs
        elif self.config.game.solve_type == 2 or self.config.game.solve_type == 3:
            print("[GTPlanner] Solving using open-loop Nash Game")
            traj_ego, traj_obs = self.nash_solve(ref_path, time_step, state_current_ego)
            return time_step, traj_ego, traj_obs
        elif self.config.game.solve_type == 4:
            print("[GTPlanner] Solving using closed-loop Nash Game")
            traj_ego_state_list, traj_obs_state_list = (
                self.run_closed_loop_receding_horizon(
                    ref_path=ref_path,
                    state_current_ego=state_current_ego,
                    total_rounds=5,
                    steps_per_round=10,
                )
            )
            return time_step, traj_ego_state_list, traj_obs_state_list
        elif self.config.game.solve_type == 5:
            print("[GTPlanner] Solving using closed-loop Stackelberg Game")
            traj_ego_state_list, traj_obs_state_list = (
                self.run_closed_loop_receding_horizon(
                    ref_path=ref_path,
                    state_current_ego=state_current_ego,
                    total_rounds=5,
                    steps_per_round=10,
                    stackelberg_mode=True,
                )
            )
            return time_step, traj_ego_state_list, traj_obs_state_list
        elif self.config.game.solve_type == 6:
            print("[GTPlanner] Solving using closed-loop Nash Game with qp planner")
            traj_ego_state_list, traj_obs_state_list = (
                self.run_closed_loop_receding_horizon(
                    ref_path=ref_path,
                    state_current_ego=state_current_ego,
                    total_rounds=5,
                    steps_per_round=10,
                )
            )
            return time_step, traj_ego_state_list, traj_obs_state_list

    def single_vehicle_reactive_planner(
            self, ref_path, start_time: int, state_current_ego, verbose=False,
    ):
        use_fail_safe = self.config.game.use_fail_safe
        print(
            "[GTPlanner] No follower found, fallback to single-vehicle reactive planner."
        )
        if use_fail_safe:
            try:
                sample_ego = self.generate_traj_bundle(
                    sample_level=self.ego_level, time_step=start_time, ref_path=ref_path
                )
                if verbose:
                    path = Path.cwd() / "output"/"figures"
                    visualize_sample_result(
                        self.scenario,
                        0,
                        self.config,
                        [sample_ego],
                        plot_limits=None,
                        fig_size=fig_size,
                        save_path=path,
                        method="Single_vehicle_reactive_planner",
                    )

                sample_ego.sort()
                best_trajectory_sample = sample_ego.traj_set[0]

                if self.config.game.with_sumo:
                    planning_result = convert_sample_to_trajectory_with_sumo(
                        trajectory=best_trajectory_sample,
                        config=self.config,
                        initial_time_step=state_current_ego.time_step,
                        x0_orientation=state_current_ego.orientation,
                        x0_yaw_rate=state_current_ego.yaw_rate,
                        dt=self.config.planning.dt,
                    )
                    best_trajectory_ego = planning_result
                else:
                    best_trajectory_ego = convert_sample_to_trajectory(
                        best_trajectory_sample,
                        self.ego_player.wheelbase,
                        initial_timestep=start_time,
                    )
            except Exception as e1:
                print(
                    "[GTPlanner] planner failed, fallback to fail-safe constant trajectory.",
                    e1,
                )
                try:
                    time_step, safe_traj, fail_safe_cost = fail_safe(
                        self.config,
                        current_state=self.ego_player.initial_state,
                        fail_safe_player=self.ego_player,
                        fail_mode="constant",
                    )
                except Exception as e2:
                    print(
                        "[GTPlanner] constant trajectory failed too, fallback to brake trajectory.",
                        e2,
                    )
                    time_step, safe_traj, fail_safe_cost = fail_safe(
                        self.config,
                        current_state=self.ego_player.initial_state,
                        fail_safe_player=self.ego_player,
                        fail_mode="brake",
                    )
                best_trajectory_ego = shift_orientation(
                    Trajectory(safe_traj[0].time_step, safe_traj)
                )
        else:
            start = time.time()
            sample_ego = self.generate_traj_bundle(
                sample_level=self.ego_level, time_step=start_time, ref_path=ref_path,
            )
            if verbose:
                path = Path.cwd() / "output" / "figures"
                used_path = Path.cwd() / "output" / "figures"/"Single_vehicle_reactive_planner_sample.pdf"
                if not used_path.exists():
                    visualize_sample_result(
                        self.scenario,
                        0,
                        self.config,
                        [sample_ego],
                        plot_limits=None,
                        fig_size=fig_size,
                        save_path=path,
                        method="Single_vehicle_reactive_planner",
                    )

            sample_ego.sort()
            best_trajectory_sample = sample_ego.traj_set[0]
            cost_ego = best_trajectory_sample.cost
            print("[SINGLE-VEHICLE] Cost of best trajectory:", cost_ego)
            self.cost_log_egoism.append(cost_ego)
            self.cost_log_courtesy.append(0)
            self.cost_log_total.append(0)
            self.solve_time.append(0)
            if self.config.game.with_sumo:
                planning_result = convert_sample_to_trajectory_with_sumo(
                    trajectory=best_trajectory_sample,
                    config=self.config,
                    initial_time_step=state_current_ego.time_step,
                    x0_orientation=state_current_ego.orientation,
                    x0_yaw_rate=state_current_ego.yaw_rate,
                    dt=self.config.planning.dt,
                )
                best_trajectory_ego = planning_result
            else:
                best_trajectory_ego = convert_sample_to_trajectory(
                    best_trajectory_sample,
                    self.ego_player.wheelbase,
                    initial_timestep=start_time,
                )
            stop = time.time()
            total_planning_time = stop - start
            reactive_Stackelberg_planning_times.append((total_planning_time,-1))
        if best_trajectory_ego.state_list:
            first_state = best_trajectory_ego.state_list[0]
            print(
                f"First: time_step={first_state.time_step}, position={first_state.position}"
            )
            last_state = best_trajectory_ego.state_list[-1]
            print(
                f"Last: time_step={last_state.time_step}, position={last_state.position}"
            )

        return best_trajectory_ego
