import copy
import math
import os
import sys
import time
from math import cos, sin
import traceback
import numpy as np

# CommonRoad
from commonroad.planning.planning_problem import PlanningProblem, PlanningProblemSet
from commonroad.scenario.scenario import Scenario
from commonroad.scenario.state import CustomState, InitialState

from configurations.configuration import build_configuration
from driving_environment.helper import load_yaml
from driving_environment.pp_to_dynamic_obstacle import pp_to_dynamic_obstacle

# Game Theory planner
from utils.find_players import FindPlayers
from utils.gt_planner import GTPlanner
from utils.route_assign_for_ego import assign_route_to_ego_vehicle
from utils.utilities import update_prediction
from utils.visualization import plot_reference_path

GOAL_REACHED_EGO_IDS = set()
CRAWL_ACTIVE = {}
CRAWL_COUNT = {}
CRAWL_STEPS = 10
cost_hist_ego, cost_hist_court, cost_hist_total = [], [], []
solve_time = []
planner_times = []
times_planner = []

def simulate_with_gt_planner(
        current_scenario: Scenario,
        state_current_ego: [InitialState, CustomState],
        planning_problem: PlanningProblem,
        reference_path,
        route,
):
    start = time.time()

    global GOAL_REACHED_EGO_IDS
    ego_id = planning_problem.planning_problem_id

    if ego_id in GOAL_REACHED_EGO_IDS:
        print(f"[SUMO] Ego {ego_id} already reached goal region, skip GT Planner.")
        # standstill_trajectory = compute_full_stop_trajectory(state_current_ego, dt=0.1, horizon=1.5)
        # next_state = standstill_trajectory[1]
        next_state = crawl_step(state_current_ego)
        print(
            f"[SUMO] Ego {ego_id} is in goal phase => next_state: pos={next_state.position}, v={next_state.velocity}"
        )
        return next_state

    # configuration
    config_name = "config_gt_planner"
    qp_planner_config_name = "config_qp_planner"
    base_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(base_dir, ".."))
    dir_config = os.path.join(project_root, "configurations")
    config = build_configuration(config_name, dir_config=dir_config)
    svo_follower = None
    svo_ego = math.pi / 4

    # initialize road network
    road_network_config = load_yaml(os.path.join(dir_config, config_name + ".yaml"))

    # load qp_planner config
    qp_planner_config_path = os.path.join(dir_config, qp_planner_config_name + ".yaml")
    qp_planner_settings = load_yaml(qp_planner_config_path)

    problem_id = planning_problem.planning_problem_id
    planning_problem_dict = {problem_id: planning_problem}
    planning_problem_set = PlanningProblemSet(list(planning_problem_dict.values()))

    planning_problem.initial_state.position = state_current_ego.position
    planning_problem.initial_state.orientation = state_current_ego.orientation
    planning_problem.initial_state.velocity = state_current_ego.velocity
    planning_problem.initial_state.acceleration = state_current_ego.acceleration

    if hasattr(state_current_ego, "steering_angle"):
        planning_problem.initial_state.steering_angle = state_current_ego.steering_angle
    if hasattr(state_current_ego, "yaw_rate"):
        planning_problem.initial_state.yaw_rate = state_current_ego.yaw_rate

    if not any(
            dy_obs.obstacle_id == ego_id for dy_obs in current_scenario.dynamic_obstacles
    ):
        # turn ego vehicle into dynamic obstacle
        pp_to_dynamic_obstacle(current_scenario, planning_problem, ego_id, config)

    qp_planner_settings["scenario_settings"][
        "scenario_name"
    ] = current_scenario.scenario_id

    # TODO Place for adding the name to the config to use later in clustering
    config.plotting.scenario_name = current_scenario.scenario_id

    print("[SUMO] GT planner running ...")
    # choose Stackelberg or nash, 1 for Stackelberg, 2 for offline IBR Nash with qp planner, 3 for offline IBR Nash with reactive planner

    solve_type = config.game.solve_type
    (
        print("[SUMO] Stackelberg game running ...")
        if config.game.solve_type == 1
        else print("[SUMO] Nash game running ...")
    )
    planner_x_0 = state_current_ego
    if not hasattr(planner_x_0, "steering_angle"):
        planner_x_0.steering_angle = 0
    if not hasattr(planner_x_0, "yaw_rate"):
        planner_x_0.yaw_rate = 0


    # just for debugging
    no_except = False
    if no_except:
        # construct driving_game, find interaction players
        findplayers = FindPlayers(
            current_scenario,
            ego_id,
            config=road_network_config,
            config_idm=config,
            planning_problem_dict=planning_problem_set.planning_problem_dict,
            rs_evaluator=None,
        )

        ia_scenario = copy.deepcopy(current_scenario)
        # build game theory planner
        gt_planner = GTPlanner(
            findplayers.world,
            ego_id,
            svo_ego,
            svo_follower,
            current_scenario,
            ia_scenario.obstacle_by_id(ego_id),
            config,
            findplayers.ranked_players,
            planning_problem_set,
            qp_planner_settings,
            global_time_step=0,
        )
        # assign route to ego vehicle
        assign_route_to_ego_vehicle(
            findplayers=findplayers,
            scenario=current_scenario,
            route=route,
            ego_id=ego_id,
        )



        result_ego, result_obs = gt_planner.planner(reference_path, planner_x_0)
        next_state = result_ego.state_list[1]


        print(
            f"[SUMO] GT planner finished ..., time={next_state.time_step}, pos={next_state.position}, v={next_state.velocity:.2f}, a={next_state.acceleration:.2f}, ori={next_state.orientation:.2f}, steering_angle={next_state.steering_angle:.2f}, yaw_rate={next_state.yaw_rate:.2f}"
        )

        if planning_problem.goal.is_reached(next_state):
            print("[SUMO] GT planner reached goal.")
            GOAL_REACHED_EGO_IDS.add(ego_id)

        for attr in next_state.attributes:
            value = getattr(next_state, attr)
            print(f"{attr}: {value}")
        # update the planned trajectory of ego
        update_prediction(ego_id, current_scenario, result_ego.state_list)

        # plot cost
        game = gt_planner.game_planner.game
        # svo_history = game.svo_history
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
            cost_hist_ego.append(gt_planner.game_planner.cost_log_egoism[-1])
            cost_hist_court.append(0)
            cost_hist_total.append(0)
    else:
        try:  # TODO this try block throws and exception
            # construct driving_game, find interaction players
            findplayers = FindPlayers(
                current_scenario,
                ego_id,
                config=road_network_config,
                config_idm=config,
                planning_problem_dict=planning_problem_set.planning_problem_dict,
                rs_evaluator=None,
            )
            # avoid crash and boxing scenarios when leader is too slow
            if config.game.use_crawl_mode:
                # when leader so slow down, use crawl strategy
                crawl_needed = findplayers.crawl_needed
                ego_crawl_now = crawl_needed
                ego_crawl_prev = CRAWL_ACTIVE.get(ego_id, False)
                left_steps = CRAWL_COUNT.get(ego_id, 0)

                if ego_crawl_prev:
                    if left_steps > 0:
                        next_state = crawl_step(state_current_ego)
                        CRAWL_COUNT[ego_id] = left_steps - 1
                        print(
                            f"[SUMO] Ego {ego_id} crawl ({left_steps})  v={next_state.velocity:.2f}"
                        )
                        return next_state
                    else:
                        CRAWL_ACTIVE[ego_id] = False
                        CRAWL_COUNT[ego_id] = 0
                        if state_current_ego.velocity < 1.0:
                            state_current_ego.velocity = 3.0
                            state_current_ego.acceleration = 0.0
                            planning_problem.initial_state.velocity = 3.0
                        print(
                            f"[SUMO] Ego {ego_id} exit crawl, v={state_current_ego.velocity:.2f}"
                        )

                if (not ego_crawl_prev) and ego_crawl_now:
                    CRAWL_ACTIVE[ego_id] = True
                    CRAWL_COUNT[ego_id] = CRAWL_STEPS - 1
                    next_state = crawl_step(state_current_ego)
                    print(
                        f"[SUMO] Ego {ego_id} enter crawl (still {CRAWL_STEPS - 1}) v={next_state.velocity:.2f}"
                    )
                    return next_state

            ia_scenario = copy.deepcopy(current_scenario)
            # build game theory planner
            gt_planner = GTPlanner(
                findplayers.world,
                ego_id,
                svo_ego,
                svo_follower,
                current_scenario,
                ia_scenario.obstacle_by_id(ego_id),
                config,
                findplayers.ranked_players,
                planning_problem_set,
                qp_planner_settings,
                global_time_step=0,
            )
            # assign route to ego vehicle
            assign_route_to_ego_vehicle(
                findplayers=findplayers,
                scenario=current_scenario,
                route=route,
                ego_id=ego_id,
            )

            # trajectory  TODO Interesting times_planner
            start = time.time()
            result_ego, result_obs = gt_planner.planner(reference_path, planner_x_0)
            next_state = result_ego.state_list[1]
            end = time.time()
            total_time = end - start
            times_planner.append(total_time)
            print(f"[SUMO] GT planner finished ...")

            if planning_problem.goal.is_reached(next_state):
                print("[SUMO] GT planner reached goal.")
                GOAL_REACHED_EGO_IDS.add(ego_id)

            for attr in next_state.attributes:
                try:
                    value = getattr(next_state, attr)
                    print(f"{attr}: {value}")
                except Exception as exception:
                    print(f"ATTRIBUTE EXCEPTION........................: {attr}: {exception}")

            # update the planned trajectory of ego
            update_prediction(ego_id, current_scenario, result_ego.state_list)

            # plot cost
            game = gt_planner.game_planner.game
            # svo_history = game.svo_history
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
                cost_hist_ego.append(gt_planner.game_planner.cost_log_egoism[-1])
                cost_hist_court.append(0)
                cost_hist_total.append(0)
            if game.solve_time is not None and len(game.solve_time) > 0:
                solve_time.append(game.solve_time)
            else:
                solve_time.append(gt_planner.game_planner.solve_time)
        except Exception as e:
            print(f"Exception: {e}")
            traceback.print_exc()
            # decelerate to full stop if the reactive planner failed
            print("[SUMO] GT planner failed, generating fail-safe trajectory.")
            next_state = copy.deepcopy(state_current_ego)
            if not hasattr(next_state, "steering_angle"):
                next_state.steering_angle = 0
            if not hasattr(next_state, "yaw_rate"):
                next_state.yaw_rate = 0

            next_state = crawl_step(state_current_ego)
            print(f"[SUMO] GT planner failed ...")
            if planning_problem.goal.is_reached(next_state):
                print("[SUMO] GT planner reached goal.")
                GOAL_REACHED_EGO_IDS.add(ego_id)

            for attr in next_state.attributes:
                value = getattr(next_state, attr)
                print(f"{attr}: {value}")

            cost_hist_ego.append(0)
            cost_hist_court.append(0)
            cost_hist_total.append(0)
            solve_time.append([0])

        sys.stderr = sys.__stderr__
        end = time.time()
        planner_time = end - start
        print("[SUMO] GT planner time: ", planner_time)
        planner_times.append(planner_time)
    return next_state


def crawl_step(state):
    next_state = copy.deepcopy(state)
    a = -9.81
    dt = 0.1
    if next_state.velocity > 0:
        v_prev = next_state.velocity
        v_new = max(0.0, v_prev + a * dt)
        v_avg = (v_prev + v_new) / 2

        x, y = next_state.position
        o = next_state.orientation
        next_state.position = np.array(
            [x + v_avg * cos(o) * dt, y + v_avg * sin(o) * dt]
        )
        next_state.velocity = v_new
    if next_state.velocity < 0:
        next_state.velocity = 0.0
    return next_state
