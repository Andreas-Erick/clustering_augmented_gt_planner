import copy
import functools
import math
import os
import sys
import time
import traceback
from math import cos, sin

import numpy as np

# CommonRoad
from commonroad.planning.planning_problem import PlanningProblem, PlanningProblemSet
from commonroad.scenario.scenario import Scenario
from commonroad.scenario.state import CustomState, InitialState

from configurations.configuration import SolveMode, build_configuration
from driving_environment.helper import load_yaml
from driving_environment.pp_to_dynamic_obstacle import pp_to_dynamic_obstacle

# Game Theory planner
from utils.find_players import FindPlayers
from utils.game_theoretical_planner import GameTheoreticalPlanner
from utils.route_assign_for_ego import assign_route_to_ego_vehicle
from utils.utilities import update_prediction

# just for debugging: let planner exceptions propagate instead of falling back to the crawl step
RAISE_PLANNER_EXCEPTIONS = False

# Per-run state of a SUMO simulation, read by sumocr_test/simulation/simulations.py
GOAL_REACHED_EGO_IDS = set()
CRAWL_ACTIVE = {}
CRAWL_COUNT = {}
CRAWL_STEPS = 10
cost_hist_ego, cost_hist_court, cost_hist_total = [], [], []
solve_time = []
planner_times = []
times_planner = []
# (reactive planner time, Stackelberg planner time) per step, -1 = not used
reactive_Stackelberg_planning_times = []
planning_Stackelberg_times = []

CONFIG_NAME = "config_gt_planner"
QP_PLANNER_CONFIG_NAME = "config_qp_planner"
DIR_CONFIG = os.path.join(
    os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")),
    "configurations",
)


@functools.lru_cache(maxsize=1)
def _load_settings():
    """(planner config, road network config, qp planner settings), read once per process"""
    config = build_configuration(CONFIG_NAME, dir_config=DIR_CONFIG)
    road_network_config = load_yaml(os.path.join(DIR_CONFIG, CONFIG_NAME + ".yaml"))
    qp_planner_settings = load_yaml(
        os.path.join(DIR_CONFIG, QP_PLANNER_CONFIG_NAME + ".yaml")
    )
    return config, road_network_config, qp_planner_settings


def simulate_with_gt_planner(
    current_scenario: Scenario,
    state_current_ego: [InitialState, CustomState],
    planning_problem: PlanningProblem,
    reference_path,
    route,
):
    start = time.time()
    ego_id = planning_problem.planning_problem_id

    if ego_id in GOAL_REACHED_EGO_IDS:
        print(f"[SUMO] Ego {ego_id} already reached goal region, skip GT Planner.")
        next_state = crawl_step(state_current_ego)
        print(
            f"[SUMO] Ego {ego_id} is in goal phase => next_state: pos={next_state.position}, v={next_state.velocity}"
        )
        return next_state

    # configuration (fresh copies: the planner mutates them)
    config, road_network_config, qp_planner_settings = copy.deepcopy(_load_settings())
    svo_follower = None
    svo_ego = math.pi / 4

    planning_problem_set = PlanningProblemSet([planning_problem])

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
    config.plotting.scenario_name = current_scenario.scenario_id

    print("[SUMO] GT planner running ...")
    print(f"[SUMO] {SolveMode(config.game.solve_type).name} running ...")
    planner_x_0 = state_current_ego
    if not hasattr(planner_x_0, "steering_angle"):
        planner_x_0.steering_angle = 0
    if not hasattr(planner_x_0, "yaw_rate"):
        planner_x_0.yaw_rate = 0

    try:
        next_state = _plan_step(
            current_scenario,
            state_current_ego,
            planning_problem,
            planning_problem_set,
            reference_path,
            route,
            config,
            road_network_config,
            qp_planner_settings,
            svo_ego,
            svo_follower,
            planner_x_0,
        )
    except Exception as e:
        if RAISE_PLANNER_EXCEPTIONS:
            raise
        print(f"Exception: {e}")
        traceback.print_exc()
        # decelerate to full stop if the planner failed
        print("[SUMO] GT planner failed, generating fail-safe trajectory.")
        next_state = crawl_step(state_current_ego)
        if not hasattr(next_state, "steering_angle"):
            next_state.steering_angle = 0
        if not hasattr(next_state, "yaw_rate"):
            next_state.yaw_rate = 0
        print("[SUMO] GT planner failed ...")
        if planning_problem.goal.is_reached(next_state):
            print("[SUMO] GT planner reached goal.")
            GOAL_REACHED_EGO_IDS.add(ego_id)
        for attr in next_state.attributes:
            print(f"{attr}: {getattr(next_state, attr)}")
        cost_hist_ego.append(0)
        cost_hist_court.append(0)
        cost_hist_total.append(0)
        solve_time.append([0])

    sys.stderr = sys.__stderr__
    planner_time = time.time() - start
    print("[SUMO] GT planner time: ", planner_time)
    planner_times.append(planner_time)
    return next_state


def _plan_step(
    current_scenario,
    state_current_ego,
    planning_problem,
    planning_problem_set,
    reference_path,
    route,
    config,
    road_network_config,
    qp_planner_settings,
    svo_ego,
    svo_follower,
    planner_x_0,
):
    """one planning step with the game-theoretic planner; returns the next ego state"""
    ego_id = planning_problem.planning_problem_id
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
        crawl_state = _crawl_mode_step(
            findplayers, ego_id, state_current_ego, planning_problem
        )
        if crawl_state is not None:
            return crawl_state

    gt_planner = GameTheoreticalPlanner(
        svo_ego,
        svo_follower,
        findplayers.ranked_players,
        findplayers.world,
        config,
        planning_problem_set,
        qp_planner_settings,
        global_time_step=0,
    )
    # assign route to ego vehicle
    assign_route_to_ego_vehicle(
        findplayers=findplayers, scenario=current_scenario, route=route, ego_id=ego_id
    )

    start = time.time()
    result_ego, result_obs = gt_planner.plan(reference_path, planner_x_0)
    reactive_Stackelberg_planning_times.extend(gt_planner.reactive_stackelberg_times)
    planning_Stackelberg_times.extend(gt_planner.stackelberg_game_times)
    next_state = result_ego.state_list[1]
    times_planner.append(time.time() - start)
    print("[SUMO] GT planner finished ...")

    if planning_problem.goal.is_reached(next_state):
        print("[SUMO] GT planner reached goal.")
        GOAL_REACHED_EGO_IDS.add(ego_id)

    for attr in next_state.attributes:
        try:
            print(f"{attr}: {getattr(next_state, attr)}")
        except Exception as exception:
            print(f"ATTRIBUTE EXCEPTION........................: {attr}: {exception}")

    # update the planned trajectory of ego
    update_prediction(ego_id, current_scenario, result_ego.state_list)

    game = gt_planner.game
    if game.cost_log_egoism and game.cost_log_courtesy and game.cost_log_total:
        cost_hist_ego.append(game.cost_log_egoism[-1])
        cost_hist_court.append(game.cost_log_courtesy[-1])
        cost_hist_total.append(game.cost_log_total[-1])
    else:
        # the fail-safe fallback logs no cost
        cost_hist_ego.append(
            gt_planner.cost_log_egoism[-1] if gt_planner.cost_log_egoism else 0
        )
        cost_hist_court.append(0)
        cost_hist_total.append(0)
    solve_time.append(game.solve_time if game.solve_time else gt_planner.solve_time)
    return next_state


def _crawl_mode_step(findplayers, ego_id, state_current_ego, planning_problem):
    """when the leader slows down, crawl for CRAWL_STEPS steps; returns the crawl state or None"""
    crawl_needed = findplayers.crawl_needed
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
        CRAWL_ACTIVE[ego_id] = False
        CRAWL_COUNT[ego_id] = 0
        if state_current_ego.velocity < 1.0:
            state_current_ego.velocity = 3.0
            state_current_ego.acceleration = 0.0
            planning_problem.initial_state.velocity = 3.0
        print(f"[SUMO] Ego {ego_id} exit crawl, v={state_current_ego.velocity:.2f}")

    if (not ego_crawl_prev) and crawl_needed:
        CRAWL_ACTIVE[ego_id] = True
        CRAWL_COUNT[ego_id] = CRAWL_STEPS - 1
        next_state = crawl_step(state_current_ego)
        print(
            f"[SUMO] Ego {ego_id} enter crawl (still {CRAWL_STEPS - 1}) v={next_state.velocity:.2f}"
        )
        return next_state
    return None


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
