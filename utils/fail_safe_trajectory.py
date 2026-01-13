import copy
import math

import numpy as np

from driving_game.player import Player


def generate_brake_trajectory(current_state, horizon, dt=0.1, a=-2.0):

    print()
    print("*** Planner failed, generating fail-safe brake trajectory. ***")
    print()

    traj = []
    state = copy.deepcopy(current_state)
    for _ in range(horizon):
        next_state = copy.deepcopy(state)
        next_state.time_step = state.time_step + 1
        next_state.steering_angle = 0.0
        if next_state.velocity > 0:
            v = next_state.velocity
            x, y = next_state.position
            o = next_state.orientation
            next_state.position = np.array(
                [x + v * math.cos(o) * dt, y + v * math.sin(o) * dt]
            )
            next_state.velocity = max(v + a * dt, 0)
        traj.append(next_state)
        state = next_state
    return traj


def generate_constant_trajectory(current_state, horizon, dt=0.1, a=-2.0):
    print()
    print("*** Planner failed, generating fail-safe constant trajectory. ***")
    print()

    traj = []
    state = copy.deepcopy(current_state)
    for _ in range(horizon):
        next_state = copy.deepcopy(state)
        next_state.time_step = state.time_step + 1
        # next_state.steering_angle = 0.0
        if next_state.velocity > 0:
            v = next_state.velocity
            x, y = next_state.position
            o = next_state.orientation
            next_state.position = np.array(
                [x + v * math.cos(o) * dt, y + v * math.sin(o) * dt]
            )
            next_state.velocity = max(v + a * dt, 0)
        traj.append(next_state)
        state = next_state
    return traj


def fail_safe(config, current_state, fail_safe_player: Player, fail_mode=None):
    """
    create a fail-safe trajectory with brake
    """

    horizon = config.planning.time_steps_computation
    if fail_mode == "brake":
        fail_safe_traj = generate_brake_trajectory(current_state, horizon)
    else:
        fail_safe_traj = generate_constant_trajectory(current_state, horizon)

    cost_fail_safe = evaluate_trajectory_cost(fail_safe_traj, fail_safe_player)
    time_step = current_state.time_step
    return time_step, fail_safe_traj, cost_fail_safe


def evaluate_trajectory_cost(trajectory, player):
    player.temp_act = trajectory
    cost = player.cost_function.evaluate_egoismus_states(player)
    return cost
