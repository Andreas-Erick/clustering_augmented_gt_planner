import logging
from abc import ABC

import numpy as np

logger = logging.getLogger(__name__)


class CostFunction(ABC):
    """
    Abstract base class for new cost functions
    """

    def __init__(self):
        pass


class DefaultCostFunction(CostFunction):
    """
    Default cost function, considers comfort, efficiency, deviation
    """

    def __init__(self, ref_path, desired_speed=None):
        """
        :param ref_path: desired trajectory of a player. in cartesian coordinate
        :param desired_speed: desired velocity
        """
        super(DefaultCostFunction, self).__init__()
        self.desired_speed = desired_speed
        self.ref_path = ref_path
        self.w = [
            0.5,
            100,
            0.1,
            100,
            100,
        ]  # weighting factor for a, delta_d, theta, v, efficiency, in cost function

    def evaluate_egoismus_states(self, player, t=0):
        states = player.temp_act[t:-1]
        car_a = np.array([state.acceleration for state in states])
        car_v = np.array([state.velocity for state in states])
        try:
            curv_s = np.array(
                [
                    player.curv_sys.convert_to_curvilinear_coords(
                        state.position[0], state.position[1]
                    )[0]
                    for state in states
                ]
            )
            # compute orientation deviation
            ref_theta = np.array(
                [
                    np.interp(s, player.position_ref, player.orientation_ref)
                    for s in curv_s
                ]
            )
            cart_theta = np.array([state.orientation for state in states])
            curv_theta = cart_theta - ref_theta
            metric_theta = (
                np.sum((10 * np.abs(curv_theta)) ** 2)
                + (50 * (np.abs(curv_theta[-1]))) ** 2
            )
            metric_eff = -(curv_s[-1] - curv_s[0])
        except Exception:
            logger.debug(
                "player %s: curvilinear conversion failed, orientation and efficiency costs set to 0",
                player.id,
                exc_info=True,
            )
            metric_theta = 0
            metric_eff = 0
        # metric_1: comfort cost
        metric_a = np.sum((car_a) ** 2)
        # metric_2: efficiency

        # metric_3: desired velocity
        metric_v = np.sum(((car_v - self.desired_speed)) ** 2)
        # metric_4: deviation cost, distance
        metric_d = np.sum(self.distance_to_reference_line(states))
        # metric_5: deviation cost, orientation

        # [0.5, 1, 0.1, 100, 1] # weighting factor for a, delta_d, theta, v, efficiency, in cost function
        return (
            metric_a * self.w[0]
            + metric_d * self.w[1]
            + metric_theta * self.w[2]
            + metric_v * metric_theta * self.w[3]
            + metric_eff * self.w[4]
        )

    def distance_to_reference_line(self, state_list):
        x_ref = self.ref_path[:, 0]
        y_ref = self.ref_path[:, 1]
        min_distance = []
        for state in state_list:
            x = state.position[0]
            y = state.position[1]
            distances = np.sqrt((x_ref - x) ** 2 + (y_ref - y) ** 2)
            min_distance.append(np.min(distances))
        return np.array(min_distance)
