from dataclasses import dataclass

from commonroad.scenario.state import FloatExactOrInterval, KSState, State


class IDMState:
    """
    class contain IDM parameters.
    """

    def __init__(
        self, v=None, a=None, T=None, delta=None, lbd=None, v_0=None, s_0=2, b=1.5
    ):
        self.v = v
        self.a = a
        self.T = T
        self.delta = delta
        self.lbd = lbd
        self.s_0 = s_0
        self.b = b
        self.v_0 = v_0


@dataclass(eq=False)
class CartesianState(KSState):
    """
    State class used for output trajectory of reactive-planner: Extends KS State attributes by acceleration and
    yaw rate
    """

    acceleration: FloatExactOrInterval = None
    yaw_rate: FloatExactOrInterval = None
    # indicator_left: bool = False
    # indicator_right: bool = False


class CurvState(State):
    """
    This is a class representing a state in curvilinear coordinate
    """

    s = None
    d = None
    s_dot = None
    s_dot_dot = None
    d_dot = None
    d_dot_dot = None
    o_ref = None  # angle of the reference path


class Observation:
    """
    class to contain the observation of other vehicles, [s, v, s_A, v_A, s_B, v_B, d, d_B]
    """

    def __init__(self, s, v, s_A, v_A, s_B, v_B, d=None, d_B=None):
        self.s = s
        self.v = v
        self.s_A = s_A
        self.v_A = v_A
        self.s_B = s_B
        self.v_B = v_B
        # self.d = d
        # self.d_B = d_B
