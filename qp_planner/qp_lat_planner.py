import logging
from typing import List, Tuple, Union

import commonroad.common.validity as val
import cvxpy
import numpy as np
from commonroad_dc.geometry.geometry import CurvilinearCoordinateSystem
from cvxpy import (
    MOSEK,
    Minimize,
    Parameter,
    Problem,
    Variable,
    norm,
    quad_form,
    square,
)
from matplotlib import pyplot as plt

from qp_planner.abstract import TrajectoryPlanner
from qp_planner.configuration import LinearVehicleModel
from qp_planner.constraints import LatConstraints, TIConstraints
from qp_planner.trajectory import Trajectory, TrajectoryType, TrajPoint

LOGGER = logging.getLogger(__name__)


# TODO: seems to be unused, using commonroad_qp_planner/configuration.py/PlanningConfigurationVehicle instead
# QPLatPlanner Weights
class QPLatPARAMS:
    W_D = 1.0  # weight for d deviation
    W_THETA = 20.0  # weight for theta deviation
    W_KAPPA = 40.0  # weight for kappa deviation

    W_D_N = 2.15  # weight for d deviation at end state
    W_THETA_N = 20.0  # weight for theta deviation at end state
    W_KAPPA_N = 40.0  # weight for kappa deviation at end state

    W_KAPPA_DOT = 0.1  # weight for kappa dot deviation
    # W_U = 1  # weight for input deviation
    W_U = 100  # weight for input deviation

    W_SLACK_L = 5.0  # linear weight for slack variables
    W_SLACK_Q = 2.0  # quadratic weight for slack variables
    KAPPA_DOT_MIN = -0.4  # -0.2  # minimum steering rate
    KAPPA_DOT_MAX = 0.4  # 0.2  # maximum steering rate
    KAPPA_DOT_DOT_MIN = -100  # minimum steering rate rate
    KAPPA_DOT_DOT_MAX = 100  # maximum steering rate rate
    KAPPA_MAX = 0.2  # maximum curvature


class QPLatState(object):
    """
    Class representing a state <d,theta,kappa,kappa_dot> within the QPLatPlanner
    """

    def __init__(
        self,
        d: float,
        theta: float,
        kappa: float,
        kappa_dot: float,
        t=0.0,
        s=None,
        v=None,
        a=None,
        j=None,
        u_lon=None,
        u_lat=None,
    ):
        self.d = d
        self.theta = theta
        self.kappa = kappa
        self.kappa_dot = kappa_dot
        self.t = t

        self.s = s
        self.v = v
        self.a = a
        self.j = j
        self.u_lon = u_lon
        self.u_lat = u_lat

    @property
    def u_lon(self) -> list:
        return self._u_lon

    @u_lon.setter
    def u_lon(self, u_lon: list):
        self._u_lon = u_lon

    @property
    def s(self) -> float:
        return self._s

    @s.setter
    def s(self, s: float):
        self._s = s

    @property
    def v(self) -> float:
        return self._v

    @v.setter
    def v(self, v: float):
        self._v = v

    @property
    def a(self) -> float:
        return self._a

    @a.setter
    def a(self, a: float):
        self._a = a

    @property
    def j(self) -> float:
        return self._j

    @j.setter
    def j(self, j: float):
        self._j = j

    @property
    def d(self) -> float:
        return self._d

    @d.setter
    def d(self, d: float):
        assert d is not None, "<QPLatState> d is not valid! d = {}".format(d)
        self._d = d

    @property
    def theta(self) -> float:
        return self._theta

    @theta.setter
    def theta(self, theta: float):
        assert val.is_valid_orientation(
            theta
        ), "<QPLatState> theta is not valid! theta = {}".format(theta)
        self._theta = theta

    @property
    def kappa(self) -> float:
        return self._kappa

    @kappa.setter
    def kappa(self, kappa: float):
        assert kappa is not None, "<QPLatState> kappa is not valid! kappa = {}".format(
            kappa
        )
        self._kappa = kappa

    @property
    def kappa_dot(self) -> float:
        return self._kappa_dot

    @kappa_dot.setter
    def kappa_dot(self, kappa_dot):
        assert val.is_valid_orientation(
            kappa_dot
        ), "<QPLatState> kappa_dot is not valid! " "kappa_dot = {}".format(kappa_dot)
        self._kappa_dot = kappa_dot

    @property
    def t(self):
        return self._t

    @t.setter
    def t(self, t: float):
        assert (
            isinstance(t, val.ValidTypes.NUMBERS) and t >= 0.0
        ), "<QPLatState> provided t is " "not valid. t = {}".format(t)
        self._t = t

    def to_array(self) -> list:
        return np.array([self.d, self.theta, self.kappa, self.kappa_dot])

    def __str__(self):
        return "<QPLatState> (d= {}, theta= {}, kappa= {}, kappa_dot= {}, t={})".format(
            self.d, self.theta, self.kappa, self.kappa_dot, self.t
        )


class QPLatRefState(object):
    """
    Class representing a state <s,v,theta,kappa> of QPLatPlanner reference (longitudinal profile and
    curvature/orientation of reference)
    """

    def __init__(
        self, s: float, v: float, a: float, j: float, theta: float, kappa: float
    ):
        self.s = s
        self.v = v
        self.a = a
        self.j = j
        self.theta = theta
        self.kappa = kappa

    @property
    def s(self) -> float:
        return self._s

    @s.setter
    def s(self, s: float):
        assert s is not None, "<QPLatRefState> s is not valid! s = {}".format(s)
        self._s = s

    @property
    def v(self) -> float:
        return self._v

    @v.setter
    def v(self, v: float):
        assert val.is_valid_velocity(
            v
        ), "<QPLatRefState> v is not valid! v = {}".format(v)
        self._v = v

    @property
    def a(self) -> float:
        return self._a

    @a.setter
    def a(self, a: float):
        assert isinstance(
            a, val.ValidTypes.NUMBERS
        ), "<QPLatRefState> a is not valid! a = {}".format(a)
        self._a = a

    @property
    def j(self) -> float:
        return self._j

    @j.setter
    def j(self, j: float):
        assert val.is_real_number(j), "<QPLatRefState>: j is not valid! j = {}".format(
            j
        )
        self._j = j

    @property
    def theta(self) -> float:
        return self._theta

    @theta.setter
    def theta(self, theta: float):
        assert val.is_valid_orientation(
            theta
        ), "<QPLatRefState> theta is not valid! theta = {}".format(theta)
        self._theta = theta

    @property
    def kappa(self) -> float:
        return self._kappa

    @kappa.setter
    def kappa(self, kappa):
        assert kappa is not None and isinstance(
            kappa, val.ValidTypes.NUMBERS
        ), "<QPLatRefState> kappa is not valid! kappa = {}".format(kappa)
        self._kappa = kappa

    def to_array(self) -> list:
        return np.array([self.s, self.v, self.a, self.j, self.theta, self.kappa])

    def __str__(self):
        return "<QPLatRefState> (s={}, v={}, a={}, theta={}, kappa={})".format(
            self.s, self.v, self.a, self.theta, self.kappa
        )


class QPLatReference(object):
    """
    Class representing a QPLatReference made up of a list of QPLatRefStates.
    The reference represents the longitudinal states interpolated on the polyline of the curvilinear system.
    """

    def __init__(self, reference: list()):
        self.reference = reference

    @property
    def reference(self):
        return self._reference

    @reference.setter
    def reference(self, reference: list()):
        # check if reference is list of reference states
        assert isinstance(reference, list) and (
            isinstance(s, QPLatRefState) for s in reference
        )
        self._reference = reference

    def length(self) -> int:
        if isinstance(self.reference, list):
            return len(self.reference)
        else:
            return 1

    @classmethod
    def construct_from_lon_traj_and_reference(
        cls, lon_traj: Trajectory, CLCS: CurvilinearCoordinateSystem, ti=None
    ) -> "QPLatReference":
        assert (
            isinstance(lon_traj, Trajectory)
            and lon_traj.coord_type is TrajectoryType.CARTESIAN
        ), "<QPLatReference>: Provided longitudinal trajectory is invalid or not in Frenet. traj = {}".format(
            lon_traj
        )
        assert np.isclose(
            np.sum(lon_traj.get_positions()[:, 1]), 0.0
        ), "<QPLatReference>: Provided longitudinal trajectory containts lateral information != 0. d = {}".format(
            lon_traj.get_positions()[:, 1]
        )

        if ti is not None:
            assert isinstance(
                ti, TIConstraints
            ), "<QPLatReference>: provided ti constraints are not valid!"

        # get s coordinates of longitudinal motion for interpolation of theta and kappa of reference
        s = lon_traj.get_positions()[:, 0]
        v = lon_traj.get_velocities()
        a = lon_traj.get_accelerations()
        j = lon_traj.get_jerk()

        assert np.all(a <= 11.5) and np.all(a >= -11.5), f"a={np.min(a), np.max(a)}"

        # interpolate curvature at s positions of trajectory
        curvature_interpolated = np.interp(s, CLCS.ref_pos, CLCS.ref_curv)

        # interpolate orientation at s positions of trajectory
        orientation_interpolated = np.interp(s, CLCS.ref_pos, CLCS.ref_theta)

        assert (
            len(curvature_interpolated) == len(orientation_interpolated) == len(s)
        ), "<QPLatReference>: interpolation failed!"

        # create QPLat reference
        states = list()
        for i in range(1, len(s)):
            states.append(
                QPLatRefState(
                    s[i],
                    v[i],
                    a[i],
                    j[i],
                    orientation_interpolated[i],
                    curvature_interpolated[i],
                )
            )

        return QPLatReference(states)


class QPLatDesired(object):
    """
    Class representing a QPLatDesired made up of a list of QPLatDesiredStates.
    It represents a desired list of states the optimizer should reach.
    """

    def __init__(self, states: list()):
        self.states = states

    @property
    def states(self):
        return self._des_states

    @states.setter
    def states(self, desired_states: list()):
        # check if reference is list of reference states
        assert isinstance(desired_states, list) and (
            isinstance(s, QPLatState) for s in desired_states
        )
        self._des_states = desired_states

    def length(self) -> int:
        if isinstance(self.states, list):
            return len(self.states)
        else:
            return 1


class QPLatPlanner(TrajectoryPlanner):
    def __init__(
        self,
        svo,
        N: int,
        wheelbase: float,
        c_ti: TIConstraints,
        num_des: Union[int, None] = None,
        slack: bool = False,
        vehicle_model: LinearVehicleModel = LinearVehicleModel.QP_VEHICLE_MODEL,
        verbose: bool = False,
        qp_lat_params: QPLatPARAMS = QPLatPARAMS(),
        logger_level=logging.DEBUG,
        failsafe=False,
        parameterization=False,
        num_threads: int = 1,
        solvers: List[str] = None,
    ):
        """
        Constructor of a QPLatPlanner

        # :param horizon: The planning horizon in s
        :param N: The number of time steps of the horizon
        # :param dT: The time_step of the planner
        :param wheelbase: The distance between rear and front circle of vehicle shape
        :param slack: If slack variable approach should be used
        :param vehicle_model: the linear vehicle model
        :param verbose: If the planner should output verbose data and plots
        :param qp_lat_params: lateral parameters and optimization variable weights
        """
        # # set super class variables
        # super().__init__(horizon, N, dT)
        self.other_vehicle_state_list = None
        self.gap_act = None
        self.distance_constraints = []
        self.svo = svo

        LOGGER.setLevel(logger_level)

        self._vehicle_model = vehicle_model
        # turn off verbose mode as default
        self.verbose = verbose
        self.num_threads = num_threads

        if self.verbose:
            self.fig = plt.figure(figsize=(10, 15))
            self.ax1 = self.fig.add_subplot(3, 1, 1)
            self.ax1.set_aspect("equal")

        # set parameters
        self._n = 4  # state vector length <d, theta, kappa, kappa_dot>
        self._m = 1  # input vector length <kappa_dot_dot>
        # ---------------------------------------- slack variable ------------------------------------------ #
        self._n_s = 4  # number of slack variables if slack has been set to True <d_l, d_u, kappa_l, kappa_u>
        # -------------------------------------------------------------------------------------------------- #

        assert val.is_positive(wheelbase), (
            "<QPLatPlanner>: provided wheelbase length "
            "is not valid! wheelbase={}".format(wheelbase)
        )
        self._wheelbase = wheelbase

        self._slack = slack

        # -------------------------------------------------------------------------------------------------- #

        # store parameters
        self._qp_lat_params = qp_lat_params

        # store solvers to use
        self._solvers = solvers

        # cost function matrices for state and input
        self._Q = np.array(
            [
                [self._qp_lat_params.W_D, 0, 0, 0],
                [0, self._qp_lat_params.W_THETA, 0, 0],
                [0, 0, self._qp_lat_params.W_KAPPA, 0],
                [0, 0, 0, self._qp_lat_params.W_KAPPA_DOT],
            ]
        )  # for deviation
        self._P = np.array(
            [
                [self._qp_lat_params.W_D_N, 0, 0, 0],
                [0, self._qp_lat_params.W_THETA_N, 0, 0],
                [0, 0, self._qp_lat_params.W_KAPPA_N, 0],
                [0, 0, 0, self._qp_lat_params.W_KAPPA_DOT],
            ]
        )  # for final state deviation
        self._W = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        self._R = self._qp_lat_params.W_U  # weight for input
        # cost function matrices for slack variables
        self._H_Q = np.identity(self._n_s) * self._qp_lat_params.W_SLACK_Q
        self._H_L = np.repeat(1, self._n_s) * self._qp_lat_params.W_SLACK_L

        self.cost = -1.0
        self.opt_traj = None
        self.opt_status = None

        self.c_ti = c_ti
        self.set_time_step(N)
        self.parameterization = parameterization
        self.failsafe = failsafe
        if num_des is None:
            self.num_des = self.N
        else:
            self.num_des = num_des
        if parameterization:
            self.set_optimization_problem()

        # self.solve_time = []

    def reset(self, dT: float):
        self._dT = dT

    def set_time_step(self, N: int):
        self._N = N
        # define variables and matrices
        self._x = Variable(shape=(self._n, self.N + 1))  # d, theta, kappa, kappa dot
        if self.slack:
            self._u = Variable(shape=(self._m, self.N + self._n_s))
        else:
            self._u = Variable(shape=(self._m, self.N))

    @property
    def slack(self):
        return self._slack

    @property
    def verbose(self):
        return self._verbose

    @verbose.setter
    def verbose(self, verbose):
        assert isinstance(
            verbose, bool
        ), "<QPLatPlanner>: verbose flag must be of type bool!"
        self._verbose = verbose

    def plan(
        self,
        x_initial: QPLatState,
        x_ref: QPLatReference,
        c_lat: LatConstraints,
        x_des: QPLatDesired = None,
    ) -> Tuple[Union[Trajectory, None], str]:
        """
        If the desired trajectory is None, then the optimizer tries to follow the reference trajectory
        (the curvilinear coordinate system's polyline).

        :param x_initial: the initial state
        :param x_ref: the reference trajectory
        :param c_ti: the time invariant constraints
        :param c_lat: the lateral time variant soft and hard constraint
        :param x_des: the desired states
        :return: the optimized trajectory and the optimization's status
        """

        # check if reference has the same size as optimization horizon
        assert x_ref.length() == self.N, (
            "<QPLatPlanner>: reference must have the same length as "
            "optimization horizon. length={}".format(x_ref.length())
        )

        # check length of time-variant constraints
        assert c_lat.N == self.N, (
            "<QPLatPlanner>: lateral time-variant constraints must have the same length as "
            "optimization horizon. length={}".format(c_lat.N)
        )

        if self.parameterization:
            if x_des is not None:
                assert len(x_des.states) == self.num_des
            traj, status, cost = self.solve_optimization_problem(
                x_initial, x_ref, c_lat, x_des
            )
        else:
            traj, status, cost = self._cvxpy_plan(x_initial, x_ref, c_lat, x_des)

        # check result
        if not "optimal" == status:
            LOGGER.debug("\t\t\t Status lateral trajectory planner: {}".format(status))

        return traj, status

    def _cvxpy_plan(
        self,
        x_initial: QPLatState,
        x_ref: QPLatReference,
        c_lat: LatConstraints,
        x_des: QPLatDesired = None,
    ) -> Tuple[Union[Trajectory, None], str, float]:
        ############################
        # Define optimization problem
        ############################
        # Calculate cost function
        cost = self.cost_function(x_ref, x_des)
        # initialize constraints
        constr = []
        # Specify time-variant constraints
        constr += self.tv_constraints(c_lat, self.c_ti, x_ref, x_initial)
        # Set up time-invariant constraints
        constr += self.ti_constraints(self.c_ti, x_initial)
        constr += self.distance_constraints
        if self.verbose:
            self.constr = constr

        ############################
        # Solve optimization problem
        ############################
        prob = Problem(Minimize(cost), constr)
        LOGGER.debug(f"Problem is convex: {prob.is_dcp()}")

        # # use desired inputs as initial guess for the solver => doesn't really change the solutions
        # if self._x.value is not None:  # (4, self.N+1)
        #     self._x.value[:, 0] = x_initial.to_array()
        #     self._x.value[:, 1:self.num_des + 1] = np.array([s.to_array() for s in x_des.states]).T
        # if self._u.value is not None:  # (1, self.N)
        #     self._u.value[:, :self.num_des] = np.array([s.u_lat for s in x_des.states])
        solver_error = False
        for solver in self._solvers:
            try:
                # t1 = time.time()
                prob.solve(solver=solver, verbose=self.verbose, warm_start=True)
                # self.solve_time.append(time.time()-t1)
            # cvxpy SolverError, or a solver's own error (e.g. a missing MOSEK licence)
            except Exception as e:
                solver_error = True
                LOGGER.debug("solver %s failed: %s", solver, e)
                continue
            if prob.status == "optimal":
                break

        ##########################
        # Check result and create output trajectory
        ##########################
        if prob.status != "optimal":
            LOGGER.debug(f"Solution not optimal: {prob.status}")
            trajectory = None
        elif solver_error:
            return None, "solver error", None
        else:
            trajectory = self.create_output_trajectory(x_ref, x_initial)

        self.cost = prob.value
        self.opt_traj = trajectory
        self.opt_status = prob.status

        return trajectory, prob.status, prob.value

    def tv_constraints(
        self,
        c_lat: LatConstraints,
        c_ti: TIConstraints,
        x_ref: QPLatReference,
        x_initial: QPLatState,
    ):
        """
        Specify time-variant transition matrices
        """
        constr = []

        # create all states of the problem along the horizon N
        self.tmp_kappa_lim = []
        for k in range(self.N):
            if k == 0:
                v = x_initial.v
                a = x_initial.a
                assert -c_ti.a_max <= a <= c_ti.a_max, "initial state failed"
                # a = np.clip(x_initial.a, -c_ti.a_max, c_ti.a_max)
            else:
                v = x_ref.reference[k - 1].v
                a = x_ref.reference[k - 1].a
                assert -c_ti.a_max <= a <= c_ti.a_max, "optimized state failed"
                # a = np.clip(x_ref.reference[k - 1].a, -c_ti.a_max, c_ti.a_max)

            assert a <= c_ti.a_max
            assert a >= -c_ti.a_max
            theta_L = x_ref.reference[k].theta

            # x = Ax+Bu+Dz
            if self._vehicle_model == LinearVehicleModel.QP_VEHICLE_MODEL:
                A = np.array(
                    [
                        [
                            1,
                            self.dT * v,
                            (self.dT**2) * 0.5 * (v**2),
                            (self.dT**3) / 6 * (v**2),
                        ],
                        [0, 1, self.dT * v, (self.dT**2) * 0.5 * v],
                        [0, 0, 1, self.dT],
                        [0, 0, 0, 1],
                    ]
                )
            elif self._vehicle_model == LinearVehicleModel.LINEARIZED_KS_VEHICLE_MODEL:
                A = np.array(
                    [
                        [
                            1,
                            self.dT * v,
                            (self.dT**2) * 0.5 * (v**2),
                            (self.dT**3) / 6 * (v**2),
                        ],
                        [0, 1, self.dT * v / self._wheelbase, (self.dT**2) * 0.5 * v],
                        [0, 0, 1, self.dT],
                        [0, 0, 0, 1],
                    ]
                )
            else:
                raise ValueError("invalid linearized vehicle model!")

            B = np.array(
                [
                    [(self.dT**4) / 24 * (v**2)],
                    [(self.dT**3) / 6 * v],
                    [(self.dT**2) * 0.5],
                    [self.dT],
                ]
            )

            # disturbances on input
            D = np.array([-self.dT * v, 0, 0, 0])
            # selection matrix for output
            S = np.array([[1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [0, 0, 1, 0, 0]])
            C = np.array(
                [
                    [1, 0, 0, 0],
                    [1, 0.5 * self._wheelbase, 0, 0],
                    [1, self._wheelbase, 0, 0],
                    [0, 0, 1, 0],
                    [0, 0, 0, 1],
                ]
            )
            # disturbances on output
            E = np.transpose(
                np.array([0, -0.5 * self._wheelbase, -self._wheelbase, 0, 0])
            )

            # state transition
            constr += [
                self._x[:, k + 1] == A @ self._x[:, k] + B @ self._u[:, k] + theta_L * D
            ]

            if self._vehicle_model == LinearVehicleModel.QP_VEHICLE_MODEL:
                assert (
                    -c_ti.a_max <= x_ref.reference[k].a <= c_ti.a_max
                ), f"a={x_ref.reference[k].a}, a_max={c_ti.a_max}"
                kappa_lim = np.min(
                    [
                        np.sqrt(c_ti.a_max**2 - x_ref.reference[k].a ** 2)
                        / x_ref.reference[k].v ** 2,
                        c_ti.kappa_max,
                    ]
                )

                self.tmp_kappa_lim.append(kappa_lim)

                assert not np.isnan(kappa_lim)
                constr += [
                    self._x[2, k + 1] <= kappa_lim
                ]  # curvature constraint Kamm's circle
                constr += [
                    self._x[2, k + 1] >= -kappa_lim
                ]  # curvature constraint Kamm's circle

            elif self._vehicle_model == LinearVehicleModel.LINEARIZED_KS_VEHICLE_MODEL:
                kappa_lim = self._wheelbase * np.min(
                    [
                        np.sqrt(c_ti.a_max**2 - a**2) / (np.max([v, 0.5]) ** 2),
                        c_ti.kappa_max,
                    ]
                )

                # TODO how to constraint the change in theta??
                #   because now the _x[2, :] state is the steering angle and not the kappa
                # constr += [self._x[2, k + 1] <= kappa_lim]  # curvature constraint Kamm's circle
                # constr += [self._x[2, k + 1] >= -kappa_lim]  # curvature constraint Kamm's circle
                # constr += [self._x[1, k + 1] - self._x[1, k] <= kappa_lim * self.dT]  # curvature constraint Kamm's circle
                # constr += [self._x[1, k + 1] - self._x[1, k] <= kappa_lim]  # curvature constraint Kamm's circle
                # constr += [self._x[1, k + 1] - self._x[1, k] >= -kappa_lim * self.dT]  # curvature constraint Kamm's circle
                # constr += [self._x[1, k + 1] - self._x[1, k] >= -kappa_lim]  # curvature constraint Kamm's circle
            else:
                raise ValueError("invalid linearized vehicle model!")

            # slack constraints
            if self.slack:
                # raise NotImplementedError("Constraint relaxation with slack variables is not implemented")
                # upper lateral bound
                constr += [
                    S * (C * self._x[:, k + 1] + E * theta_L) - self._u[:, self.N]
                    <= (c_lat.d_soft_max[k])
                ]
                # lower lateral bound
                constr += [
                    S * (C * self._x[:, k + 1] + E * theta_L) + self._u[:, self.N + 1]
                    >= (c_lat.d_soft_min[k])
                ]
            else:
                # upper lateral bound
                if np.all(c_lat.d_hard_max[k] != np.inf):
                    constr += [
                        S @ (C @ self._x[:, k + 1] + E * theta_L)
                        <= (c_lat.d_hard_max[k])
                    ]
                # lower lateral bound
                if np.all(c_lat.d_hard_min[k] != -np.inf):
                    constr += [
                        S @ (C @ self._x[:, k + 1] + E * theta_L)
                        >= (c_lat.d_hard_min[k])
                    ]

            # constraint for small angle approximation
            constr += [self._x[1, k] - theta_L <= c_ti.theta_rel_max]
            constr += [self._x[1, k] - theta_L >= c_ti.theta_rel_min]

        # linear constraints of d
        # last time step
        if c_lat.iss_d_max is not None and c_lat.iss_d_min is not None:
            var_d = self._x[0, self.N]  # rear axle?
            constr += [var_d <= c_lat.iss_d_max]
            constr += [var_d >= c_lat.iss_d_min]
        if self.failsafe:
            theta_L = x_ref.reference[-1].theta
            constr += [
                self._x[1, -1] - theta_L == 0.0
            ]  # fail-safe trajectories must end with zero relative orientation
            constr += [
                self._x[2, -1] == 0.0
            ]  # fail-safe trajectories must end with zero kappa
            constr += [
                self._x[3, -1] == 0.0
            ]  # fail-safe trajectories must end with zero kappa_dot

        return constr

    def ti_constraints(self, c_ti: TIConstraints, x_initial: QPLatState):
        """
        Set up time-invariant constraints.
        """
        # _x = [d,theta,kappa,kappa_dot]^T for one time step
        eps = 1e-1  # 2 # to avoid constraint violation due to numerical errors
        constr = []
        constr += [
            self._x[:, 0] == x_initial.to_array()[:]
        ]  # initial state constr on d, theta, kappa, kappa_dot

        # constr += [self._x[1, self.N] >= np.deg2rad(-10.), self._x[1, self.N] <= np.deg2rad(10.)] # theta
        constr += [self._x[3, :] <= c_ti.kappa_dot_max - eps]  # kappa_dot
        constr += [self._x[3, :] >= c_ti.kappa_dot_min + eps]  # kappa_dot

        constr += [
            self._u[:, : self.N] <= c_ti.kappa_dot_dot_max - eps
        ]  # input constraint
        constr += [
            self._u[:, : self.N] >= c_ti.kappa_dot_dot_min + eps
        ]  # input constraint

        if self.slack:
            constr += [
                self._u[:, self.N :].T >= np.zeros(shape=(self._n_s, self._m))
            ]  # slack variables must be non-negative
        return constr

    def cost_function(self, x_ref: QPLatReference, x_des: QPLatDesired):
        """
        Define cost function including reference.
        If the desired lateral trajectory is not provided, then the cost function will be the deviation from the
        reference trajectory.
        """
        cost = 0.0
        self.gap_act = cvxpy.Variable(self.N, nonneg=True)

        # create all states of the problem along the horizon N
        for k in range(self.N):
            #########################################
            # Define cost function including reference
            #########################################

            # theta = x_ref.reference[k].theta
            # kappa = x_ref.reference[k].kappa
            if k != self.N - 1:
                _Q = self._Q
            else:
                _Q = self._P
            try:
                if x_des is not None:
                    x_desired = [
                        x_des.states[k].d,
                        x_des.states[k].theta,
                        x_des.states[k].kappa,
                        x_des.states[k].kappa_dot,
                    ]
                    # cost += quad_form(self._x[:, k + 1] - x_desired, _Q)
                    cost += norm((self._x[:, k + 1] - x_desired) * _Q, 1)
                    if x_des.states[k].u_lat is not None:
                        u_desired = x_des.states[k].u_lat
                    else:
                        u_desired = 0.0
                else:
                    # x_desired = [0., theta, kappa, 0.]
                    u_desired = 0.0
                # cost += square(self._u[:, k] - u_desired) * self._R
                cost += norm((self._u[:, k] - u_desired) * self._R, 1)
            except IndexError:
                continue

            if self.other_vehicle_state_list is not None:
                # svo cost for lateral

                # egoistic goal: lane change and overtaking
                lane_center = cvxpy.Constant(0)
                d_ego = self._x[0, k + 1]
                r1_self = cvxpy.square(d_ego - lane_center)

                # prosocial goal: keep enough room for other cars
                d_gap_des = cvxpy.Constant(0.5)
                d_other = cvxpy.Constant(self.other_vehicle_state_list[k].position[1])

                self.distance_constraints += [
                    self.gap_act[k] >= (d_ego - d_other),
                    self.gap_act[k] >= (d_other - d_ego),
                ]
                gap_penalty = cvxpy.pos(d_gap_des - self.gap_act[k])
                self.svo = 1e-1 if self.svo == 0 else self.svo
                lambda_lat = cvxpy.Constant(np.sin(self.svo) * 0.001)

                cos_svo = cvxpy.Constant(np.cos(self.svo))
                sin_svo = cvxpy.Constant(np.sin(self.svo))

                r2_other = lambda_lat * cvxpy.square(gap_penalty)
                cost += cos_svo * r1_self + r2_other

            else:
                safe_distance_weight = 0.5
                lane_center = 3.75
                d_val = self._x[0, k + 1]
                # egoistic goal: lane change and overtaking
                r1_self = (d_val - lane_center) ** 2
                # prosocial goal: keep enough room for other cars
                r2_other = 1.0 * safe_distance_weight
                cost += np.cos(self.svo) * r1_self - np.sin(self.svo) * r2_other

        if self.slack:
            # linear and quad cost for slack variables
            cost += self._H_L * self._u[:, self.N :].T + quad_form(
                self._u[:, self.N :].T, self._H_Q
            )

        return cost

    def create_output_trajectory(self, x_ref, x_initial):
        """
        Generates output trajectory.
        """
        traj = []
        ref = x_ref.reference
        # add initial state
        assert (
            x_initial.s is not None
            and x_initial.v is not None
            and x_initial.a is not None
        ), "<QPLateralPlanner>: initial long state information missing!"
        traj.append(
            TrajPoint(
                t=x_initial.t,
                x=x_initial.s,
                y=self._x[0, 0].value,
                theta=self._x[1, 0].value,
                v=x_initial.v,
                a=x_initial.a,
                j=x_initial.j,
                kappa=self._x[2, 0].value,
                kappa_dot=self._x[3, 0].value,
                lane=-1,
            )
        )

        for k in range(self.N):
            traj.append(
                TrajPoint(
                    t=x_initial.t + (k + 1) * self.dT,
                    x=ref[k].s,
                    y=self._x[0, k + 1].value,
                    theta=self._x[1, k + 1].value,
                    v=ref[k].v,
                    a=ref[k].a,
                    kappa=self._x[2, k + 1].value,
                    j=ref[k].j,
                    kappa_dot=self._x[3, k + 1].value,
                    lane=-1,
                )
            )

        traj = Trajectory(traj, TrajectoryType.CARTESIAN)
        traj._u_lon = x_initial.u_lon
        traj._u_lat = np.transpose(self._u.value.flatten())[: self.N]
        return traj

    def set_optimization_problem(self):
        ######################## initialize all parameters ########################
        # cost
        self.x_desired_param = Parameter(shape=(4, self.num_des), name="x_desired_lat")
        self.u_desired_param = Parameter(shape=(self.num_des,), name="u_desired_lat")

        # tv constraints
        # self.v_param = Parameter(shape=(self.N,), name="")
        # self.A_param = Parameter(shape=(4, 4, self.N), name="system_matrix_A") parameter with 3 dim not supported
        # self.B_param = Parameter(shape=(4, 1, self.N), name="system_matrix_B")
        self.A_param_list = [
            Parameter(shape=(4, 4), name=f"system_matrix_A_{i}") for i in range(self.N)
        ]
        self.B_param_list = [
            Parameter(shape=(4, 1), name=f"system_matrix_B_{i}") for i in range(self.N)
        ]
        self.theta_L_param = Parameter(shape=(self.N,), name="theta_L")
        self.theta_L_variable = Variable(shape=(self.N,), name="theta_L")
        self.kappa_lim_param = Parameter(shape=(self.N,), name="kappa_limit")
        self.D_param = Parameter(shape=(4, self.N), name="system_matrix_D")
        if not self.slack:
            self.d_hard_max_param = Parameter(shape=(self.N, 3), name="d_hard_max")
            self.d_hard_min_param = Parameter(shape=(self.N, 3), name="d_hard_min")
        else:
            self.d_soft_max_param = Parameter(shape=(self.N, 3), name="d_soft_max")
            self.d_soft_min_param = Parameter(shape=(self.N, 3), name="d_soft_min")

        self.iss_d_max_param = Parameter(shape=(), name="iss_d_max")
        self.iss_d_min_param = Parameter(shape=(), name="iss_d_min")

        # ti constraints
        self.x_initial_param = Parameter(shape=(4,), name="x_initial")

        # setup cost
        cost = 0.0
        for k in range(self.num_des):
            if k != self.N - 1:
                _Q = self._Q
            else:
                _Q = self._P
            cost += quad_form(self._x[:, k + 1] - self.x_desired_param[:, k], _Q)
            cost += square(self._u[:, k] - self.u_desired_param[k]) * self._R

        if self.slack:
            # linear and quad cost for slack variables
            cost += self._H_L * self._u[:, self.N :].T + quad_form(
                self._u[:, self.N :].T, self._H_Q
            )

        # initialize constraints
        constr = []

        # Specify time-variant constraints
        assert self._vehicle_model == LinearVehicleModel.QP_VEHICLE_MODEL

        # selection matrix for output
        S = np.array([[1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [0, 0, 1, 0, 0]])
        C = np.array(
            [
                [1, 0, 0, 0],
                [1, 0.5 * self._wheelbase, 0, 0],
                [1, self._wheelbase, 0, 0],
                [0, 0, 1, 0],
                [0, 0, 0, 1],
            ]
        )
        # disturbances on output
        E = np.transpose(np.array([0, -0.5 * self._wheelbase, -self._wheelbase, 0, 0]))
        # DPP ruleset doesn't allow taking the product of two parametrized expressions.
        # This is a simple trick to make the optimization problem DCP-compliant
        # refer to following link for detail:
        # https://www.cvxpy.org/tutorial/advanced/index.html#:~:text=Just%20as%20it%20is%20possible%20to%20rewrite%20non%2DDCP%20problems%20in%20DCP%2Dcompliant%20ways%2C%20it%20is%20also%20possible%20to%20re%2Dexpress%20non%2DDPP%20problems%20in%20DPP%2Dcompliant%20ways
        constr += [self.theta_L_variable == self.theta_L_param]

        for k in range(self.N):
            # state transition: x = Ax+Bu+Dz
            constr += [
                self._x[:, k + 1]
                == self.A_param_list[k] @ self._x[:, k]
                + self.B_param_list[k] @ self._u[:, k]
                + self.theta_L_variable[k] * self.D_param[:, k]
            ]

            # curvature constraint: Kamm's circle
            constr += [self._x[2, k + 1] <= self.kappa_lim_param[k]]
            constr += [self._x[2, k + 1] >= -self.kappa_lim_param[k]]

            # position constraints
            if self.slack:
                constr += [
                    S * (C * self._x[:, k + 1] + E * self.theta_L_param[k])
                    - self._u[:, self.N]
                    <= self.d_soft_max_param[k]
                ]
                constr += [
                    S * (C * self._x[:, k + 1] + E * self.theta_L_param[k])
                    + self._u[:, self.N + 1]
                    >= self.d_soft_min_param[k]
                ]
            else:
                constr += [
                    S @ (C @ self._x[:, k + 1] + E * self.theta_L_param[k])
                    <= self.d_hard_max_param[k]
                ]
                constr += [
                    S @ (C @ self._x[:, k + 1] + E * self.theta_L_param[k])
                    >= self.d_hard_min_param[k]
                ]

            # constraint for small angle approximation
            constr += [self._x[1, k] - self.theta_L_param[k] <= self.c_ti.theta_rel_max]
            constr += [self._x[1, k] - self.theta_L_param[k] >= self.c_ti.theta_rel_min]

        # linear constraints of d
        # last time step
        constr += [self._x[0, self.N] <= self.iss_d_max_param]
        constr += [self._x[0, self.N] >= self.iss_d_min_param]

        # Set up time-invariant constraints
        # _x = [d,theta,kappa,kappa_dot]^T for one time step
        eps = 1e-1  # 2 # to avoid constraint violation due to numerical errors
        constr += [
            self._x[:, 0] == self.x_initial_param
        ]  # initial state constr on d, theta, kappa, kappa_dot

        # constr += [self._x[1, self.N] >= np.deg2rad(-10.), self._x[1, self.N] <= np.deg2rad(10.)] # theta
        constr += [self._x[3, :] <= self.c_ti.kappa_dot_max - eps]  # kappa_dot
        constr += [self._x[3, :] >= self.c_ti.kappa_dot_min + eps]  # kappa_dot

        constr += [
            self._u[:, : self.N] <= self.c_ti.kappa_dot_dot_max - eps
        ]  # input constraint
        constr += [
            self._u[:, : self.N] >= self.c_ti.kappa_dot_dot_min + eps
        ]  # input constraint

        if self.failsafe:
            constr += [
                self._x[1, -1] - self.theta_L_param[-1] == 0.0
            ]  # fail-safe trajectories must end with zero relative orientation
            constr += [
                self._x[2, -1] == 0.0
            ]  # fail-safe trajectories must end with zero kappa
            constr += [
                self._x[3, -1] == 0.0
            ]  # fail-safe trajectories must end with zero kappa_dot

        if self.slack:  # slack variables must be non-negative
            constr += [self._u[:, self.N :].T >= np.zeros(shape=(self._n_s, self._m))]

        self.prob = Problem(Minimize(cost), constr)
        assert self.prob.is_dcp(dpp=True)
        # LOGGER.debug(f"Problem is convex: {self.prob.is_dcp(dpp=True)}")

    def solve_optimization_problem(
        self,
        x_initial: QPLatState,
        x_ref: QPLatReference,
        c_lat: LatConstraints,
        x_des: QPLatDesired = None,
    ) -> Tuple[Union[Trajectory, None], str, float]:
        ################## assign parameter values ###################
        # cost
        self.x_desired_param.value = np.zeros(shape=self.x_desired_param.shape)
        self.u_desired_param.value = np.zeros(shape=self.u_desired_param.shape)
        if x_des is not None:
            for i, state in enumerate(x_des.states):
                self.x_desired_param.value[:, i] = [
                    state.d,
                    state.theta,
                    state.kappa,
                    state.kappa_dot,
                ]
                if state.u_lat is not None:
                    self.u_desired_param.value[i] = state.u_lat

        # tv constraints
        # self.A_param.value = np.zeros(shape=(4, 4, self.N))
        # self.B_param.value = np.zeros(shape=(4, 1, self.N))
        self.theta_L_param.value = np.zeros(shape=(self.N,))
        self.kappa_lim_param.value = np.zeros(shape=(self.N,))
        self.D_param.value = np.zeros(shape=(4, self.N))

        for k in range(self.N):
            if k == 0:
                v = x_initial.v
                a = x_initial.a
                assert -self.c_ti.a_max <= a <= self.c_ti.a_max, "initial state failed"
            else:
                v = x_ref.reference[k - 1].v
                a = x_ref.reference[k - 1].a
                assert (
                    -self.c_ti.a_max <= a <= self.c_ti.a_max
                ), "optimized state failed"

            ref_theta = x_ref.reference[k].theta

            self.theta_L_param.value[k] = ref_theta

            # assert np.isclose(ref_theta, 0., atol=1e-04), \
            #     f"parameterization should be only used for zero ref theta: ref_theta = {ref_theta}"

            # x = Ax+Bu+Dz
            self.A_param_list[k].value = np.array(
                [
                    [
                        1,
                        self.dT * v,
                        (self.dT**2) * 0.5 * (v**2),
                        (self.dT**3) / 6 * (v**2),
                    ],
                    [0, 1, self.dT * v, (self.dT**2) * 0.5 * v],
                    [0, 0, 1, self.dT],
                    [0, 0, 0, 1],
                ]
            )

            self.B_param_list[k].value = np.array(
                [
                    [(self.dT**4) / 24 * (v**2)],
                    [(self.dT**3) / 6 * v],
                    [(self.dT**2) * 0.5],
                    [self.dT],
                ]
            )

            self.D_param.value[:, k] = np.array([-self.dT * v, 0, 0, 0])

            assert (
                -self.c_ti.a_max <= x_ref.reference[k].a <= self.c_ti.a_max
            ), f"a={x_ref.reference[k].a}, a_max={self.c_ti.a_max}"

            kappa_lim = np.min(
                [
                    np.sqrt(self.c_ti.a_max**2 - x_ref.reference[k].a ** 2)
                    / x_ref.reference[k].v ** 2,
                    self.c_ti.kappa_max,
                ]
            )
            assert not np.isnan(kappa_lim)

            self.kappa_lim_param.value[k] = kappa_lim

        if self.slack:
            self.d_soft_max_param.value = c_lat.d_soft_max
            self.d_soft_min_param.value = c_lat.d_soft_min
        else:
            self.d_hard_max_param.value = c_lat.d_hard_max
            self.d_hard_min_param.value = c_lat.d_hard_min

        if c_lat.iss_d_max is not None and c_lat.iss_d_min is not None:
            self.iss_d_max_param.value = c_lat.iss_d_max
            self.iss_d_min_param.value = c_lat.iss_d_min
        else:  # dummy constraints
            self.iss_d_max_param.value = (
                1000.0  # np.inf: ValueError: Parameter value must be real.
            )
            self.iss_d_min_param.value = (
                -1000.0
            )  # -np.inf: ValueError: Parameter value must be real.

        # ti constraints
        self.x_initial_param.value = x_initial.to_array()[:]

        # # use desired inputs as initial guess for the solver => doesn't really change the solutions
        # if self._x.value is not None: # (4, self.N+1)
        #     self._x.value[:, 0] = x_initial.to_array()
        #     self._x.value[:, 1:self.num_des+1] = np.array([s.to_array() for s in x_des.states]).T
        # if self._u.value is not None: # (1, self.N)
        #     self._u.value[:, :self.num_des] = np.array([s.u_lat for s in x_des.states])

        ############################
        # Solve optimization problem
        ############################
        for solver in self._solvers:
            solver_error = False
            try:
                # t1 = time.time()
                if solver == MOSEK:
                    self.prob.solve(
                        solver=solver,
                        verbose=self.verbose,
                        warm_start=False,
                        mosek_params={"MSK_IPAR_NUM_THREADS": self.num_threads},
                    )  # mosek_params={mosek.iparam.num_threads: 10})
                else:
                    self.prob.solve(solver=solver, verbose=self.verbose)
                # self.solve_time.append(time.time()-t1)
            # cvxpy SolverError, or a solver's own error (e.g. a missing MOSEK licence)
            except Exception as e:
                solver_error = True
                LOGGER.debug("solver %s failed: %s", solver, e)
                continue
            if not solver_error:
                break
            # if self.prob.status == "optimal":
            #     break

        ##########################
        # Check result and create output trajectory
        ##########################
        if (
            self.prob.status != "optimal" or solver_error
        ):  # self.prob.status is not updated if solver error happens
            LOGGER.debug(f"Solution not optimal: {self.prob.status}")
            trajectory = None
            return trajectory, "not optimal", None
        else:
            trajectory = self.create_output_trajectory(x_ref, x_initial)
            return trajectory, self.prob.status, self.prob.value

        # self.cost = self.prob.value
        # self.opt_traj = trajectory
        # self.opt_status = self.prob.status

        # return trajectory, self.prob.status, self.prob.value
