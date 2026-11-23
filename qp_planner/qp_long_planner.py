import logging
from typing import List, Tuple, Union

import cvxpy
import numpy as np
from cvxpy import (
    MOSEK,
    Minimize,
    Parameter,
    Problem,
    Variable,
    abs,
    norm,
    quad_form,
    square,
)
from matplotlib import pyplot as plt

try:
    from commonroad_iss.inner_polyhedron_approximation.iris.utils import (
        get_polyhedron_drawing_vertices,
    )
except ImportError:
    pass
import commonroad.common.validity as val

from qp_planner.abstract import TrajectoryPlanner
from qp_planner.constraints import LonConstraints, TIConstraints
from qp_planner.trajectory import Trajectory, TrajectoryType, TrajPoint

LOGGER = logging.getLogger(__name__)


# Weights
class QPLongPARAMS:
    W_S = 4  # weight for state deviation
    W_V = 2  # weight for velocity deviation
    W_A = 1  # weight for acceleration deviation
    W_J = 0.1  # weight for jerk deviation

    W_U = 0.1  # weight for input

    W_S_Q = 10.0  # weight for quadratic slack costs SOFT POS CONSTRAINTS
    W_S_L = 50.0  # weight for linear slack costs SOFT POS CONSTRAINTS
    W_S_A_L = 10  # weight for lower acceleration slack
    W_S_A_U = 2  # weight for upper acceleration slack
    L_ENLARGE = 0.0  # added to the length of every vehicle to increase distance
    W_C_Q = 5.0  # weight for quadratic slack costs for collision mitigation
    W_C_L = 50.0  # weight for linear slack costs for collision mitigation


class QPLongState(object):
    def __init__(
        self,
        s: float = None,
        v: float = None,
        a: float = None,
        j: float = None,
        t=0.0,
        u=None,
    ):
        self.s = s
        self.v = v
        self.a = a
        self.j = j
        self.t = t
        self.u = u

    @property
    def t(self) -> float:
        return self._t

    @t.setter
    def t(self, t: float):
        assert (
            isinstance(t, val.ValidTypes.NUMBERS) and t >= 0.0
        ), "<QPLongState>: t is not valid. t = {}".format(t)
        self._t = t

    def to_array(self) -> np.ndarray:
        return np.array([self.s, self.v, self.a, self.j])

    def __str__(self):
        # to represents the class objects as a string
        return "<QPLongState> (s={}, v={}, a={}, j={}, t={})".format(
            self.s, self.v, self.a, self.j, self.t
        )


class QPLongDesired(object):
    def __init__(self, state):
        self.states = state

    @property
    def states(self):
        return self._reference

    @states.setter
    def states(self, state):
        # check if state is single state or list of states
        assert isinstance(state, QPLongState) or (
            isinstance(state, list) and (isinstance(s, QPLongState) for s in state)
        )
        self._reference = state

    def length(self) -> int:
        if isinstance(self.states, list):
            return len(self.states)
        else:
            return 1


class QPLongPlanner(TrajectoryPlanner):
    def __init__(
        self,
        svo,
        N: int,
        c_ti: TIConstraints,
        num_des: Union[int, None] = None,
        slack: bool = False,
        verbose: bool = False,
        qp_long_params: QPLongPARAMS = QPLongPARAMS(),
        logger_level=logging.DEBUG,
        parameterization=False,
        num_threads: int = 1,
        solvers: List[str] = None,
    ):
        # super().__init__(horizon, N, dT)

        self.other_vehicle_state_list = None
        self.gap_act = None
        self.distance_constraints = []
        self.svo = svo

        LOGGER.setLevel(logger_level)
        # turn off verbose mode as default
        self.verbose = verbose
        self.num_threads = num_threads

        if self.verbose:
            self.fig = plt.figure(figsize=(10, 5))
            # add_subplot(nrows, ncols, index, **kwargs)
            self.ax1 = self.fig.add_subplot(1, 1, 1)
            # self.ax2 = self.fig.add_subplot(2, 1, 2, sharex=self.ax1, sharey=self.ax1)
            self.ax1.set_aspect("equal")

        # set parameters
        self._n = 4  # state dimension
        self._m = 1  # input dimension
        # ---------------------------------------- slack variable -------------------------------------------#
        self._slack = slack
        self._slack_soft_pos = False
        # number of slack variables if slack has been set to True <s_l_soft, s_u_soft>
        self._n_s = 2 if self._slack_soft_pos else 0
        # plus additional 2 soft for acceleration bath tubs
        self._slack_acc = False
        self._n_a = 3 if self._slack_acc else 0
        # NEW SLACK APPROACH -> only slacking s_u_hard otherwise vehicle crashes on purpose with following
        # vehicles
        # In total N slacks now to check collision at each time step
        self._n_c = 1 if self._slack else 0  # self.N # currently only one slack support

        # store parameters
        self._qp_long_params = qp_long_params

        # store solvers to use
        self._solvers = solvers

        # weight matrices states and inputs
        self._Q = np.eye(self._n) * np.transpose(
            np.array(
                [
                    self._qp_long_params.W_S,
                    self._qp_long_params.W_V,
                    self._qp_long_params.W_A,
                    self._qp_long_params.W_J,
                ]
            )
        )
        self._R = self._qp_long_params.W_U
        # weight matrices for slack variables
        self._H_Q = np.identity(self._n_s) * self._qp_long_params.W_S_Q
        self._H_L = np.repeat(1, self._n_s) * self._qp_long_params.W_S_L

        self.cost = -1.0
        self.opt_traj = None
        self.opt_status = None
        self.prob = None

        self.c_ti = c_ti
        self.set_time_step(N)

        self.parameterization = parameterization
        if num_des is None:
            self.num_des = self.N
        else:
            self.num_des = num_des
        if parameterization:
            self.set_optimization_problem(c_ti)

        # self.solve_time = []

    def set_time_step(self, N: int):
        """set planning relavant parameters (N - num of planning steps)"""
        self._N = N

        # define variables and matrices
        self._x = Variable(shape=(self._n, self.N + 1))
        self._u = Variable(shape=(self._m, self.N + self._n_s + self._n_a + self._n_c))

    def reset(self, dT: float):
        """set scenario relavant parameters (dT)"""
        self._dT = dT

        # state transition matrices
        if self.parameterization:
            self._A_param.value = np.array(
                [
                    [1, dT, (dT**2.0) / 2.0, (dT**3.0) / 6.0],
                    [0, 1.0, dT, (dT**2.0) / 2.0],
                    [0, 0, 1.0, dT],
                    [0, 0, 0, 1],
                ]
            )
            self._B_param.value = np.array(
                [[(dT**4.0) / 24.0], [(dT**3.0) / 6.0], [(dT**2.0) / 2.0], [dT]]
            )
        else:
            self._A = np.array(
                [
                    [1, dT, (dT**2.0) / 2.0, (dT**3.0) / 6.0],
                    [0, 1.0, dT, (dT**2.0) / 2.0],
                    [0, 0, 1.0, dT],
                    [0, 0, 0, 1],
                ]
            )
            self._B = np.array(
                [[(dT**4.0) / 24.0], [(dT**3.0) / 6.0], [(dT**2.0) / 2.0], [dT]]
            )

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
        self, x_initial: QPLongState, x_des: QPLongDesired, c_long: LonConstraints
    ) -> Tuple[Union[Trajectory, None], str]:

        if self.parameterization:
            assert len(x_des.states) == self.num_des
            traj, status, cost = self.solve_optimization_problem(
                x_initial, x_des, c_long
            )
        else:
            traj, status, cost = self._cvxpy_plan(x_initial, x_des, c_long)
        # check result
        if not "optimal" == status:
            LOGGER.debug(
                "\t\t\t Status longitudinal trajectory planner: {}".format(status)
            )

        return traj, status

    def _cvxpy_plan(
        self, x_initial: QPLongState, x_des: QPLongDesired, c_long: LonConstraints
    ) -> Tuple[Union[Trajectory, None], str, float]:
        """
        Plans a longitudinal trajectory for a given initial state and reference with respect to
        time-variant and invariant constraints
        :param x_initial: The initial state of the vehicle
        :param x_des: The desired state or list of states (goals)
        :param c_ti: The time-invariant constraints
        :param c_long: The time-variant longitudinal constraints
        :return: A longitudinal trajectory where the lateral component is set to zero
        """

        ############################
        # Define optimization problem
        ############################
        # Calculate cost function
        cost = self.cost_function(x_des, self.c_ti)

        # initialize constraints
        constr = []

        # Specify time-variant constraints
        constr += self.tv_constraints(c_long)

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
        #     self._u.value[:, :self.num_des] = np.array([s.u for s in x_des.states])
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

        if self.verbose and not prob.status == "infeasible":
            LOGGER.debug(
                "Created optimization with |x|=%s and |u|=%s",
                self._x.size,
                self._u.size,
            )
            if self._slack_soft_pos:
                LOGGER.debug(
                    "Soft Pos Slack variables = {}".format(
                        self._u[self.N : (self.N + self._n_s)].value.A.flatten()
                    )
                )
            if self._slack_acc:
                LOGGER.debug(
                    "Soft Acc Slack variables = {}".format(
                        self._u[
                            (self.N + self._n_s) : (self.N + self._n_s + 2)
                        ].value.A.flatten()
                    )
                )
            if self.slack:
                if self._n_c > 1:
                    LOGGER.debug(
                        "Hard Pos Slack variables = {}".format(
                            self._u[(self.N + self._n_s) :].value.A.flatten()
                        )
                    )
                else:
                    LOGGER.debug(
                        "Hard Pos Slack variable = {}".format(
                            self._u[(self.N + self._n_s + self._n_a)].value
                        )
                    )
            LOGGER.debug("Costs = {}".format(cost))

        ##########################
        # Create output trajectory
        ##########################
        if prob.status == "optimal":
            trajectory = self.create_output_trajectory(x_initial)

            if self.verbose:
                sv_list = [[state.position[0], state.v] for state in trajectory.states]
                self.ax1.plot(*sv_list[0], "g*", label="optimal trajectory")
                for sv_i in sv_list:
                    self.ax1.plot(*sv_i, "g*")
                self.ax1.legend()
        elif solver_error:
            return None, "solver error", None
        else:
            trajectory = None

        self.cost = prob.value
        self.opt_traj = trajectory
        self.opt_status = prob.status

        return trajectory, prob.status, prob.value

    def set_optimization_problem(self, c_ti: TIConstraints):
        """
        Plans a longitudinal trajectory for a given initial state and reference with respect to
        time-variant and invariant constraints
        :param c_ti: The time-invariant constraints
        :return: A longitudinal trajectory where the lateral component is set to zero
        """
        ######################## initialize all parameters ########################
        self.num_dummy_iss_constr = 60  # needed since unclear how many constr will be generated after iss approx

        # cost
        self.x_desired_param = Parameter(shape=(4, self.num_des), name="x_desired_long")
        self.u_desired_param = Parameter(shape=(self.num_des,), name="u_desired_long")

        # ti constraints
        self.x_initial_param = Parameter(shape=(4,), name="x_initial")

        # tv constraints
        self._A_param = Parameter(shape=(4, 4), name="system_matrix_A")
        self._B_param = Parameter(shape=(4, 1), name="system_matrix_B")
        self.s_hard_min_param = Parameter(shape=(self.N,), name="s_hard_min")
        self.s_hard_max_param = Parameter(shape=(self.N,), name="s_hard_max")
        if self._slack_soft_pos:
            self.s_soft_min_param = Parameter(shape=(self.N,), name="s_soft_min")
            self.s_soft_max_param = Parameter(shape=(self.N,), name="s_soft_max")
        self.iss_A_param = Parameter(shape=(self.num_dummy_iss_constr, 2), name="iss_A")
        self.iss_b_param = Parameter(shape=(self.num_dummy_iss_constr,), name="iss_b")

        # define cost function
        cost = 0.0
        for k in range(self.num_des):
            cost += quad_form(self._x[:, k + 1] - self.x_desired_param[:, k], self._Q)
            cost += square(self._u[:, k] - self.u_desired_param[k]) * self._R

        # penalize slack variables
        if self.slack:
            raise NotImplementedError  # TODO: slack costs from Christian's code are missing here!!!

        # define constraints
        constr = []

        # specify time-variant constraints
        # create all states of the problem along the horizon N
        for k in range(self.N):
            # state transition based on kinematic model
            constr += [
                self._x[:, k + 1]
                == self._A_param @ self._x[:, k] + self._B_param @ self._u[:, k]
            ]
            constr += [
                self._x[0, k + 1]
                >= self.s_hard_min_param[k] + self._qp_long_params.L_ENLARGE
            ]
            constr += [
                self._x[0, k + 1]
                <= self.s_hard_max_param[k] - self._qp_long_params.L_ENLARGE
            ]

            # consider soft position constraints including slack
            if self._slack_soft_pos:
                constr += [
                    self._x[0, k + 1] + self._u[:, self.N] >= self.s_soft_min_param[k]
                ]
                constr += [
                    self._x[0, k + 1] - self._u[:, self.N + 1]
                    <= self.s_soft_max_param[k]
                ]

        # linear constraints of s and v derived from invariably safe set are only considered for last time step
        # _x = [s,v,a,j]^T for one time step
        # TODO: set a dummy number of half spaces constr and set to A=0, b=1 for nonactive ones => try 100
        tol_vec = np.ones(shape=(self.num_dummy_iss_constr,)) * 1e-6
        constr += [self.iss_A_param @ self._x[:2, self.N] - self.iss_b_param <= tol_vec]

        # set up time-invariant constraints
        eps = 1e-1  # to avoid constraint violation due to numerical errors
        constr += [
            self._x[0, :] >= self.x_initial_param[0]
        ]  # long pos s (can not go backwards)
        constr += [
            self._x[:, 0] == self.x_initial_param
        ]  # initial state constraint with s,v,a,j
        constr += [
            self._x[1, :] >= c_ti.v_long_min + eps,
            self._x[1, :] <= c_ti.v_long_max - eps,
        ]  # velocity
        constr += [
            self._x[2, :] >= c_ti.a_long_min + eps,
            self._x[2, :] <= c_ti.a_long_max - eps,
        ]  # acceleration

        if np.isfinite(c_ti.j_long_min):
            constr += [self._x[3, :] >= c_ti.j_long_min + eps]  # jerk
        if np.isfinite(c_ti.j_long_max):
            constr += [self._x[3, :] <= c_ti.j_long_max - eps]  # jerk

        # jerk_dot = c_ti.j_long_dot_max  # 2 * c_ti.a_long_max / np.power(self.dT, 2)
        constr += [
            self._u[:] >= c_ti.j_long_dot_min + eps,
            self._u[:] <= c_ti.j_long_dot_max - eps,
        ]

        # set up optimization problem
        self.prob = Problem(Minimize(cost), constr)
        assert self.prob.is_dcp(dpp=True)
        # LOGGER.debug(f"Problem is convex: {self.prob.is_dcp(dpp=True)}")

    def solve_optimization_problem(
        self, x_initial: QPLongState, x_des: QPLongDesired, c_long: LonConstraints
    ):
        """
        Plans a longitudinal trajectory for a given initial state and reference with respect to
        time-variant and invariant constraints
        :param x_initial: The initial state of the vehicle
        :param x_des: The desired state or list of states (goals)
        :param c_long: The time-variant longitudinal constraints
        :return: A longitudinal trajectory where the lateral component is set to zero
        """
        ################## assign parameter values ###################
        # cost
        self.x_desired_param.value = np.zeros(shape=self.x_desired_param.shape)
        self.u_desired_param.value = np.zeros(shape=self.u_desired_param.shape)
        for i, state in enumerate(x_des.states):
            self.x_desired_param.value[:, i] = [
                state.s,
                np.clip(state.v, self.c_ti.v_long_min, self.c_ti.v_long_max),
                np.clip(state.a, self.c_ti.a_long_min, self.c_ti.a_long_max),
                np.clip(state.j, self.c_ti.j_long_min, self.c_ti.j_long_max),
            ]
            if state.u is not None:
                self.u_desired_param.value[i] = state.u

        # ti constraints
        self.x_initial_param.value = x_initial.to_array()

        # tv constraints
        self.s_hard_min_param.value = c_long.s_hard_min
        self.s_hard_max_param.value = c_long.s_hard_max
        if self._slack_soft_pos:
            self.s_soft_min_param.value = c_long.s_soft_min
            self.s_soft_max_param.value = c_long.s_soft_max

        self.iss_A_param.value = np.zeros(shape=(self.num_dummy_iss_constr, 2))
        self.iss_b_param.value = np.ones(shape=(self.num_dummy_iss_constr,))
        if c_long.iss_A_sv is not None and c_long.iss_b is not None:
            num_iss_constr = c_long.iss_A_sv.shape[0]
            assert (
                num_iss_constr <= self.num_dummy_iss_constr
            ), f"iss constr parameter: set dummy number of constraints higher: {num_iss_constr}!"
            self.iss_A_param.value[:num_iss_constr, :] = c_long.iss_A_sv
            self.iss_b_param.value[:num_iss_constr] = c_long.iss_b

        # # use desired inputs as initial guess for the solver => doesn't really change the solutions
        # if self._x.value is not None: # (4, self.N+1)
        #     self._x.value[:, 0] = x_initial.to_array()
        #     self._x.value[:, 1:self.num_des+1] = np.array([s.to_array() for s in x_des.states]).T
        # if self._u.value is not None: # (1, self.N)
        #     self._u.value[:, :self.num_des] = np.array([s.u for s in x_des.states])

        ################## assign parameter values ###################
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
                    )  # True, mosek_params={"MSK_IPAR_NUM_THREADS": os.cpu_count()}) # "MSK_IPAR_INTPNT_MAX_ITERATIONS": 2,  {mosek.iparam.num_threads: 2, mosek.iparam.intpnt_multi_thread: mosek.onoffkey.off})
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
        if self.verbose and not self.prob.status == "infeasible":
            LOGGER.debug(
                "Created optimization with |x|=%s and |u|=%s",
                self._x.size,
                self._u.size,
            )
            if self._slack_soft_pos:
                LOGGER.debug(
                    "Soft Pos Slack variables = {}".format(
                        self._u[self.N : (self.N + self._n_s)].value.A.flatten()
                    )
                )
            if self._slack_acc:
                LOGGER.debug(
                    "Soft Acc Slack variables = {}".format(
                        self._u[
                            (self.N + self._n_s) : (self.N + self._n_s + 2)
                        ].value.A.flatten()
                    )
                )
            if self.slack:
                if self._n_c > 1:
                    LOGGER.debug(
                        "Hard Pos Slack variables = {}".format(
                            self._u[(self.N + self._n_s) :].value.A.flatten()
                        )
                    )
                else:
                    LOGGER.debug(
                        "Hard Pos Slack variable = {}".format(
                            self._u[(self.N + self._n_s + self._n_a)].value
                        )
                    )
            LOGGER.debug("Costs = {}".format(self.prob.value))

        ##########################
        # Create output trajectory
        ##########################
        if (
            self.prob.status == "optimal" and not solver_error
        ):  # self.prob.status is not updated if solver error happens
            trajectory = self.create_output_trajectory(x_initial)

            if self.verbose:
                sv_list = [[state.position[0], state.v] for state in trajectory.states]
                self.ax1.plot(*sv_list[0], "g*", label="optimal trajectory")
                for sv_i in sv_list:
                    self.ax1.plot(*sv_i, "g*")
                self.ax1.legend()
            return trajectory, self.prob.status, self.prob.value
        elif solver_error:
            trajectory = None
            return trajectory, "solver error", None
        else:
            trajectory = None
            return trajectory, "not optimal", None
        # self.opt_traj = trajectory
        # self.opt_status = self.prob.status

        # return trajectory, self.prob.status, self.prob.value

    def tv_constraints(self, c_long: LonConstraints):
        """
        Specify time-variant constraints.
        """
        constr = []

        # create all states of the problem along the horizon N
        for k in range(self.N):
            # state transition based on kinematic model
            constr += [
                self._x[:, k + 1] == self._A @ self._x[:, k] + self._B @ self._u[:, k]
            ]
            # position constraints
            if c_long.s_hard_min[k] != -np.inf:
                constr += [
                    self._x[0, k + 1]
                    >= c_long.s_hard_min[k] + self._qp_long_params.L_ENLARGE
                ]
            if c_long.s_hard_max[k] != np.inf:
                constr += [
                    self._x[0, k + 1]
                    <= c_long.s_hard_max[k] - self._qp_long_params.L_ENLARGE
                ]

            # consider soft position constraints including slack
            if self._slack_soft_pos:
                if c_long.s_soft_min[k] != -np.inf:
                    # position constraints
                    constr += [
                        self._x[0, k + 1] + self._u[:, self.N] >= c_long.s_soft_min[k]
                    ]
                if c_long.s_soft_max[k] != np.inf:
                    constr += [
                        self._x[0, k + 1] - self._u[:, self.N + 1]
                        <= c_long.s_soft_max[k]
                    ]

        # linear constraints of s and v derived from invariably safe set are only considered for
        # last time step
        # _x = [s,v,a,j]^T for one time step
        if c_long.iss_A_sv is not None and c_long.iss_b is not None:
            A_sv, b = c_long.iss_A_sv, c_long.iss_b
            tol_vec = np.ones_like(b) * 1e-6
            constr += [A_sv @ self._x[:2, self.N] - b <= tol_vec]

            if self.verbose:
                s_min = np.min(c_long.s_hard_min)
                s_max = np.max(c_long.s_hard_max)
                s = np.arange(s_min - 30, s_max + 30, 0.0001)

                # TODO use PPL to get the correct vertices and plot the polyhedron
                # c_long.iss_polyhedron_sv.draw(ax=self.ax1, edgecolor='orange', label=f"constr_sv_t{self.N}")

                polyhedron_drawing_vertices, _ = get_polyhedron_drawing_vertices(
                    c_long.iss_polyhedron_sv
                )
                polyhedron_drawing_vertices = np.vstack(
                    [polyhedron_drawing_vertices, polyhedron_drawing_vertices[0, :]]
                )
                self.ax1.plot(
                    polyhedron_drawing_vertices[:, 0],
                    polyhedron_drawing_vertices[:, 1],
                    "-",
                    color="orange",
                    label=f"constr_sv_t{self.N}",
                )

        return constr

    def ti_constraints(self, c_ti: TIConstraints, x_initial: QPLongState):
        """
        Set up time-invariant constraints.
        """
        eps = 1e-1  # to avoid constraint violation due to numerical errors
        constr = []
        constr += [
            self._x[0, :] >= x_initial.to_array()[0]
        ]  # long pos s (can not go backwards)
        constr += [
            self._x[1, :] >= c_ti.v_long_min + eps,
            self._x[1, :] <= c_ti.v_long_max - eps,
        ]  # velocity
        constr += [
            self._x[2, :] >= c_ti.a_long_min + eps,
            self._x[2, :] <= c_ti.a_long_max - eps,
        ]  # acceleration

        if np.isfinite(c_ti.j_long_min):
            constr += [self._x[3, :] >= c_ti.j_long_min + eps]  # jerk
        if np.isfinite(c_ti.j_long_max):
            constr += [self._x[3, :] <= c_ti.j_long_max - eps]  # jerk

        constr += [
            self._x[:, 0] == x_initial.to_array()[:]
        ]  # initial state constraint with s,v,a,j

        # jerk_dot = 1000.  # 2 * c_ti.a_long_max / np.power(self.dT, 2)
        constr += [
            self._u[:] >= c_ti.j_long_dot_min + eps,
            self._u[:] <= c_ti.j_long_dot_max - eps,
        ]

        return constr

    def cost_function(self, x_des: QPLongDesired, c_ti: TIConstraints):
        """
        Define cost function including reference.
        """
        cost = 0.0
        self.gap_act = cvxpy.Variable(self.N, nonneg=True)

        for k in range(self.N):
            if x_des is not None:
                try:
                    # state terms in cost function
                    if None not in [
                        x_des.states[k].s,
                        x_des.states[k].v,
                        x_des.states[k].a,
                        x_des.states[k].j,
                    ]:
                        x_desired = [
                            x_des.states[k].s,
                            np.clip(
                                x_des.states[k].v, c_ti.v_long_min, c_ti.v_long_max
                            ),
                            np.clip(
                                x_des.states[k].a, c_ti.a_long_min, c_ti.a_long_max
                            ),
                            np.clip(
                                x_des.states[k].j, c_ti.j_long_min, c_ti.j_long_max
                            ),
                        ]
                        # cost += quad_form(self._x[:, k + 1] - x_desired, self._Q)
                        cost += norm((self._x[:, k + 1] - x_desired) * self._Q, 1)
                    # control input terms in cost function
                    if x_des.states[k].u is not None:
                        u_desired = x_des.states[k].u
                    else:
                        u_desired = np.zeros(shape=self._u[:, k].shape)
                        cost += norm(abs(self._u[:, k] - u_desired) * self._R, 1)
                except IndexError:
                    continue

            if self.other_vehicle_state_list is not None:
                # svo cost for longitude

                # egoistic goal: reach the desired speed
                v_des = cvxpy.Constant(12.0)
                v_val = self._x[1, k + 1]

                r1_self = cvxpy.square(v_val - v_des)

                # prosocial goal: keep enough room for other cars
                gap_des = cvxpy.Constant(1.0)
                s_other = cvxpy.Constant(self.other_vehicle_state_list[k].position[0])
                s_ego = self._x[0, k + 1]

                self.distance_constraints += [
                    self.gap_act[k] >= (s_ego - s_other),
                    self.gap_act[k] >= (s_other - s_ego),
                ]
                gap_penalty = cvxpy.pos(gap_des - self.gap_act[k])
                self.svo = 1e-1 if self.svo == 0.0 else self.svo
                lambda_long = cvxpy.Constant(np.sin(self.svo) * 0.001)

                cos_svo = cvxpy.Constant(np.cos(self.svo))
                sin_svo = cvxpy.Constant(np.sin(self.svo))

                r2_other = lambda_long * cvxpy.square(gap_penalty)
                cost += cos_svo * r1_self + r2_other

            else:
                safe_distance_weight = 0.5
                # svo cost for longitude
                v_des = 10.0
                v_val = self._x[1, k + 1]
                # egoistic goal: reach the desired speed
                r1_self = (v_val - v_des) ** 2
                # prosocial goal: keep enough room for other cars
                r2_other = 1.0 * safe_distance_weight

                cost += np.cos(self.svo) * r1_self - np.sin(self.svo) * r2_other

        # penalize slack variables
        if self.slack:
            raise NotImplementedError  # TODO: slack costs from Christian's code are missing here!!!

        return cost

    def create_output_trajectory(self, x_initial):
        """
        Generates output trajectory.
        """
        traj = list()
        for k in range(self.N + 1):
            traj.append(
                TrajPoint(
                    t=x_initial.t + self.dT * k,
                    x=self._x[0, k].value,
                    v=self._x[1, k].value,
                    a=self._x[2, k].value,
                    j=self._x[3, k].value,
                    y=0.0,
                    theta=0.0,
                )
            )
        traj = Trajectory(traj, TrajectoryType.CARTESIAN)
        traj._u_lon = np.transpose(self._u.value.flatten())[: self.N]
        return traj
