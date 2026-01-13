import datetime
import logging
import math
from decimal import Decimal
from typing import Dict, List, Tuple, Union

import cvxpy
import matplotlib.pyplot as plt
import numpy as np
from commonroad.common.util import make_valid_orientation, subtract_orientations
from commonroad.planning.planning_problem import PlanningProblem
from commonroad.scenario.scenario import Scenario
from commonroad.scenario.state import CustomState, InitialState, State

# commonroad-io
from commonroad.scenario.trajectory import State
from commonroad.scenario.trajectory import Trajectory as CRTrajectory

from qp_planner.configuration import (
    LinearVehicleModel,
    PlanningConfigurationVehicle,
    ReferencePoint,
)

# trajectory planning tools
from qp_planner.constraints import (
    LatConstraints,
    LonConstraints,
    TIConstraints,
    TVConstraints,
)
from qp_planner.initialization import compute_initial_state, convert_pos_curvilinear
from qp_planner.qp_lat_planner import (
    QPLatDesired,
    QPLatPARAMS,
    QPLatPlanner,
    QPLatReference,
    QPLatState,
)
from qp_planner.qp_long_planner import (
    QPLongDesired,
    QPLongPARAMS,
    QPLongPlanner,
    QPLongState,
)
from qp_planner.trajectory import Trajectory, TrajectoryType, TrajPoint

LOGGER = logging.getLogger(__name__)


class LongitudinalTrajectoryPlanningError(RuntimeError):
    """
    Error is raised when something goes wrong during the longitudinal planning.
    """

    def __init__(self, message: str = ""):
        self.message = message


class LateralTrajectoryPlanningError(RuntimeError):
    """
    Error is raised when something goes wrong during the lateral planning.
    """

    def __init__(self, message: str = ""):
        self.message = message


class QPPlanner:
    """
    __init__: set vehicle-relevant parameters and planning steps
    reset: set scenario-relevant parameters: dt
    plan: set planning-relevant parameters: initial state, desired velocity
    """

    def __init__(
        self,
        svo,
        vehicle_configuration: PlanningConfigurationVehicle,
        num_planning_steps: int,
        num_des: Union[int, None] = None,
        qp_long_parameters: Union[Dict, None] = None,
        qp_lat_parameters: Union[Dict, None] = None,
        slack_usage: bool = False,
        verbose: bool = True,
        vehicle_model: LinearVehicleModel = LinearVehicleModel.QP_VEHICLE_MODEL,
        logger_level=logging.DEBUG,
        failsafe: bool = False,
        parameterization: bool = False,
        num_threads: int = 1,
        solvers: List[str] = None,
    ):

        LOGGER.setLevel(logger_level)
        self.logger_level = logger_level

        self._vehicle_model = vehicle_model
        self.vehicle_configuration = vehicle_configuration

        # if vehicle_configuration.reference_point != ReferencePoint.REAR:
        # raise ValueError('<QPPlanner>: Reference point must be rear axis!')

        self.slack_usage = slack_usage
        self.verbose = verbose
        self.num_threads = num_threads

        self.time_invariant_constraints = self._set_time_invariant_constraints(
            vehicle_configuration
        )

        if qp_long_parameters is not None:
            self.qp_long_params = self._set_qp_longitudinal_parameters(
                qp_long_parameters
            )
        else:
            self.qp_long_params = QPLongPARAMS()

        if qp_lat_parameters is not None:
            self.qp_lat_params = self._set_qp_lateral_parameters(qp_lat_parameters)
        else:
            self.qp_lat_params = QPLatPARAMS()

        # if no solvers provided: create default solver list
        if solvers is None:
            solvers = ["OSQP", "MOSEK", "GUROBI"]

        self.set_planning_step(num_planning_steps)
        self.svo = svo
        self.num_des = num_des
        self.lon_planner = QPLongPlanner(
            self.svo,
            self.N,
            self.time_invariant_constraints,
            num_des=num_des,
            slack=False,
            verbose=self.verbose,
            qp_long_params=self.qp_long_params,
            logger_level=self.logger_level,
            parameterization=parameterization,
            num_threads=num_threads,
            solvers=solvers,
        )
        self.lat_planner = QPLatPlanner(
            self.svo,
            self.N,
            self.vehicle_configuration.wheelbase,
            self.time_invariant_constraints,
            num_des=num_des,
            slack=self.slack_usage,
            verbose=self.verbose,
            qp_lat_params=self.qp_lat_params,
            vehicle_model=self._vehicle_model,
            logger_level=self.logger_level,
            failsafe=failsafe,
            parameterization=parameterization,
            num_threads=num_threads,
            solvers=solvers,
        )

    def reset(self, scenario: Scenario):
        self.scenario = scenario
        if not hasattr(scenario, "dt"):
            self.dt = 0.1  # default time step
            LOGGER.warning(f"Default time step is set: {self.dt}")
        else:
            self.dt = scenario.dt

        self.lon_planner.reset(self.dt)
        self.lat_planner.reset(self.dt)

    @staticmethod
    def desired_speed_from_planning_problem(planning_problem: PlanningProblem):
        if planning_problem.goal.state_list:
            if hasattr(planning_problem.goal.state_list[0], "velocity"):
                return planning_problem.goal.state_list[0].velocity.end
        return None

    def set_initial_state(self, initial_state: Union[State, TrajPoint]):
        # set planning initial state
        if isinstance(initial_state, State):
            self.initial_state = compute_initial_state(
                initial_state, self.vehicle_configuration
            )
        elif isinstance(initial_state, TrajPoint):
            self.initial_state = initial_state
        else:
            raise NotImplementedError(
                f"<QPPlanner/__init__>: Initial state must be of type {type(State)} or "
                f"of type {type(TrajPoint)}. Got type {type(initial_state)}."
            )

    def set_desired_velocity(self, desired_velocity: Union[float, None]):
        if desired_velocity is not None:
            self.vehicle_configuration.desired_speed = desired_velocity
        else:
            self.vehicle_configuration.desired_speed = self.initial_state.v

    def set_planning_step(self, num_planning_steps: int):
        # cannot use time horizon to set planning steps since dt could change between scenarios
        # if Decimal(str(time_horizon)) % Decimal(str(self.dt)) != Decimal('0.0'):
        #     raise ValueError('<QPPlanner>: the given time step {} is inapproparite,'
        #                      'since time horizon is {}.'.format(self.dt, time_horizon))

        self.N = num_planning_steps  # round(time_horizon / self.dt)

    def step(
        self,
        initial_state: Union[State, TrajPoint],
        desired_velocity: Union[float, None] = None,
    ):
        self.set_initial_state(initial_state)
        self.set_desired_velocity(desired_velocity)

    def plan_trajectories(
        self,
        initial_state: Union[State, TrajPoint],
        c_tv: TVConstraints,
        lon_traj_des: QPLongDesired,
        lat_traj_des: QPLatDesired = None,
        desired_velocity: Union[float, None] = None,
    ):
        assert c_tv is not None, "Given constraints is not defined"

        self.step(initial_state, desired_velocity)

        LOGGER.debug("\t\t Longitudinal optimization")
        traj_lon, status = self.longitudinal_trajectory_planning(c_tv.lon, lon_traj_des)
        if status is not "optimal":
            raise LongitudinalTrajectoryPlanningError(
                f"<QPPlanner/_longitudinal_trajectory_planning> "
                f"failed, status: {status}"
            )

        LOGGER.debug("\t\t Lateral optimization")
        trajectory, status = self.lateral_trajectory_planning(
            traj_lon, c_tv.lat, lat_traj_des
        )
        if "optimal" not in status:
            raise LateralTrajectoryPlanningError(
                f"<QPPlanner/_lateral_trajectory_planning> failed, " f"status: {status}"
            )

        return trajectory

    @classmethod
    def _set_time_invariant_constraints(cls, configuration) -> TIConstraints:
        time_invariant_constraints = TIConstraints(configuration)
        return time_invariant_constraints

    @classmethod
    def _set_qp_longitudinal_parameters(cls, qp_long_parameters: Dict) -> QPLongPARAMS:
        qp_long_params = QPLongPARAMS()
        qp_long_params.W_S = qp_long_parameters["W_S"]
        qp_long_params.W_V = qp_long_parameters["W_V"]
        qp_long_params.W_A = qp_long_parameters["W_A"]
        qp_long_params.W_J = qp_long_parameters["W_J"]
        qp_long_params.W_U = qp_long_parameters["W_U"]
        qp_long_params.W_S_Q = qp_long_parameters["W_S_Q"]
        qp_long_params.W_S_L = qp_long_parameters["W_S_L"]
        qp_long_params.W_S_C_Q = qp_long_parameters["W_C_Q"]
        qp_long_params.W_S_C_L = qp_long_parameters["W_C_L"]
        qp_long_params.W_S_A_L = qp_long_parameters["W_S_A_L"]
        qp_long_params.W_S_A_U = qp_long_parameters["W_S_A_U"]
        qp_long_params.L_ENLARGE = qp_long_parameters["L_ENLARGE"]
        return qp_long_params

    @classmethod
    def _set_qp_lateral_parameters(cls, qp_lat_parameters: Dict) -> QPLatPARAMS:
        qp_lat_params = QPLatPARAMS()
        qp_lat_params.W_D = qp_lat_parameters["W_D"]
        qp_lat_params.W_THETA = qp_lat_parameters["W_THETA"]
        qp_lat_params.W_KAPPA = qp_lat_parameters["W_KAPPA"]
        qp_lat_params.W_D_N = qp_lat_parameters["W_D_N"]
        qp_lat_params.W_THETA_N = qp_lat_parameters["W_THETA_N"]
        qp_lat_params.W_KAPPA_N = qp_lat_parameters["W_KAPPA_N"]
        qp_lat_params.W_KAPPA_DOT = qp_lat_parameters["W_KAPPA_DOT"]
        qp_lat_params.W_U = qp_lat_parameters["W_U"]
        qp_lat_params.W_SLACK_L = qp_lat_parameters["W_SLACK_L"]
        qp_lat_params.W_SLACK_Q = qp_lat_parameters["W_SLACK_Q"]
        qp_lat_params.KAPPA_DOT_MIN = qp_lat_parameters["KAPPA_DOT_MIN"]
        qp_lat_params.KAPPA_DOT_MAX = qp_lat_parameters["KAPPA_DOT_MAX"]
        qp_lat_params.KAPPA_DOT_DOT_MIN = qp_lat_parameters["KAPPA_DOT_DOT_MIN"]
        qp_lat_params.KAPPA_DOT_DOT_MAX = qp_lat_parameters["KAPPA_DOT_DOT_MAX"]
        qp_lat_params.KAPPA_MAX = qp_lat_parameters["KAPPA_MAX"]
        return qp_lat_params

    def transform_trajectory_to_cartesian_coordinates(
        self, trajectory: Trajectory, ignore_out_of_projection_points=False
    ):
        cartesian_traj_points = list()
        for state in trajectory.states:
            try:
                cart_pos = self.vehicle_configuration.CLCS.convert_to_cartesian_coords(
                    state.position[0], state.position[1]
                )
            except ValueError as e:
                if (
                    "Coordinate outside of projection domain" in str(e)
                    and ignore_out_of_projection_points
                ):
                    break
                else:
                    raise e
            cartesian_traj_points.append(
                TrajPoint(
                    t=state.t,
                    x=cart_pos[0],
                    y=cart_pos[1],
                    theta=state.orientation,
                    v=state.v,
                    a=state.a,
                    kappa=state.kappa,
                    kappa_dot=state.kappa_dot,
                    j=state.j,
                    lane=state.lane,
                )
            )

        traj = Trajectory(cartesian_traj_points, TrajectoryType.CARTESIAN)

        traj._u_lon = trajectory.u_lon
        traj._u_lat = trajectory.u_lat

        return traj

    def transform_cr_trajectory_to_qp_desired_states(
        self, intended_trajectory: List[State], intended_inputs=None
    ) -> Tuple[QPLongDesired, QPLatDesired]:

        d_ref, s_ref = list(), list()
        for state in intended_trajectory:
            pos = convert_pos_curvilinear(state, self.vehicle_configuration)
            if not hasattr(state, "acceleration"):
                state.acceleration = 0.0
            if not hasattr(state, "jerk"):
                state.jerk = 0.0
            if not hasattr(state, "slip_angle"):
                state.slip_angle = 0.0
            if not hasattr(state, "yaw_rate"):
                state.yaw_rate = 0.0

            # state.velocity_z = u_input[0]
            # state.roll_rate = u_input[1]
            if hasattr(state, "velocity_z"):
                # TODO: use velocity_z to store jerk_dot, change after updating to new State in cr-io
                s_ref.append(
                    QPLongState(
                        s=pos[0],
                        v=state.velocity,
                        a=state.acceleration,
                        j=state.jerk,
                        t=state.time_step * self.dt,
                        u=state.velocity_z,
                    )
                )
            else:
                s_ref.append(
                    QPLongState(
                        s=pos[0],
                        v=state.velocity,
                        a=state.acceleration,
                        j=state.jerk,
                        t=state.time_step * self.dt,
                    )
                )
            if hasattr(state, "roll_rate"):
                # TODO: use roll_rate to store kappa_dot_dot, change after updating to new State in cr-io
                d_ref.append(
                    QPLatState(
                        d=pos[1],
                        theta=state.orientation,
                        kappa=state.slip_angle,
                        kappa_dot=state.yaw_rate,
                        t=state.time_step * self.dt,
                        s=pos[0],
                        v=state.velocity,
                        a=state.acceleration,
                        j=state.jerk,
                        u_lon=state.velocity_z,
                        u_lat=state.roll_rate,
                    )
                )
            else:
                d_ref.append(
                    QPLatState(
                        d=pos[1],
                        theta=state.orientation,
                        kappa=state.slip_angle,
                        kappa_dot=state.yaw_rate,
                        t=state.time_step * self.dt,
                        s=pos[0],
                        v=state.velocity,
                        a=state.acceleration,
                        j=state.jerk,
                    )
                )

        return QPLongDesired(s_ref), QPLatDesired(d_ref)

    def longitudinal_trajectory_planning(
        self, c_long: LonConstraints, x_des: QPLongDesired, time_step=None
    ):
        ##############################
        # Plan longitudinal trajectory
        ##############################

        # initial state s,v,a,j,t
        if isinstance(self.initial_state, TrajPoint):
            x_init = QPLongState(
                self.initial_state.position[0],
                self.initial_state.v,
                self.initial_state.a,
                self.initial_state.j,
                t=0.0,
            )
        else:
            raise ValueError(
                "<QPPlanner/_longitudinal_trajectory_planning>: Initial state must be of type {} or "
                "of type {}. Got type {}.".format(
                    type(State), type(TrajPoint), type(self.initial_state)
                )
            )

        traj, status = self.lon_planner.plan(x_init, x_des, c_long)

        if status == "optimal":
            if self.verbose:
                LOGGER.debug("x_init: {}".format(x_init))
                for i, s in enumerate(traj.cartesian_ptsX()[1:]):
                    LOGGER.debug(
                        "\t\t\t Longitudinal constraints: time step= {}, s = {}, s_min = {}, s_max = {}".format(
                            i + 1, s, c_long.s_hard_min[i], c_long.s_hard_max[i]
                        )
                    )
        else:
            if self.verbose:
                LOGGER.warning("x_init: {}".format(x_init))
                for i, s in enumerate(c_long.s_hard_min):
                    LOGGER.warning(
                        "\t\t\t Longitudinal constraints: time step= {}, s_min = {}, s_max = {}".format(
                            i + 1, c_long.s_hard_min[i], c_long.s_hard_max[i]
                        )
                    )

        if status != "optimal" and self.verbose:
            # plot state variables
            LOGGER.warning("\t\t\t Lon state: {}".format(x_init))

            s_list = (
                x_init.s
                + x_init.v * self.dt * (np.array(range(c_long.N)) + 1)
                + 0.5 * x_init.a * ((np.array(range(self.N)) + 1) * self.dt) ** 2
                + (1 / 6) * x_init.j * ((np.array(range(self.N)) + 1) * self.dt) ** 3
            )

            v_list = (
                x_init.v
                + x_init.a * ((np.array(range(self.N)) + 1) * self.dt)
                + 0.5 * x_init.j * ((np.array(range(self.N)) + 1) * self.dt) ** 2
            )

            self.lon_planner.ax1.plot(
                s_list, v_list, "*m", linewidth=5, label="propagated states", zorder=38
            )

            if self.verbose:
                self.lon_planner.ax1.set_xlabel("s position[m]")
                self.lon_planner.ax1.set_ylabel("v velocity[m/s]")
                self.lon_planner.ax1.plot(
                    x_init.s,
                    x_init.v,
                    "*",
                    label="initial state",
                    zorder=80,
                    color="black",
                )

                ref_sv = np.array([[state.s, state.v] for state in x_des.states])
                self.lon_planner.ax1.plot(
                    ref_sv[:, 0],
                    ref_sv[:, 1],
                    "*b",
                    linewidth=5,
                    label="reference",
                    zorder=38,
                )

                x0 = np.array([x_init.s, x_init.v, x_init.a, x_init.j])

                # system matrices for double integrator
                A = np.array([[1, self.lon_planner.dT], [0, 1]])

                B = np.array(
                    [[(self.lon_planner.dT**2.0) / 2.0], [self.lon_planner.dT]]
                )

                # full braking
                x_max_brake = [x0]
                xk = x0[:2]
                for idx in range(self.N):
                    xkp1 = A @ xk + B[:, 0] * -self.vehicle_configuration.a_lon_max
                    xkp1[1] = np.clip(
                        xkp1[1],
                        self.vehicle_configuration.v_lon_min,
                        self.vehicle_configuration.v_lon_max,
                    )
                    x_max_brake.append(xkp1)
                    xk = xkp1

                # full acceleration
                x_max_acc = [x0]
                xk = x0[:2]
                for idx in range(self.N):
                    xkp1 = A @ xk + B[:, 0] * self.vehicle_configuration.a_lon_max
                    xkp1[1] = np.clip(
                        xkp1[1],
                        self.vehicle_configuration.v_lon_min,
                        self.vehicle_configuration.v_lon_max,
                    )

                    x_max_acc.append(xkp1)
                    xk = xkp1

                sv_min = np.array([[state[0], state[1]] for state in x_max_brake])
                sv_max = np.array([[state[0], state[1]] for state in x_max_acc])

                self.lon_planner.ax1.plot(
                    sv_min[:, 0],
                    sv_min[:, 1],
                    "*r",
                    linewidth=5,
                    label="full brake",
                    zorder=39,
                )
                self.lon_planner.ax1.plot(
                    sv_max[:, 0],
                    sv_max[:, 1],
                    "*c",
                    linewidth=5,
                    label="full accel",
                    zorder=39,
                )

                s_constraints = np.vstack([c_long.s_hard_min, c_long.s_hard_max]).T
                for idx, (s_constr, v) in enumerate(zip(s_constraints, sv_min[1:, 1])):
                    print(
                        f"time_step={idx + 1}, s_min={c_long.s_hard_min[idx]}, s_max={c_long.s_hard_max[idx]}, "
                        f"s_acc={sv_max[idx + 1, 0]}, s_brake={sv_min[idx + 1, 0]}, s_ref={ref_sv[idx, 0]}"
                    )
                    self.lon_planner.ax1.plot(
                        s_constr,
                        [v, v],
                        "-",
                        color=f"{(idx % 10) / 10.:.1f}",  # "o--
                        label=f"constr_s_t{idx + 1}",
                    )

                self.lon_planner.ax1.legend()
                self.lon_planner.ax1.autoscale()
                plt.title(status)
                plt.savefig(
                    f"{self.scenario.scenario_id}_longitudinal_{datetime.datetime.now()}_{time_step}.png"
                )
            # plt.title("longitudinal")
            # plt.show(block=False)

        return traj, status

    def lateral_trajectory_planning(
        self,
        longitudinal_trajectory: Trajectory,
        c_lat: LatConstraints,
        x_des: QPLatDesired = None,
        failsafe=False,
    ):
        #########################
        # Plan lateral trajectory
        #########################
        # TODO: remove if condition
        if isinstance(self.initial_state, TrajPoint):
            x_init = QPLatState(
                d=self.initial_state.position[1],
                theta=self.initial_state.orientation,
                kappa=self.initial_state.kappa,
                kappa_dot=self.initial_state.kappa_dot,
                t=0.0,
                s=longitudinal_trajectory.states[0].position[0],
                v=longitudinal_trajectory.states[0].v,
                a=longitudinal_trajectory.states[0].a,
                j=longitudinal_trajectory.states[0].j,
                u_lon=longitudinal_trajectory.u_lon,
            )
        else:
            raise ValueError(
                "<QPPlanner/_longitudinal_trajectory_planning>: Initial state must be of type {} or "
                "of type {}. Got type {}.".format(
                    type(State), type(TrajPoint), type(self.initial_state)
                )
            )

        x_ref = QPLatReference.construct_from_lon_traj_and_reference(
            longitudinal_trajectory,
            self.vehicle_configuration.CLCS,
            self.time_invariant_constraints,
        )

        # plan trajectory
        traj_lat, status = self.lat_planner.plan(x_init, x_ref, c_lat, x_des)

        if status != "optimal" and self.verbose:
            for s in longitudinal_trajectory.states:
                LOGGER.warning("\t\t\t Lon state: {}".format(s))
            LOGGER.warning("Lat state: {} \n".format(x_init))
            for s in x_ref.reference:
                LOGGER.warning("\t\t\t Ref state: {}".format(s))

            if self.verbose:
                from qp_planner.utils import validate_orientation

                self.lat_planner.ax1.set_xlabel("s position[m]")
                self.lat_planner.ax1.set_ylabel("d position[m]")
                self.lat_planner.ax1.plot(
                    x_init.s, x_init.d, "*", label="initial state", zorder=60
                )

                if True:  # x_des:
                    # position plot
                    # ref_sd = np.array([[state.s, state.d] for state in x_des.states])
                    ref_sd = np.array([[0.0, 0.0] for _ in range(self.N)])
                    self.lat_planner.ax1.plot(
                        ref_sd[:, 0], ref_sd[:, 1], "+r:", label="x_des_rear", zorder=38
                    )

                    if traj_lat is not None:
                        opt_traj_sd = np.array(
                            [state.position for state in traj_lat.states]
                        )
                        self.lat_planner.ax1.plot(
                            opt_traj_sd[:, 0],
                            opt_traj_sd[:, 1],
                            "g*-.",
                            label="x_opt",
                            zorder=39,
                        )

                    self.lat_planner.ax1.plot(
                        ref_sd[:, 0],
                        c_lat.d_hard_min[:, 0],
                        "b+--",
                        label="d_hard_min_rear",
                        zorder=38,
                    )
                    self.lat_planner.ax1.plot(
                        ref_sd[:, 0],
                        c_lat.d_hard_max[:, 0],
                        "k+--",
                        label="d_hard_max_rear",
                        zorder=38,
                    )

                    offset = 4.0
                    self.lat_planner.ax1.plot(
                        ref_sd[:, 0],
                        c_lat.d_hard_max[:, 0] + offset,
                        "k+--",
                        label=f"d_hard_max_rear_offset_{offset}",
                        zorder=38,
                    )
                    self.lat_planner.ax1.plot(
                        ref_sd[:, 0],
                        c_lat.d_hard_max[:, 1] + offset,
                        "+--",
                        label=f"d_hard_max_center_offset_{offset}",
                        zorder=38,
                    )
                    self.lat_planner.ax1.plot(
                        ref_sd[:, 0],
                        c_lat.d_hard_max[:, 2] + offset,
                        "+--",
                        label=f"d_hard_max_front_offset_{offset}",
                        zorder=38,
                    )
                    # # TODO: plot for centers of other two circles
                    # theta_delta = []
                    # for desired_state, reference in zip(x_des.states, x_ref.reference):
                    #     theta_delta.append(validate_orientation(desired_state.theta - reference.theta))

                    # offset = -4.
                    # # ref_d_center = ref_sd[:, 1] + 0.5 * self.vehicle_configuration.wheelbase * np.array(theta_delta)
                    # lat_planner.ax1.plot(ref_sd[:,
                    #                      0], ref_d_center + offset, '+:', label=f"x_des_center_offset_{offset}", zorder=38)
                    # lat_planner.ax1.plot(ref_sd[:, 0], c_lat.d_hard_min[:,
                    #                                    1] + offset, '+--', label=f"d_hard_min_center_offset_{offset}", zorder=38)
                    # lat_planner.ax1.plot(ref_sd[:, 0], c_lat.d_hard_max[:,
                    #                                    1] + offset, '+--', label=f"d_hard_max_center_offset_{offset}", zorder=38)
                    #
                    # offset = -8.
                    # ref_d_front = ref_sd[:, 1] + self.vehicle_configuration.wheelbase * np.array(theta_delta)
                    # lat_planner.ax1.plot(ref_sd[:,
                    #                      0], ref_d_front + offset, '+:', label=f"x_des_front_offset_{offset}", zorder=38)
                    # lat_planner.ax1.plot(ref_sd[:, 0], c_lat.d_hard_min[:,
                    #                                    2] + offset, '+--', label=f"d_hard_min_front_offset_{offset}", zorder=38)
                    # lat_planner.ax1.plot(ref_sd[:, 0], c_lat.d_hard_max[:,
                    #                                    2] + offset, '+--', label=f"d_hard_max_front_offset_{offset}", zorder=38)

                    y_lim_min, y_lim_max = min(c_lat.d_hard_min[:, 0]), max(
                        c_lat.d_hard_max[:, 0]
                    )

                    if c_lat.iss_d_min is not None:
                        self.lat_planner.ax1.plot(
                            ref_sd[-1, 0],
                            c_lat.iss_d_min,
                            "b*--",
                            label="iss_d_min",
                            zorder=38,
                        )
                        y_lim_min = min([y_lim_min, c_lat.iss_d_min])
                    if c_lat.iss_d_max is not None:
                        self.lat_planner.ax1.plot(
                            ref_sd[-1, 0],
                            c_lat.iss_d_max,
                            "k*--",
                            label="iss_d_max",
                            zorder=38,
                        )
                        y_lim_max = max([y_lim_max, c_lat.iss_d_max])

                    self.lat_planner.ax1.legend(loc="lower left")
                    self.lat_planner.ax1.set_xlim([x_init.s - 10, x_init.s + 10])
                    self.lat_planner.ax1.set_ylim([y_lim_min - 10.0, y_lim_max + 5.0])

                    # # kappa
                    # ax2 = lat_planner.fig.add_subplot(3, 1, 2)
                    # ax2.set_aspect('equal')
                    # desired_kappa = [state.kappa for state in x_des.states]
                    # ax2.plot(list(range(5)), desired_kappa, 'k*--', label="desired_kappa")
                    # ax2.plot(list(range(5)), [self.time_invariant_constraints.kappa_max] * 5, 'b+--', label="kappa_max")
                    # ax2.plot(list(range(5)), lat_planner.tmp_kappa_lim, "g+--", label="kappa_max_tv")
                    # ax2.set_ylim([np.min(desired_kappa) - 0.5, self.time_invariant_constraints.kappa_max + 0.5])
                    # ax2.legend()

                    # # kappa_dot
                    # ax3 = lat_planner.fig.add_subplot(3, 1, 3)
                    # ax3.set_aspect('equal')
                    # ax3.plot(list(range(5)), [state.kappa_dot for state in x_des.states], 'k*--', label="desired_kappa_dot")
                    # ax3.plot(list(range(5)), [
                    #                              self.time_invariant_constraints.kappa_dot_max] * 5, 'b+--', label="kappa_dot_max")
                    # ax3.plot(list(range(5)), [
                    #                              self.time_invariant_constraints.kappa_dot_min] * 5, 'r+--', label="kappa_dot_min")
                    # ax3.set_ylim([self.time_invariant_constraints.kappa_dot_min - 0.5,
                    #               self.time_invariant_constraints.kappa_dot_max + 0.5])
                    # ax3.legend()

                    # plt.show(block=False)
                    plt.title(status)
                    plt.savefig(
                        f"{self.scenario.scenario_id}_lateral_{datetime.datetime.now()}.png"
                    )

        return traj_lat, status

    def planning_cost(self) -> float:
        """
        Returns cost of the longitudinal and lateral planner, if they are present, -1.0 otherwise.

        :return: cost of the longitudinal and lateral planner
        """
        if self.lon_planner.cost < 0.0 or self.lat_planner.cost < 0.0:
            return -1.0

        return self.lon_planner.cost + self.lat_planner.cost

    def convert_to_cartesian_cr_ks_trajectory(self, trajectory: Trajectory, CLCS):
        """
        Converts the current trajectory to a CommonRoad trajectory
        :return: CommonRoad trajectory object
        """

        def convert_curvature_to_angle(kappa: float, wheelbase: float = 2.471) -> float:
            # TODO: remove after fix vehicle model in qp planner
            # tan(steering angle) = wheelbase/radius = wheelbase * kappa
            return np.arctan(wheelbase * kappa)
            # if kappa > 0 or kappa < 0:
            #     steering_angle = np.arctan(wheelbase * kappa)
            # else:
            #     steering_angle = 0.0
            # return steering_angle

        wheelbase = self.vehicle_configuration.wheelbase

        state_list = []
        # transform every trajectory point
        for p in trajectory.states:
            # convert rear ref point to center point
            x, y = CLCS.convert_to_cartesian_coords(p.position[0], p.position[1])
            if self.vehicle_configuration.reference_point == ReferencePoint.REAR:
                x, y = [x, y] + self.vehicle_configuration.wb_ra * np.array(
                    [np.cos(p.orientation), np.sin(p.orientation)]
                )

            # PM model
            # state_values = dict()
            # state_values['position'] = np.array(x, y)
            # state_values['velocity'] = float(p.v * np.cos(p.orientation))
            # state_values['velocity_y'] = float(p.v * np.sin(p.orientation))
            # state_values['acceleration'] = float(p.a * np.cos(p.orientation))
            # state_values['acceleration_y'] = float(p.a * np.sin(p.orientation))
            # state_values['orientation'] = float(p.orientation)
            # state_values['time_step'] = int(round(p.t / dT))

            # KS model
            kwarg = {
                "position": np.array([x, y]),
                "steering_angle": convert_curvature_to_angle(
                    p.kappa, wheelbase=wheelbase
                ),
                "velocity": float(p.v),
                "orientation": make_valid_orientation(float(p.orientation)),
                "acceleration": float(p.a),
                "yaw_rate": float(p.kappa * p.v),
                "time_step": int(round(p.t / self.dt)),
            }
            state_list.append(CustomState(**kwarg))

        return CRTrajectory(state_list[0].time_step, state_list)
