import logging
import math

import casadi as ca
import numpy as np
from commonroad.scenario.scenario import Scenario
from commonroad.scenario.state import CustomState, State

from configurations.configuration import Configuration
from driving_game.player import Player
from qp_planner.constraints import LatConstraints, LonConstraints, TVConstraints
from qp_planner.initialization import set_up
from qp_planner.qp_long_planner import QPLongDesired, QPLongState
from qp_planner.qp_planner import QPPlanner
from qp_planner.trajectory import Trajectory
from utils.utilities import update_lanelet_assignment
from utils.vehicle_update import update_ego_vehicle

logger = logging.getLogger(__name__)


def two_dim_casadi(x, u):
    """
    2-d model
    :param x: states = [sPos, dPos, sVel, dVel]
    :param u: control input = [sAcc, dAcc]
    :return: function of point mass vehicle dynamic
    """
    return ca.vertcat(x[2], x[3], u[0], u[1])  # vs  # vd  # as  # ad


class TDIMOptPredictor:
    def __init__(
        self,
        svo_ego,
        svo_follower,
        main_vehicle: Player,
        ref_vehicle: Player,
        planning_problem_set=None,
        qp_planner_settings=None,
        scenario: Scenario = None,
        config: Configuration = None,
        initial_state: State = None,
        world=None,
        horizon=None,
        sample=True,
        ego_id=None,
    ):
        """
        :param planning_problem_set: planning problems of the current run (the ego's problem is used by the QP planner)
        :param qp_planner_settings: QP planner settings of the current run
        :param ego_id: id of the ego vehicle; the ego is planned with the QP planner, others with the NLP predictor
        """
        if ego_id is None:
            raise ValueError("TDIMOptPredictor needs the ego vehicle id (ego_id)")
        self.ego_id = ego_id
        self.svo_ego = svo_ego
        self.svo_follower = svo_follower
        self.qp_planner_settings = qp_planner_settings
        self.config = config
        self.sample = sample
        self.main_vehicle = main_vehicle
        self.ref_vehicle = ref_vehicle
        self.scenario = scenario
        self.planning_problem_set = planning_problem_set
        self.is_ego = self.main_vehicle.id == ego_id

        self.world = world
        self.initial_state = initial_state
        self.init_timestep = initial_state.time_step
        self.clcs = self.main_vehicle.vehicle.ref_path_lane.clcs
        self.a_max = self.config.vehicle.a_max
        self.lateral_safe_distance = config.game.lateral_safe_distance
        # todo: to configuration
        self.t_d = 0.4
        self.Q = np.diag([0.0, 0.0, 0.0, 0.0])
        self.R = np.diag([1, 1])
        self.rule_to_constraints = True

        if not hasattr(self.scenario, "dt"):
            self.dt = 0.1
        else:
            self.dt = self.scenario.dt

        if horizon is not None:
            self.horizon = horizon
        else:
            self.horizon = 20
        self.equal_constr = []
        self.inequal_constr = []
        self.opt_variables = None
        if not self.is_ego:
            self.lb_x_veh = [-ca.inf, -10, 0, -ca.inf]
            self.ub_x_veh = [ca.inf, 10, ca.inf, ca.inf]
            self.lb_u_veh = [-10, -2]
            self.ub_u_veh = [10, 2]
        else:
            self.lb_x_veh = None
            self.ub_x_veh = None
            self.lb_u_veh = None
            self.ub_u_veh = None
        # casadi problem
        self.num_states = 4
        self.num_controls = 2
        self.nr_var = int(
            self.num_states * (self.horizon + 1) + self.num_controls * self.horizon
        )
        self.lbx = None
        self.ubx = None
        self.w_courtesy = svo_follower
        self.cost_function_total = 0
        # parameters for ipopt solver
        self.opts_setting = {
            "ipopt.max_iter": 50,
            "ipopt.print_level": 0,
            "print_time": 0,
            "ipopt.acceptable_tol": 1e-1,
            "ipopt.acceptable_obj_change_tol": 1e-1,
        }

    def ref_vehicle_state_list(self):
        if self.ref_vehicle is None:
            return None
        if self.sample:
            return self.ref_vehicle.temp_act
        else:
            return self.scenario.obstacle_by_id(
                self.ref_vehicle.id
            ).prediction.trajectory.state_list

    def main_vehicle_state_list(self):
        if self.sample:
            return self.main_vehicle.temp_act
        else:
            return self.scenario.obstacle_by_id(
                self.main_vehicle.id
            ).prediction.trajectory.state_list

    def update_svo(self, svo):
        self.w_courtesy = svo
        self.cost_function_total = 0
        self.define_cost_function(self.states, self.controls, self.X, self.U)
        self.nlp_prob["f"] = self.cost_function_total

    def cost_function_v(self, states, inputs):
        # cost function for a single vehicle
        # return states.T @ self.Q @ states + inputs.T @ self.R @ inputs
        middle_state = ca.mtimes(self.Q, states)  # (1×4 4x4 4x1)
        cost_state = ca.dot(states, middle_state)
        middle_input = ca.mtimes(self.R, inputs)
        cost_input = ca.dot(inputs, middle_input)  # (1×2 2x2 2x1)

        return cost_state + cost_input

    # def cost_function_vehicle(self, states_v1, inputs_v1, horizon):
    #     # states: num * horizon
    #     states_v1 = states_v1[:, horizon]
    #     cost = np.trace(states_v1.T @ self.Q @ states_v1 + inputs_v1.T @ self.R @ inputs_v1)
    #     return cost

    def dynamic_constraints(self, states, inputs, f, horizon):
        g = []
        if self.is_ego:
            return g
        delta_t = self.config.planning.dt
        for i in range(horizon):
            x_next = f(states[:, i], inputs[:, i]) * delta_t + states[:, i]
            g.append(states[:, i + 1] - x_next)
        return g

    def safe_distance(self, X, t):
        """
        ego as reference vehicle
        obs as main vehicle
        """
        if self.ref_vehicle is None:
            return 0
        if self.ref_vehicle.temp_act is None or t >= len(self.ref_vehicle.temp_act):
            # if no trajectory or out of range => no constraint
            return 0
        # make sure x_v1 in the front
        v_ref = self.ref_vehicle_state_list()[t].velocity
        pos_ref = self.ref_vehicle_state_list()[t].position
        s_ref = self.ref_vehicle.curv_sys.convert_to_curvilinear_coords(*pos_ref)[0]

        s_main = X[0]
        v_main = X[2]
        s_safe = (
            -(v_ref**2) / (2 * self.a_max)
            + v_main**2 / (2 * self.a_max)
            + v_main * self.t_d
        )

        s_actual = s_ref - s_main
        # start to consider the cut in vehicle since the lane change starts
        slack = s_actual - s_safe

        slack = ca.if_else(s_ref >= s_main, slack, 0)

        return slack

    def define_state_variables_and_dynamic(self):
        """
        for obs use 2d casadi
        for ego use qp-planner, keep interfaces consistent
        """
        # set states variables
        if self.is_ego:
            # for ego vehicle: qp planner
            states = ca.SX.sym("X_ego_dummy", 4, self.horizon + 1)
            controls = ca.SX.sym("U_ego_dummy", 2, self.horizon)
            f = ca.Function("f_ego_dummy", [], [ca.DM.zeros(4, 1)])
            return states, controls, f
        else:
            # for other players: 2D model
            s = ca.SX.sym("s")
            d = ca.SX.sym("d")
            vs = ca.SX.sym("vs")
            vd = ca.SX.sym("vd")
            states = ca.vertcat(s, d, vs, vd)

            # set control variables
            as_ = ca.SX.sym("as")
            ad_ = ca.SX.sym("ad")

            controls = ca.vertcat(as_, ad_)
            rhs = two_dim_casadi(states, controls)
            f = ca.Function(
                "f", [states, controls], [rhs], ["state", "control"], ["rhs"]
            )
            return states, controls, f

    def define_opt_variables(self):
        if self.is_ego:
            X = ca.SX.sym("X_ego_dummy", 4, self.horizon + 1)
            U = ca.SX.sym("U_ego_dummy", 2, self.horizon)
            self.lbx = ca.DM.zeros(0, 1)
            self.ubx = ca.DM.zeros(0, 1)
            self.opt_variables = ca.SX.sym("dummy_optvars", 1, 1)  # just dummy
            return X, U
        else:
            X = ca.SX.sym("X", self.num_states, self.horizon + 1)
            if self.lbx is None:
                self.lbx = ca.DM(np.tile(self.lb_x_veh, self.horizon + 1))
                self.ubx = ca.DM(np.tile(self.ub_x_veh, self.horizon + 1))
                self.opt_variables = ca.reshape(X, -1, 1)
            else:
                self.lbx = ca.vertcat(
                    self.lbx, ca.DM(np.tile(self.lb_x_veh, self.horizon + 1))
                )
                self.ubx = ca.vertcat(
                    self.ubx, ca.DM(np.tile(self.ub_x_veh, self.horizon + 1))
                )
                self.opt_variables = ca.vertcat(
                    self.opt_variables, ca.reshape(X, -1, 1)
                )
            U = ca.SX.sym("U", self.num_controls, self.horizon)
            lbu, ubu = self.get_input_bound()
            self.lbx = ca.vertcat(self.lbx, lbu)
            self.ubx = ca.vertcat(self.ubx, ubu)
            self.opt_variables = ca.vertcat(self.opt_variables, ca.reshape(U, -1, 1))
            return X, U

    def get_input_bound(self):
        lbu = ca.DM(np.tile(self.lb_u_veh, self.horizon))
        ubu = ca.DM(np.tile(self.ub_u_veh, self.horizon))
        return lbu, ubu

    def define_cost_function(self, states, controls, X, U):
        cf = ca.Function(
            "cf", [states, controls], [self.cost_function_v(states, controls)]
        )
        forward_weight = 0.3
        safe_distance_weight = 0.5
        long_distance_weight = 3.0
        # print(f"predicted SVO for follower: {self.w_courtesy}")
        for i in range(self.horizon):
            self.cost_function_total += math.cos(self.w_courtesy) * cf(X[:, i], U[:, i])
            # negation of slack distance in cost function
            self.cost_function_total += (
                -math.sin(self.w_courtesy)
                * self.safe_distance(X[:, i], i)
                * safe_distance_weight
            )
            # forward incentive
            # self.cost_function_total += (
            #     -math.cos(self.w_courtesy) * forward_weight * X[0, i]
            # )
        # for driving efficiency
        # self.cost_function_total += - math.cos(self.w_courtesy) * long_distance_weight * X[0, self.horizon]

    def define_inequal_constr(self, states, inputs):
        # if player is leader, no inequality constraints
        if not self.ref_vehicle_state_list():
            return
        pos_ref = self.ref_vehicle_state_list()[0].position
        s_ref = self.ref_vehicle.curv_sys.convert_to_curvilinear_coords(*pos_ref)[0]

        s_main = self.clcs.convert_to_curvilinear_coords(
            self.initial_state.position[0], self.initial_state.position[1]
        )[0]
        if s_main > s_ref:
            return
        # collision avoidance constraint
        for t in range(self.horizon):
            slack_obs_long = self.safe_distance(states[:, t], t)
            # print("Adding longitudinal constraint")
            self.inequal_constr.append(slack_obs_long)

    def compute_cost(self, X, U, verbose=False):
        # for debug
        courtesy_cost = 0
        self_cost = 0
        for i in range(self.horizon):
            self_cost += self.cost_function_v(X[:, i], U[:, i])
            courtesy_cost += self.safe_distance(X[:, i], i)
        cost = (
            math.sin(self.w_courtesy) * courtesy_cost
            + math.cos(self.w_courtesy) * self_cost
        )
        if verbose:
            logger.info(
                "predictor cost: courtesy %s, self %s, total %s",
                courtesy_cost,
                self_cost,
                cost,
            )

    def construct_problem(self):
        self.states, self.controls, f = self.define_state_variables_and_dynamic()
        self.X, self.U = self.define_opt_variables()
        self.define_cost_function(self.states, self.controls, self.X, self.U)

        # dynamic constr.
        self.equal_constr += self.dynamic_constraints(self.X, self.U, f, self.horizon)

        # initial constr.
        # adding the initial condition
        if self.is_ego:
            self.lbg = ca.DM.zeros(0, 1)
            self.ubg = ca.DM.zeros(0, 1)
        else:
            s_init = self.clcs.convert_to_curvilinear_coords(
                self.initial_state.position[0], self.initial_state.position[1]
            )[0]
            d_init = self.clcs.convert_to_curvilinear_coords(
                self.initial_state.position[0], self.initial_state.position[1]
            )[1]
            vs_init = self.initial_state.velocity
            vd_init = 0.0
            init_state_casadi = ca.DM([s_init, d_init, vs_init, vd_init])

            # add equality constraints
            self.equal_constr.append(self.X[:, 0] - init_state_casadi)
            self.lbg = ca.DM.zeros(
                (self.num_states * (self.horizon + 1), 1)
            )  # constraints lower bound
            self.ubg = ca.DM.zeros(
                (self.num_states * (self.horizon + 1), 1)
            )  # constraints upper bound

        # add inequality constraints
        self.define_inequal_constr(self.X, self.U)

        num_ineq_constr = len(self.inequal_constr)
        lbg_ineq = ca.DM.zeros(num_ineq_constr, 1)
        ubg_ineq = ca.DM.inf(num_ineq_constr, 1)

        self.lbg = ca.vertcat(self.lbg, lbg_ineq)
        self.ubg = ca.vertcat(self.ubg, ubg_ineq)
        # self.define_inequal_constr(states_v1, states_v2, X_v1, X_v2, U_v2, cf_v2_dx2, cf_v2_du2)
        # define nlp problem
        all_constraints = ca.vertcat(*self.equal_constr, *self.inequal_constr)
        self.nlp_prob = {
            "f": self.cost_function_total,
            "x": self.opt_variables,
            "g": all_constraints,
        }

    def solve(self, verbose=False, plot=False):
        """
        if ego vehicle, use qp planner
        if other vehicle, use casadi solver
        """
        if self.is_ego:
            ego_state_list = self.solve_ego_qpplanner()
            if plot:
                self.plot_each_iter_trajectory(
                    ego_state_list, self.ref_vehicle_state_list(), self.config
                )
            return ego_state_list
        else:
            # NLP solver created with ipopt plugin
            self.solver = ca.nlpsol("solver", "ipopt", self.nlp_prob, self.opts_setting)

            x_0 = ca.DM.zeros(self.nr_var, 1)
            self.res = self.solver(
                x0=x_0, lbg=self.lbg, lbx=self.lbx, ubg=self.ubg, ubx=self.ubx
            )
            # print('time: ', time.time() - t)
            # Check the status
            status = self.solver.stats()["success"]

            assert status == True, "optimization failed"
            optimal_values = self.res["x"].full()
            cost_func = self.res["f"].full()[0, 0]
            # print(optimal_values)

            if verbose:
                # print(cost_func)
                if status:
                    logger.info("predictor problem solved")
                else:
                    logger.info("predictor solver failed with status %s", status)
            X_opt = (
                optimal_values[0 : self.X.numel()]
                .reshape(self.horizon + 1, self.num_states)
                .T
            )
            U_opt = optimal_values[
                self.X.numel() : self.X.numel() + self.U.numel()
            ].reshape(self.horizon, self.num_controls)
            # k_opt = optimal_values[X_v1.numel() + U_v1.numel() + X_v2.numel() + U_v2.numel():].reshape(k.shape)
            self.compute_cost(X_opt, U_opt.T, verbose)

            # trasfer to state list, add previous states
            main_state_list = self.convert_obs_to_state_list(X_opt, U_opt)
            if plot:
                self.plot_each_iter_trajectory(
                    main_state_list, self.ref_vehicle_state_list(), self.config
                )

            return main_state_list

    def solve_ego_qpplanner(self):
        """
        for ego use qp planner
        """
        qp_planner_settings = self.qp_planner_settings
        problems = self.planning_problem_set.planning_problem_dict
        planning_problem = problems.get(self.ego_id) or list(problems.values())[0]
        qp_planner_settings["scenario_settings"][
            "scenario_name"
        ] = self.scenario.scenario_id
        # set up necessary configurations, e.g., curvilinear coordinate system, collision checker, etc.
        vehicle_configuration = set_up(
            qp_planner_settings, self.scenario, planning_problem
        )

        # visualize CLCS domain
        # plot_clcs_domain(vehicle_configuration.CLCS.projection_domain())

        # Initialize QPPlanner
        qp_planner = QPPlanner(
            self.svo_ego,
            vehicle_configuration,
            # the constraints and desired states below span self.horizon steps, so the QP must too
            num_planning_steps=self.horizon,
            qp_long_parameters=qp_planner_settings["qp_planner"][
                "longitudinal_parameters"
            ],
            qp_lat_parameters=qp_planner_settings["qp_planner"]["lateral_parameters"],
            verbose=False,
            logger_level=logging.INFO,
            failsafe=False,
            parameterization=False,
        )
        qp_planner.reset(self.scenario)
        qp_planner.set_initial_state(self.initial_state)

        if self.ref_vehicle is not None:
            qp_planner.lon_planner.other_vehicle_state_list = self.ref_vehicle.temp_act
            qp_planner.lat_planner.other_vehicle_state_list = self.ref_vehicle.temp_act

        # add longitude constraints, initialized to inf
        s_min = np.full(self.horizon, -np.inf)
        s_max = np.full(self.horizon, +np.inf)

        # extract lanelet ID and obstacle from scenario
        update_ego_vehicle(
            self.world.road_network,
            self.world.vehicle_by_id(self.main_vehicle.id),
            self.main_vehicle.temp_act,
            0,
            self.scenario.dt,
        )
        # update lanelet assignment
        center_assignment, shape_assignment = update_lanelet_assignment(
            self.main_vehicle.temp_act, self.scenario, self.main_vehicle.vehicle.shape
        )
        self.main_vehicle.vehicle.lanelet_assignment = shape_assignment[0]
        ego_lane_id = list(self.main_vehicle.vehicle.lanelet_assignment)[0]

        # if obs and ego are on the same lanelet, add them to the list for longitudinal constraints
        dyn_obstacles = []
        for o in self.scenario.dynamic_obstacles:
            if o.obstacle_id == self.main_vehicle.vehicle.id:
                continue
            if o.prediction is None:
                obs_lane_id = o.initial_shape_lanelet_ids
                ego_lanelet = self.scenario.lanelet_network.find_lanelet_by_id(
                    ego_lane_id
                )
                predecessors = ego_lanelet.predecessor
                successors = ego_lanelet.successor
                valid_lane_ids = set([ego_lane_id] + predecessors + successors)
                if obs_lane_id & valid_lane_ids:
                    dyn_obstacles.append(o)
            else:
                for lane_id_set in o.prediction.center_lanelet_assignment.values():
                    if ego_lane_id in lane_id_set:
                        dyn_obstacles.append(o)
                        break

        for o in dyn_obstacles:
            if o.prediction is None:
                obstacle_states = [o.initial_state]
            else:
                obstacle_states = o.prediction.trajectory.state_list[0 : self.horizon]

            # get the curvilinear coordinates of the obstacle
            try:
                obs_s_arr = []
                for state in obstacle_states:
                    o_s, o_d = vehicle_configuration.CLCS.convert_to_curvilinear_coords(
                        state.position[0], state.position[1]
                    )
                    obs_s_arr.append(o_s)
            except Exception:
                logger.info(
                    "obstacle %s: prediction leaves the projection domain, using its first 10 states",
                    o.obstacle_id,
                    exc_info=logger.isEnabledFor(logging.DEBUG),
                )
                obs_s_arr = []
                for state in obstacle_states[:10]:
                    o_s, o_d = vehicle_configuration.CLCS.convert_to_curvilinear_coords(
                        state.position[0], state.position[1]
                    )
                    obs_s_arr.append(o_s)

            obs_s_arr = np.array(obs_s_arr)

            ego_s_list = []
            ego_s_init = qp_planner.initial_state.position[0]
            ego_s_list.append(ego_s_init)

            if len(obs_s_arr) == 0:
                continue

            delta = o.obstacle_shape.length / 2.0 + 2.5
            # determine whether the obstacle is leading or following
            if obs_s_arr[0] > ego_s_init:
                # print('Leading vehicle id={}'.format(o.obstacle_id))
                for t in range(len(obs_s_arr)):
                    s_max[t] = min(s_max[t], obs_s_arr[t] - delta)
                if len(obs_s_arr) < len(s_max):
                    last_val = obs_s_arr[-1] - delta
                    for t in range(len(obs_s_arr), len(s_max)):
                        s_max[t] = min(s_max[t], last_val)
            else:
                for t in range(len(obs_s_arr)):
                    s_min[t] = max(s_min[t], obs_s_arr[t] + delta)
                if len(obs_s_arr) < len(s_max):
                    last_val = obs_s_arr[-1] - delta
                    for t in range(len(obs_s_arr), len(s_max)):
                        s_max[t] = min(s_max[t], last_val)

        s_min = np.array(s_min)
        s_max = np.array(s_max)
        c_long = LonConstraints.construct_constraints(s_min, s_max, s_min, s_max)

        # lat constraints
        d_min = np.full(self.horizon, -5.0)
        d_max = np.full(self.horizon, 5.0)
        d_min_3col = np.array([d_min, d_min, d_min]).T
        d_max_3col = np.array([d_max, d_max, d_max]).T
        c_lat = LatConstraints.construct_constraints(
            d_min_3col, d_max_3col, d_min_3col, d_max_3col
        )

        # construct time variant constraints
        c_tv = TVConstraints(c_long, c_lat)

        v_des = qp_planner_settings["vehicle_settings"][
            planning_problem.planning_problem_id
        ]["desired_speed"]
        x_ref = list()
        for i in range(len(s_min)):
            # make vehicle travel at the desired velocity
            x_ref.append(QPLongState(0.0, v_des, 0.0, 0.0, 0.0))
        desired_long_states = QPLongDesired(x_ref)

        trajectory = qp_planner.plan_trajectories(
            self.initial_state, c_tv, desired_long_states
        )
        if trajectory is None:
            logger.info("ego QP planner found no curvilinear solution")
            return None

        trajectory_cartesian = qp_planner.transform_trajectory_to_cartesian_coordinates(
            trajectory
        )
        if trajectory_cartesian is None:
            logger.info("ego QP trajectory could not be converted to Cartesian")
            return None

        ############################
        # visualize updated scenario
        ############################
        # ego_vehicle = trajectory_cartesian.convert_to_cr_ego_vehicle(
        #    vehicle_configuration.width, vehicle_configuration.length,
        #    vehicle_configuration.wheelbase, vehicle_configuration.wb_ra, vehicle_configuration.vehicle_id)
        # plot_result(self.scenario, ego_vehicle)

        # plot position constraints
        # plot_position_constraints(trajectory, (s_min, s_max), (d_min, d_max))

        # plot curvilinear coordinates constraints
        # plot_clcs_domain(vehicle_configuration.CLCS.projection_domain())

        return self.convert_ego_qp_trajectory(trajectory_cartesian)

    def convert_ego_qp_trajectory(self, trajectory: Trajectory):
        states_list = []
        for i, p in enumerate(trajectory.states):
            x = p.position[0]
            y = p.position[1]
            orientation = p.orientation
            v = p.v
            # a = p.a
            if i > 0:
                dt = trajectory.states[i].t - trajectory.states[i - 1].t
                if dt > 0:
                    a = (trajectory.states[i].v - trajectory.states[i - 1].v) / dt
                else:
                    a = 0
            else:
                a = 0
            jerk = p.j
            new_state = CustomState(
                position=np.array([x, y]),
                orientation=orientation,
                velocity=v,
                acceleration=a,
                time_step=self.init_timestep + i,
            )
            new_state.jerk = jerk
            states_list.append(new_state)
        return states_list

    def convert_obs_to_state_list(self, X_opt, U_opt):
        state_list = []
        for i in range(self.horizon + 1):
            s_i = X_opt[0, i]
            d_i = X_opt[1, i]
            vs_i = X_opt[2, i]
            vd_i = X_opt[3, i]
            pos = self.clcs.convert_to_cartesian_coords(s_i, d_i)
            o = self.main_vehicle.vehicle.ref_path_lane.orientation(s_i)
            v = math.sqrt(vs_i**2 + vd_i**2)
            a_s = U_opt[i - 1, 0]
            a_d = U_opt[i - 1, 1]

            a = 0
            if v > 0.001:
                v_prev = state_list[-1].velocity if len(state_list) > 0 else v
                if abs(v - v_prev) > 0.0001:
                    a = (a_s * vs_i + a_d * vd_i) / v
            # a = (a_s * vs_i + a_d * vd_i) / v if v>0.001 else 0

            new_state = CustomState(
                position=pos,
                orientation=o,
                velocity=v,
                acceleration=a,
                time_step=self.init_timestep + i,
            )
            # delattr(new_state, 'steering_angle')
            new_state.jerk = 0
            if len(state_list) > 0:
                state_list[-1].jerk = (
                    a - state_list[-1].acceleration
                ) / self.config.planning.dt
            state_list.append(new_state)
        return state_list

    def plot_each_iter_trajectory(self, main_state_list, ref_state_list, config):
        import matplotlib.gridspec as gridspec  # plotting only
        import matplotlib.pyplot as plt

        fig = plt.figure(figsize=(12, 8))
        gs = gridspec.GridSpec(2, 2, height_ratios=[2, 1])
        # plot position
        ax1 = fig.add_subplot(gs[0, :])
        for i in range(len(main_state_list)):
            plt.scatter(
                main_state_list[i].position[0],
                main_state_list[i].position[1],
                c="b",
                s=5,
            )
            if i < len(ref_state_list):
                plt.scatter(
                    ref_state_list[i].position[0],
                    ref_state_list[i].position[1],
                    c="y",
                    s=1,
                )

        ax1.set_xlim(config.debug.plot_limits[0:2])
        ax1.set_ylim(config.debug.plot_limits[2:])
        ax1.set_aspect("equal", adjustable="box")
        ax1.set_xlabel("x in m")
        ax1.set_ylabel("y in m")
        ax1.set_title("Vehicle Position Trajectory")
        ax1.grid(True)

        # plot velocity
        ax2 = fig.add_subplot(gs[1, 0])
        main_speeds = [state.velocity for state in main_state_list]
        ref_speeds = [state.velocity for state in ref_state_list]
        min_len = min(len(main_speeds), len(ref_speeds))
        time_steps = range(min_len)

        ax2.plot(time_steps, main_speeds[:min_len], "b-")
        ax2.plot(time_steps, ref_speeds[:min_len], "y--")
        ax2.set_xlabel("Time Step")
        ax2.set_ylabel("Speed (m/s)")
        ax2.set_title("Vehicle Speed Profile")
        ax2.grid(True)

        # plot acceleration
        ax3 = fig.add_subplot(gs[1, 1])
        main_acc = [state.acceleration for state in main_state_list]
        ref_acc = [state.acceleration for state in ref_state_list]
        min_len = min(len(main_acc), len(ref_acc))
        time_steps = range(min_len)

        ax3.plot(time_steps, main_acc[:min_len], "b-")
        ax3.plot(time_steps, ref_acc[:min_len], "y--")
        ax3.set_xlabel("Time Step")
        ax3.set_ylabel("Acceleration ")
        ax3.set_title("Vehicle Acceleration Profile")
        ax3.grid(True)

        # plt.tight_layout()
        plt.show()
