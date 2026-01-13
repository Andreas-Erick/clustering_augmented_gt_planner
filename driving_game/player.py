import copy

import numpy as np
from commonroad.planning.planning_problem import PlanningProblem
from commonroad.scenario.lanelet import LaneletNetwork
from commonroad_dc.geometry.util import (
    compute_orientation_from_polyline,
    compute_pathlength_from_polyline,
)
from commonroad_dc.pycrccosy import CurvilinearCoordinateSystem

from driving_environment.vehicle import Vehicle
from utils.cost_function import DefaultCostFunction
from utils.trajectory import SampleResult


class Player:
    def __init__(
        self,
        vehicle: Vehicle,
        gamma,
        planning_problem: PlanningProblem,
        sample_result: SampleResult = None,
        lanelet_network: LaneletNetwork = None,
    ):
        self.initial_state = vehicle.states_cr[0]
        self.id = vehicle.id
        self.vehicle = vehicle
        self.initial_traj = copy.deepcopy(self.vehicle.state_list_cr)
        self.planning_problem = planning_problem
        if self.vehicle.ref_path_lane is not None:
            self.curv_sys = self.vehicle.ref_path_lane.clcs
        else:
            ref_path = lanelet_network.find_lanelet_by_id(
                list(self.vehicle.lanelet_assignment[0])[0]
            ).center_vertices
            self.curv_sys = CurvilinearCoordinateSystem(ref_path, 25.0, 0.1)
        self.wheelbase = vehicle.vehicle_param.get("wheelbase")
        self.gamma = gamma
        self.interaction_type = None
        if sample_result:
            self.traj_set = sample_result.traj_set
            self.ref_path = (
                sample_result.ref_path
                if sample_result.ref_path is not None
                else np.array(self.curv_sys.reference_path())
            )
            self.desired_v = (
                sample_result.desired_v
                if sample_result.desired_v is not None
                else self.vehicle.state_list_cr[0].velocity
            )
            self.sample_start_time = sample_result.t_start
        else:
            self.traj_set = None
            self.ref_path = np.array(self.curv_sys.reference_path())
            self.desired_v = self.vehicle.state_list_cr[0].velocity
            self.sample_start_time = 0
        self.temp_act = self.vehicle.state_list_cr  # storage temporal trajectory
        self.initial_cost = None  # cost of the initial trajectory
        self.cost_function = DefaultCostFunction(self.ref_path, self.desired_v)
        # reference for curv_sys
        self.orientation_ref = compute_orientation_from_polyline(
            np.array(self.curv_sys.reference_path())
        )
        self.position_ref = compute_pathlength_from_polyline(
            np.array(self.curv_sys.reference_path())
        )
        self.observations = self.initial_traj

    def update_initial_states_vehicle(self, states, vehicle):
        self.initial_traj = states
        self.vehicle = vehicle

    def update_observation(self, observations):
        self.observations = observations

    def sample_update(self, sample_result: SampleResult):
        if sample_result:
            self.traj_set = sample_result.traj_set
            self.ref_path = (
                sample_result.ref_path
                if sample_result.ref_path is not None
                else np.array(self.curv_sys.reference_path())
            )
            # update reference in cost function
            self.cost_function.ref_path = self.ref_path
            self.desired_v = (
                sample_result.desired_v
                if sample_result.desired_v is not None
                else self.vehicle.state_list_cr[0].velocity
            )
            self.sample_start_time = sample_result.t_start
