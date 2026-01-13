import os

from commonroad.common.file_writer import CommonRoadFileWriter
from commonroad.common.solution import (
    CommonRoadSolutionReader,
    CostFunction,
    VehicleModel,
    VehicleType,
)
from commonroad.common.writer.file_writer_interface import OverwriteExistingFile
from commonroad.planning.planning_problem import PlanningProblemSet
from commonroad.scenario.scenario import Scenario
from commonroad_rp.utility.config import ReactivePlannerConfiguration

from sumocr_test.planner.commonroad_rp.utility.evaluation import (
    reconstruct_inputs,
    run_evaluation,
)
from sumocr_test.simulation.simulations import simulate_with_planner

# from commonroad_dc.feasibility.solution_checker import valid_solution
from sumocr_test.simulation.solution_check import valid_solution
from sumocr_test.simulation.utility import save_solution


def motion_planner(scenario: Scenario, solution_dir: str):
    """
    Motion planner that takes a scenario and outputs a solution.

    Drivability Checker toolbox (`commonroad_dc`) can be used
    here to make sure the solution is feasible and does not
    collide with other scenario
    elements.
    """

    # Implement your own planner here

    # As a template, load already existing dummy solution and return
    solution_path = (
        "/commonroad/dummy_solutions/dummy_solution_KS2:SM1:CHN_Sha-4_1_T-1:2018b.xml"
    )
    return CommonRoadSolutionReader.open(solution_path)


def motion_planner_interactive(
    scenario_path: str,
    solution_dir: str,
    planning_problem_set: PlanningProblemSet,
    verbose: bool = None,
):
    """
    Motion planner that takes the path of the folder with an interactive scenario folder and saves a solution.

    Drivability Checker toolbox (`commonroad_dc`) can be used here to make sure the solution is feasible and does not
    collide with other scenario elements.
    """
    # a sample code
    vehicle_type = VehicleType.BMW_320i
    vehicle_model = VehicleModel.KS
    cost_function = CostFunction.TR1

    # option 1: run your motion planner with closed-loop simulation
    # Implement your own planner in the simulate_scenario function within simulation/simulations.py.
    scenario_with_planner, pps, ego_vehicles_planner = simulate_with_planner(
        interactive_scenario_path=scenario_path
    )

    # save the planned trajectory to solution file
    if scenario_with_planner:
        print("Saving solutions..")
        save_solution(
            scenario_with_planner,
            planning_problem_set,
            ego_vehicles_planner,
            vehicle_type,
            vehicle_model,
            cost_function,
            solution_dir,
            overwrite=True,
        )

        # comment out to return the solution file
        name_scenario = scenario_path.split("/")[-1]
        solution_path = f"../solutions/solution_KS2:TR1:{name_scenario}:2020a.xml"
        solution = CommonRoadSolutionReader.open(solution_path)
        # check if the solution is valid
        if verbose:
            valid_solution(
                scenario=scenario_with_planner,
                planning_problem_set=planning_problem_set,
                solution=solution,
            )

        # write simulated scenario to file
        path_scenarios_simulated = "../simulated_scenarios"
        fw = CommonRoadFileWriter(scenario_with_planner, pps)
        fw.write_to_file(
            os.path.join(path_scenarios_simulated, name_scenario + "_planner.xml"),
            OverwriteExistingFile.ALWAYS,
        )

        # visualize_scenario_with_trajectory(scenario_with_planner, pps, gif_path = solution_path + ".gif")
        return solution

    # option 2: retrieve the initial state of the interactive scenario and perform an open-loop planning
    # name_scenario = scenario_path.split("/")[-1]
    # path_scenario_cr = f"{scenario_path}/{name_scenario}.cr.xml"
    # scenario, planning_problem_set = CommonRoadFileReader(path_scenario_cr).open()
    return None
