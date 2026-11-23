import logging
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
from commonroad.common.file_reader import CommonRoadFileReader
from commonroad.common.file_writer import CommonRoadFileWriter
from commonroad.common.solution import (
    CommonRoadSolutionReader,
    CostFunction,
    VehicleModel,
    VehicleType,
)
from commonroad.common.writer.file_writer_interface import OverwriteExistingFile
from tqdm import tqdm

from sumocr_test.planner.planner import save_solution
from sumocr_test.simulation.simulations import (
    load_sumo_configuration,
    simulate_with_planner,
)
from sumocr_test.simulation.solution_check import (
    SolutionCheckerException,
    valid_solution,
)
from utils.logging_setup import configure_logging, log_context, log_run_provenance

logger = logging.getLogger(__name__)

scenario_dir = "../interactive_scenarios"
solution_dir = "../interactive_scenarios_solutions"


def simulate_and_check_scenario(scenario_folder: str, solution_dir: str):

    conf = load_sumo_configuration(scenario_folder)
    scenario_file = os.path.join(scenario_folder, f"{conf.scenario_name}.cr.xml")

    cr_reader = CommonRoadFileReader(scenario_file)
    scenario, planning_problem_set = cr_reader.open()

    vehicle_type = VehicleType.BMW_320i
    vehicle_model = VehicleModel.KS
    cost_function = CostFunction.TR1
    try:
        scenario_with_planner, pps, ego_vehicles_planner = simulate_with_planner(
            interactive_scenario_path=scenario_folder,
        )

        # Save the planned trajectory to solution file
        save_solution(
            scenario=scenario_with_planner,
            planning_problem_set=planning_problem_set,
            ego_vehicles=ego_vehicles_planner,
            vehicle_type=vehicle_type,
            vehicle_model=vehicle_model,
            cost_function=cost_function,
            output_path=solution_dir,
            overwrite=True,
        )

        name_scenario = scenario_folder.split("/")[-1]
        solution_path = os.path.join(
            solution_dir, f"solution_KS2:TR1:{name_scenario}:2020a.xml"
        )
        solution = CommonRoadSolutionReader.open(solution_path)

        # check if the solution is valid
        valid_general, feasible, valid_all = valid_solution(
            scenario=scenario_with_planner,
            planning_problem_set=planning_problem_set,
            solution=solution,
        )

        path_scenarios_simulated = "../interactive_simulated_scenarios"
        fw = CommonRoadFileWriter(scenario_with_planner, pps)
        fw.write_to_file(
            os.path.join(path_scenarios_simulated, name_scenario + "_planner.xml"),
            OverwriteExistingFile.ALWAYS,
        )

        if valid_all:
            return True, f"{conf.scenario_name} passed all checks"
        else:
            reason = []
            if not valid_general:
                reason.append("general solution check failed")
            if not feasible:
                reason.append("feasibility check failed")
            return False, ";".join(reason)

    except SolutionCheckerException as e:
        logger.warning("solution check raised: %s", e)
        return False, f"SolutionCheckerException: {str(e)}"
    except Exception as e:
        logger.exception("scenario failed")
        return False, f"Exception: {str(e)}"


def write_if_passed(scenario, passes):
    if passes:
        with open("passed_with_clustering.txt", "a") as f:
            f.write(f"{scenario}\n")
    else:
        with open("failed_with_clustering.txt", "a") as f:
            f.write(f"{scenario}\n")


def load_names_into_set():
    passed_scenarios_file = Path.cwd() / "specific_scenarios.txt"
    if passed_scenarios_file.exists():
        allowed_scenarios = set(passed_scenarios_file.read_text().splitlines())
    else:
        raise Exception(f"File {passed_scenarios_file} does not exist")
    return allowed_scenarios


if __name__ == "__main__":
    configure_logging()

    all_scenario_folders = [
        os.path.join(scenario_dir, d)
        for d in os.listdir(scenario_dir)
        if os.path.isdir(os.path.join(scenario_dir, d))
    ]
    # chosen_scenario = "../interactive_scenarios/DEU_Essen-53_3_I-1"
    log_run_provenance(
        logger, scenario_dir=scenario_dir, scenarios=len(all_scenario_folders)
    )
    results = []
    count = 0
    # scenarios_that_pass = load_names_into_set()
    for scenario_folder in tqdm(all_scenario_folders, desc="Processing Scenarios"):
        # if scenario_folder not in scenarios_that_pass:
        #     continue
        # if scenario_folder !=chosen_scenario:
        #     continue
        np.random.seed(count)
        random.seed(count)
        # visualize_scenarios(scenario_folder=scenario_folder)
        # continue
        with log_context(scenario=os.path.basename(scenario_folder), seed=count):
            logger.info("scenario started")
            passed, info = simulate_and_check_scenario(
                scenario_folder=scenario_folder,
                solution_dir=solution_dir,
            )
            logger.info(
                "scenario %s: %s",
                "passed" if passed else "not passed",
                info,
                extra={"passed": passed},
            )
        # write_if_passed(scenario=scenario_folder, passes=passed)

        results.append((scenario_folder, passed, info))
        count += 1

    # Save results to CSV
    results_df = pd.DataFrame(results, columns=["Scenario", "Passed", "Info"])
    results_df.to_csv("simulation_results.csv", index=False)
    logger.info(
        "%d of %d scenarios passed, results saved to simulation_results.csv",
        sum(passed for _, passed, _ in results),
        len(results),
    )
