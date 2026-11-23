import logging
import os

from commonroad.common.file_reader import CommonRoadFileReader
from commonroad.common.solution import CommonRoadSolutionReader
from tqdm import tqdm

from sumocr_test.simulation.simulations import (
    load_sumo_configuration,
)
from sumocr_test.simulation.solution_check import valid_solution
from utils.logging_setup import configure_logging, log_context, log_run_provenance

logger = logging.getLogger(__name__)

scenario_dir = "../interactive_scenarios"
solution_dir = "../interactive_scenarios_solutions"
simulated_scenario_dir = "../interactive_simulated_scenarios"


def check_solutions(scenario_folder, simulated_scenario_dir, solution_dir):
    # Load the scenario
    conf = load_sumo_configuration(scenario_folder)
    scenario_file = os.path.join(scenario_folder, f"{conf.scenario_name}.cr.xml")
    scenario, planning_problem_set = CommonRoadFileReader(scenario_file).open()
    # Load the solution
    name_scenario = scenario_folder.split("/")[-1]
    solution_path = os.path.join(
        solution_dir, f"solution_KS2:TR1:{name_scenario}:2020a.xml"
    )
    solution = CommonRoadSolutionReader.open(solution_path)
    # Load the simulated scenario
    simulated_scenario__file = os.path.join(
        simulated_scenario_dir, f"{conf.scenario_name}_planner.xml"
    )
    simulated_scenario, _ = CommonRoadFileReader(simulated_scenario__file).open()

    # Check if the solution is valid
    valid_general, feasible, valid_all = valid_solution(
        scenario=simulated_scenario,
        planning_problem_set=planning_problem_set,
        solution=solution,
    )

    if valid_all:
        return True, f"{conf.scenario_name} passed all checks"
    else:
        reason = []
        if not valid_general:
            reason.append("general solution check failed")
        if not feasible:
            reason.append("feasibility check failed")
        return False, "; ".join(reason)


if __name__ == "__main__":
    configure_logging()
    all_scenario_folders = [
        os.path.join(scenario_dir, d)
        for d in os.listdir(scenario_dir)
        if os.path.isdir(os.path.join(scenario_dir, d))
    ]
    log_run_provenance(
        logger, scenario_dir=scenario_dir, scenarios=len(all_scenario_folders)
    )
    passed_count = 0

    for scenario_folder in tqdm(all_scenario_folders, desc="Processing Scenarios"):
        with log_context(scenario=os.path.basename(scenario_folder)):
            passed, info = check_solutions(
                scenario_folder=scenario_folder,
                simulated_scenario_dir=simulated_scenario_dir,
                solution_dir=solution_dir,
            )
            logger.info(
                "scenario %s: %s",
                "passed" if passed else "not passed",
                info,
                extra={"passed": passed},
            )
        passed_count += passed

    logger.info("%d of %d scenarios passed", passed_count, len(all_scenario_folders))
