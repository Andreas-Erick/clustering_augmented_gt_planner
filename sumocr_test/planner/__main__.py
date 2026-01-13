import os.path

from commonroad.common.solution import CommonRoadSolutionWriter, Solution

from sumocr_test.planner.iterator import (
    scenario_iterator_interactive,
    scenario_iterator_non_interactive,
)

# Load planner module
from sumocr_test.planner.planner import motion_planner_interactive
from sumocr_test.simulation.visualize_solution import visualize_solution


def save_solution(solution: Solution, path: str) -> None:
    """
    Save the given solution to the given path.
    """
    return CommonRoadSolutionWriter(solution).write_to_file(
        output_path=path, overwrite=True, pretty=True
    )


# Run Main Process
if __name__ == "__main__":
    scenario_dir = "../../sumocr_test/scenario"
    solution_dir = "../../sumocr_test/solutions"
    obstacle_dir = "../../sumocr_test/simulated_scenarios"

    # solve all non-interactive scenarios
    for scenario, planning_problem_set in scenario_iterator_non_interactive(
        scenario_dir
    ):
        print(f"Processing scenario {str(scenario.scenario_id)} ...")
        # solution = motion_planner(scenario, solution_dir)

    # solve all interactive scenarios
    for scenario_path, scenario, planning_problem_set in scenario_iterator_interactive(
        scenario_dir
    ):
        scenario_basename = os.path.basename(scenario_path)
        selected_scenario = "DEU_Jena-16_3_I-1"
        if selected_scenario and scenario_basename != selected_scenario:
            continue
        print(f"Processing scenario {scenario_basename} ...")
        # get the solution, verbose for solution valid checking
        solution = motion_planner_interactive(
            scenario_path,
            solution_dir,
            planning_problem_set=planning_problem_set,
            verbose=True,
        )

        scenario_path = os.path.join(
            scenario_dir, scenario_basename, f"{scenario_basename}" + ".cr.xml"
        )
        solution_path = os.path.join(
            solution_dir, f"solution_KS2:TR1:{scenario_basename}:2020a.xml"
        )
        obstacle_path = os.path.join(
            obstacle_dir, f"{scenario_basename}" + "_planner.xml"
        )
        # visualize the solution
        visualize = True
        if visualize:
            visualize_solution(
                scenario_path=scenario_path,
                solution_path=solution_path,
                obstacles_solution_path=obstacle_path,
                verbose=True,
                save_plot=False,
            )
