import os
from enum import Enum
from pathlib import Path

import matplotlib.pyplot as plt
from commonroad.common.file_reader import CommonRoadFileReader
from utils.visualization import plot_scenario_with_traj

from commonroad.visualization.mp_renderer import (
    DynamicObstacleParams,
    MPRenderer,
    OccupancyParams,
)
from sumocr_test.simulation.simulations import (
    load_sumo_configuration,
    simulate_with_planner,
)


class TUMcolor(Enum):
    TUMblue = [0, 101 / 255, 189 / 255]
    TUMgreen = [162 / 255, 173 / 255, 0]
    TUMgray = [156 / 255, 157 / 255, 159 / 255]
    TUMdarkgray = [88 / 255, 88 / 255, 99 / 255]
    TUMorange = [227 / 255, 114 / 255, 34 / 255]
    TUMdarkblue = [0, 82 / 255, 147 / 255]
    TUMwhite = [1, 1, 1]
    TUMblack = [0, 0, 0]
    TUMlightgray = [217 / 255, 218 / 255, 219 / 255]


scenario_dir = "../interactive_scenarios"
solution_dir = "../interactive_scenarios_solutions"


def visualize_scenarios(scenario_folder):
    conf = load_sumo_configuration(scenario_folder)
    scenario_file = os.path.join(scenario_folder, f"{conf.scenario_name}.cr.xml")

    cr_reader = CommonRoadFileReader(scenario_file)
    scenario, planning_problem_set = cr_reader.open()


    rnd = MPRenderer(figsize=(25, 10))
    scenario.draw(rnd)
    planning_problem_set.draw(rnd)
    
    rnd.render(show=False)
    cwd = Path.cwd()
    save_dir = cwd / "scenario_visualizations"
    save_dir.mkdir(parents=True, exist_ok=True)
    for fmt in ["pdf", "svg"]:
        filename = save_dir / f"{scenario.scenario_id}.{fmt}"
        save_args = {"dpi": 300, "bbox_inches": "tight", "format": fmt}
        if fmt == "svg":
            save_args.update(
                {"facecolor": "none", "edgecolor": "none", "transparent": True}
            )
        plt.savefig(filename, **save_args)
        print("save", f"{fmt}", "file success!")

    # fig_size = (15, 15)
    # plot_scenario_with_traj(scenario=scenario, plot_limits=None, fig_size=fig_size, title=scenario.scenario_id,
    #                         save_plot=True, mode="Stackelberg",passed_ego_id=ego_id)



