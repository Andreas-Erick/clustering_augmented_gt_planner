"""
Setup of the highway experiment (C-ZAM_Highway-2_1_T-1) for test_scripts/gt_planner_experiment.py.

Importing this module reads and modifies the scenario files, so only entry-point scripts may import
it; planner modules receive the scenario, planning problems and settings as arguments.
"""

import math
import os

from commonroad.common.file_reader import CommonRoadFileReader

from configurations.configuration import build_configuration
from driving_environment.helper import load_yaml
from driving_environment.pp_to_dynamic_obstacle import pp_to_dynamic_obstacle

# config for GT planner
config_name = "config_gt_planner"
id_scenario = "C-ZAM_Highway-2_1_T-1"
# id_scenario = "DEU_Jena-16_3_I-1.cr"
# id_scenario = "DEU_Augsburg-19_8_I-1.cr"
qp_planner_config_name = "config_qp_planner"


base_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(base_dir, ".."))
dir_config = os.path.join(project_root, "configurations")
config = build_configuration(config_name, dir_config=dir_config)
config.game.with_sumo = False

fig_size = (15, 15)
if id_scenario == "C-ZAM_Highway-2_1_T-1":
    config.debug.plot_limits = [10, 85, -8, 5]
    fig_size = (10, 6)
# initialize road network
road_network_config = load_yaml(os.path.join(dir_config, config_name + ".yaml"))

# load qp_planner config
qp_planner_config_path = os.path.join(dir_config, qp_planner_config_name + ".yaml")
qp_planner_settings = load_yaml(qp_planner_config_path)

# load scenario
path_scenario = os.path.join(project_root, "scenarios/")
# read in scenario and planning problem set, lanelet_assignment needs to be True
scenario, planning_problem_set = CommonRoadFileReader(
    path_scenario + id_scenario + ".xml"
).open(lanelet_assignment=True)

# get problem id from planning problem set
ego_id = list(planning_problem_set.planning_problem_dict.keys())[0]
planning_problem = planning_problem_set.planning_problem_dict[ego_id]
# turn ego vehicle into dynamic obstacle
pp_to_dynamic_obstacle(
    scenario, planning_problem_set.planning_problem_dict[ego_id], ego_id, config
)

# config for online estimation of SVO
online_estimate_svo = True

# config for social value orientation
mode = 4  # option values: 1, 2, 3, 4, 5
if online_estimate_svo:
    svo_follower = None
    if mode == 1:  # Individualistic
        svo_ego = 0.0
        svo_state = r"$\textbf{Individualistic}\ (\mathbf{V_{\text{ego}}})$"
    elif mode == 2:  # Competitive
        svo_ego = -math.pi / 4
        svo_state = r"$\textbf{Competitive}\ (\mathbf{V_{\text{ego}}})$"
    elif mode == 3:  # Altruistic
        svo_ego = math.pi / 2
        svo_state = r"$\textbf{Altruistic}\ (\mathbf{V_{\text{ego}}})$"
    elif mode == 4:  # Cooperative
        svo_ego = math.pi / 4
        svo_state = r"$\textbf{Cooperative}\ (\mathbf{V_{\text{ego}}})$"
else:
    if mode == 1:  # Individualistic-Individualistic
        svo_ego = 0.0
        svo_follower = 0.0
        svo_state = r"$\textbf{Individualistic}\ (\mathbf{V_{\text{ego}}}) - \textbf{Individualistic}\ (\mathbf{V_1})$"
    elif mode == 2:  # Competitive-Competitive
        svo_ego = -math.pi / 4
        svo_follower = -math.pi / 4
        svo_state = r"$\textbf{Competitive}\ (\mathbf{V_{\text{ego}}}) - \textbf{Competitive}\ (\mathbf{V_1})$"
    elif mode == 3:  # Altruistic-Altruistic
        svo_ego = math.pi / 2
        svo_follower = math.pi / 2
        svo_state = r"$\textbf{Altruistic}\ (\mathbf{V_{\text{ego}}}) - \textbf{Altruistic}\ (\mathbf{V_1})$"
    elif mode == 4:  # Cooperative-Cooperative
        svo_ego = math.pi / 4
        svo_follower = math.pi / 4
        svo_state = r"$\textbf{Cooperative}\ (\mathbf{V_{\text{ego}}}) - \textbf{Cooperative}\ (\mathbf{V_1})$"
    elif mode == 5:  # Individualistic-Altruistic
        svo_ego = 0.0
        svo_follower = math.pi / 2
        svo_state = r"$\textbf{Individualistic}\ (\mathbf{V_{\text{ego}}}) - \textbf{Altruistic}\ (\mathbf{V_1})$"
    elif mode == 6:  # Altruistic-Individualistic
        svo_ego = math.pi / 2
        svo_follower = 0.0
        svo_state = r"$\textbf{Altruistic}\ (\mathbf{V_{\text{ego}}}) - \textbf{Individualistic}\ (\mathbf{V_1})$"
