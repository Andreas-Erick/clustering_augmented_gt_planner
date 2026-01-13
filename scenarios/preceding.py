import os

import matplotlib.pyplot as plt
from commonroad.common.file_reader import CommonRoadFileReader
from commonroad.visualization.mp_renderer import MPRenderer

path_notebook = os.getcwd()
path_scenario = path_notebook + "/"
id_scenario = "DEU_Gar-1_1_T-1"
with_obstacle = True
prediction_length = 30
# read in scenario and planning problem set, lanelet_assignment needs to be True
scenario, planning_problem_set = CommonRoadFileReader(
    path_scenario + id_scenario + ".xml"
).open(lanelet_assignment=True)

ego_id = 200
# ego vehicle with the initially-planned trajectory
ego_initial = scenario.obstacle_by_id(ego_id)

# plot the planning problem and the scenario for the fifth time step
plt.figure(figsize=(25, 10))
rnd = MPRenderer()
rnd.draw_params.time_begin = 0
scenario.draw(rnd)
planning_problem_set.draw(rnd)
rnd.render()
plt.xlim([-20, 60])
plt.ylim([-10, 10])
plt.show()
