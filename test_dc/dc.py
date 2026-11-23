import matplotlib.pyplot as plt
from commonroad.common.file_reader import CommonRoadFileReader
from commonroad.scenario.state import CustomState
from commonroad.visualization.mp_renderer import MPRenderer

# load the exemplary CommonRoad scenario using the CommonRoad file reader
scenario, planning_problem_set = CommonRoadFileReader("ZAM_Tutorial-1_2_T-1.xml").open()

import numpy as np
from commonroad.geometry.shape import Rectangle
from commonroad.prediction.prediction import TrajectoryPrediction
from commonroad.scenario.trajectory import Trajectory
from commonroad_dc.collision.collision_detection.pycrcc_collision_dispatch import (
    create_collision_checker,
    create_collision_object,
)

# create a trajectory for the ego vehicle starting at time step 0
position = np.array(
    [
        [2.5, 0.0],
        [4.5, 0.0],
        [6.5, 0.0],
        [8.5, 0.0],
        [10.5, 0.0],
        [12.5, 0.0],
        [14.5, 0.0],
    ]
)
state_list = list()
for k in range(0, len(position)):
    state_list.append(
        CustomState(**{"time_step": k, "position": position[k], "orientation": 0.0})
    )
trajectory = Trajectory(0, state_list)
cc = create_collision_checker(scenario)
# create the shape of the ego vehicle
shape = Rectangle(length=4.5, width=2.0)
# create a TrajectoryPrediction object consisting of the trajectory and the shape of the ego vehicle
traj_pred = TrajectoryPrediction(trajectory=trajectory, shape=shape)

# create a collision object using the trajectory prediction of the ego vehicle
co = create_collision_object(traj_pred)

# test the trajectory of the ego vehicle for collisions
print(
    "Collision between the trajectory of the ego vehicle and objects in the environment: ",
    cc.collide(co),
)

rnd = MPRenderer(figsize=(25, 10))
rnd.draw_params.axis_visible = False
scenario.lanelet_network.draw(rnd)
cc.draw(rnd)
rnd.draw_params.shape.facecolor = "#e37222"
co.draw(rnd)
rnd.render()
plt.savefig("dc.png", dpi=300)
plt.show()
