import logging
import os
import xml.etree.ElementTree as ET

import matplotlib.pyplot as plt
import numpy as np
from commonroad.common.file_reader import CommonRoadFileReader
from commonroad.common.solution import CommonRoadSolutionReader
from commonroad.geometry.shape import Rectangle
from commonroad.prediction.prediction import TrajectoryPrediction
from commonroad.scenario.obstacle import DynamicObstacle, ObstacleType
from commonroad.scenario.state import InitialState
from commonroad.scenario.trajectory import Trajectory
from commonroad.visualization.mp_renderer import DynamicObstacleParams

# from commonroad.visualization.mp_renderer import MPDrawParams, MPRenderer
from sumocr_test.simulation.renderer import MPDrawParams, MPRenderer

logger = logging.getLogger(__name__)

try:
    from commonroad.prediction.prediction import TrajectoryPrediction
except ImportError:
    from commonroad.scenario.trajectory import Trajectory

    class TrajectoryPrediction:
        def __init__(self, trajectory, shape):
            self.trajectory = trajectory
            self.shape = shape
            self.final_time_step = (
                trajectory.state_list[-1].time_step if trajectory.state_list else 0
            )


def visualize_solution(
    scenario_path, solution_path, obstacles_solution_path, verbose=None, save_plot=None
):
    # open solution file
    solution = CommonRoadSolutionReader.open(solution_path)

    # open obstacle solution file
    obstacles_dicts = parse_dynamic_obstacles(obstacles_solution_path)

    # open scenario
    scenario, pp_set = CommonRoadFileReader(scenario_path).open()
    planning_problem = list(pp_set.planning_problem_dict.values())[0]

    # add ego vehicle
    ego_obstacle = list(solution.create_dynamic_obstacle().values())[0]
    scenario.add_objects(ego_obstacle)

    # add obstacles
    for obs_dict in obstacles_dicts:
        dyn_obs = convert_dict_to_dynamic_obstacle(obs_dict)
        scenario.add_objects(dyn_obs)

    # visualization
    draw_params = MPDrawParams()
    time_ends = []
    if hasattr(ego_obstacle, "prediction") and ego_obstacle.prediction is not None:
        time_ends.append(ego_obstacle.prediction.final_time_step)
    for obs in scenario.dynamic_obstacles:
        if hasattr(obs, "prediction") and obs.prediction is not None:
            time_ends.append(obs.prediction.final_time_step)
    draw_params.time_end = max(time_ends) if time_ends else 50
    draw_params.dynamic_obstacle.show_label = False
    draw_params.dynamic_obstacle.draw_icon = True
    draw_params.dynamic_obstacle.draw_shape = True
    draw_params.dynamic_obstacle.trajectory.draw_trajectory = True
    draw_params.lanelet_network.lanelet.show_label = False
    draw_params.lanelet_network.lanelet.unique_colors = False
    draw_params.lanelet_network.intersection.draw_intersections = False
    draw_params.goal_region.draw_occupancies = False

    # save plot
    fig = plt.figure(figsize=(60, 60))
    ax = fig.add_subplot(111)
    plot_limits = [-75.0, 75.0, -75.0, 75.0]
    rnd = MPRenderer(ax=ax, focus_obstacle=ego_obstacle, plot_limits=plot_limits)

    scenario.lanelet_network.draw(rnd, draw_params=draw_params.lanelet_network)
    for obs in scenario.dynamic_obstacles:
        draw_params_dobs = DynamicObstacleParams()
        draw_params_dobs.draw_icon = True
        draw_params_dobs.draw_direction = True
        draw_params_dobs.radius = 1.8
        draw_params_dobs.zorder = 2.0
        draw_params_dobs.opacity = 1.0
        obs.draw(rnd, draw_params=draw_params_dobs)
    rnd.render()

    # save gif
    gif_path = "../videos/"
    if verbose:
        logger.info("saving gif to %s", gif_path)
        rnd.create_video(
            [scenario, planning_problem],
            gif_path + str(scenario.scenario_id) + ".gif",
            draw_params=draw_params,
        )

    # save plot
    if save_plot:
        image_filename = os.path.join(gif_path, f"{scenario.scenario_id}_t0.png")
        plt.savefig(image_filename)


def parse_dynamic_obstacles(solution_file):
    """
    Parse dynamic obstacles from a solution file
    :param solution_file: solution_file
    :return: list of dynamic obstacles
    """
    tree = ET.parse(solution_file)
    root = tree.getroot()
    obstacles = []
    # get all dynamic obstacles
    for dyn in root.findall("dynamicObstacle"):
        obstacle = {}
        obstacle["id"] = dyn.get("id")
        obstacle["type"] = dyn.findtext("type")
        rect = dyn.find("./shape/rectangle")
        if rect is not None:
            obstacle["length"] = float(rect.findtext("length"))
            obstacle["width"] = float(rect.findtext("width"))

        init_time_text = dyn.findtext("./initialState/time/exact")
        if init_time_text is None or init_time_text.strip() == "":
            init_time = 0
        else:
            init_time = float(init_time_text)
        init_state = {
            "time": init_time,
            "position": {
                "x": float(dyn.findtext("./initialState/position/point/x")),
                "y": float(dyn.findtext("./initialState/position/point/y")),
            },
            "orientation": float(dyn.findtext("./initialState/orientation/exact")),
            "velocity": float(dyn.findtext("./initialState/velocity/exact")),
            "acceleration": float(dyn.findtext("./initialState/acceleration/exact")),
        }
        obstacle["initialState"] = init_state
        # get trajectory
        trajectory = []
        traj_elem = dyn.find("trajectory")
        if traj_elem is not None:
            for state in traj_elem.findall("state"):
                state_dict = {
                    "time": float(state.findtext("./time/exact")),
                    "position": {
                        "x": float(state.findtext("./position/point/x")),
                        "y": float(state.findtext("./position/point/y")),
                    },
                    "orientation": float(state.findtext("./orientation/exact")),
                    "velocity": float(state.findtext("./velocity/exact")),
                    "acceleration": float(state.findtext("./acceleration/exact")),
                }
                trajectory.append(state_dict)
        obstacle["trajectory"] = trajectory

        obstacles.append(obstacle)
    return obstacles


def convert_dict_to_dynamic_obstacle(obs_dict):
    """
    Convert a dictionary to a dynamic obstacle for commonroad
    :param obs_dict: dictionary
    :return: dynamic obstacle
    """
    # create initial state
    init_state = InitialState()
    init_time = obs_dict["initialState"].get("time")
    if init_time is None:
        init_time = 0
    init_state.time_step = int(init_time)
    init_state.position = np.array(
        [
            obs_dict["initialState"]["position"]["x"],
            obs_dict["initialState"]["position"]["y"],
        ]
    )
    init_state.orientation = obs_dict["initialState"]["orientation"]
    init_state.velocity = obs_dict["initialState"]["velocity"]
    init_state.acceleration = obs_dict["initialState"]["acceleration"]

    shape = Rectangle(obs_dict["length"], obs_dict["width"])

    states = []
    for state_dict in obs_dict["trajectory"]:
        s = InitialState()
        s.time_step = int(state_dict["time"])
        s.position = np.array(
            [state_dict["position"]["x"], state_dict["position"]["y"]]
        )
        s.orientation = state_dict["orientation"]
        s.velocity = state_dict["velocity"]
        s.acceleration = state_dict["acceleration"]
        states.append(s)
    # create trajectory
    traj = Trajectory(init_state.time_step, states)
    prediction = TrajectoryPrediction(traj, shape)
    # create dynamic obstacle
    dyn_obs = DynamicObstacle(
        int(obs_dict["id"]), ObstacleType.CAR, shape, init_state, prediction
    )
    return dyn_obs
