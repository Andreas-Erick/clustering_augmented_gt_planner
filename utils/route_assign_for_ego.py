import numpy as np


def assign_route_to_ego_vehicle(findplayers, scenario, route, ego_id):
    ego_vehicle = findplayers._world.vehicle_by_id(ego_id)
    if ego_vehicle is None:
        raise ValueError("Ego vehicle not found in the scenario.")
    # extract lanelet ids from the route
    lanelet_ids = route.lanelet_ids
    lanelet_network = scenario.lanelet_network

    first_lanelet = lanelet_network.find_lanelet_by_id(lanelet_ids[0])
    center_list = [first_lanelet.center_vertices.copy()]
    left_list = [first_lanelet.left_vertices.copy()]
    right_list = [first_lanelet.right_vertices.copy()]

    # append the center, left, and right vertices of the lanelets
    for lanelet_id in lanelet_ids[1:]:
        ln = lanelet_network.find_lanelet_by_id(lanelet_id)
        center_list.append(ln.center_vertices[1:])
        left_list.append(ln.left_vertices[1:])
        right_list.append(ln.right_vertices[1:])

    center_vertices = np.vstack(center_list)
    left_vertices = np.vstack(left_list)
    right_vertices = np.vstack(right_list)

    # assign the route to the ego vehicle
    ego_vehicle.lanelets_dir = lanelet_ids
    ego_vehicle.lanelets_dir_center_vertices = center_vertices
    ego_vehicle.lanelets_dir_left_vertices = left_vertices
    ego_vehicle.lanelets_dir_right_vertices = right_vertices
