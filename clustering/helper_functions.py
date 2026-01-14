from math import floor
from typing import Callable, List
import copy
from commonroad_rp.trajectories import CartesianSample

from .similarity_functions import *
from multiprocessing import Pool
from concurrent.futures import ThreadPoolExecutor
from scipy.spatial.distance import cdist


def build_cartesian_samples(all_trajectories: List[TrajectorySample]):
    cartesian_samples = []

    for index, trajectory in enumerate(all_trajectories):
        cartesian = trajectory.cartesian
        cartesian_samples.append(cartesian)

    return cartesian_samples


def build_RMSE_distance_matrix_fast(samples):
    """
    This method computes the distance matrix fast when using RMSD.
    """
    try:
        data_list = [np.stack([t.cartesian.x, t.cartesian.y], axis=1) for t in samples]
        data_matrix = np.array(data_list)
    except ValueError as e:
        print("Error: All trajectories must be the same length for vectorized calculation.")
        raise e
    N_samples = data_matrix.shape[0]
    Length = data_matrix.shape[1]
    flat_data = data_matrix.reshape(N_samples, -1)
    euclidean_matrix = cdist(flat_data, flat_data, metric='euclidean')
    matrix_RMSE = euclidean_matrix / np.sqrt(Length)
    return matrix_RMSE


def build_distance_matrix(samples, similarity_function: Callable[[TrajectorySample, TrajectorySample], float]):
    """
    This method builds the distance matrix based on the chosen distance metric
    """
    length = len(samples)
    distance_matrix = np.zeros((length, length), dtype=float)
    for i in range(length):
        for j in range(i + 1, length):
            value = similarity_function(samples[i], samples[j])
            distance_matrix[i, j] = value
            distance_matrix[j, i] = value

    return distance_matrix


def build_distance_matrix_multiproc(samples, similarity_function: Callable[[TrajectorySample, TrajectorySample], float],
                                    nr_processes=None):
    """
    This method builds the distance matrix based on the chosen distance metric using multiprocessing
    """
    length = len(samples)
    distance_matrix = np.zeros((length, length), dtype=float)
    jobs = []
    for i in range(length):
        for j in range(i + 1, length):
            jobs.append((samples, similarity_function, i, j))

    with Pool(processes=nr_processes) as pool:
        results = pool.map(_worker, jobs)

    for i, j, value in results:
        distance_matrix[i, j] = value
        distance_matrix[j, i] = value

    return distance_matrix


def build_distance_matrix_multithreading(samples,
                                         similarity_function: Callable[[TrajectorySample, TrajectorySample], float],
                                         nr_workers=None):
    """
    This method builds the distance matrix based on the chosen distance metric using multithreading
    """
    length = len(samples)
    distance_matrix = np.zeros((length, length), dtype=float)
    jobs = []
    for i in range(length):
        for j in range(i + 1, length):
            jobs.append((samples, similarity_function, i, j))

    with ThreadPoolExecutor(max_workers=nr_workers) as executor:
        results = executor.map(_worker, jobs)

    for i, j, value in results:
        distance_matrix[i, j] = value
        distance_matrix[j, i] = value

    return distance_matrix


def _worker(args):
    sample_array, similarity_f, i, j = args
    return i, j, similarity_f(sample_array[i], sample_array[j])


def skip_trajectory_states(trajectories: List[TrajectorySample], percentage):
    """
    This method skips a given percentage of trajectories states
    """
    copied_trajectories = copy.deepcopy(trajectories)
    trajectory = copied_trajectories[0]
    length = trajectory.length()
    int_percentage = int(percentage)
    nr_to_skip = floor((int_percentage * length) / 100)
    if nr_to_skip == 0:
        return trajectories, nr_to_skip, length, int_percentage
    new_trajectories = []
    for trajectory in copied_trajectories:
        t_cartesian = trajectory.cartesian
        cartesian_x = t_cartesian.x
        cartesian_y = t_cartesian.y
        sliced_x = cartesian_x[nr_to_skip:]
        sliced_y = cartesian_y[nr_to_skip:]
        sliced_theta = t_cartesian.theta[nr_to_skip:]
        sliced_v = t_cartesian.v[nr_to_skip:]
        sliced_a = t_cartesian.a[nr_to_skip:]
        sliced_kappa = t_cartesian.kappa[nr_to_skip:]
        sliced_kappa_dot = t_cartesian.kappa_dot[nr_to_skip:]
        new_cartesian_sample = CartesianSample(x=sliced_x, y=sliced_y, theta=sliced_theta, v=sliced_v,
                                               a=sliced_a, kappa=sliced_kappa,
                                               kappa_dot=sliced_kappa_dot,
                                               current_time_step=t_cartesian.current_time_step)
        new_trajectory = trajectory
        new_trajectory.cartesian = new_cartesian_sample
        new_trajectories.append(new_trajectory)

    return new_trajectories, nr_to_skip, length, int_percentage


def map_to_similarity_measure(similarity_int):
    """
    This method maps integer values to distance metrics.
    """
    if similarity_int == 1:
        return euclidean_distance, "euclidean"
    elif similarity_int == 2:
        return RMSD, "legacy_rmsd"
    elif similarity_int == 3:
        return RMSD, "rmsd"
    elif similarity_int == 4:
        return frechet_distance, "frechet_distance"
    elif similarity_int == 5:
        return hausdorff_distance, "hausdorff_distance"
    else:
        raise ValueError(f"Invalid similarity_int: {similarity_int}")


def map_to_cluster_method(cluster_method_int):
    """
    This method maps integer values to cluster methods.
    """
    if cluster_method_int == 1:
        return "HDBSCAN"
    elif cluster_method_int == 2:
        return "KMeans"
    elif cluster_method_int == 3:
        return "Agglomerative"
    elif cluster_method_int == 4:
        return "Agglomerative_K"
    elif cluster_method_int == 5:
        return "DBSCAN"
    else:
        raise ValueError(f"Invalid cluster_method_int: {cluster_method_int}")
