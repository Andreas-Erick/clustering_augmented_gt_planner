import numpy as np
import pylab as p
from commonroad_rp.trajectories import TrajectorySample

from scipy.spatial.distance import directed_hausdorff

from frechetdist import frdist


def euclidean_distance(t1: TrajectorySample, t2: TrajectorySample):
    """
    Calculates the Euclidean distance between two trajectories.
    """
    t1_trajectory, t2_trajectory = transform(t1, t2)
    #pointwise_distance = np.linalg.norm(t1_trajectory - t2_trajectory, axis=1)
    euclidean_dist = np.linalg.norm(t1_trajectory - t2_trajectory)
    #return pointwise_distance.mean()
    return euclidean_dist

def RMSD(t1: TrajectorySample, t2: TrajectorySample):
    """
    Calculates the Root Mean Square Deviation (RMSD) between two trajectories.
    """
    t1_trajectory, t2_trajectory = transform(t1, t2)
    squared_difference = np.sum((t1_trajectory - t2_trajectory) ** 2, axis=1)
    return np.sqrt(p.mean(squared_difference))


def frechet_distance(t1: TrajectorySample, t2: TrajectorySample):
    """
    Calculates the Frechet distance between two trajectories.
    """
    t1_trajectory, t2_trajectory = transform(t1, t2)
    return frdist(t1_trajectory, t2_trajectory)


def hausdorff_distance(t1: TrajectorySample, t2: TrajectorySample):
    """
    Calculates the Hausdorff distance between two trajectories.
    """
    t1_trajectory, t2_trajectory = transform(t1, t2)
    d1 = directed_hausdorff(t1_trajectory, t2_trajectory)[0]
    d2 = directed_hausdorff(t2_trajectory, t1_trajectory)[0]

    return max(d1, d2)


def transform(t1: TrajectorySample, t2: TrajectorySample):
    """

    """
    t1_cartesian = t1.cartesian
    t2_cartesian = t2.cartesian

    t1_trajectory = np.stack([t1_cartesian.x, t1_cartesian.y], axis=1)
    t2_trajectory = np.stack([t2_cartesian.x, t2_cartesian.y], axis=1)
    return t1_trajectory, t2_trajectory


def trajectory_to_vector(traj: np.ndarray):
    """

    """
    return traj.flatten()
