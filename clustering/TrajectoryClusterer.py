from typing import List
import time
import numpy as np
from commonroad_rp.trajectories import TrajectorySample
from .helper_functions import build_cartesian_samples
from .helper_functions import map_to_similarity_measure
from .helper_functions import build_distance_matrix, build_distance_matrix_multiproc, \
    build_distance_matrix_multithreading, build_RMSE_distance_matrix_fast
from .helper_functions import map_to_cluster_method
from .helper_functions import skip_trajectory_states
from .ClusterPlotCreator import ClusterPlotCreator

from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN, HDBSCAN
from .similarity_functions import trajectory_to_vector

RED = "\033[31m"
GREEN = "\033[32m"
BLUE = "\033[34m"
MAGENTA = "\033[35m"
CYAN = "\033[36m"
WHITE = "\033[37m"
RESET = "\033[0m"

"""
The parameters for the clustering algorithms are provided by scikit-learn:
Scikit-learn: Machine Learning in Python, Pedregosa et al., JMLR 12, pp. 2825-2830, 2011.
API design for machine learning software: experiences from the scikit-learn project, Buitinck et al., 2013.
"""


def map_color_to_code(color):
    if color == "Red":
        return RED
    elif color == "Green":
        return GREEN
    elif color == "Blue":
        return BLUE
    elif color == "Magenta":
        return MAGENTA
    elif color == "Cyan":
        return CYAN
    elif color == "White":
        return WHITE
    else:
        raise Exception("Invalid color for debugging info")


def clustering_with_HDBSCAN(distance_matrix: np.ndarray, min_cluster_size=2, min_samples=None):
    """
    Method for clustering using HDBSCAN
    :param distance_matrix: the computed distance matrix based on the similarity measure
    :param min_cluster_size
    :param min_samples
    """
    # m_samples = None if min_samples == "None" else min_samples
    # clusterer = hdbscan.HDBSCAN(
    #     metric="precomputed",
    #     min_cluster_size=min_cluster_size,
    #     min_samples=m_samples,
    # )
    # labels = clusterer.fit_predict(distance_matrix)
    # return labels, clusterer
    m_samples = None if min_samples == "None" else min_samples
    clusterer = HDBSCAN(
        metric="precomputed",
        min_cluster_size=min_cluster_size,
        min_samples=m_samples,
    )
    labels = clusterer.fit_predict(distance_matrix)

    return labels, clusterer


def clustering_with_DBSCAN(distance_matrix: np.ndarray, eps=0.5, min_samples=5):
    """
    Method for clustering using DBSCAN
    :param distance_matrix: the computed distance matrix based on the similarity measure
    :param eps: the epsilon parameter
    :param min_samples
    """
    clusterer = DBSCAN(
        eps=eps,
        metric="precomputed",
        min_samples=min_samples
    )
    labels = clusterer.fit_predict(distance_matrix)
    return labels, clusterer


def clustering_with_KMeans(trajectories: List[TrajectorySample], n_clusters=15, init="k-means++", n_init="auto",
                           max_iter=300, tol=1e-4, verbose=False, random_state=None, algorithm="lloyd"):
    """
    Method for clustering using KMeans
    :param trajectories: the trajectories to be clustered
    :param n_clusters
    :param init
    :param n_init
    :param max_iter
    :param tol
    :param verbose
    :param random_state
    :param algorithm

    """

    vecs = []
    for traj in trajectories:
        t = np.stack([traj.cartesian.x, traj.cartesian.y], axis=1)
        vecs.append(trajectory_to_vector(t))
    x = np.vstack(vecs)
    r_state = None if random_state == "None" else int(random_state)
    k_means = KMeans(
        n_clusters=n_clusters,
        init=init,
        n_init=n_init,
        max_iter=max_iter,
        tol=tol,
        verbose=verbose,
        random_state=r_state,
        algorithm=algorithm
    )
    labels = k_means.fit_predict(x)
    centroids = k_means.cluster_centers_

    return labels, k_means, centroids, x


def clustering_with_AgglomerativeClustering(distance_matrix: np.ndarray, threshold, linkage="average"):
    """
    Method for clustering using Agglomerative Clustering
    :param distance_matrix: the computed distance matrix based on the similarity measure
    :param threshold: the threshold parameter
    :param linkage
    """
    clusterer = AgglomerativeClustering(
        n_clusters=None,
        distance_threshold=threshold,
        linkage=linkage,
        metric="precomputed"
    )
    labels = clusterer.fit_predict(distance_matrix)
    return labels, clusterer


def clustering_with_Agglomerative_K_Clustering(distance_matrix: np.ndarray, n_clusters=8, linkage="average"):
    """
    Method for clustering using Agglomerative Clustering (K clusters)
    :param k: the number of clusters
    :param distance_matrix: the computed distance matrix based on the similarity measure
    :param n_clusters
    :param linkage
    """
    clusterer = AgglomerativeClustering(
        n_clusters=n_clusters,
        linkage=linkage,
        metric="precomputed"
    )

    labels = clusterer.fit_predict(distance_matrix)

    return labels, clusterer


def extract_medoids_as_representatives(distance_matrix: np.ndarray, labels):
    """
    Method for extracting the medoid as a cluster representative
    """
    trajectory_to_cluster_dict = {}
    medoids_dict = {}
    for _, cluster_index in enumerate(labels):
        if cluster_index == -1:  # Noise
            continue
        trajectory_to_cluster_dict[cluster_index] = []

    for trajectory_index, cluster_index in enumerate(labels):
        if cluster_index == -1:  # Noise
            continue

        trajectory_to_cluster_dict[cluster_index].append(trajectory_index)

    for cluster_id, trajectory_indices in trajectory_to_cluster_dict.items():
        sub_matrix = distance_matrix[np.ix_(trajectory_indices, trajectory_indices)] #for considering only the trajectories in the specific cluster

        row_sums = sub_matrix.sum(axis=1)
        min_submatrix_index = np.argmin(row_sums)
        min_index = trajectory_indices[min_submatrix_index]

        medoids_dict[cluster_id] = min_index

    return medoids_dict


def extract_closest_trajectories_to_centroids(cluster_labels: np.ndarray, centroids, matrix):
    """
    Method for extracting the closest trajectory to the centroid as a cluster representative
    """
    representatives = []
    trajectory_to_cluster_dict = {}
    for _, cluster_index in enumerate(cluster_labels):
        trajectory_to_cluster_dict[cluster_index] = []
    for trajectory_index, cluster_index in enumerate(cluster_labels):
        trajectory_to_cluster_dict[cluster_index].append(trajectory_index)

    for cluster_id, trajectory_indices in trajectory_to_cluster_dict.items():
        centroid = centroids[cluster_id]
        trajectories_of_cluster = matrix[trajectory_indices]
        distance = np.sum((centroid - trajectories_of_cluster) ** 2, axis=1)
        index_of_closest = np.argmin(distance)
        representatives.append(trajectory_indices[index_of_closest])
    return representatives


class TrajectoryClusterer:
    """
    Trajectory clustering framework for the planner
    """

    def __init__(self, cluster_config, plot_config=None):

        self.clustering_method = cluster_config.clustering_method
        self.similarity_method = cluster_config.similarity_method
        self.application_stage = cluster_config.application_stage
        self.multiproc = cluster_config.multiproc
        self.multithreading = cluster_config.multithreading
        self.nr_processes = cluster_config.nr_processes
        self.nr_threads = cluster_config.nr_threads
        self.verbose_level = cluster_config.verbose_level
        self.skip_percentage = cluster_config.skip_percentage
        self.color = map_color_to_code(cluster_config.color)
        # self.K = cluster_config.K
        # self.agglomerative_K = cluster_config.agglomerative_K
        # self.agglomerative_threshold = cluster_config.agglomerative_threshold
        self.config_DBSCAN = cluster_config.DBSCAN
        self.config_HDBSCAN = cluster_config.HDBSCAN
        self.config_KMeans = cluster_config.KMeans
        self.config_Agglomerative = cluster_config.Agglomerative
        self.config_Agglomerative_K = cluster_config.Agglomerative_K

        self.plot_config = plot_config

        _, measure_name = map_to_similarity_measure(self.similarity_method)
        self.name_measure = measure_name
        cluster_method_name = map_to_cluster_method(self.clustering_method)
        initial_text = self.constructor_text(measure_name=measure_name, cluster_method_name=cluster_method_name)
        self.print_info(initial_text, for_level=2, color=CYAN)
        self.current_initial_trajectories = []

    def cluster_trajectories(self, trajectories: List[TrajectorySample]):
        """
        This method is called outside the framework for initiating the clustering process
        :param trajectories: a list of TrajectorySample objects
        """
        self.print_info(f"Number of trajectories to cluster: {len(trajectories)}", for_level=2)
        self.current_initial_trajectories = trajectories
        final_trajectories: List[TrajectorySample] = []
        cartesian_samples = build_cartesian_samples(trajectories)
        similarity_measure, measure_name = map_to_similarity_measure(self.similarity_method)
        cluster_method = map_to_cluster_method(self.clustering_method)
        if not self.enough_trajectories(trajectories=trajectories, cluster_method=cluster_method):
            return trajectories

        representatives, labels, clusterer, method_name = self.clustering_trajectories(trajectories=trajectories,
                                                                                       similarity_measure=similarity_measure,
                                                                                       cluster_method=cluster_method)

        if (method_name == "HDBSCAN" or method_name == "Agglomerative" or method_name == "Agglomerative_K"
                or method_name == "DBSCAN"):
            for cluster_id, medoid_index in representatives.items():
                final_trajectories.append(trajectories[medoid_index])
        elif method_name == "KMeans":
            for rep_index in representatives:
                final_trajectories.append(trajectories[rep_index])

        self.print_info(f"Remaining number of trajectories after clustering: {len(final_trajectories)}\n", for_level=0)
        if len(final_trajectories) == 0:
            self.print_info("No remaining trajectories after clustering, continuing with the initial trajectories....",
                            for_level=3)
            return trajectories
        else:
            if self.plot_config.create_plots:
                cluster_plot_creator = ClusterPlotCreator(cluster_method=cluster_method,
                                                          measure_name=measure_name, plot_config=self.plot_config,
                                                          cartesian_samples=cartesian_samples, labels=labels,
                                                          clusterer=clusterer, initial_nr_trajectories=len(
                        self.current_initial_trajectories),
                                                          final_nr_trajectories=len(final_trajectories))
                cluster_plot_creator.plot()
            return final_trajectories

    def clustering_trajectories(self, trajectories, similarity_measure, cluster_method):
        """
        Internal method for the clustering process
        :param trajectories: a list of TrajectorySample objects
        :param similarity_measure: the similarity measure
        :param cluster_method: the clustering method
        """

        if cluster_method == "HDBSCAN":
            self.print_info("Clustering using HDBSCAN", for_level=1)
            distance_matrix = self.get_distance_matrix(trajectories=trajectories, similarity_measure=similarity_measure)
            labels, clusterer = clustering_with_HDBSCAN(distance_matrix,
                                                        min_cluster_size=self.config_HDBSCAN.min_cluster_size,
                                                        min_samples=self.config_HDBSCAN.min_samples)

            self.print_info(f"Number of unique labels: {len(np.unique(labels))}", for_level=2)
            # medoids = get_cluster_medoids(cluster_labels=labels, distance_matrix=distance_matrix)
            medoids = extract_medoids_as_representatives(distance_matrix=distance_matrix, labels=labels)
            return medoids, labels, clusterer, "HDBSCAN"
        elif cluster_method == "KMeans":
            self.print_info("Clustering using KMeans", for_level=1)
            labels, k_means, centroids, x = clustering_with_KMeans(trajectories,
                                                                   n_clusters=self.config_KMeans.n_clusters,
                                                                   init=self.config_KMeans.init,
                                                                   n_init=self.config_KMeans.n_init,
                                                                   max_iter=self.config_KMeans.max_iter,
                                                                   tol=self.config_KMeans.tol,
                                                                   verbose=self.config_KMeans.verbose,
                                                                   random_state=self.config_KMeans.random_state,
                                                                   algorithm=self.config_KMeans.algorithm)
            self.print_info(f"Number of labels: {len(np.unique(labels))}", for_level=2)
            representatives = extract_closest_trajectories_to_centroids(cluster_labels=labels, centroids=centroids,
                                                                        matrix=x)
            return representatives, labels, k_means, "KMeans"
        elif cluster_method == "Agglomerative":
            self.print_info("Clustering using Agglomerative Clustering", for_level=1)
            distance_matrix = self.get_distance_matrix(trajectories=trajectories, similarity_measure=similarity_measure)
            labels, clusterer = clustering_with_AgglomerativeClustering(distance_matrix=distance_matrix,
                                                                        threshold=self.config_Agglomerative.distance_threshold,
                                                                        linkage=self.config_Agglomerative.linkage)
            # medoids = get_cluster_medoids(cluster_labels=labels, distance_matrix=distance_matrix)
            self.print_info(f"Number of unique labels: {len(np.unique(labels))}", for_level=2)
            medoids = extract_medoids_as_representatives(distance_matrix=distance_matrix, labels=labels)
            return medoids, labels, clusterer, "Agglomerative"
        elif cluster_method == "Agglomerative_K":
            self.print_info("Clustering using Agglomerative_K Clustering", for_level=1)
            distance_matrix = self.get_distance_matrix(trajectories=trajectories, similarity_measure=similarity_measure)
            labels, clusterer = clustering_with_Agglomerative_K_Clustering(
                n_clusters=self.config_Agglomerative_K.n_clusters,
                linkage=self.config_Agglomerative_K.linkage,
                distance_matrix=distance_matrix)
            # medoids = get_cluster_medoids(cluster_labels=labels, distance_matrix=distance_matrix)
            self.print_info(f"Number of unique labels: {len(np.unique(labels))}", for_level=2)
            medoids = extract_medoids_as_representatives(distance_matrix=distance_matrix, labels=labels)
            return medoids, labels, clusterer, "Agglomerative_K"
        elif cluster_method == "DBSCAN":
            self.print_info(f"Clustering using DBSCAN with eps={self.config_DBSCAN.eps}", for_level=1)
            distance_matrix = self.get_distance_matrix(trajectories=trajectories, similarity_measure=similarity_measure)
            labels, clusterer = clustering_with_DBSCAN(distance_matrix=distance_matrix, eps=self.config_DBSCAN.eps,
                                                       min_samples=self.config_DBSCAN.min_samples)
            # medoids = get_cluster_medoids(cluster_labels=labels, distance_matrix=distance_matrix)
            self.print_info(f"Number of unique labels: {len(np.unique(labels))}", for_level=2)
            medoids = extract_medoids_as_representatives(distance_matrix=distance_matrix, labels=labels)
            return medoids, labels, clusterer, "DBSCAN"

        else:
            raise Exception(f"Invalid cluster method {cluster_method}")

    def print_info(self, info, for_level, color=None):
        """
        Used for printing information
        :param info: The information to be printed
        :param for_level: The level for which information is printed
        :param color: The color of the printed information
        """
        color_to_use = self.color if color is None else color
        level_name = None
        if for_level == 1:
            level_name = "INFO"
        elif for_level == 2:
            level_name = "DEBUG, INFO"
        elif for_level == 3:
            print(f"{RED}Clustering warning [WARNING]: {info}{RESET}")
            return

        if self.verbose_level >= for_level:
            print(f"{color_to_use}Clustering info [{level_name}]: {info}{RESET}")

    def get_distance_matrix(self, trajectories, similarity_measure):
        """
        Distance matrix computation
        """

        new_trajectories, nr_skipped, initial_nr, percentage = skip_trajectory_states(trajectories=trajectories,
                                                                                      percentage=self.skip_percentage)
        self.print_info(f"Number of states skipped: {nr_skipped} out of {initial_nr} ({percentage}%)\n", for_level=2)
        if self.name_measure == "rmsd":
            start_time = time.perf_counter()
            distance_matrix = build_RMSE_distance_matrix_fast(new_trajectories)
            end_time = time.perf_counter()
            total_time = end_time - start_time
            self.print_info(f"Computing the fast RMSD distance matrix took: {total_time:.2f} seconds", for_level=2)
            return distance_matrix

        if self.multiproc:
            start_time = time.perf_counter()
            distance_matrix = build_distance_matrix_multiproc(new_trajectories, similarity_measure, self.nr_processes)
            end_time = time.perf_counter()
            total_time = end_time - start_time
            self.print_info(f"Computing the distance matrix took: {total_time:.2f} seconds (Multiprocessing)",
                            for_level=2)

        elif self.multithreading:
            start_time = time.perf_counter()
            distance_matrix = build_distance_matrix_multithreading(new_trajectories, similarity_measure,
                                                                   self.nr_threads)
            end_time = time.perf_counter()
            total_time = end_time - start_time
            self.print_info(f"Computing the distance matrix took: {total_time:.2f} seconds (Multithreading)",
                            for_level=2)

        else:
            start_time = time.perf_counter()
            distance_matrix = build_distance_matrix(new_trajectories, similarity_measure)
            end_time = time.perf_counter()
            total_time = end_time - start_time
            self.print_info(f"Computing the distance matrix took: {total_time:.2f} seconds", for_level=2)
        return distance_matrix

    def constructor_text(self, measure_name, cluster_method_name):
        """
        Method for text creation (DEBUG level)
        """
        if self.multiproc:
            text_multiproc = f"Multiprocessing activated with {self.nr_processes} worker processes (Multithreading deactivated)."
        elif self.multithreading:
            text_multiproc = f"Multithreading activated with {self.nr_threads} worker threads (Multiprocessing deactivated)."
        else:
            text_multiproc = "Multiprocessing deactivated.\nMultithreading deactivated."

        if self.application_stage == 0:
            text_stage = f"Application stage: {self.application_stage} (Before collision checks).\n"
        else:
            text_stage = f"Application stage: {self.application_stage} (After collision checks).\n"

        text = (f"Initialization Complete of Trajectory Clusterer\nMethod name: {cluster_method_name}\n"
                f"{text_stage}"
                f"Measure for trajectory similarity: {measure_name}\n"
                f"Verbose level: {self.verbose_level}\n"
                f"Create plots: {self.plot_config.create_plots}\n{text_multiproc}\n")
        return text

    def enough_trajectories(self, trajectories, cluster_method):
        """
        Method for checking if there are enough trajectories to cluster
        """
        if cluster_method == "KMeans":
            if len(trajectories) <= self.config_KMeans.n_clusters:
                self.print_info(
                    f"No clustering needed for {len(trajectories)} trajectories,"
                    f" given {self.config_KMeans.n_clusters} required clusters.", for_level=1)
                return False
            else:
                return True
        elif cluster_method == "Agglomerative_K":
            if len(trajectories) <= self.config_Agglomerative_K.n_clusters:
                self.print_info(
                    f"No clustering needed for {len(trajectories)} trajectories,"
                    f" given {self.config_KMeans.n_clusters} required clusters.", for_level=1)
                return False
            else:
                return True
        return True
