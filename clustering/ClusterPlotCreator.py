import hdbscan
from hdbscan import plots as hdbscan_plots
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

from matplotlib.ticker import MaxNLocator

directory_of_this_file = Path(__file__).resolve().parent
root_directory = directory_of_this_file.parent
plots_directory = root_directory / "clustering" / "plots"

colors = [
    '#3b0f70', '#51127c', '#641a80', '#782281', '#8c2981',
    '#a1307e', '#b73779', '#ca3e72', '#de4968', '#ed5a5f',
    '#f7705c', '#fc8961', '#fe9f6d', '#feb77e', '#fecf92'
]

class ClusterPlotCreator:
    def __init__(self, cluster_method, measure_name, plot_config, cartesian_samples, labels, clusterer,
                 initial_nr_trajectories, final_nr_trajectories):
        self.cluster_method = cluster_method
        self.measure_name = measure_name
        self.plot_config = plot_config
        self.cartesian_samples = cartesian_samples
        self.labels = labels
        self.clusterer = clusterer
        self.scenario_name = plot_config.scenario_name

        self.initial_nr_trajectories = initial_nr_trajectories
        self.final_nr_trajectories = final_nr_trajectories

    def plot(self):
        if self.plot_config.colored_traj_based_on_cluster:
            self.plot_trajectories_colored_by_cluster()
        if self.plot_config.bar_chart_cluster_sizes:
            self.plot_cluster_sizes()

    def plot_trajectories_colored_by_cluster(self):
        unique_labels = np.unique(self.labels)
        cmap = plt.cm.get_cmap("magma")
        color_map = cmap(np.linspace(0.2, 0.9, len(unique_labels)))
        # color_map = plt.get_cmap("tab20")

        label_to_color = {
            lab: color_map[i % len(color_map)]
            for i, lab in enumerate(unique_labels) if lab != -1
        }
        # label_to_color = {
        #     lab: color_map(i % color_map.N) for i, lab in enumerate(unique_labels) if lab != -1
        # }
        plt.figure(figsize=self.plot_config.figure_size)

        for label in unique_labels:
            if label == -1:
                color = 'grey'
                alpha = 0.4
                zorder = 1
            else:
                color = label_to_color[label]
                alpha = 0.5
                zorder = 2

            indices = np.where(self.labels == label)[0]
            for index in indices:
                trajectory = self.cartesian_samples[index]
                x_coord = trajectory.x
                y_coord = trajectory.y
                plt.plot(y_coord, x_coord, lw=0.8, color=color, alpha=alpha, zorder=zorder)

        path = self.create_directory_path(cluster_method=self.cluster_method, measure_name=self.measure_name)
        plt.xlabel("x")
        plt.ylabel("y")
        plt.title(f"Trajectories colored by cluster, method {self.cluster_method}")
        plt.axis("equal")
        plt.grid(self.plot_config.use_grid)

        plt.savefig(path, dpi=300)
        plt.show()

    def plot_cluster_sizes(self):


        path, other_path = self.create_directory_path(cluster_method=self.cluster_method,
                                                      measure_name=self.measure_name,
                                                      bar_chart=True)
        if not path.exists():
            unique, counts = np.unique(self.labels, return_counts=True)
            x_labels = [("noise" if lab == -1 else str(lab)) for lab in unique]


            plt.figure(figsize=self.plot_config.bar_chart_figure_size)
            plt.bar(x_labels, counts)
            plt.xlabel("Cluster label")
            plt.ylabel("Cluster size")
            plt.gca().yaxis.set_major_locator(MaxNLocator(integer=True))
            plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
            #plt.title("Cluster sizes (including noise)") if self.cluster_method == "HDBSCAN" else plt.title("Cluster sizes")
            # plt.text(
            #     0.99, 0.99, additional_info,
            #     transform=plt.gca().transAxes,
            #     fontsize=9,
            #     va="top",
            #     ha="right",  # right-align text relative to x
            #     bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.7),
            # )

            plt.savefig(path, dpi=300)
            plt.savefig(other_path, dpi=300)
            plt.show()


    def create_directory_path(self, cluster_method, measure_name, bar_chart=False):
        plots_dir = plots_directory / str(self.scenario_name)
        plots_dir.mkdir(parents=False, exist_ok=True)
        other_path = None
        if cluster_method == "KMeans":
            if bar_chart:
                path = plots_dir / f"{self.cluster_method}_bar_chart.pdf"
                other_path = plots_dir / f"{self.cluster_method}_{self.initial_nr_trajectories}_bar_chart.pdf"
            else:
                path = plots_dir / f"{self.cluster_method}.pdf"
        else:
            if bar_chart:
                path = plots_dir / f"{self.cluster_method}_{measure_name}_bar_chart.pdf"
                other_path = plots_dir / f"{self.cluster_method}_{self.initial_nr_trajectories}_bar_chart.pdf"
            else:
                path = plots_dir / f"{self.cluster_method}_{measure_name}.pdf"
        return path,other_path

    def create_information_for_plots(self):
        info = f"Initial Number of Trajectories: {self.initial_nr_trajectories}\n"
        return info
