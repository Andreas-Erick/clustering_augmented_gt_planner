from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

DEFAULT_PLOTS_DIRECTORY = Path(__file__).resolve().parent / "plots"


class ClusterPlotCreator:
    """
    Observer for TrajectoryClusterer that writes cluster-specific plots after each clustering.
    Plots go to <output_directory>/<scenario_name>/ (default output directory: clustering/plots).
    """

    def __init__(self, plot_config, output_directory: Path = DEFAULT_PLOTS_DIRECTORY):
        self.plot_config = plot_config
        self.output_directory = Path(output_directory)

    def __call__(
        self, result, points, method: str, metric: str, nr_before: int, nr_after: int
    ):
        if self.plot_config.colored_traj_based_on_cluster:
            self.plot_trajectories_colored_by_cluster(
                result.labels, points, method, metric
            )
        if self.plot_config.bar_chart_cluster_sizes:
            self.plot_cluster_sizes(result.labels, method, metric, nr_before)

    def _finish(self):
        if self.plot_config.show_plots:
            plt.show()
        plt.close()

    def plot_trajectories_colored_by_cluster(self, labels, points, method, metric):
        unique_labels = np.unique(labels)
        color_map = plt.get_cmap("magma")(np.linspace(0.2, 0.9, len(unique_labels)))
        label_to_color = {
            lab: color_map[i % len(color_map)]
            for i, lab in enumerate(unique_labels)
            if lab != -1
        }

        plt.figure(figsize=self.plot_config.figure_size)
        for label in unique_labels:
            if label == -1:
                color, alpha, zorder = "grey", 0.4, 1
            else:
                color, alpha, zorder = label_to_color[label], 0.5, 2
            for index in np.where(labels == label)[0]:
                x_coord, y_coord = points[index][:, 0], points[index][:, 1]
                plt.plot(
                    y_coord, x_coord, lw=0.8, color=color, alpha=alpha, zorder=zorder
                )

        plt.xlabel("x")
        plt.ylabel("y")
        plt.title(f"Trajectories colored by cluster, method {method}")
        plt.axis("equal")
        plt.grid(self.plot_config.use_grid)
        plt.savefig(self._path(method, metric), dpi=300)
        self._finish()

    def plot_cluster_sizes(self, labels, method, metric, nr_before):
        """bar chart of the trajectory distribution over clusters (written once per path)"""
        path = self._path(method, metric, suffix="_bar_chart")
        if path.exists():
            return
        unique, counts = np.unique(labels, return_counts=True)
        x_labels = [("noise" if lab == -1 else str(lab)) for lab in unique]

        plt.figure(figsize=self.plot_config.bar_chart_figure_size)
        plt.bar(x_labels, counts)
        plt.xlabel("Cluster label")
        plt.ylabel("Cluster size")
        plt.gca().yaxis.set_major_locator(MaxNLocator(integer=True))
        plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
        plt.savefig(path, dpi=300)
        plt.savefig(self._directory() / f"{method}_{nr_before}_bar_chart.pdf", dpi=300)
        self._finish()

    def _directory(self) -> Path:
        directory = self.output_directory / str(self.plot_config.scenario_name)
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    def _path(self, method, metric, suffix="") -> Path:
        # KMeans ignores the metric, so it is left out of the file name
        name = method if method == "KMeans" else f"{method}_{metric}"
        return self._directory() / f"{name}{suffix}.pdf"
