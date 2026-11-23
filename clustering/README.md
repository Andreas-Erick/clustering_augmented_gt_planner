# Trajectory Clustering Framework
This trajectory clustering framework allows the use of the following clustering algorithms: DBSCAN, HDBSCAN, K-Means, and Agglomerative Clustering.
The available distance metrics are: Euclidean distance, RMSD, Fréchet distance and Hausdorff distance.
## Folder Structure
```
├─ plots                        # directory for storing plots
├─ ClusterPlotCreator.py        # optional plot observer (bar charts, trajectories coloured by cluster)
├─ methods.py                   # clustering methods and representative selection (medoids / closest to centroid)
├─ metrics.py                   # distance metrics on (T, 2) point arrays and the distance-matrix builder
└─ TrajectoryClusterer.py       # cluster(points, spec) and TrajectoryClusterer (built from the YAML config)
```

## Usage
The trajectory sampler builds one `TrajectoryClusterer` from the `trajectory_clusterer` and `cluster_plot_creator`
sections of `configurations/config_gt_planner.yaml` and calls `reduce(trajectories, stage)` before and after the
collision checks; clustering runs only at the configured `application_stage` (0 = before, 1 = after collision checks).

To experiment without the planner, call the pure function on point arrays:

```python
from clustering.TrajectoryClusterer import ClusteringSpec, cluster
result = cluster(points, ClusteringSpec("Agglomerative_K", "rmsd", {"n_clusters": 15, "linkage": "average"}))
result.representatives  # indices of one trajectory per cluster
```

## References
- [1] F. Pedregosa et al. “Scikit-learn: Machine Learning in Python.” In: Journal of Machine Learning Research 12 (2011), pp. 2825–2830.
- [2] L. Buitinck et al. “API design for machine learning software: experiences from the scikit-learn project.” In: ECML PKDD Workshop: Languages for Data Mining and Machine Learning. 2013, pp. 108–122.
- [3] C. R. Harris et al. “Array programming with NumPy.” In: Nature 585.7825 (Sept. 2020), pp. 357–362.
- [4] P. Virtanen et al. “SciPy 1.0: Fundamental Algorithms for Scientific Computing in Python.” In: Nature Methods 17 (2020), pp. 261–272.
- [5] A. Taha and A. Hanbury. “An Efficient Algorithm for Calculating the Exact Hausdorff Distance.” In: IEEE Transactions on Pattern Analysis and Machine Intelligence 37.11 (2015), pp. 2153–2163.
- [6] T. Eiter and H. Manilla. Computing discrete Fréchet distance. Tech. Rep. CD-TR 94/64. Vienna, Austria: Information Systems Dept., Technical University of Vienna, 1994.