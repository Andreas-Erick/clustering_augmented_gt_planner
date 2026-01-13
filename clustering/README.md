# Trajectory Clustering Framework
This trajectory clustering framework allows the use of the following clustering algorithms: DBSCAN, HDBSCAN, K-Means, and Agglomerative Clustering.
The available distance metrics are: Euclidean distance, RMSD, Fréchet distance and Hausdorff distance.
## Folder Structure
```
├─ plots                        # directory for storing plots
├─ ClusterPlotCreator.py        # class for creating cluster-specific plots
├─ helper_functions.py          # helper fucntions used (examples include functions for computing the distance matrix)
├─ similarity_functions.py      # available distance metrics
└─ TrajectoryClusterer.py       # class for trajectory clustering
```

## References
- [1] F. Pedregosa et al. “Scikit-learn: Machine Learning in Python.” In: Journal of Machine Learning Research 12 (2011), pp. 2825–2830.
- [2] L. Buitinck et al. “API design for machine learning software: experiences from the scikit-learn project.” In: ECML PKDD Workshop: Languages for Data Mining and Machine Learning. 2013, pp. 108–122.
- [3] C. R. Harris et al. “Array programming with NumPy.” In: Nature 585.7825 (Sept. 2020), pp. 357–362.
- [4] P. Virtanen et al. “SciPy 1.0: Fundamental Algorithms for Scientific Computing in Python.” In: Nature Methods 17 (2020), pp. 261–272.
- [5] A. Taha and A. Hanbury. “An Efficient Algorithm for Calculating the Exact Hausdorff Distance.” In: IEEE Transactions on Pattern Analysis and Machine Intelligence 37.11 (2015), pp. 2153–2163.
- [6] T. Eiter and H. Manilla. Computing discrete Fréchet distance. Tech. Rep. CD-TR 94/64. Vienna, Austria: Information Systems Dept., Technical University of Vienna, 1994.