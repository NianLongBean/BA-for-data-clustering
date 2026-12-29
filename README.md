# Bat Algorithm for Data Clustering

A dependency-free Python implementation of bat-algorithm clustering with a
small Tkinter GUI. The included Iris and Wine CSV files can be clustered
without downloading data or installing Python packages.

## Run the GUI

From the project directory:

```powershell
py gui.py
```

Choose **Iris** or **Wine**, set the cluster count, bat population, iterations,
and algorithm, then click **Run clustering**. Use **Browse CSV...** to load
another CSV with a header row and numeric feature columns. The GUI automatically
runs K-Means as a baseline on startup. Each run displays only that algorithm's
result; click **Compare results** to open a grouped bar chart for K-Means and
the algorithms run for the current dataset and settings. It compares SSE/MRE/RSE
when class labels are available, or SSE/silhouette/runtime otherwise, and shows
the measured value above each bar. The comparison is logged to
`clustering.log`. The GUI runs clustering in a worker thread so it remains
responsive.

Features are standardized by default. This is especially important for Wine,
whose features have very different units and ranges. The plot shows a
two-dimensional principal-component projection alongside the SSE convergence
history, and marks the projected centroids. When the CSV has a detected class
column, centroid errors (MRE, RSE, MAE, and RMSE) and adjusted Rand index are
shown; class labels are evaluation-only and never used by an optimizer.

## Run from Python

```python
from pathlib import Path

from khoitao import (
    bat_clustering, centroid_error_metrics, class_centroids,
    kmeans_clustering, load_csv_dataset, standardize_data,
)

iris_csv = next(Path("Iris").glob("*/iris.csv"))
features, feature_names, known_labels, label_name = load_csv_dataset(iris_csv)
scaled_features = standardize_data(features)
result = bat_clustering(
    scaled_features, n_clusters=3, seed=7, variant="hybrid_kmeans"
)
baseline = kmeans_clustering(scaled_features, n_clusters=3, seed=7)
if known_labels is not None:
    errors = centroid_error_metrics(
        class_centroids(scaled_features, known_labels), result["centers"]
    )

print(result["inertia"])
print(baseline["inertia"], errors if known_labels is not None else "")
print(result["labels"])
```

`load_csv_dataset` automatically excludes a recognized label column named
`class`, `label`, `species`, `target`, or `wine`, as well as a single
non-numeric column. It returns numeric rows, feature names, optional label
values, and the optional label-column name. The numeric Wine class column is
excluded just like the textual Iris species column.

## Algorithm

Each bat encodes `k` cluster centers as one position vector. The objective is
the sum of squared distances from each row to its nearest center. For every
iteration, the optimizer:

1. Samples a frequency and updates each bat's velocity and position relative
   to the current best solution.
2. Uses a loudness-scaled local random walk around the best solution according
   to the bat's pulse rate.
3. Accepts improved personal solutions probabilistically, reduces loudness,
   and increases pulse rate over time.
4. Keeps the best solution seen so far and returns its centers, row
   assignments, inertia, and optimization history.

The public `bat_clustering` function accepts `n_clusters`, `n_bats`,
`iterations`, frequency limits, loudness/pulse parameters, a random `seed`,
and a `variant`: `standard`, `inertia`, `levy`, or `hybrid_kmeans`. The hybrid
variant refines BA's best centers with Lloyd's K-Means updates.
`kmeans_clustering` provides a multi-start baseline. `class_centroids` and
`centroid_error_metrics` compute nearest-centroid MRE, RSE, MAE, and RMSE
against ground-truth class centroids. Feature standardization is separate, so
callers can choose their own preprocessing.

## Tests

Run the standard-library tests with:

```powershell
py -m unittest
```
# BA-for-data-clustering
