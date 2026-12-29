"""Standard-library bat algorithm and helpers for numeric data clustering."""

import csv
import math
import random
from pathlib import Path
import statistics
import time


LABEL_HEADERS = {"class", "label", "species", "target", "wine"}


def load_csv_dataset(path):
    """Load numeric CSV features and infer an optional class/label column."""
    path = Path(path)
    with path.open("r", newline="", encoding="utf-8-sig") as source:
        rows = list(csv.reader(source))
    if len(rows) < 2:
        raise ValueError("The CSV must contain a header and at least one data row.")

    headers = [header.strip() for header in rows[0]]
    if not headers or any(not header for header in headers):
        raise ValueError("Every CSV column must have a header.")
    if len(set(headers)) != len(headers):
        raise ValueError("CSV column headers must be unique.")

    data_rows = [row for row in rows[1:] if any(value.strip() for value in row)]
    if not data_rows:
        raise ValueError("The CSV does not contain any data rows.")
    for row_number, row in enumerate(data_rows, start=2):
        if len(row) != len(headers):
            raise ValueError(
                f"Row {row_number} has {len(row)} columns; expected {len(headers)}."
            )

    named_labels = [
        index for index, header in enumerate(headers)
        if header.casefold() in LABEL_HEADERS
    ]
    non_numeric = []
    for column in range(len(headers)):
        if column in named_labels:
            continue
        try:
            for row in data_rows:
                value = float(row[column])
                if not math.isfinite(value):
                    raise ValueError
        except ValueError:
            non_numeric.append(column)

    if named_labels:
        label_column = named_labels[0]
    elif len(non_numeric) == 1:
        label_column = non_numeric[0]
    elif len(non_numeric) > 1:
        names = ", ".join(headers[index] for index in non_numeric)
        raise ValueError(
            f"Found multiple non-numeric columns ({names}); "
            "expected one label column and numeric features."
        )
    else:
        label_column = None

    feature_columns = [
        index for index in range(len(headers)) if index != label_column
    ]
    if not feature_columns:
        raise ValueError("The CSV must contain at least one numeric feature.")

    features = []
    for row_number, row in enumerate(data_rows, start=2):
        values = []
        for column in feature_columns:
            try:
                value = float(row[column])
            except ValueError as error:
                raise ValueError(
                    f"Row {row_number}, column '{headers[column]}' is not numeric."
                ) from error
            if not math.isfinite(value):
                raise ValueError(
                    f"Row {row_number}, column '{headers[column]}' must be finite."
                )
            values.append(value)
        features.append(values)

    target_labels = None
    target_name = None
    if label_column is not None:
        target_labels = [row[label_column].strip() for row in data_rows]
        if any(not label for label in target_labels):
            raise ValueError(
                f"Column '{headers[label_column]}' contains an empty label."
            )
        target_name = headers[label_column]

    return features, [headers[index] for index in feature_columns], target_labels, target_name


def standardize_data(data):
    """Standardize each feature to mean zero and unit variance."""
    _validate_data(data)
    means = [sum(row[column] for row in data) / len(data)
             for column in range(len(data[0]))]
    scales = []
    for column, mean in enumerate(means):
        variance = sum((row[column] - mean) ** 2 for row in data) / len(data)
        scales.append(math.sqrt(variance) or 1.0)
    return [
        [(value - means[column]) / scales[column]
         for column, value in enumerate(row)]
        for row in data
    ]


def _validate_data(data):
    if not data or not data[0]:
        raise ValueError("Data must contain at least one row and one feature.")
    width = len(data[0])
    for row_index, row in enumerate(data):
        if len(row) != width:
            raise ValueError(f"Data row {row_index + 1} has an inconsistent width.")
        if any(not math.isfinite(float(value)) for value in row):
            raise ValueError("Data must contain only finite numeric values.")


def initialize_bat_population(data, n_clusters, n_bats=30, A_init=0.95,
                              r_init=0.1, seed=None):
    """Create bat positions, velocities, bounds, loudness, and pulse rates."""
    _validate_data(data)
    if not 1 <= n_clusters <= len(data):
        raise ValueError("n_clusters must be between 1 and the number of rows.")
    if n_bats < 1:
        raise ValueError("n_bats must be at least 1.")
    if not 0 <= A_init <= 1 or not 0 <= r_init <= 1:
        raise ValueError("Initial loudness and pulse rate must be between 0 and 1.")

    rng = random.Random(seed)
    dimensions = len(data[0])
    lower_bound = [min(row[column] for row in data)
                   for column in range(dimensions)] * n_clusters
    upper_bound = [max(row[column] for row in data)
                   for column in range(dimensions)] * n_clusters
    positions = []
    for _ in range(n_bats):
        centers = rng.sample(data, n_clusters)
        positions.append([value for center in centers for value in center])

    return {
        "positions": positions,
        "velocities": [[0.0] * (n_clusters * dimensions) for _ in range(n_bats)],
        "frequencies": [0.0] * n_bats,
        "loudness": [float(A_init)] * n_bats,
        "pulse_rates": [float(r_init)] * n_bats,
        "r_0": [float(r_init)] * n_bats,
        "lower_bound": lower_bound,
        "upper_bound": upper_bound,
    }


def _centers_from_position(position, n_clusters, dimensions):
    return [
        position[index * dimensions:(index + 1) * dimensions]
        for index in range(n_clusters)
    ]


def assign_clusters(data, centers):
    """Assign each row to its nearest center and return labels and squared error."""
    labels = []
    inertia = 0.0
    for row in data:
        best_cluster = min(
            range(len(centers)),
            key=lambda cluster: sum(
                (value - center_value) ** 2
                for value, center_value in zip(row, centers[cluster])
            ),
        )
        labels.append(best_cluster)
        inertia += sum(
            (value - center_value) ** 2
            for value, center_value in zip(row, centers[best_cluster])
        )
    return labels, inertia


def _local_random_walk(best_position, scale, rng, variant, spread):
    """Perturb every centroid coordinate independently around the best position."""
    beta = 1.5
    sigma = (
        math.gamma(1 + beta) * math.sin(math.pi * beta / 2)
        / (math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))
    ) ** (1 / beta)
    candidate = []
    for value in best_position:
        if variant == "levy":
            numerator = rng.gauss(0.0, sigma)
            denominator = abs(rng.gauss(0.0, 1.0)) ** (1 / beta)
            step = numerator / max(denominator, 1e-12) * 0.01 * spread
        else:
            step = rng.uniform(-1.0, 1.0)
        candidate.append(value + step * scale)
    return candidate


def _lloyd_refine(data, centers, max_iterations=300):
    """Polish initial centers with Lloyd's K-Means updates."""
    centers = [center[:] for center in centers]
    history = [assign_clusters(data, centers)[1]]
    for _ in range(max_iterations):
        labels, _ = assign_clusters(data, centers)
        sums = [[0.0] * len(data[0]) for _ in centers]
        counts = [0] * len(centers)
        for row, label in zip(data, labels):
            counts[label] += 1
            for dimension, value in enumerate(row):
                sums[label][dimension] += value
        updated = [
            [value / counts[index] for value in sums[index]]
            if counts[index] else centers[index]
            for index in range(len(centers))
        ]
        if updated == centers:
            break
        centers = updated
        _, inertia = assign_clusters(data, centers)
        history.append(inertia)
    labels, inertia = assign_clusters(data, centers)
    return centers, labels, inertia, history


def kmeans_clustering(data, n_clusters, n_init=10, max_iterations=300, seed=None):
    """Cluster data with K-Means using multiple seeded random initializations."""
    _validate_data(data)
    if not 1 <= n_clusters <= len(data):
        raise ValueError("n_clusters must be between 1 and the number of rows.")
    if n_init < 1 or max_iterations < 1:
        raise ValueError("n_init and max_iterations must be at least 1.")

    rng = random.Random(seed)
    best = None
    for _ in range(n_init):
        initial = [row[:] for row in rng.sample(data, n_clusters)]
        centers, labels, inertia, history = _lloyd_refine(
            data, initial, max_iterations
        )
        if best is None or inertia < best[2]:
            best = centers, labels, inertia, history
    centers, labels, inertia, history = best
    return {
        "centers": centers,
        "labels": labels,
        "inertia": inertia,
        "iterations": len(history) - 1,
        "history": history,
        "parameters": {
            "n_clusters": n_clusters,
            "n_init": n_init,
            "iterations": len(history) - 1,
            "seed": seed,
            "variant": "kmeans",
        },
    }


def bat_clustering(data, n_clusters, n_bats=30, iterations=150, f_min=0.0,
                   f_max=2.0, A_init=0.95, alpha=0.9, r_init=0.1,
                   gamma=0.9, seed=None, variant="standard"):
    """Minimize within-cluster squared error with the bat metaheuristic."""
    _validate_data(data)
    if not 2 <= n_clusters < len(data):
        raise ValueError("n_clusters must be at least 2 and less than row count.")
    if iterations < 1:
        raise ValueError("iterations must be at least 1.")
    if f_min < 0 or f_max < f_min:
        raise ValueError("Frequencies must satisfy 0 <= f_min <= f_max.")
    if not 0 < alpha <= 1 or gamma < 0:
        raise ValueError("alpha must be in (0, 1] and gamma must be non-negative.")
    if variant not in {"standard", "inertia", "levy", "hybrid_kmeans"}:
        raise ValueError(
            "variant must be 'standard', 'inertia', 'levy', or 'hybrid_kmeans'."
        )

    rng = random.Random(seed)
    population = initialize_bat_population(
        data, n_clusters, n_bats, A_init, r_init, seed
    )
    dimensions = len(data[0])
    positions = population["positions"]
    velocities = population["velocities"]
    loudness = population["loudness"]
    pulse_rates = population["pulse_rates"]
    initial_pulse_rates = population["r_0"]
    lower_bound = population["lower_bound"]
    upper_bound = population["upper_bound"]

    personal_best_positions = [position[:] for position in positions]
    personal_best_costs = [
        assign_clusters(data, _centers_from_position(position, n_clusters, dimensions))[1]
        for position in positions
    ]
    best_index = min(range(n_bats), key=personal_best_costs.__getitem__)
    best_position = personal_best_positions[best_index][:]
    best_cost = personal_best_costs[best_index]
    history = [best_cost]

    for iteration in range(1, iterations + 1):
        for bat in range(n_bats):
            frequency = rng.uniform(f_min, f_max)
            population["frequencies"][bat] = frequency
            candidate = []
            inertia_weight = 0.9 - 0.5 * (iteration - 1) / max(iterations - 1, 1)
            for dimension in range(len(positions[bat])):
                previous_velocity = velocities[bat][dimension]
                if variant == "inertia":
                    previous_velocity *= inertia_weight
                velocity = previous_velocity + (
                    positions[bat][dimension] - best_position[dimension]
                ) * frequency
                velocities[bat][dimension] = velocity
                value = positions[bat][dimension] + velocity
                candidate.append(min(upper_bound[dimension],
                                     max(lower_bound[dimension], value)))

            if rng.random() > pulse_rates[bat]:
                walk = _local_random_walk(
                    best_position, sum(loudness) / len(loudness), rng,
                    variant,
                    max(high - low for low, high in zip(lower_bound, upper_bound)),
                )
                candidate = [
                    min(upper_bound[index], max(lower_bound[index], value))
                    for index, value in enumerate(walk)
                ]

            candidate_cost = assign_clusters(
                data, _centers_from_position(candidate, n_clusters, dimensions)
            )[1]
            if rng.random() < loudness[bat] and candidate_cost < personal_best_costs[bat]:
                positions[bat] = candidate
                personal_best_positions[bat] = candidate[:]
                personal_best_costs[bat] = candidate_cost
                loudness[bat] *= alpha
                pulse_rates[bat] = initial_pulse_rates[bat] * (
                    1.0 - math.exp(-gamma * iteration)
                )
                if candidate_cost < best_cost:
                    best_position = candidate[:]
                    best_cost = candidate_cost
        history.append(best_cost)

    centers = _centers_from_position(best_position, n_clusters, dimensions)
    if variant == "hybrid_kmeans":
        centers, labels, inertia, refinement_history = _lloyd_refine(data, centers)
        history.extend(refinement_history[1:])
    else:
        labels, inertia = assign_clusters(data, centers)
    return {
        "centers": centers,
        "labels": labels,
        "inertia": inertia,
        "iterations": iterations,
        "history": history,
        "parameters": {
            "n_clusters": n_clusters,
            "n_bats": n_bats,
            "iterations": iterations,
            "f_min": f_min,
            "f_max": f_max,
            "A_init": A_init,
            "alpha": alpha,
            "r_init": r_init,
            "gamma": gamma,
            "seed": seed,
            "variant": variant,
        },
    }


def class_centroids(data, labels):
    """Calculate one feature-space centroid for each known class label."""
    _validate_data(data)
    if len(labels) != len(data):
        raise ValueError("There must be one class label per data row.")
    groups = {}
    counts = {}
    for row, label in zip(data, labels):
        total = groups.setdefault(label, [0.0] * len(row))
        for dimension, value in enumerate(row):
            total[dimension] += value
        counts[label] = counts.get(label, 0) + 1
    return [
        [value / counts[label] for value in groups[label]]
        for label in groups
    ]


def centroid_error_metrics(actual_centers, predicted_centers):
    """Compare predicted centers with their nearest known class centroids."""
    if not actual_centers or not predicted_centers:
        raise ValueError("Both actual and predicted centers must be non-empty.")
    dimensions = len(actual_centers[0])
    if any(len(center) != dimensions for center in actual_centers + predicted_centers):
        raise ValueError("All centers must have the same number of coordinates.")

    matched = []
    for predicted in predicted_centers:
        actual = min(
            actual_centers,
            key=lambda center: sum((a - p) ** 2 for a, p in zip(center, predicted)),
        )
        matched.extend(zip(actual, predicted))

    errors = [predicted - actual for actual, predicted in matched]
    absolute_errors = [abs(error) for error in errors]
    mre = sum(
        error / max(abs(actual), 1e-12)
        for error, (actual, _) in zip(absolute_errors, matched)
    ) / len(matched)
    mean_actual = sum(actual for actual, _ in matched) / len(matched)
    squared_error = sum(error * error for error in errors)
    actual_variation = sum((actual - mean_actual) ** 2 for actual, _ in matched)
    rse = squared_error / actual_variation if actual_variation else (
        0.0 if squared_error == 0 else math.inf
    )
    return {
        "MRE": mre,
        "RSE": rse,
        "MAE": sum(absolute_errors) / len(absolute_errors),
        "RMSE": math.sqrt(squared_error / len(errors)),
    }


def cluster_feature_profiles(raw_features, headers, labels, target=None):
    """Profile predicted clusters in original units and align them to true classes."""
    _validate_data(raw_features)
    if len(headers) != len(raw_features[0]):
        raise ValueError("There must be one feature header per data column.")
    if len(labels) != len(raw_features):
        raise ValueError("There must be one predicted cluster label per data row.")
    if target is not None and len(target) != len(raw_features):
        raise ValueError("There must be one true class label per data row.")

    clusters = {}
    for row, label in zip(raw_features, labels):
        clusters.setdefault(label, []).append(row)

    classes = list(dict.fromkeys(target)) if target is not None else []
    contingency = {
        cluster_id: {class_label: 0 for class_label in classes}
        for cluster_id in clusters
    }
    if target is not None:
        for cluster_id, class_label in zip(labels, target):
            contingency[cluster_id][class_label] += 1

    class_means = {}
    if target is not None:
        class_means = dict(zip(classes, class_centroids(raw_features, target)))

    profiles = []
    cluster_means = []
    for cluster_id, rows in clusters.items():
        means = [
            statistics.mean(row[column] for row in rows)
            for column in range(len(headers))
        ]
        cluster_means.append(means)
        class_counts = contingency[cluster_id]
        matched_class = (
            max(classes, key=lambda class_label: class_counts[class_label])
            if classes else None
        )
        profiles.append({
            "cluster_id": cluster_id,
            "count": len(rows),
            "means": dict(zip(headers, means)),
            "stddevs": {
                header: statistics.pstdev(row[column] for row in rows)
                for column, header in enumerate(headers)
            },
            "class_counts": class_counts,
            "matched_class": matched_class,
            "purity": (
                class_counts[matched_class] / len(rows)
                if matched_class is not None else None
            ),
            "true_class_means": (
                dict(zip(headers, class_means[matched_class]))
                if matched_class is not None else None
            ),
        })

    centroid_errors = None
    if target is not None:
        standardized_features = standardize_data(raw_features)
        standardized_clusters = {}
        for row, label in zip(standardized_features, labels):
            standardized_clusters.setdefault(label, []).append(row)
        standardized_means = [
            [
                statistics.mean(row[column] for row in standardized_clusters[cluster_id])
                for column in range(len(headers))
            ]
            for cluster_id in clusters
        ]
        actual_raw_centers = class_centroids(raw_features, target)
        actual_standardized_centers = class_centroids(standardized_features, target)
        centroid_errors = {
            "raw_feature_units": centroid_error_metrics(
                actual_raw_centers, cluster_means
            ),
            "standardized": centroid_error_metrics(
                actual_standardized_centers, standardized_means
            ),
        }

    return {
        "clusters": profiles,
        "classes": classes,
        "contingency": contingency,
        "class_means": {
            class_label: dict(zip(headers, means))
            for class_label, means in class_means.items()
        },
        "centroid_errors": centroid_errors,
    }


def silhouette_score(data, labels):
    """Calculate the exact mean silhouette coefficient (range -1 to 1)."""
    _validate_data(data)
    if len(labels) != len(data):
        raise ValueError("There must be one cluster label per data row.")
    groups = {}
    for index, label in enumerate(labels):
        groups.setdefault(label, []).append(index)
    if len(groups) < 2 or len(groups) >= len(data):
        return 0.0

    scores = []
    for index, row in enumerate(data):
        own_group = groups[labels[index]]
        if len(own_group) == 1:
            scores.append(0.0)
            continue
        intra = sum(
            math.sqrt(sum((a - b) ** 2 for a, b in zip(row, data[other])))
            for other in own_group if other != index
        ) / (len(own_group) - 1)
        nearest_other = min(
            sum(math.sqrt(sum((a - b) ** 2 for a, b in zip(row, data[other])))
                for other in members) / len(members)
            for label, members in groups.items() if label != labels[index]
        )
        denominator = max(intra, nearest_other)
        scores.append(
            (nearest_other - intra) / denominator if denominator else 0.0
        )
    return sum(scores) / len(scores)


def adjusted_rand_index(actual, predicted):
    """Compare cluster assignments with known labels using adjusted Rand index."""
    if len(actual) != len(predicted) or not actual:
        raise ValueError("Label collections must have the same non-zero length.")
    actual_groups = {}
    predicted_groups = {}
    cells = {}
    for true_label, cluster in zip(actual, predicted):
        actual_groups[true_label] = actual_groups.get(true_label, 0) + 1
        predicted_groups[cluster] = predicted_groups.get(cluster, 0) + 1
        cells[(true_label, cluster)] = cells.get((true_label, cluster), 0) + 1

    choose_two = lambda count: count * (count - 1) / 2
    cell_pairs = sum(choose_two(count) for count in cells.values())
    actual_pairs = sum(choose_two(count) for count in actual_groups.values())
    predicted_pairs = sum(choose_two(count) for count in predicted_groups.values())
    total_pairs = choose_two(len(actual))
    if total_pairs == 0:
        return 1.0
    expected = actual_pairs * predicted_pairs / total_pairs
    maximum = (actual_pairs + predicted_pairs) / 2
    if maximum == expected:
        return 1.0
    return (cell_pairs - expected) / (maximum - expected)


def principal_component_projection(data, points=None):
    """Project rows or other feature-space points using this data's PCA basis."""
    _validate_data(data)
    standardized = standardize_data(data)
    dimensions = len(standardized[0])
    means = [sum(row[column] for row in data) / len(data)
             for column in range(dimensions)]
    scales = [
        math.sqrt(sum((row[column] - means[column]) ** 2 for row in data) / len(data))
        or 1.0
        for column in range(dimensions)
    ]
    source = data if points is None else points
    _validate_data(source)
    if len(source[0]) != dimensions:
        raise ValueError("Projected points must have the same feature dimensions.")
    if dimensions == 1:
        return [
            [(row[0] - means[0]) / scales[0], 0.0]
            for row in source
        ]

    covariance = [[
        sum(row[left] * row[right] for row in standardized) / len(standardized)
        for right in range(dimensions)
    ] for left in range(dimensions)]
    eigenvectors = [[float(left == right) for right in range(dimensions)]
                    for left in range(dimensions)]

    for _ in range(max(1, dimensions * dimensions * 10)):
        p, q = max(
            ((p, q) for p in range(dimensions) for q in range(p + 1, dimensions)),
            key=lambda pair: abs(covariance[pair[0]][pair[1]]),
        )
        if abs(covariance[p][q]) < 1e-12:
            break
        angle = 0.5 * math.atan2(
            2.0 * covariance[p][q], covariance[q][q] - covariance[p][p]
        )
        cosine = math.cos(angle)
        sine = math.sin(angle)
        app, aqq, apq = covariance[p][p], covariance[q][q], covariance[p][q]
        for index in range(dimensions):
            if index not in (p, q):
                aip, aiq = covariance[index][p], covariance[index][q]
                covariance[index][p] = covariance[p][index] = cosine * aip - sine * aiq
                covariance[index][q] = covariance[q][index] = sine * aip + cosine * aiq
        covariance[p][p] = (
            cosine * cosine * app - 2.0 * sine * cosine * apq + sine * sine * aqq
        )
        covariance[q][q] = (
            sine * sine * app + 2.0 * sine * cosine * apq + cosine * cosine * aqq
        )
        covariance[p][q] = covariance[q][p] = 0.0
        for index in range(dimensions):
            vip, viq = eigenvectors[index][p], eigenvectors[index][q]
            eigenvectors[index][p] = cosine * vip - sine * viq
            eigenvectors[index][q] = sine * vip + cosine * viq

    components = sorted(
        range(dimensions), key=lambda index: covariance[index][index], reverse=True
    )[:2]
    return [
        [
            sum(((row[column] - means[column]) / scales[column]) *
                eigenvectors[column][component]
                for column in range(dimensions))
            for component in components
        ]
        for row in source
    ]

def _pad_history(history, target_length):
    """Extend a converged history list to match target_length for plotting."""
    if not history:
        return [0.0] * target_length
    if len(history) >= target_length:
        return history[:target_length]
    return history + [history[-1]] * (target_length - len(history))


def _summarize_values(values):
    """Compute best (min), worst (max), mean, and sample std for a metric."""
    return {
        "best": min(values),
        "worst": max(values),
        "mean": statistics.mean(values),
        "std": statistics.stdev(values) if len(values) > 1 else 0.0,
    }


def run_comparison_benchmark(
    data,
    n_clusters,
    target=None,
    n_runs=10,
    n_bats=30,
    iterations=150,
    base_seed=7,
    improved_variant="hybrid_kmeans",
):
    """Run multiple independent trials comparing K-Means, Standard BA, and Improved BA."""
    _validate_data(data)
    if n_runs < 1:
        raise ValueError("n_runs must be at least 1.")

    actual_centers = class_centroids(data, target) if target is not None else None
    algorithms = [
        ("K-Means", "kmeans"),
        ("Standard BA", "standard"),
        (f"Improved BA ({improved_variant})", improved_variant),
    ]

    summary = {}
    mean_histories = {}
    last_runs = {}

    for label, mode in algorithms:
        sse_list, sil_list, ari_list, rmse_list, time_ms_list = [], [], [], [], []
        padded_histories = []

        for run_idx in range(n_runs):
            seed = base_seed + run_idx
            start = time.perf_counter()
            if mode == "kmeans":
                res = kmeans_clustering(
                    data, n_clusters, n_init=1, max_iterations=iterations, seed=seed
                )
            else:
                res = bat_clustering(
                    data,
                    n_clusters,
                    n_bats=n_bats,
                    iterations=iterations,
                    seed=seed,
                    variant=mode,
                )
            elapsed_ms = (time.perf_counter() - start) * 1000.0

            sse_list.append(res["inertia"])
            sil_list.append(silhouette_score(data, res["labels"]))
            time_ms_list.append(elapsed_ms)
            padded_histories.append(_pad_history(res["history"], iterations + 1))

            if target is not None:
                ari_list.append(adjusted_rand_index(target, res["labels"]))
                err = centroid_error_metrics(actual_centers, res["centers"])
                rmse_list.append(err["RMSE"])

            last_runs[label] = res

        summary[label] = {
            "runs": n_runs,
            "sse": _summarize_values(sse_list),
            "silhouette": _summarize_values(sil_list),
            "time_ms": _summarize_values(time_ms_list),
            "ari": _summarize_values(ari_list) if ari_list else None,
            "rmse": _summarize_values(rmse_list) if rmse_list else None,
        }
        mean_histories[label] = [
            statistics.mean(hist[step] for hist in padded_histories)
            for step in range(iterations + 1)
        ]

    return {
        "summary": summary,
        "mean_histories": mean_histories,
        "last_runs": last_runs,
    }


def export_benchmark_csv(benchmark, output_path):
    """Save multi-run comparison metrics to a CSV file for reports/slides."""
    output_path = Path(output_path)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "Algorithm",
            "Runs",
            "SSE_Best",
            "SSE_Worst",
            "SSE_Mean",
            "SSE_Std",
            "Silhouette_Mean",
            "ARI_Mean",
            "Centroid_RMSE_Mean",
            "Time_ms_Mean",
        ])
        for name, stats in benchmark["summary"].items():
            writer.writerow([
                name,
                stats["runs"],
                f"{stats['sse']['best']:.4f}",
                f"{stats['sse']['worst']:.4f}",
                f"{stats['sse']['mean']:.4f}",
                f"{stats['sse']['std']:.4f}",
                f"{stats['silhouette']['mean']:.4f}",
                f"{stats['ari']['mean']:.4f}" if stats["ari"] else "N/A",
                f"{stats['rmse']['mean']:.4f}" if stats["rmse"] else "N/A",
                f"{stats['time_ms']['mean']:.2f}",
            ])


def export_feature_profiles_csv(profiles, headers, output_path):
    """Export cluster means, matched-class means, and class contingency counts."""
    classes = profiles["classes"]
    feature_headers = [
        f"Cluster mean: {header}" for header in headers
    ] + [
        f"Matched class mean: {header}" for header in headers
    ] + [
        f"Cluster standard deviation: {header}" for header in headers
    ]
    output_headers = [
        "Cluster ID",
        "Cluster count",
        "Matched true class",
        "Purity",
        *(f"True class count: {class_label}" for class_label in classes),
        *feature_headers,
    ]

    output_path = Path(output_path)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(output_headers)
        for profile in profiles["clusters"]:
            matched_means = profile["true_class_means"] or {}
            writer.writerow([
                profile["cluster_id"],
                profile["count"],
                profile["matched_class"] if profile["matched_class"] is not None else "",
                profile["purity"] if profile["purity"] is not None else "",
                *(profile["class_counts"].get(class_label, 0) for class_label in classes),
                *(profile["means"][header] for header in headers),
                *(matched_means.get(header, "") for header in headers),
                *(profile["stddevs"][header] for header in headers),
            ])