import csv
import random
import tempfile
import unittest
from pathlib import Path

from khoitao import (
    adjusted_rand_index,
    bat_clustering,
    centroid_error_metrics,
    cluster_feature_profiles,
    export_feature_profiles_csv,
    initialize_bat_population,
    _local_random_walk,
    kmeans_clustering,
    load_csv_dataset,
    principal_component_projection,
    silhouette_score,
    standardize_data,
)


ROOT = Path(__file__).resolve().parent


class DatasetLoadingTests(unittest.TestCase):
    def test_iris_and_wine_labels_are_excluded_from_features(self):
        iris_path = next((ROOT / "Iris").glob("*/iris.csv"))
        wine_path = next((ROOT / "wine").glob("*/wine.csv"))
        iris, iris_features, iris_labels, iris_label_name = load_csv_dataset(iris_path)
        wine, wine_features, wine_labels, wine_label_name = load_csv_dataset(wine_path)

        self.assertEqual((len(iris), len(iris_features), len(set(iris_labels))), (150, 4, 3))
        self.assertEqual(iris_label_name, "species")
        self.assertEqual((len(wine), len(wine_features), len(set(wine_labels))), (178, 13, 3))
        self.assertEqual(wine_label_name, "Wine")

    def test_infers_a_single_non_numeric_label(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.csv"
            path.write_text("x,y,group\n1,2,a\n3,4,b\n", encoding="utf-8")
            data, headers, labels, label_name = load_csv_dataset(path)
        self.assertEqual(data, [[1.0, 2.0], [3.0, 4.0]])
        self.assertEqual(headers, ["x", "y"])
        self.assertEqual(labels, ["a", "b"])
        self.assertEqual(label_name, "group")

    def test_rejects_multiple_non_numeric_columns(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.csv"
            path.write_text("x,group,city\n1,a,north\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "multiple non-numeric"):
                load_csv_dataset(path)


class BatClusteringTests(unittest.TestCase):
    def setUp(self):
        self.data = [
            [0.0, 0.0], [0.1, 0.2], [-0.1, 0.1],
            [10.0, 10.0], [10.1, 9.9], [9.9, 10.2],
            [20.0, 0.0], [20.2, 0.1], [19.9, -0.2],
        ]

    def test_population_has_expected_dimensions_and_is_seeded(self):
        first = initialize_bat_population(self.data, 3, n_bats=5, seed=7)
        second = initialize_bat_population(self.data, 3, n_bats=5, seed=7)
        self.assertEqual(first["positions"], second["positions"])
        self.assertEqual(len(first["positions"]), 5)
        self.assertEqual(len(first["positions"][0]), 6)
        self.assertEqual(len(first["velocities"][0]), 6)

    def test_bat_finds_separated_clusters_deterministically(self):
        first = bat_clustering(
            self.data, 3, n_bats=12, iterations=35, seed=11
        )
        second = bat_clustering(
            self.data, 3, n_bats=12, iterations=35, seed=11
        )
        self.assertEqual(first["labels"], second["labels"])
        self.assertAlmostEqual(first["inertia"], second["inertia"])
        self.assertEqual(len(first["labels"]), len(self.data))
        self.assertEqual(len(set(first["labels"])), 3)
        self.assertTrue(all(
            earlier >= later
            for earlier, later in zip(first["history"], first["history"][1:])
        ))
        self.assertLess(first["inertia"], 1.0)

    def test_centroid_error_metrics_zero_when_exact(self):
        centers = [[1.0, 3.0], [-2.0, 5.0]]
        metrics = centroid_error_metrics(centers, [centers[1], centers[0]])
        self.assertEqual(metrics["MAE"], 0.0)
        self.assertEqual(metrics["RMSE"], 0.0)
        self.assertEqual(metrics["MRE"], 0.0)
        self.assertEqual(metrics["RSE"], 0.0)

    def test_improved_variants_outperform_or_match_standard(self):
        standard = bat_clustering(
            self.data, 3, n_bats=20, iterations=45, seed=31
        )
        for variant in ("hybrid_kmeans", "levy"):
            with self.subTest(variant=variant):
                result = bat_clustering(
                    self.data, 3, n_bats=20, iterations=45,
                    seed=31, variant=variant,
                )
                self.assertLessEqual(result["inertia"], standard["inertia"] + 1e-12)

    def test_local_walk_perturbs_dimensions_independently(self):
        walk = _local_random_walk(
            [0.0] * 8, 1.0, random.Random(9), "standard", 1.0
        )
        self.assertGreater(len(set(walk)), 1)

    def test_kmeans_baseline_returns_centers_and_convergence(self):
        result = kmeans_clustering(self.data, 3, seed=7)
        self.assertEqual(len(result["centers"]), 3)
        self.assertEqual(len(result["labels"]), len(self.data))
        self.assertAlmostEqual(result["inertia"], result["history"][-1])
        self.assertTrue(all(
            earlier >= later
            for earlier, later in zip(result["history"], result["history"][1:])
        ))

    def test_metrics_and_projection(self):
        labels = [0, 0, 0, 1, 1, 1, 2, 2, 2]
        self.assertEqual(adjusted_rand_index(labels, labels), 1.0)
        self.assertGreater(silhouette_score(self.data, labels), 0.9)
        projection = principal_component_projection(standardize_data(self.data))
        self.assertEqual(len(projection), len(self.data))
        self.assertTrue(all(len(point) == 2 for point in projection))

    def test_feature_profiles_use_raw_units_and_match_ground_truth(self):
        raw_features = [
            [100.0, 1.0], [120.0, 3.0],
            [300.0, 9.0], [320.0, 11.0],
        ]
        target = ["north", "north", "south", "south"]
        scaled = standardize_data(raw_features)
        clustered = kmeans_clustering(scaled, 2, seed=7)

        profiles = cluster_feature_profiles(
            raw_features, ["distance", "size"], clustered["labels"], target
        )

        expected_means = {
            "north": {"distance": 110.0, "size": 2.0},
            "south": {"distance": 310.0, "size": 10.0},
        }
        self.assertEqual(len(profiles["clusters"]), 2)
        for profile in profiles["clusters"]:
            self.assertEqual(profile["count"], 2)
            self.assertEqual(profile["purity"], 1.0)
            matched_class = profile["matched_class"]
            self.assertIn(matched_class, expected_means)
            self.assertEqual(profile["class_counts"][matched_class], 2)
            self.assertEqual(profile["means"], expected_means[matched_class])
            self.assertEqual(
                profile["true_class_means"], expected_means[matched_class]
            )
        self.assertEqual(
            profiles["contingency"][profiles["clusters"][0]["cluster_id"]]
            [profiles["clusters"][0]["matched_class"]],
            2,
        )
        self.assertAlmostEqual(
            profiles["centroid_errors"]["raw_feature_units"]["RMSE"], 0.0
        )
        self.assertAlmostEqual(
            profiles["centroid_errors"]["standardized"]["RMSE"], 0.0
        )

    def test_feature_profiles_export_means_and_contingency_counts(self):
        raw_features = [[10.0], [12.0], [20.0], [22.0]]
        target = ["A", "A", "B", "B"]
        clustered = kmeans_clustering(standardize_data(raw_features), 2, seed=7)
        profiles = cluster_feature_profiles(
            raw_features, ["measurement"], clustered["labels"], target
        )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profiles.csv"
            export_feature_profiles_csv(profiles, ["measurement"], path)
            with path.open(newline="", encoding="utf-8") as source:
                rows = list(csv.reader(source))

        self.assertIn("True class count: A", rows[0])
        self.assertIn("Cluster mean: measurement", rows[0])
        self.assertIn("Matched class mean: measurement", rows[0])
        self.assertEqual(len(rows), 3)

    def test_silhouette_handles_identical_points(self):
        self.assertEqual(
            silhouette_score([[1.0], [1.0], [1.0], [1.0]], [0, 0, 1, 1]),
            0.0,
        )

    def test_invalid_cluster_count_is_rejected(self):
        with self.assertRaises(ValueError):
            bat_clustering(self.data, 1)


if __name__ == "__main__":
    unittest.main()
