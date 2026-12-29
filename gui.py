"""Tkinter interface for bat-algorithm data clustering."""

import logging
import queue
import statistics
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from khoitao import (
    adjusted_rand_index,
    bat_clustering,
    cluster_feature_profiles,
    export_feature_profiles_csv,
    kmeans_clustering,
    load_csv_dataset,
    principal_component_projection,
    silhouette_score,
    standardize_data,
)


ROOT = Path(__file__).resolve().parent
COLORS = [
    "#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c",
    "#0891b2", "#db2777", "#65a30d", "#4f46e5", "#ca8a04",
    "#0f766e", "#c026d3",
]


def _find_dataset(folder, filename):
    matches = sorted((ROOT / folder).glob(f"*/{filename}"))
    return matches[0] if matches else None


class ClusteringApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Bat Algorithm Data Clustering")
        self.root.geometry("1100x800")
        self.root.minsize(860, 650)
        self.result_queue = queue.Queue()
        self.comparison_results = {}
        self.worker_running = False
        self.dataset_paths = {
            "Iris": _find_dataset("Iris", "iris.csv"),
            "Wine": _find_dataset("wine", "wine.csv"),
        }
        self.custom_path = None

        available_datasets = [
            name for name, path in self.dataset_paths.items() if path is not None
        ]
        self.dataset_choice = tk.StringVar(
            value="Iris" if "Iris" in available_datasets
            else available_datasets[0] if available_datasets else "Browse CSV..."
        )
        self.cluster_count = tk.IntVar(value=3)
        self.bat_count = tk.IntVar(value=30)
        self.iteration_count = tk.IntVar(value=150)
        self.algorithm_choice = tk.StringVar(value="Standard BA")
        self.normalize = tk.BooleanVar(value=True)
        self.status = tk.StringVar(value="Choose settings, then click Run clustering.")
        self.summary = tk.StringVar(value="Results will appear here.")

        self._build_layout()
        self.root.after(0, self._start_baseline)

    def _build_layout(self):
        controls = ttk.LabelFrame(self.root, text="Clustering settings", padding=12)
        controls.pack(fill=tk.X, padx=12, pady=(12, 8))
        controls.columnconfigure(7, weight=1)

        ttk.Label(controls, text="Dataset").grid(row=0, column=0, sticky="w")
        dataset_values = [
            name for name, path in self.dataset_paths.items() if path is not None
        ] + ["Browse CSV..."]
        if not dataset_values:
            dataset_values = ["Browse CSV..."]
        self.dataset_box = ttk.Combobox(
            controls, textvariable=self.dataset_choice, values=dataset_values,
            state="readonly", width=18,
        )
        self.dataset_box.grid(row=0, column=1, padx=(6, 14), sticky="w")
        self.dataset_box.bind("<<ComboboxSelected>>", self._dataset_selected)

        ttk.Label(controls, text="Clusters").grid(row=0, column=2, sticky="w")
        ttk.Spinbox(
            controls, from_=2, to=100, textvariable=self.cluster_count, width=6
        ).grid(row=0, column=3, padx=(6, 14), sticky="w")
        ttk.Label(controls, text="Bats").grid(row=0, column=4, sticky="w")
        ttk.Spinbox(
            controls, from_=5, to=200, textvariable=self.bat_count, width=6
        ).grid(row=0, column=5, padx=(6, 14), sticky="w")
        ttk.Label(controls, text="Iterations").grid(row=0, column=6, sticky="w")
        ttk.Spinbox(
            controls, from_=10, to=2000, increment=10,
            textvariable=self.iteration_count, width=8,
        ).grid(row=0, column=7, padx=(6, 14), sticky="w")

        ttk.Label(controls, text="Algorithm").grid(row=1, column=0, sticky="w", pady=(10, 0))
        self.algorithm_box = ttk.Combobox(
            controls, textvariable=self.algorithm_choice,
            values=[
                "Standard BA", "Hybrid BA-KMeans", "Lévy Flight BA",
                "Inertia Weight BA", "K-Means (Baseline)",
            ],
            state="readonly", width=22,
        )
        self.algorithm_box.grid(
            row=1, column=1, columnspan=3, padx=(6, 14), sticky="w", pady=(10, 0)
        )
        self.normalize_box = ttk.Checkbutton(
            controls, text="Standardize features", variable=self.normalize
        )
        self.normalize_box.grid(row=1, column=4, columnspan=3, sticky="w", pady=(10, 0))
        self.run_button = ttk.Button(
            controls, text="Run clustering", command=self._start_clustering
        )
        self.run_button.grid(row=1, column=7, sticky="e", pady=(8, 0))
        self.compare_button = ttk.Button(
            controls, text="Compare results", command=self._show_comparison
        )
        self.compare_button.grid(row=2, column=7, sticky="e", pady=(8, 0))
        self.compare_button.configure(state=tk.DISABLED)

        result_frame = ttk.LabelFrame(self.root, text="Results", padding=10)
        result_frame.pack(fill=tk.X, padx=12, pady=8)
        ttk.Label(
            result_frame, textvariable=self.summary, justify=tk.LEFT,
            wraplength=850,
        ).pack(anchor="w")
        ttk.Label(
            result_frame, text="Real-Feature Cluster Verification",
        ).pack(anchor="w", pady=(8, 2))
        profile_frame = ttk.Frame(result_frame)
        profile_frame.pack(fill=tk.X, expand=True)
        self.profile_table = ttk.Treeview(
            profile_frame, columns=(
                "cluster_id", "row_count", "matched_class", "purity", "breakdown"
            ), show="headings", height=3,
        )
        self.profile_table.grid(row=0, column=0, sticky="nsew")
        profile_y_scroll = ttk.Scrollbar(
            profile_frame, orient=tk.VERTICAL, command=self.profile_table.yview
        )
        profile_y_scroll.grid(row=0, column=1, sticky="ns")
        profile_x_scroll = ttk.Scrollbar(
            profile_frame, orient=tk.HORIZONTAL, command=self.profile_table.xview
        )
        profile_x_scroll.grid(row=1, column=0, sticky="ew")
        self.profile_table.configure(
            yscrollcommand=profile_y_scroll.set,
            xscrollcommand=profile_x_scroll.set,
        )
        profile_frame.columnconfigure(0, weight=1)
        self.profile_export_button = ttk.Button(
            result_frame, text="Export feature profiles CSV",
            command=self._export_feature_profiles,
        )
        self.profile_export_button.pack(anchor="e", pady=(4, 0))
        self.profile_export_button.configure(state=tk.DISABLED)
        ttk.Label(
            self.root, textvariable=self.status, anchor="w",
        ).pack(fill=tk.X, padx=16, pady=(0, 6))

        plot_frame = ttk.LabelFrame(self.root, text="Clustering visualization", padding=8)
        plot_frame.pack(fill=tk.BOTH, expand=True, padx=12, pady=(0, 12))
        scatter_frame = ttk.LabelFrame(plot_frame, text="Cluster scatter", padding=4)
        scatter_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 4))
        convergence_frame = ttk.LabelFrame(
            plot_frame, text="SSE convergence", padding=4
        )
        convergence_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(4, 0))
        axis_frame = ttk.Frame(scatter_frame)
        axis_frame.pack(fill=tk.X, padx=4, pady=(2, 4))
        ttk.Label(axis_frame, text="X-axis").pack(side=tk.LEFT)
        self.x_axis = tk.StringVar(value="PC1 (PCA)")
        self.x_axis_box = ttk.Combobox(
            axis_frame, textvariable=self.x_axis, state="readonly",
            values=["PC1 (PCA)", "PC2 (PCA)"], width=17,
        )
        self.x_axis_box.pack(side=tk.LEFT, padx=(4, 10))
        self.x_axis_box.bind("<<ComboboxSelected>>", self._axis_selected)
        ttk.Label(axis_frame, text="Y-axis").pack(side=tk.LEFT)
        self.y_axis = tk.StringVar(value="PC2 (PCA)")
        self.y_axis_box = ttk.Combobox(
            axis_frame, textvariable=self.y_axis, state="readonly",
            values=["PC1 (PCA)", "PC2 (PCA)"], width=17,
        )
        self.y_axis_box.pack(side=tk.LEFT, padx=4)
        self.y_axis_box.bind("<<ComboboxSelected>>", self._axis_selected)
        self.canvas = tk.Canvas(
            scatter_frame, background="white", highlightthickness=0, height=360
        )
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Configure>", self._redraw)
        self.convergence_canvas = tk.Canvas(
            convergence_frame, background="white", highlightthickness=0, height=360
        )
        self.convergence_canvas.pack(fill=tk.BOTH, expand=True)
        self.convergence_canvas.bind("<Configure>", self._redraw_convergence)
        self.points = None
        self.labels = None
        self.centers = None
        self.raw_features = None
        self.raw_centers = None
        self.pca_points = None
        self.pca_centers = None
        self.profile_headers = []
        self.current_profiles = None
        self.history = None
        self._draw_empty_plot()

    def _dataset_selected(self, _event=None):
        if self.dataset_choice.get() == "Browse CSV...":
            chosen = filedialog.askopenfilename(
                title="Choose a CSV dataset",
                filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
            )
            if chosen:
                self.custom_path = Path(chosen)
                self.dataset_choice.set(self.custom_path.name)
            elif self.custom_path is None:
                self.dataset_choice.set(
                    "Iris" if self.dataset_paths.get("Iris") else "Browse CSV..."
                )

    def _selected_path(self):
        choice = self.dataset_choice.get()
        if choice in self.dataset_paths:
            path = self.dataset_paths[choice]
            if path is None:
                raise ValueError(f"The {choice} CSV was not found in the project.")
            return path
        if self.custom_path is not None:
            return self.custom_path
        raise ValueError("Choose a dataset or browse to a CSV file.")

    @staticmethod
    def _context_key(path, clusters, normalize, bats, iterations):
        return str(Path(path).resolve()), clusters, normalize, bats, iterations

    def _start_baseline(self):
        if self.worker_running:
            return
        try:
            path = self._selected_path()
            clusters = self.cluster_count.get()
            bats = self.bat_count.get()
            iterations = self.iteration_count.get()
        except (ValueError, tk.TclError):
            self.status.set("Choose a dataset to run the K-Means baseline.")
            return

        options = {
            "path": path,
            "clusters": clusters,
            "normalize": self.normalize.get(),
            "context": self._context_key(
                path, clusters, self.normalize.get(), bats, iterations
            ),
        }
        self._start_worker("baseline", options)

    def _start_clustering(self):
        if self.worker_running:
            return
        try:
            path = self._selected_path()
            clusters = self.cluster_count.get()
            bats = self.bat_count.get()
            iterations = self.iteration_count.get()
            if clusters < 2 or bats < 5 or iterations < 10:
                raise ValueError("Use at least 2 clusters, 5 bats, and 10 iterations.")
        except (ValueError, tk.TclError) as error:
            messagebox.showerror("Invalid settings", str(error), parent=self.root)
            return

        context = self._context_key(
            path, clusters, self.normalize.get(), bats, iterations
        )
        options = {
            "path": path,
            "clusters": clusters,
            "bats": bats,
            "iterations": iterations,
            "normalize": self.normalize.get(),
            "algorithm": self.algorithm_choice.get(),
            "context": context,
            "baseline": self.comparison_results.get(context, {}).get("K-Means"),
        }
        self._start_worker("run", options)

    def _start_worker(self, mode, options):
        self.worker_running = True
        self.run_button.configure(state=tk.DISABLED)
        self.compare_button.configure(state=tk.DISABLED)
        if mode == "baseline":
            self.status.set(
                f"Running the K-Means baseline for {options['path'].name}..."
            )
        else:
            self.status.set(
                f"Running {options['algorithm']} on {options['path'].name}..."
            )
        threading.Thread(
            target=self._cluster_worker, args=(mode, options), daemon=True
        ).start()
        self.root.after(100, self._check_worker)

    def _cluster_worker(self, mode, options):
        try:
            raw_features, headers, target, target_name = load_csv_dataset(
                options["path"]
            )
            data = (
                standardize_data(raw_features)
                if options["normalize"] else raw_features
            )
            if mode == "baseline":
                started = time.perf_counter()
                result = kmeans_clustering(data, options["clusters"], seed=7)
                profiles = cluster_feature_profiles(
                    raw_features, headers, result["labels"], target
                )
                self.result_queue.put({
                    "mode": "baseline",
                    "context": options["context"],
                    "entry": {
                        "result": result,
                        "silhouette": silhouette_score(data, result["labels"]),
                        "seconds": time.perf_counter() - started,
                        "centroid_errors": profiles["centroid_errors"],
                    },
                    "path": options["path"],
                })
                return

            algorithm_variants = {
                "Standard BA": "standard",
                "Hybrid BA-KMeans": "hybrid_kmeans",
                "Lévy Flight BA": "levy",
                "Inertia Weight BA": "inertia",
            }
            selected_variant = algorithm_variants.get(options["algorithm"])

            def run_ba(variant):
                return bat_clustering(
                    data,
                    options["clusters"],
                    n_bats=options["bats"],
                    iterations=options["iterations"],
                    seed=7,
                    variant=variant,
                )

            baseline_entry = options["baseline"]
            if baseline_entry is None:
                baseline_started = time.perf_counter()
                baseline_result = kmeans_clustering(
                    data, options["clusters"], seed=7
                )
                baseline_entry = {
                    "result": baseline_result,
                    "silhouette": silhouette_score(data, baseline_result["labels"]),
                    "seconds": time.perf_counter() - baseline_started,
                    "centroid_errors": cluster_feature_profiles(
                        raw_features, headers, baseline_result["labels"], target
                    )["centroid_errors"],
                }

            started = time.perf_counter()
            result = (
                baseline_entry["result"]
                if selected_variant is None
                else run_ba(selected_variant)
            )
            result_seconds = (
                baseline_entry["seconds"]
                if selected_variant is None
                else time.perf_counter() - started
            )
            profiles = cluster_feature_profiles(
                raw_features, headers, result["labels"], target
            )
            raw_centers = [
                [profile["means"][header] for header in headers]
                for profile in profiles["clusters"]
            ]
            projection = principal_component_projection(raw_features)
            center_projection = principal_component_projection(
                raw_features, raw_centers
            )
            score = silhouette_score(data, result["labels"])
            ari = (
                adjusted_rand_index(target, result["labels"])
                if target is not None else None
            )
            self.result_queue.put({
                "result": result,
                "mode": "run",
                "context": options["context"],
                "baseline": baseline_entry,
                "entry": {
                    "result": result,
                    "silhouette": score,
                    "seconds": result_seconds,
                    "centroid_errors": profiles["centroid_errors"],
                },
                "projection": projection,
                "center_projection": center_projection,
                "history": result["history"],
                "profiles": profiles,
                "raw_centers": raw_centers,
                "features": raw_features,
                "headers": headers,
                "target_name": target_name,
                "silhouette": score,
                "ari": ari,
                "path": options["path"],
                "normalized": options["normalize"],
                "algorithm": options["algorithm"],
            })
        except Exception as error:
            self.result_queue.put({"mode": mode, "error": str(error)})

    def _check_worker(self):
        try:
            outcome = self.result_queue.get_nowait()
        except queue.Empty:
            self.root.after(100, self._check_worker)
            return

        self.worker_running = False
        self.run_button.configure(state=tk.NORMAL)
        if "error" in outcome:
            self.compare_button.configure(
                state=tk.NORMAL if self.comparison_results else tk.DISABLED
            )
            self.status.set("Clustering did not complete.")
            messagebox.showerror("Clustering error", outcome["error"], parent=self.root)
            return

        if outcome["mode"] == "baseline":
            self.comparison_results[outcome["context"]] = {
                "K-Means": outcome["entry"]
            }
            self.compare_button.configure(state=tk.NORMAL)
            self.status.set(
                f"K-Means baseline ready for {outcome['path'].name}. "
                "Run an algorithm, then compare results."
            )
            return

        results = self.comparison_results.setdefault(outcome["context"], {})
        results.setdefault("K-Means", outcome["baseline"])
        results[outcome["algorithm"]] = outcome["entry"]
        self.compare_button.configure(state=tk.NORMAL)
        result = outcome["result"]
        counts = [
            result["labels"].count(cluster)
            for cluster in range(len(result["centers"]))
        ]
        lines = [
            f"Dataset: {outcome['path'].name} | "
            f"{len(result['labels'])} rows | {len(outcome['headers'])} features",
            f"Clusters: {len(counts)} ({', '.join(str(count) for count in counts)} rows) | "
            f"Inertia (SSE): {result['inertia']:.3f} | "
            f"Silhouette: {outcome['silhouette']:.3f}",
            f"Algorithm: {outcome['algorithm']} | "
            f"Standardized: {'yes' if outcome['normalized'] else 'no'} | "
            f"Iterations: {result['iterations']}" + (
                f" | Bats: {result['parameters']['n_bats']}"
                if "n_bats" in result["parameters"] else ""
            ),
        ]
        if outcome["ari"] is not None:
            lines.append(
                f"Adjusted Rand index vs. '{outcome['target_name']}' "
                f"(evaluation only): {outcome['ari']:.3f}"
            )
        centroid_errors = outcome["profiles"]["centroid_errors"]
        if centroid_errors is not None:
            for label, key in (
                ("original units", "raw_feature_units"),
                ("standardized", "standardized"),
            ):
                metrics = centroid_errors[key]
                lines.append(
                    f"Centroid errors ({label}): "
                    f"MRE {metrics['MRE']:.4g} | RSE {metrics['RSE']:.4g} | "
                    f"MAE {metrics['MAE']:.4g} | RMSE {metrics['RMSE']:.4g}"
                )
        self.summary.set("\n".join(lines))
        self.raw_features = outcome["features"]
        self.raw_centers = outcome["raw_centers"]
        self.pca_points = outcome["projection"]
        self.pca_centers = outcome["center_projection"]
        self.labels = result["labels"]
        self.profile_headers = outcome["headers"]
        self.current_profiles = outcome["profiles"]
        self._populate_profile_table(self.current_profiles, self.profile_headers)
        self.profile_export_button.configure(state=tk.NORMAL)
        axis_values = ["PC1 (PCA)", "PC2 (PCA)", *self.profile_headers]
        self.x_axis_box.configure(values=axis_values)
        self.y_axis_box.configure(values=axis_values)
        variances = [
            statistics.pvariance(row[column] for row in self.raw_features)
            for column in range(len(self.profile_headers))
        ]
        highest_variance = sorted(
            range(len(variances)), key=variances.__getitem__, reverse=True
        )
        self.x_axis.set(self.profile_headers[highest_variance[0]])
        self.y_axis.set(
            self.profile_headers[highest_variance[1]]
            if len(highest_variance) > 1 else "PC2 (PCA)"
        )
        self.history = outcome["history"]
        self.status.set("Clustering complete. Choose real-feature or PCA axes to inspect the clusters.")
        self._axis_selected()
        self._redraw_convergence()

    def _populate_profile_table(self, profiles, headers):
        columns = ["cluster_id", "row_count", "matched_class", "purity", "breakdown"]
        column_headers = [
            ("Cluster", 65), ("Rows", 55), ("Matched class", 115),
            ("Purity", 65), ("Class breakdown", 260),
        ]
        for index, header in enumerate(headers):
            columns.extend((f"cluster_mean_{index}", f"class_mean_{index}"))
            column_headers.extend((
                (f"{header} cluster mean", 145),
                (f"{header} class mean", 145),
            ))

        self.profile_table.configure(columns=columns)
        for column, (heading, width) in zip(columns, column_headers):
            self.profile_table.heading(column, text=heading)
            self.profile_table.column(column, width=width, minwidth=55, stretch=False)
        for item in self.profile_table.get_children():
            self.profile_table.delete(item)

        for profile in profiles["clusters"]:
            breakdown = ", ".join(
                f"{class_label}: {count}"
                for class_label, count in profile["class_counts"].items()
            ) or "N/A"
            values = [
                profile["cluster_id"],
                profile["count"],
                profile["matched_class"] if profile["matched_class"] is not None else "N/A",
                f"{profile['purity']:.3f}" if profile["purity"] is not None else "N/A",
                breakdown,
            ]
            true_means = profile["true_class_means"] or {}
            for header in headers:
                values.extend((
                    f"{profile['means'][header]:.6g}",
                    f"{true_means[header]:.6g}" if header in true_means else "N/A",
                ))
            self.profile_table.insert("", tk.END, values=values)

    def _export_feature_profiles(self):
        if self.current_profiles is None:
            return
        output_path = filedialog.asksaveasfilename(
            title="Export real-feature cluster profiles",
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if not output_path:
            return
        try:
            export_feature_profiles_csv(
                self.current_profiles, self.profile_headers, output_path
            )
        except (OSError, ValueError, KeyError) as error:
            messagebox.showerror(
                "Export failed", str(error), parent=self.root
            )
            return
        self.status.set(f"Feature profiles exported to {Path(output_path).name}.")

    def _axis_selected(self, _event=None):
        if self.raw_features is None or self.pca_points is None:
            return

        def coordinate(axis, raw_row, pca_row):
            if axis == "PC1 (PCA)":
                return pca_row[0]
            if axis == "PC2 (PCA)":
                return pca_row[1]
            return raw_row[self.profile_headers.index(axis)]

        x_axis, y_axis = self.x_axis.get(), self.y_axis.get()
        self.points = [
            (
                coordinate(x_axis, raw_row, pca_row),
                coordinate(y_axis, raw_row, pca_row),
            )
            for raw_row, pca_row in zip(self.raw_features, self.pca_points)
        ]
        self.centers = [
            (
                coordinate(x_axis, raw_row, pca_row),
                coordinate(y_axis, raw_row, pca_row),
            )
            for raw_row, pca_row in zip(self.raw_centers, self.pca_centers)
        ]
        self._redraw()

    def _show_comparison(self):
        try:
            path = self._selected_path()
            context = self._context_key(
                path, self.cluster_count.get(), self.normalize.get(),
                self.bat_count.get(), self.iteration_count.get(),
            )
        except (ValueError, tk.TclError) as error:
            messagebox.showerror("Comparison unavailable", str(error), parent=self.root)
            return

        results = self.comparison_results.get(context, {})
        if not results:
            self.status.set("No results are available for the current settings.")
            return

        headers = ("Algorithm", "Inertia (SSE)", "Silhouette", "Time (s)")
        rows = [
            (
                name,
                f"{entry['result']['inertia']:.3f}",
                f"{entry['silhouette']:.3f}",
                f"{entry['seconds']:.3f}",
            )
            for name, entry in results.items()
        ]
        widths = [
            max(len(headers[index]), *(len(row[index]) for row in rows))
            for index in range(len(headers))
        ]
        table = "\n".join([
            " | ".join(value.ljust(widths[index]) for index, value in enumerate(headers)),
            "-+-".join("-" * width for width in widths),
            *(
                " | ".join(
                    value.ljust(widths[index])
                    for index, value in enumerate(row)
                )
                for row in rows
            ),
        ])
        logging.info("Comparison summary for %s:\n%s", path.name, table)
        popup = tk.Toplevel(self.root)
        popup.title(f"Comparison summary - {path.name}")
        popup.transient(self.root)
        popup.geometry("850x500")
        popup.minsize(620, 380)

        chart = tk.Canvas(
            popup, background="white", highlightthickness=0,
        )
        chart.pack(fill=tk.BOTH, expand=True, padx=10, pady=(10, 4))

        def draw_comparison(_event=None):
            chart.delete("all")
            width, height = chart.winfo_width(), chart.winfo_height()
            if width < 100 or height < 100:
                return

            error_metrics = [
                entry.get("centroid_errors") for entry in results.values()
            ]
            has_centroid_errors = all(
                metrics is not None for metrics in error_metrics
            )
            metrics = (
                ("SSE", "MRE", "RSE")
                if has_centroid_errors else ("SSE", "Silhouette", "Time (s)")
            )
            values_by_metric = []
            for metric in metrics:
                values = []
                for entry in results.values():
                    if metric == "SSE":
                        value = entry["result"]["inertia"]
                    elif metric == "Silhouette":
                        value = entry["silhouette"]
                    elif metric == "Time (s)":
                        value = entry["seconds"]
                    else:
                        value = entry["centroid_errors"]["standardized"][metric]
                    values.append(value)
                values_by_metric.append(values)

            chart.create_text(
                width / 2, 24, text="Algorithm comparison",
                font=("Segoe UI", 16, "bold"), fill="#1e293b",
            )
            chart.create_text(
                width / 2, 48,
                text="Bars are scaled within each metric; labels show measured values.",
                font=("Segoe UI", 9), fill="#64748b",
            )
            left, right, top, bottom = 64, width - 24, 84, height - 90
            chart.create_line(left, top, left, bottom, fill="#64748b")
            chart.create_line(left, bottom, right, bottom, fill="#64748b")
            for fraction in (0, 0.25, 0.5, 0.75, 1):
                y = bottom - (bottom - top) * fraction
                chart.create_line(left, y, right, y, fill="#e2e8f0")
                chart.create_text(
                    left - 10, y, text=f"{fraction:.2g}",
                    anchor="e", font=("Segoe UI", 8), fill="#475569",
                )

            colors = ["#e67e22", "#2980b9", "#16a34a", "#9333ea", "#dc2626"]
            group_width = (right - left) / len(metrics)
            bar_width = min(
                34, group_width / max(len(results) * 1.6, 1)
            )
            for metric_index, (metric, values) in enumerate(
                zip(metrics, values_by_metric)
            ):
                center = left + group_width * (metric_index + 0.5)
                total_width = bar_width * len(values)
                for index, value in enumerate(values):
                    x = center - total_width / 2 + index * bar_width
                    normalized = (
                        (value + 1) / 2
                        if metric == "Silhouette"
                        else value / max(max(values), 1e-12)
                    )
                    bar_height = (bottom - top) * normalized
                    y = bottom - bar_height
                    color = colors[index % len(colors)]
                    chart.create_rectangle(
                        x + 1, y, x + bar_width - 1, bottom,
                        fill=color, outline="",
                    )
                    chart.create_text(
                        x + bar_width / 2, max(top - 3, y - 10),
                        text=f"{value:.3g}", anchor="s",
                        font=("Segoe UI", 8), fill="#1e293b",
                    )
                chart.create_text(
                    center, bottom + 20, text=metric,
                    font=("Segoe UI", 10, "bold"), fill="#1e293b",
                )

            legend_y = height - 28
            legend_items_width = sum(
                24 + len(name) * 7 + 20 for name in results
            )
            legend_x = max(12, (width - legend_items_width) / 2)
            for index, name in enumerate(results):
                color = colors[index % len(colors)]
                chart.create_rectangle(
                    legend_x, legend_y - 6, legend_x + 14, legend_y + 6,
                    fill=color, outline="",
                )
                chart.create_text(
                    legend_x + 19, legend_y, text=name, anchor="w",
                    font=("Segoe UI", 9), fill="#334155",
                )
                legend_x += 24 + len(name) * 7 + 20

        chart.bind("<Configure>", draw_comparison)
        ttk.Button(popup, text="Close", command=popup.destroy).pack(
            anchor="e", padx=10, pady=(0, 10)
        )
        self.status.set("Comparison summary opened.")

    def _draw_empty_plot(self):
        self.canvas.delete("all")
        self.canvas.create_text(
            180, 150, text="Run clustering to view the scatter plot.",
            fill="#64748b", font=("Segoe UI", 12),
        )
        self.convergence_canvas.delete("all")
        self.convergence_canvas.create_text(
            180, 150, text="SSE history will appear here.",
            fill="#64748b", font=("Segoe UI", 12),
        )

    def _redraw(self, _event=None):
        if self.points is None or self.labels is None:
            self._draw_empty_plot()
            return
        width = max(self.canvas.winfo_width(), 200)
        height = max(self.canvas.winfo_height(), 160)
        left, right, top, bottom = 54, width - 24, 22, height - 46
        self.canvas.delete("all")
        self.canvas.create_line(left, top, left, bottom, fill="#94a3b8")
        self.canvas.create_line(left, bottom, right, bottom, fill="#94a3b8")
        self.canvas.create_text(
            width / 2, height - 15, text=self.x_axis.get(), fill="#475569"
        )
        self.canvas.create_text(
            15, height / 2, text=self.y_axis.get(), angle=90, fill="#475569"
        )

        x_values = [point[0] for point in self.points]
        y_values = [point[1] for point in self.points]
        x_min, x_max = min(x_values), max(x_values)
        y_min, y_max = min(y_values), max(y_values)
        x_span, y_span = x_max - x_min or 1.0, y_max - y_min or 1.0
        for point, label in zip(self.points, self.labels):
            x = left + (point[0] - x_min) / x_span * (right - left)
            y = bottom - (point[1] - y_min) / y_span * (bottom - top)
            color = COLORS[label % len(COLORS)]
            self.canvas.create_oval(
                x - 3.5, y - 3.5, x + 3.5, y + 3.5,
                fill=color, outline="",
            )

        for center, label in zip(self.centers or [], range(len(self.centers or []))):
            x = left + (center[0] - x_min) / x_span * (right - left)
            y = bottom - (center[1] - y_min) / y_span * (bottom - top)
            self.canvas.create_text(
                x, y, text="X", fill=COLORS[label % len(COLORS)],
                font=("Segoe UI", 18, "bold"),
            )

        for cluster in sorted(set(self.labels)):
            color = COLORS[cluster % len(COLORS)]
            self.canvas.create_oval(
                left + 10, top + 8 + cluster * 19, left + 20, top + 18 + cluster * 19,
                fill=color, outline="",
            )
            self.canvas.create_text(
                left + 26, top + 13 + cluster * 19,
                text=f"Cluster {cluster + 1}", anchor="w", fill="#334155",
            )

    def _redraw_convergence(self, _event=None):
        canvas = self.convergence_canvas
        canvas.delete("all")
        if not self.history:
            canvas.create_text(
                180, 150, text="SSE history will appear here.",
                fill="#64748b", font=("Segoe UI", 12),
            )
            return
        width = max(canvas.winfo_width(), 200)
        height = max(canvas.winfo_height(), 160)
        left, right, top, bottom = 54, width - 18, 22, height - 46
        canvas.create_line(left, top, left, bottom, fill="#94a3b8")
        canvas.create_line(left, bottom, right, bottom, fill="#94a3b8")
        canvas.create_text(
            width / 2, height - 15, text="Iteration", fill="#475569"
        )
        canvas.create_text(
            15, height / 2, text="SSE", angle=90, fill="#475569"
        )
        low, high = min(self.history), max(self.history)
        span = high - low or 1.0
        points = [
            (
                left + index / max(len(self.history) - 1, 1) * (right - left),
                bottom - (value - low) / span * (bottom - top),
            )
            for index, value in enumerate(self.history)
        ]
        if len(points) == 1:
            x, y = points[0]
            canvas.create_oval(x - 3, y - 3, x + 3, y + 3, fill="#2563eb", outline="")
        else:
            for first, second in zip(points, points[1:]):
                canvas.create_line(*first, *second, fill="#2563eb", width=2)


def main():
    logging.basicConfig(
        filename=ROOT / "clustering.log",
        level=logging.INFO,
        format="%(asctime)s %(levelname)s: %(message)s",
    )
    root = tk.Tk()
    ClusteringApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
