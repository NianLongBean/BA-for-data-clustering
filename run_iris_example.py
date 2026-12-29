"""Run bat clustering on Iris and evaluate the first Iris feature vector."""

import tkinter as tk
from tkinter import ttk
from pathlib import Path

from khoitao import (
    assign_clusters,
    bat_clustering,
    load_csv_dataset,
    principal_component_projection,
)


COLORS = ["#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c"]


def _draw_pca(canvas, points, labels, centers, first_point):
    canvas.delete("all")
    width = max(canvas.winfo_width(), 240)
    height = max(canvas.winfo_height(), 200)
    left, right, top, bottom = 54, width - 18, 18, height - 46

    all_points = points + centers + [first_point]
    x_values = [point[0] for point in all_points]
    y_values = [point[1] for point in all_points]
    x_min, x_max = min(x_values), max(x_values)
    y_min, y_max = min(y_values), max(y_values)
    x_span, y_span = x_max - x_min or 1.0, y_max - y_min or 1.0
    to_canvas = lambda point: (
        left + (point[0] - x_min) / x_span * (right - left),
        bottom - (point[1] - y_min) / y_span * (bottom - top),
    )

    canvas.create_line(left, top, left, bottom, fill="#94a3b8")
    canvas.create_line(left, bottom, right, bottom, fill="#94a3b8")
    canvas.create_text(width / 2, height - 14, text="Principal component 1")
    canvas.create_text(14, height / 2, text="Principal component 2", angle=90)
    for point, label in zip(points, labels):
        x, y = to_canvas(point)
        color = COLORS[label % len(COLORS)]
        canvas.create_oval(x - 3, y - 3, x + 3, y + 3, fill=color, outline="")
    for index, center in enumerate(centers):
        x, y = to_canvas(center)
        canvas.create_text(
            x, y, text="X", fill=COLORS[index % len(COLORS)],
            font=("Segoe UI", 18, "bold"),
        )
    x, y = to_canvas(first_point)
    canvas.create_oval(
        x - 7, y - 7, x + 7, y + 7, outline="#111827", width=2
    )


def _draw_convergence(canvas, history):
    canvas.delete("all")
    width = max(canvas.winfo_width(), 240)
    height = max(canvas.winfo_height(), 200)
    left, right, top, bottom = 58, width - 18, 18, height - 46
    low, high = min(history), max(history)
    span = high - low or 1.0
    canvas.create_line(left, top, left, bottom, fill="#94a3b8")
    canvas.create_line(left, bottom, right, bottom, fill="#94a3b8")
    canvas.create_text(width / 2, height - 14, text="Iteration")
    canvas.create_text(15, height / 2, text="SSE", angle=90)
    canvas.create_text(left - 5, top, text=f"{high:.2f}", anchor="e")
    canvas.create_text(left - 5, bottom, text=f"{low:.2f}", anchor="e")
    coordinates = [
        (
            left + index / max(len(history) - 1, 1) * (right - left),
            bottom - (value - low) / span * (bottom - top),
        )
        for index, value in enumerate(history)
    ]
    for first, second in zip(coordinates, coordinates[1:]):
        canvas.create_line(*first, *second, fill="#2563eb", width=2)


def _show_results(data, result, point, cluster, squared_distance):
    projection = principal_component_projection(data)
    center_projection = principal_component_projection(data, result["centers"])
    point_projection = principal_component_projection(data, [point])[0]

    window = tk.Tk()
    window.title("Iris Bat Clustering Results")
    window.geometry("1100x620")
    window.minsize(760, 460)
    ttk.Label(
        window,
        text=(
            f"Total SSE: {result['inertia']:.6f}    |    "
            f"X_1 is closest to C_{cluster + 1} "
            f"(squared distance: {squared_distance:.6f})"
        ),
        padding=10,
    ).pack(fill=tk.X)

    plots = ttk.Frame(window, padding=(8, 0, 8, 8))
    plots.pack(fill=tk.BOTH, expand=True)
    pca_frame = ttk.LabelFrame(plots, text="2D PCA cluster projection", padding=6)
    pca_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 4))
    sse_frame = ttk.LabelFrame(plots, text="SSE convergence", padding=6)
    sse_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(4, 0))
    pca_canvas = tk.Canvas(pca_frame, background="white", highlightthickness=0)
    pca_canvas.pack(fill=tk.BOTH, expand=True)
    sse_canvas = tk.Canvas(sse_frame, background="white", highlightthickness=0)
    sse_canvas.pack(fill=tk.BOTH, expand=True)

    pca_canvas.bind(
        "<Configure>",
        lambda _event: _draw_pca(
            pca_canvas, projection, result["labels"], center_projection,
            point_projection,
        ),
    )
    sse_canvas.bind(
        "<Configure>",
        lambda _event: _draw_convergence(sse_canvas, result["history"]),
    )
    window.mainloop()


def main():
    project_dir = Path(__file__).resolve().parent
    iris_csv = next((project_dir / "Iris").glob("*/iris.csv"), None)
    if iris_csv is None:
        raise FileNotFoundError("Could not find the Iris CSV dataset.")

    data, _, _, _ = load_csv_dataset(iris_csv)
    result = bat_clustering(data, n_clusters=3, seed=7)
    bat_vector = [
        coordinate
        for center in result["centers"]
        for coordinate in center
    ]

    point = [5.1, 3.5, 1.4, 0.2]
    labels, squared_distance = assign_clusters([point], result["centers"])

    print(f"Bat vector S_i ({len(bat_vector)} coordinates):")
    print(", ".join(f"{coordinate:.6f}" for coordinate in bat_vector))
    print(f"Total SSE: {result['inertia']:.6f}")
    print(
        f"X_1 = {tuple(point)} is closest to centroid C_{labels[0] + 1} "
        f"(squared distance: {squared_distance:.6f})"
    )
    _show_results(data, result, point, labels[0], squared_distance)


if __name__ == "__main__":
    main()
