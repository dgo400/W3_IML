import argparse
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors

from parser import load_arff
from preprocessing import preprocess
from metrics import evaluate

DATASETS = ["satimage", "kr-vs-kp", "horse-colic"]
METRICS = ["euclidean", "manhattan", "cosine"]
ALGORITHMS = ["auto", "ball_tree", "kd_tree", "brute"]

# Parameter grids per dataset (eps ranges chosen from the 5-NN distance plots)
GRID = {
    "satimage": {
        "min_samples": [5, 10, 20],
        "eps": {
            "euclidean": [1.0, 1.5, 2.0, 2.5],
            "manhattan": [4.0, 6.0, 8.0, 10.0],
            "cosine": [0.03, 0.05, 0.08, 0.12],
        },
    },
    "kr-vs-kp": {
        "min_samples": [3, 5, 10],
        "eps": {
            "euclidean": [1.4, 1.8, 2.0, 2.4],
            "manhattan": [2.0, 4.0, 6.0, 8.0],
            "cosine": [0.03, 0.05, 0.08, 0.12],
        },
    },
    "horse-colic": {
        "min_samples": [3, 5, 8],
        "eps": {
            "euclidean": [2.5, 3.2, 3.8, 4.5],
            "manhattan": [8.0, 11.0, 14.0, 17.0],
            "cosine": [0.15, 0.22, 0.28, 0.35],
        },
    },
}


def run_dbscan(X, eps=0.5, min_samples=5, metric="euclidean", algorithm="auto"):
    """Fit DBSCAN on X and return cluster labels and runtime in seconds."""
    if metric == "cosine" and algorithm != "brute":
        raise ValueError("cosine distance only works with algorithm='brute'")

    start = time.perf_counter()
    labels = DBSCAN(eps=eps, min_samples=min_samples, metric=metric, algorithm=algorithm).fit_predict(X)
    return labels, time.perf_counter() - start


def run_experiments(dataset_names=DATASETS, output_csv="results/dbscan_results.csv"):
    """Run the DBSCAN parameter grid across the selected datasets."""
    rows = []

    for name in dataset_names:
        print("Processing dataset:", name)
        X, y = load_arff("data/" + name + ".arff")
        X = preprocess(X)
        y = y.to_numpy()
        cfg = GRID[name]

        for metric in METRICS:
            # Cosine violates the triangle inequality, so sklearn only allows brute force
            algos = ["brute"] if metric == "cosine" else ALGORITHMS
            for algo in algos:
                for min_samples in cfg["min_samples"]:
                    for eps in cfg["eps"][metric]:
                        labels, elapsed = run_dbscan(
                            X, eps=eps, min_samples=min_samples, metric=metric, algorithm=algo
                        )
                        row = {
                            "dataset": name,
                            "metric": metric,
                            "nn_algorithm": algo,
                            "eps": eps,
                            "min_samples": min_samples,
                        }
                        row.update(evaluate(X, y, labels))
                        row["time"] = elapsed
                        rows.append(row)

    results = pd.DataFrame(rows)
    if output_csv:
        os.makedirs(os.path.dirname(output_csv), exist_ok=True)
        results.to_csv(output_csv, index=False)
        print("Results saved to:", output_csv)
    return results


def print_summary_table(results, dataset_name, metric):
    target_algo = "brute" if metric == "cosine" else "auto"
    sub = results[
        (results["dataset"] == dataset_name)
        & (results["metric"] == metric)
        & (results["nn_algorithm"] == target_algo)
    ]
    if sub.empty:
        return

    cols = ["eps", "min_samples", "n_clusters", "noise_points", "noise_ratio", "Silhouette", "ARI", "Purity", "time"]
    print(f"\n{dataset_name} | {metric} ({target_algo})")
    print(sub[cols].to_string(index=False))


def generate_plots(output_dir="results/figures", csv_path="results/dbscan_results.csv"):
    """Save 5-NN distance plots and parameter sensitivity curves."""
    os.makedirs(output_dir, exist_ok=True)

    fig, axes = plt.subplots(1, len(DATASETS), figsize=(6.5 * len(DATASETS), 5))
    k = 5
    for ax, name in zip(axes, DATASETS):
        X, _ = load_arff("data/" + name + ".arff")
        X = preprocess(X)
        for metric in METRICS:
            nbrs = NearestNeighbors(n_neighbors=k, metric=metric, algorithm="brute").fit(X)
            distances, _ = nbrs.kneighbors(X)
            ax.plot(np.sort(distances[:, -1]), label=metric.capitalize())
        ax.set_title(f"k-Distance Plot: {name} (k={k})")
        ax.set_xlabel("Sorted Points (Ascending)")
        ax.set_ylabel(f"{k}-NN Distance")
        ax.legend()
        ax.grid(True, linestyle="--", alpha=0.6)

    fig.tight_layout()
    k_dist_path = os.path.join(output_dir, "k_distance_plots.png")
    fig.savefig(k_dist_path, dpi=300)
    plt.close(fig)
    print("Saved:", k_dist_path)

    if not os.path.exists(csv_path):
        return

    df = pd.read_csv(csv_path)
    for name in DATASETS:
        # Neighbour search algorithm only changes runtime, not the clusters
        sub = df[(df["dataset"] == name) & (df["nn_algorithm"].isin(["auto", "brute"]))]
        if sub.empty:
            continue

        metrics = sub["metric"].unique()
        fig, axes = plt.subplots(len(metrics), 4, figsize=(20, 3.5 * len(metrics)), squeeze=False)
        for i, m in enumerate(metrics):
            sub_m = sub[sub["metric"] == m]
            for ms in sorted(sub_m["min_samples"].unique()):
                curve = sub_m[sub_m["min_samples"] == ms].sort_values("eps")
                axes[i, 0].plot(curve["eps"], curve["n_clusters"], marker="o", label=f"min_samples={ms}")
                axes[i, 1].plot(curve["eps"], curve["noise_ratio"], marker="s", label=f"min_samples={ms}")
                axes[i, 2].plot(curve["eps"], curve["Silhouette"], marker="^", label=f"min_samples={ms}")
                axes[i, 3].plot(curve["eps"], curve["ARI"], marker="d", label=f"min_samples={ms}")

            y_labels = [f"{m.upper()}\nClusters (n)", "Noise Ratio", "Silhouette", "ARI"]
            for col, ylabel in enumerate(y_labels):
                axes[i, col].set_ylabel(ylabel)
                axes[i, col].grid(True, linestyle="--", alpha=0.5)
                axes[i, col].legend()
                if i == len(metrics) - 1:
                    axes[i, col].set_xlabel("eps")

        fig.suptitle(f"DBSCAN Parameter Sensitivity: {name}", fontsize=14)
        fig.tight_layout()
        sens_path = os.path.join(output_dir, f"sensitivity_{name}.png")
        fig.savefig(sens_path, dpi=300)
        plt.close(fig)
        print("Saved:", sens_path)


def parse_args():
    parser = argparse.ArgumentParser(description="Run DBSCAN experiments or a single configuration.")
    parser.add_argument("--dataset", choices=DATASETS, default=None)
    parser.add_argument("--eps", type=float, default=None)
    parser.add_argument("--min-samples", type=int, default=None)
    parser.add_argument("--metric", choices=METRICS, default="euclidean")
    parser.add_argument("--algorithm", choices=ALGORITHMS, default="auto")
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--output-csv", default="results/dbscan_results.csv")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.plot:
        generate_plots(csv_path=args.output_csv)
        if not args.sweep and not (args.dataset and args.eps is not None):
            raise SystemExit(0)

    if args.dataset and args.eps is not None and args.min_samples is not None:
        algo = "brute" if args.metric == "cosine" else args.algorithm
        X, y = load_arff("data/" + args.dataset + ".arff")
        X = preprocess(X)
        labels, elapsed = run_dbscan(X, eps=args.eps, min_samples=args.min_samples, metric=args.metric, algorithm=algo)
        scores = evaluate(X, y.to_numpy(), labels)
        print(f"{args.dataset} | metric={args.metric}, algorithm={algo}, eps={args.eps}, min_samples={args.min_samples}")
        print(f"time: {elapsed * 1000:.2f} ms")
        for k, v in scores.items():
            print(f"  {k}: {v}")
    else:
        results = run_experiments(output_csv=args.output_csv)
        for ds in DATASETS:
            for m in METRICS:
                print_summary_table(results, ds, m)
