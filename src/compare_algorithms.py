# Compare the best configuration of every algorithm with several validation metrics (reads results/summary.csv).
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # save figures without opening a window
import matplotlib.pyplot as plt
from sklearn.metrics import adjusted_rand_score

from parser import load_arff
from preprocessing import preprocess
from dbscan import run_dbscan
from birch import run_birch
from kmeans import run_kmeans
from kmeans_plusplus import run_kmeans_plusplus
from clarans import run_clarans
from fuzzy_cmeans import run_fcm

DATASETS = ["satimage", "kr-vs-kp", "horse-colic"]
ALGORITHMS = {"dbscan": "DBSCAN", "birch": "BIRCH", "kmeans": "K-Means", "kmeans_plusplus": "K-Means++",
              "clarans": "CLARANS", "fuzzy_cmeans": "FCM"}

#final CLARANS setting of its analysis (the most stable one), not the best one by ARI
FIXED_PARAMS = {"clarans": {"numlocal": 2, "maxneighbor": 1000}}

#only for the best configuration by each metric: Purity and Davies-Bouldin reward one cluster per point (BIRCH
#without final k), and internal metrics ignore DBSCAN noise
CLUSTER_RANGE = (2, 10)  # same range as the k grids
MAX_NOISE = 0.5

#True if higher is better
METRICS = {"ARI": True, "Purity": True, "F-measure": True, "Silhouette": True, "Davies-Bouldin": False,
           "Calinski-Harabasz": True}
PLOT_METRICS = ["ARI", "Purity", "F-measure", "Silhouette", "Davies-Bouldin"]

SUMMARY_CSV = "results/summary.csv"
BEST_CSV = "results/comparison_best.csv"
BY_METRIC_CSV = "results/comparison_by_metric.csv"
SELECTION_CSV = "results/comparison_selection.csv"
AGREEMENT_CSV = "results/comparison_agreement.csv"
AGREEMENT_SEED = 0
FIGURE_PATH = "results/figures/comparison_metrics.png"


def comparable_configs(summary):
    #FCM collapse (PC = 1/C), same filter as summary.best_configs
    keep = ~((summary["algorithm"] == "fuzzy_cmeans") & (summary["PC_mean"] - 1 / summary["k"] < 1e-3))
    for algorithm, params in FIXED_PARAMS.items():
        for param, value in params.items():
            keep &= (summary["algorithm"] != algorithm) | (summary[param] == value)
    return summary[keep]


def eligible(configs):
    return configs[configs["n_clusters_mean"].between(*CLUSTER_RANGE)
                   & (configs["noise_ratio_mean"].fillna(0) <= MAX_NOISE)]


def best_per_algorithm(configs, metric):
    idx = configs.dropna(subset=[f"{metric}_mean"]).groupby(["dataset", "algorithm"])[f"{metric}_mean"].idxmax()
    best = configs.loc[idx].copy()
    order = best["dataset"].map(DATASETS.index) * len(ALGORITHMS) + best["algorithm"].map(list(ALGORITHMS).index)
    return best.loc[order.sort_values().index]


def best_by_ari(configs):
    best = best_per_algorithm(configs, "ARI")
    cols = ["dataset", "algorithm", "params", "n_clusters_mean", "noise_ratio_mean"]
    for metric in METRICS:
        cols += [f"{metric}_mean", f"{metric}_std"]
    return best[cols + ["time_mean", "time_std"]]


def selection_without_labels(configs, best):
    """Setting of each algorithm chosen by Silhouette (no class labels), next to its best setting by ARI."""
    chosen = best_per_algorithm(eligible(configs), "Silhouette")
    chosen = chosen[["dataset", "algorithm", "params", "n_clusters_mean", "noise_ratio_mean", "Silhouette_mean",
                     "ARI_mean", "ARI_std"]]
    oracle = best[["dataset", "algorithm", "params", "ARI_mean"]].rename(
        columns={"params": "params_best_ARI", "ARI_mean": "best_ARI"})
    return chosen.merge(oracle, on=["dataset", "algorithm"], how="left")


def best_by_metric(configs):
    configs = eligible(configs)
    rows = []
    for name in DATASETS:
        sub = configs[configs["dataset"] == name]
        for metric, higher_is_better in METRICS.items():
            col = f"{metric}_mean"
            valid = sub.dropna(subset=[col])
            best = valid.loc[valid[col].idxmax() if higher_is_better else valid[col].idxmin()]
            rows.append({"dataset": name, "metric": metric, "algorithm": best["algorithm"], "params": best["params"],
                         "value": best[col], "n_clusters": best["n_clusters_mean"],
                         "noise_ratio": best["noise_ratio_mean"], "ARI": best["ARI_mean"]})
    return pd.DataFrame(rows)


def run_config(algorithm, row, X):
    """Labels of one configuration of comparison_best.csv (seed AGREEMENT_SEED for the random algorithms)."""
    k = int(row["k"]) if pd.notna(row["k"]) else None
    if algorithm == "dbscan":
        return run_dbscan(X, eps=row["eps"], min_samples=int(row["min_samples"]), metric=row["metric"],
                          algorithm=row["nn_algorithm"])[0]
    if algorithm == "birch":
        return run_birch(X, row["threshold"], int(row["branching_factor"]), k)
    if algorithm == "kmeans":
        return run_kmeans(X, k, int(row["max_iter"]), AGREEMENT_SEED)[0]
    if algorithm == "kmeans_plusplus":
        return run_kmeans_plusplus(X, k, int(row["max_iter"]), AGREEMENT_SEED)[0]
    if algorithm == "clarans":
        return run_clarans(X, k, int(row["numlocal"]), int(row["maxneighbor"]), AGREEMENT_SEED)[0]
    return run_fcm(X, k, row["m"], row["init"], row["tol"], int(row["max_iter"]), AGREEMENT_SEED).labels_


def partition_agreement(best_rows):
    """ARI between the partitions of the best configuration of every pair of algorithms."""
    rows = []
    for name in DATASETS:
        X, y = load_arff("data/" + name + ".arff")
        X = preprocess(X)
        sub = best_rows[best_rows["dataset"] == name]
        labels = {r["algorithm"]: run_config(r["algorithm"], r, X) for _, r in sub.iterrows()}
        for a in labels:
            rows.append({"dataset": name, "algorithm": a,
                         **{b: adjusted_rand_score(labels[a], labels[b]) for b in labels}})
    return pd.DataFrame(rows)


def plot(best):
    fig, axes = plt.subplots(len(DATASETS), len(PLOT_METRICS), figsize=(3.6 * len(PLOT_METRICS), 3.4 * len(DATASETS)),
                             sharey="col")
    x = range(len(ALGORITHMS))
    for row, name in enumerate(DATASETS):
        sub = best[best["dataset"] == name].set_index("algorithm").reindex(list(ALGORITHMS))
        for ax, metric in zip(axes[row], PLOT_METRICS):
            ax.bar(x, sub[f"{metric}_mean"], yerr=sub[f"{metric}_std"].fillna(0), capsize=3,
                   color=[f"C{i}" for i in x])
            labels = [f"{label}\n({noise:.0%} noise)" if noise > 0.05 else label
                      for label, noise in zip(ALGORITHMS.values(), sub["noise_ratio_mean"].fillna(0))]
            ax.set_xticks(x, labels, rotation=45, ha="right", fontsize=8)
            ax.axhline(0, color="black", linewidth=0.5)
            ax.grid(True, axis="y", linestyle="--", alpha=0.5)
            ax.set_title(metric if row == 0 else "")
        axes[row, 0].set_ylabel(name)
    fig.suptitle("Best configuration of each algorithm by ARI (mean ± std over seeds; Davies-Bouldin: lower is better)")
    os.makedirs(os.path.dirname(FIGURE_PATH), exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURE_PATH, dpi=200)
    plt.close(fig)
    print("Figure saved to:", FIGURE_PATH)


if __name__ == "__main__":
    configs = comparable_configs(pd.read_csv(SUMMARY_CSV))
    best = best_by_ari(configs)
    by_metric = best_by_metric(configs)
    selection = selection_without_labels(configs, best)
    agreement = partition_agreement(best_per_algorithm(configs, "ARI"))
    best.to_csv(BEST_CSV, index=False)
    by_metric.to_csv(BY_METRIC_CSV, index=False)
    selection.to_csv(SELECTION_CSV, index=False)
    agreement.to_csv(AGREEMENT_CSV, index=False)

    pd.set_option("display.width", 250)
    cols = ["dataset", "algorithm", "params", "n_clusters_mean"] + [f"{m}_mean" for m in METRICS] + ["time_mean"]
    print(best[cols].round(3).to_string(index=False))
    print()
    print(by_metric.round(3).to_string(index=False))
    print()
    print(selection.round(3).to_string(index=False))
    print()
    print(agreement.round(2).to_string(index=False))
    plot(best)
