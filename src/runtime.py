# Execution time against the number of observations, attributes and clusters, on satimage (the largest data set).
# Every algorithm runs with its best satimage setting on the same machine, changing one of n, d or k at a time.
# The grid CSVs were produced on different machines, so their times are not compared across algorithms.
import os
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # save figures without opening a window
import matplotlib.pyplot as plt

from parser import load_arff
from preprocessing import preprocess
from dbscan import run_dbscan
from birch import run_birch
from kmeans import run_kmeans
from kmeans_plusplus import run_kmeans_plusplus
from clarans import run_clarans
from fuzzy_cmeans import run_fcm

DATASET = "satimage"
N_SAMPLES = [500, 1000, 2000, 4000, 6435]
N_FEATURES = [4, 9, 18, 36]  # first d columns (satimage: 9 pixels x 4 spectral bands)
N_CLUSTERS = [2, 4, 6, 8, 10]
DEFAULT_K = 6
SEEDS = [0, 1, 2]

#best satimage setting of each algorithm (results/best_configs.csv), with k = DEFAULT_K unless k is the variable
DBSCAN_EPS_PER_FEATURE = 8 / 36  # Manhattan eps=8 on 36 features; Manhattan distances grow with d
DBSCAN_MIN_SAMPLES = 10
BIRCH_THRESHOLD = 1.0
BIRCH_BRANCHING_FACTOR = 100
MAX_ITER = 100
CLARANS_NUMLOCAL = 2
CLARANS_MAXNEIGHBOR = 1000
FCM_M = 2.0
FCM_INIT = "membership"
FCM_TOL = 1e-3
FCM_MAX_ITER = 300

NAMES = {"dbscan": "DBSCAN", "birch": "BIRCH", "kmeans": "K-Means", "kmeans_plusplus": "K-Means++",
         "clarans": "CLARANS", "fuzzy_cmeans": "FCM"}

EXPERIMENTS = {"samples": ("n", "number of observations n (d = 36, k = 6)"),
               "features": ("d", "number of attributes d (n = 6435, k = 6)"),
               "clusters": ("k", "number of clusters k (n = 6435, d = 36)")}

RESULTS_CSV = "results/runtime_scaling.csv"
FIGURE_PATH = "results/figures/runtime.png"


def run(algorithm, X, k, seed):
    """Run one algorithm and return its number of iterations (None if it has none). DBSCAN does not use k."""
    if algorithm == "dbscan":
        run_dbscan(X, eps=DBSCAN_EPS_PER_FEATURE * X.shape[1], min_samples=DBSCAN_MIN_SAMPLES,
                   metric="manhattan", algorithm="auto")
        return None
    if algorithm == "birch":
        run_birch(X, BIRCH_THRESHOLD, BIRCH_BRANCHING_FACTOR, k)
        return None
    if algorithm == "kmeans":
        return run_kmeans(X, k, MAX_ITER, seed)[2]
    if algorithm == "kmeans_plusplus":
        return run_kmeans_plusplus(X, k, MAX_ITER, seed)[2]
    if algorithm == "clarans":
        return run_clarans(X, k, CLARANS_NUMLOCAL, CLARANS_MAXNEIGHBOR, seed)[2]
    return run_fcm(X, k, FCM_M, FCM_INIT, FCM_TOL, FCM_MAX_ITER, seed).n_iter_


def loglog_slope(x, y):
    return np.polyfit(np.log(x), np.log(y), 1)[0]


def plot(results):
    fig, axes = plt.subplots(1, len(EXPERIMENTS), figsize=(5.5 * len(EXPERIMENTS), 4.8), sharey=True)
    for ax, (experiment, (col, label)) in zip(axes, EXPERIMENTS.items()):
        sub = results[results["experiment"] == experiment]
        for i, algorithm in enumerate(NAMES):
            if experiment == "clusters" and algorithm == "dbscan":
                continue
            t = sub[sub["algorithm"] == algorithm].groupby(col)["time"].agg(["mean", "std"])
            slope = loglog_slope(t.index, t["mean"])
            ax.errorbar(t.index, t["mean"], yerr=t["std"], fmt="o-", capsize=3, color=f"C{i}",
                        label=f"{NAMES[algorithm]} (slope {slope:.2f})")
        values = sorted(sub[col].unique())
        ax.set(xscale="log", yscale="log", xlabel=label, title=f"Time vs {col}")
        ax.set_xticks(values, [str(v) for v in values])
        ax.minorticks_off()
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(fontsize=8, title="log-log slope", title_fontsize=8)
    axes[0].set_ylabel("time (s)")
    fig.suptitle(f"{DATASET}: execution time (mean ± std over runs)")
    os.makedirs(os.path.dirname(FIGURE_PATH), exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURE_PATH, dpi=200)
    plt.close(fig)
    print("Figure saved to:", FIGURE_PATH)


if __name__ == "__main__":
    X, y = load_arff("data/" + DATASET + ".arff")
    X = preprocess(X)
    for algorithm in NAMES:
        run(algorithm, X[:200], DEFAULT_K, 0)  # warm-up, so the first measurement does not include library loading

    rows = []
    n_all, d_all = X.shape
    settings = ([("samples", n, d_all, DEFAULT_K) for n in N_SAMPLES] +
                [("features", n_all, d, DEFAULT_K) for d in N_FEATURES] +
                [("clusters", n_all, d_all, k) for k in N_CLUSTERS])
    for experiment, n, d, k in settings:
        print(f"Processing {experiment}: n={n}, d={d}, k={k}")
        for seed in SEEDS:
            rows_idx = np.random.default_rng(seed).choice(n_all, n, replace=False)
            X_sub = X[rows_idx, :d]
            for algorithm in NAMES:
                if experiment == "clusters" and algorithm == "dbscan":
                    continue
                start = time.time()
                n_iter = run(algorithm, X_sub, k, seed)
                rows.append({"experiment": experiment, "n": n, "d": d, "k": k, "algorithm": algorithm,
                             "seed": seed, "iterations": n_iter, "time": time.time() - start})

    results = pd.DataFrame(rows)
    os.makedirs("results", exist_ok=True)
    results.to_csv(RESULTS_CSV, index=False)

    pd.set_option("display.width", 200)
    for experiment, (col, _) in EXPERIMENTS.items():
        sub = results[results["experiment"] == experiment]
        print(f"\nMean time (s) and iterations against {col}:")
        print(sub.pivot_table(index=col, columns="algorithm", values=["time", "iterations"]).round(3).to_string())
    plot(results)
