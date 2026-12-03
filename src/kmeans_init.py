# K-Means vs K-Means++: what the K-Means++ seeding changes, with more seeds than the grid runs.
# For every seed: SSE of the initial centroids (before any Lloyd iteration), final SSE, iterations and ARI.
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # save figures without opening a window
import matplotlib.pyplot as plt
from sklearn.metrics import adjusted_rand_score

import kmeans
from parser import load_arff
from preprocessing import preprocess
from kmeans import KMeans, init_random_clusters
from kmeans_plusplus import KMeansPlusPlus, init_kmeans_plusplus

DATASETS = ["satimage", "kr-vs-kp", "horse-colic"]
N_CLUSTERS = [2, 3, 4, 6, 8, 10]
MAX_ITER = 100
SEEDS = list(range(20))
BEST_TOLERANCE = 1e-3  # a run "reaches the best minimum" if its SSE is within 0.1 % of the lowest SSE found

RESULTS_CSV = "results/kmeans_init.csv"
SUMMARY_CSV = "results/kmeans_init_summary.csv"
D2_CSV = "results/kmeans_init_d2.csv"
CHECK_CSV = "results/kmeans_init_check.csv"
D2_POINTS = 20  # random points used to measure how far D² sampling is from uniform sampling
FIGURE_PATH = "results/figures/kmeans_init.png"


def sse_of(X, centroids):
    """SSE when every point goes to its closest centroid."""
    distances = np.sum((X[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
    return float(distances.min(axis=1).sum())


def kmeans_from(X, centroids):
    """Our K-Means (src/kmeans.py) started from the given centroids instead of random points."""
    original = kmeans.init_random_clusters
    kmeans.init_random_clusters = lambda X_, k, seed: centroids.copy()
    try:
        model = KMeans(n_clusters=len(centroids), max_iter=MAX_ITER)
        model.fit(X)
    finally:
        kmeans.init_random_clusters = original
    return model


def same_lloyd_check(X, k):
    """Both implementations started from the same K-Means++ centroids (seed 0): relative SSE difference and
    whether they need the same number of iterations. If they match, any difference comes from the seeding."""
    pp = KMeansPlusPlus(n_clusters=k, max_iter=MAX_ITER, seed=0).fit(X)
    km = kmeans_from(X, init_kmeans_plusplus(X, k, 0))
    return abs(km.sse_ - pp.sse_) / pp.sse_, km.n_iter_ == pp.n_iter_


def d2_spread(X, seed=0):
    """How different D² sampling is from uniform sampling, from D2_POINTS random first centroids: coefficient of
    variation of the squared distances, and probability mass on the 10 % farthest points (0.10 if uniform)."""
    cv, mass = [], []
    for i in np.random.default_rng(seed).choice(len(X), D2_POINTS, replace=False):
        d2 = np.sum((X - X[i]) ** 2, axis=1)
        cv.append(d2.std() / d2.mean())
        mass.append(np.sort(d2 / d2.sum())[-len(X) // 10:].sum())
    return float(np.mean(cv)), float(np.mean(mass))


def summarise(results):
    best = results.groupby(["dataset", "k"])["sse"].transform("min")
    results = results.assign(init_ratio=results["init_sse"] / best, final_ratio=results["sse"] / best,
                             reaches_best=results["sse"] <= best * (1 + BEST_TOLERANCE))
    summary = results.groupby(["dataset", "k", "algorithm"], sort=False).agg(
        init_ratio_mean=("init_ratio", "mean"), init_ratio_std=("init_ratio", "std"),
        final_ratio_mean=("final_ratio", "mean"), final_ratio_max=("final_ratio", "max"),
        reaches_best=("reaches_best", "mean"), iterations_mean=("iterations", "mean"),
        ARI_mean=("ARI", "mean"), ARI_std=("ARI", "std"), ARI_min=("ARI", "min"))
    return summary.reset_index()


def plot(summary):
    metrics = [("init_ratio_mean", "initial SSE / best SSE"), ("final_ratio_mean", "final SSE / best SSE"),
               ("reaches_best", "share of seeds reaching the best SSE"), ("iterations_mean", "iterations"),
               ("ARI_mean", "ARI")]
    fig, axes = plt.subplots(len(DATASETS), len(metrics), figsize=(4 * len(metrics), 3.4 * len(DATASETS)),
                             squeeze=False)
    for row, name in enumerate(DATASETS):
        sub = summary[summary["dataset"] == name]
        for ax, (col, label) in zip(axes[row], metrics):
            for i, algorithm in enumerate(["K-Means", "K-Means++"]):
                t = sub[sub["algorithm"] == algorithm]
                std = t["init_ratio_std"] if col == "init_ratio_mean" else t["ARI_std"] if col == "ARI_mean" else None
                ax.errorbar(t["k"], t[col], yerr=std, fmt="o-", capsize=3, color=f"C{i}", label=algorithm)
            ax.set_xticks(N_CLUSTERS)
            ax.grid(True, linestyle="--", alpha=0.5)
            ax.set_title(label if row == 0 else "", fontsize=10)
        axes[row, 0].set_ylabel(name)
    for ax in axes[-1]:
        ax.set_xlabel("k")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"K-Means vs K-Means++ over {len(SEEDS)} seeds (mean; error bars = std over seeds)")
    os.makedirs(os.path.dirname(FIGURE_PATH), exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURE_PATH, dpi=200)
    plt.close(fig)
    print("Figure saved to:", FIGURE_PATH)


if __name__ == "__main__":
    rows = []
    checks = []
    spread = []
    for name in DATASETS:
        X, y = load_arff("data/" + name + ".arff")
        X = preprocess(X)
        print("Processing dataset:", name)
        spread.append((name,) + d2_spread(X))
        for k in N_CLUSTERS:
            checks.append((name, k) + same_lloyd_check(X, k))
            for seed in SEEDS:
                for algorithm, init, model in [
                        ("K-Means", init_random_clusters(X, k, seed), KMeans(n_clusters=k, max_iter=MAX_ITER, seed=seed)),
                        ("K-Means++", init_kmeans_plusplus(X, k, seed),
                         KMeansPlusPlus(n_clusters=k, max_iter=MAX_ITER, seed=seed))]:
                    model.fit(X)  # each fit draws the same initial centroids as `init` (same seed, same function)
                    rows.append({"dataset": name, "k": k, "algorithm": algorithm, "seed": seed,
                                 "init_sse": sse_of(X, init), "sse": model.sse_, "iterations": model.n_iter_,
                                 "ARI": adjusted_rand_score(y, model.labels_)})

    results = pd.DataFrame(rows)
    os.makedirs("results", exist_ok=True)
    results.to_csv(RESULTS_CSV, index=False)
    summary = summarise(results)
    summary.to_csv(SUMMARY_CSV, index=False)

    pd.set_option("display.width", 200)
    print(summary.round(3).to_string(index=False))
    checks = pd.DataFrame(checks, columns=["dataset", "k", "relative_sse_difference", "same_iterations"])
    checks.to_csv(CHECK_CSV, index=False)
    print("\nSame Lloyd iterations from the same K-Means++ start (seed 0):")
    print(checks.to_string(index=False))
    spread = pd.DataFrame(spread, columns=["dataset", "d2_cv", "mass_on_farthest_10pct"])
    spread.to_csv(D2_CSV, index=False)
    print("\nD² sampling vs uniform (uniform: mass on farthest 10 % = 0.10):")
    print(spread.round(2).to_string(index=False))
    plot(summary)
