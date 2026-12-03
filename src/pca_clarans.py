import os
import time
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import adjusted_rand_score

from parser import load_arff
from preprocessing import preprocess
from metrics import evaluate
from clarans import run_clarans
from pca import PCA, VARIANCE_TO_KEEP

DATASETS = ["satimage", "kr-vs-kp", "horse-colic"]

#best k by ARI for CLARANS (results/best_configs.csv)
N_CLUSTERS = {"satimage": 6, "kr-vs-kp": 2, "horse-colic": 4}
NUMLOCAL = 2
MAXNEIGHBOR = 1000
N_COMPONENTS = [2, 3, 5, 10, 20]
SEEDS = [0, 1, 2, 3, 4]

RESULTS_CSV = "results/pca_clarans.csv"
SUMMARY_CSV = "results/pca_clarans_summary.csv"
FIGURE_PATH = "results/figures/pca_clarans.png"


def reduce(X, n_components):
    if n_components is None:
        return X, 1.0, 0.0
    start = time.time()
    pca = PCA(n_components=n_components).fit(X)
    Z = pca.transform(X)
    return Z, float(pca.explained_variance_ratio_[:pca.k_].sum()), time.time() - start


def plot(summary):
    datasets = list(summary["dataset"].unique())
    metrics = ["ARI", "Silhouette", "ARI_vs_original", "seed_agreement", "time"]
    fig, axes = plt.subplots(len(datasets), len(metrics), figsize=(4.5 * len(metrics), 3.5 * len(datasets)),
                             squeeze=False)
    for row, name in enumerate(datasets):
        sub = summary[summary["dataset"] == name]
        reduced, original = sub[~sub["original"]], sub[sub["original"]].iloc[0]
        k90 = reduced.loc[reduced["is_k90"], "n_components"].iloc[0]
        for ax, metric in zip(axes[row], metrics):
            col = metric if metric == "seed_agreement" else f"{metric}_mean"
            std = reduced[f"{metric}_std"].fillna(0) if metric != "seed_agreement" else None
            ax.errorbar(reduced["n_components"], reduced[col], yerr=std, fmt="o-", capsize=3, label="PCA + CLARANS")
            ax.axhline(original[col], color="black", linestyle="--",
                       label=f"original data (d={int(original['n_components'])})")
            ax.axvline(k90, color="red", linestyle=":", linewidth=1, label=f"{VARIANCE_TO_KEEP:.0%} variance")
            ax.set_xscale("log")
            ax.set_xticks(reduced["n_components"], [str(int(c)) for c in reduced["n_components"]])
            ax.minorticks_off()
            ax.set_ylabel(metric)
            ax.grid(True, linestyle="--", alpha=0.5)
        axes[row, 0].set_title(f"{name} (k={N_CLUSTERS[name]})")
    for ax in axes[-1]:
        ax.set_xlabel("number of principal components")
    axes[0, -1].legend(fontsize=8)
    fig.suptitle(f"CLARANS on PCA-reduced data (numlocal={NUMLOCAL}, maxneighbor={MAXNEIGHBOR}, mean ± std over seeds)")
    os.makedirs(os.path.dirname(FIGURE_PATH), exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURE_PATH, dpi=200)
    plt.close(fig)
    print("Figure saved to:", FIGURE_PATH)


if __name__ == "__main__":
    rows = []
    agreement = []  #stability of each setting
    for name in DATASETS:
        X, y = load_arff("data/" + name + ".arff")
        X = preprocess(X)
        print("Processing dataset:", name)
        k90 = PCA(n_components=VARIANCE_TO_KEEP).fit(X).k_
        settings = [None] + sorted(set(c for c in N_COMPONENTS if c < X.shape[1]) | {k90})

        original_labels = {}
        for n_components in settings:
            Z, variance, pca_time = reduce(X, n_components)
            seed_labels = []
            for seed in SEEDS:
                start = time.time()
                labels, cost, n_moves = run_clarans(Z, N_CLUSTERS[name], NUMLOCAL, MAXNEIGHBOR, seed)
                clarans_time = time.time() - start
                seed_labels.append(labels)
                if n_components is None:
                    original_labels[seed] = labels

                row = {"dataset": name, "n_components": Z.shape[1], "original": n_components is None,
                       "is_k90": n_components == k90, "variance_kept": variance,
                       "k": N_CLUSTERS[name], "numlocal": NUMLOCAL, "maxneighbor": MAXNEIGHBOR, "seed": seed}
                row.update(evaluate(X, y, labels))
                row["ARI_vs_original"] = adjusted_rand_score(original_labels[seed], labels)
                row["iterations"] = n_moves
                row["pca_time"] = pca_time
                row["clarans_time"] = clarans_time
                row["time"] = pca_time + clarans_time
                rows.append(row)
            agreement.append({"dataset": name, "n_components": Z.shape[1], "seed_agreement": np.mean(
                [adjusted_rand_score(a, b) for a, b in combinations(seed_labels, 2)])})

    results = pd.DataFrame(rows)
    os.makedirs("results", exist_ok=True)
    results.to_csv(RESULTS_CSV, index=False)

    metrics = ["ARI", "Silhouette", "Davies-Bouldin", "Purity", "F-measure", "ARI_vs_original",
               "iterations", "pca_time", "clarans_time", "time"]
    group = ["dataset", "n_components", "original", "is_k90", "variance_kept"]
    summary = results.groupby(group, sort=False)[metrics].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary = summary.reset_index().merge(pd.DataFrame(agreement), on=["dataset", "n_components"])
    summary.to_csv(SUMMARY_CSV, index=False)

    cols = ["dataset", "n_components", "variance_kept", "ARI_mean", "ARI_std", "Silhouette_mean",
            "ARI_vs_original_mean", "seed_agreement", "clarans_time_mean", "time_mean"]
    pd.set_option("display.width", 200)
    print(summary[cols].round(3).to_string(index=False))
    plot(summary)
