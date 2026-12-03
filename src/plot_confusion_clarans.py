# Confusion matrices (known classes vs clusters) of CLARANS with its final setting, one panel per data set.
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # save figures without opening a window
import matplotlib.pyplot as plt
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics.cluster import contingency_matrix

from parser import load_arff
from preprocessing import preprocess
from clarans import run_clarans
from pca_clarans import N_CLUSTERS, NUMLOCAL, MAXNEIGHBOR

DATASETS = ["satimage", "kr-vs-kp", "horse-colic"]
SEED = 0

# satimage class codes (UCI description)
CLASS_NAMES = {"satimage": {"1": "1 red soil", "2": "2 cotton crop", "3": "3 grey soil", "4": "4 damp grey soil",
                            "5": "5 stubble", "7": "7 very damp grey soil"},
               "horse-colic": {"yes": "surgical", "no": "not surgical"}}

FIGURE_PATH = "results/figures/clarans_confusion.png"
RESULTS_CSV = "results/clarans_confusion.csv"


def order_clusters(matrix):
    """Column order: clusters grouped by their majority class, largest first, so the matrix reads diagonally."""
    majority = matrix.argmax(axis=0)
    return sorted(range(matrix.shape[1]), key=lambda j: (majority[j], -matrix[:, j].sum()))


def plot_panel(ax, matrix, classes, title):
    # colour = share of each class in each cluster (rows sum to 1), text = number of points
    shares = matrix / matrix.sum(axis=1, keepdims=True)
    ax.imshow(shares, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(matrix.shape[1]), [f"C{j}\n(n={matrix[:, j].sum()})" for j in range(matrix.shape[1])],
                  fontsize=8)
    ax.set_yticks(range(len(classes)), classes, fontsize=9)
    ax.set_xlabel("CLARANS clusters (ordered by majority class)")
    ax.set_title(title, fontsize=10)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center", fontsize=8,
                    color="white" if shares[i, j] > 0.5 else "black")


if __name__ == "__main__":
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(17, 5), gridspec_kw={"width_ratios": [2.2, 1, 1.4]})
    rows = []
    for ax, name in zip(axes, DATASETS):
        X, y = load_arff("data/" + name + ".arff")
        X = preprocess(X)
        y = y.astype(str).to_numpy()
        k = N_CLUSTERS[name]
        labels, _, _ = run_clarans(X, k, NUMLOCAL, MAXNEIGHBOR, SEED)

        matrix = contingency_matrix(y, labels)
        classes = np.unique(y)
        matrix = matrix[:, order_clusters(matrix)]
        names = [CLASS_NAMES.get(name, {}).get(c, c) for c in classes]
        ari = adjusted_rand_score(y, labels)
        plot_panel(ax, matrix, names, f"{name}: CLARANS k={k} (ARI {ari:.3f})")
        for i, c in enumerate(classes):
            rows.append({"dataset": name, "class": c, **{f"C{j}": int(matrix[i, j]) for j in range(k)}})
        print(f"{name} (k={k}, ARI {ari:.3f})")
        print(pd.DataFrame(matrix, index=names, columns=[f"C{j}" for j in range(k)]).to_string())

    fig.suptitle(f"CLARANS (numlocal={NUMLOCAL}, maxneighbor={MAXNEIGHBOR}, seed {SEED}): known classes vs clusters. "
                 "Numbers: points; colour: share of each class in each cluster")
    os.makedirs(os.path.dirname(FIGURE_PATH), exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURE_PATH, dpi=200)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(RESULTS_CSV, index=False)
    print("Figure saved to:", FIGURE_PATH)
