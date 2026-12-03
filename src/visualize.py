#2D visualisation of every data set with our PCA and with Isomap (sklearn).
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # save figures without opening a window
import matplotlib.pyplot as plt
from sklearn.manifold import Isomap

from parser import load_arff
from preprocessing import preprocess
from clarans import run_clarans
from pca import PCA, VARIANCE_TO_KEEP
from pca_clarans import N_CLUSTERS, NUMLOCAL, MAXNEIGHBOR

DATASETS = ["satimage", "kr-vs-kp", "horse-colic"]

ISOMAP_NEIGHBORS = 10
ISOMAP_NEIGHBORS_TESTED = [5, 10, 30]
SEED = 0

FIGURES_DIR = "results/figures"


def scatter(ax, E, labels, title, point_size):
    for value in sorted(pd.unique(labels)):
        mask = (labels == value)
        ax.scatter(E[mask, 0], E[mask, 1], s=point_size, alpha=0.6, label=str(value))
    ax.set_title(title, fontsize=10)
    ax.legend(markerscale=3, fontsize=7, loc="best")


def save(fig, file_name):
    os.makedirs(FIGURES_DIR, exist_ok=True)
    path = os.path.join(FIGURES_DIR, file_name)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print("Figure saved to:", path)


if __name__ == "__main__":
    fig_nb, axes_nb = plt.subplots(len(DATASETS), len(ISOMAP_NEIGHBORS_TESTED),
                                   figsize=(5 * len(ISOMAP_NEIGHBORS_TESTED), 4.5 * len(DATASETS)), squeeze=False)

    for row, name in enumerate(DATASETS):
        X, y = load_arff("data/" + name + ".arff")
        X = preprocess(X)
        y = y.to_numpy()
        point_size = 3 if len(X) > 1000 else 10
        print("Processing dataset:", name)

        #original data and PCA-reduced data
        k = N_CLUSTERS[name]
        labels_original, _, _ = run_clarans(X, k, NUMLOCAL, MAXNEIGHBOR, SEED)
        pca_reduce = PCA(n_components=VARIANCE_TO_KEEP).fit(X)
        labels_reduced, _, _ = run_clarans(pca_reduce.transform(X), k, NUMLOCAL, MAXNEIGHBOR, SEED)

        # 2D embeddings
        embeddings = {"PCA": PCA(n_components=2).fit(X).transform(X),
                      f"Isomap (n_neighbors={ISOMAP_NEIGHBORS})":
                          Isomap(n_neighbors=ISOMAP_NEIGHBORS, n_components=2).fit_transform(X)}
        colourings = [("known classes", y),
                      (f"CLARANS k={k}, original data (d={X.shape[1]})", labels_original),
                      (f"CLARANS k={k}, PCA-reduced data (k={pca_reduce.k_})", labels_reduced)]

        fig, axes = plt.subplots(len(embeddings), len(colourings), figsize=(5 * len(colourings), 4.5 * len(embeddings)))
        for i, (embedding_name, E) in enumerate(embeddings.items()):
            for j, (colouring_name, labels) in enumerate(colourings):
                scatter(axes[i, j], E, labels, f"{embedding_name}: {colouring_name}", point_size)
        fig.suptitle(f"{name}: known classes and CLARANS clusters in 2D")
        save(fig, f"clusters_{name}.png")

        #Isomap neighbourhood size, coloured by class
        for col, n_neighbors in enumerate(ISOMAP_NEIGHBORS_TESTED):
            E = Isomap(n_neighbors=n_neighbors, n_components=2).fit_transform(X)
            scatter(axes_nb[row, col], E, y, f"{name}: Isomap n_neighbors={n_neighbors}", point_size)

    fig_nb.suptitle("Isomap with different neighbourhood sizes (coloured by known class)")
    save(fig_nb, "isomap_neighbors.png")
