"""
Fuzzy C-Means (Bezdek, 1981).

Every point x_j belongs to every cluster i with a membership u_ij in [0, 1] and
each row of memberships sums to 1. The algorithm minimises

    J_m = sum_i sum_j u_ij^m * ||x_j - v_i||^2

alternating the two updates
    v_i  = sum_j u_ij^m x_j / sum_j u_ij^m
    u_ij = 1 / sum_k (d_ij / d_kj)^(2 / (m - 1))
until the memberships change less than `tol` (max absolute change) or `max_iter` is reached.

m > 1 is the fuzzy exponent: m -> 1 gives hard K-Means, large m gives equal memberships.
In high dimensions (the one-hot encoded kr-vs-kp and horse-colic) m >= 1.5 already makes
every center collapse to the data mean with u_ij = 1/C (Winkler et al., 2011), so the
grid includes m close to 1 and we report the minimum distance between centers.
Initialisation: "membership" draws a random U (Bezdek's original), "centers" picks C
random points as the first centers (as our K-Means).
Hard labels for the external metrics: cluster with the highest membership.

Distance: squared Euclidean on the same preprocessed data as K-Means.
"""

import os
import time

import numpy as np
import pandas as pd

from parser import load_arff
from preprocessing import preprocess
from metrics import evaluate

DATASETS = ["satimage", "kr-vs-kp", "horse-colic"]

# Parameter values to test
N_CLUSTERS = [2, 3, 4, 6, 8, 10]
M_VALUES = [1.1, 1.2, 1.3, 1.5, 2.0, 3.0]
INITS = ["membership", "centers"]
TOLS = [1e-3, 1e-5]
MAX_ITER = 300
SEEDS = [0, 1, 2, 3, 4]


def squared_distances(X, centers):
    """Squared Euclidean distance from every row of X to every center, shape (n, c)."""
    return np.sum((X[:, None, :] - centers[None, :, :]) ** 2, axis=2)


class FuzzyCMeans:
    def __init__(self, n_clusters, m=2.0, init="membership", tol=1e-5, max_iter=300, seed=None):
        self.n_clusters = n_clusters
        self.m = m
        self.init = init
        self.tol = tol
        self.max_iter = max_iter
        self.seed = seed

    def update_centers(self, X, U):
        W = U ** self.m  # (n, c)
        return (W.T @ X) / W.sum(axis=0)[:, None]

    def update_memberships(self, X, centers):
        # u_ij = d_ij^(-2/(m-1)) / sum_k d_kj^(-2/(m-1)), with d^2 already squared.
        # A point on top of a center would give 0^(-p), so the distance is clipped.
        D2 = np.fmax(squared_distances(X, centers), 1e-12)
        inv = D2 ** (-1.0 / (self.m - 1))
        return inv / inv.sum(axis=1, keepdims=True)

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        rng = np.random.default_rng(self.seed)
        n, c = len(X), self.n_clusters

        if self.init == "membership":
            U = rng.random((n, c))
            U /= U.sum(axis=1, keepdims=True)
        else:
            centers = X[rng.choice(n, size=c, replace=False)]
            U = self.update_memberships(X, centers)

        for iteration in range(1, self.max_iter + 1):
            centers = self.update_centers(X, U)
            U_new = self.update_memberships(X, centers)
            change = np.max(np.abs(U_new - U))
            U = U_new
            if change < self.tol:
                break

        self.n_iter_ = iteration
        self.centers_ = self.update_centers(X, U)
        self.u_ = U
        self.labels_ = U.argmax(axis=1)
        D2 = squared_distances(X, self.centers_)
        self.objective_ = float(np.sum(U ** self.m * D2))
        return self

    def predict(self, X):
        return self.update_memberships(np.asarray(X, dtype=float), self.centers_).argmax(axis=1)


def fuzzy_validity(model, X):
    """
    Internal indices that use the memberships, to choose C without the class:
    PC (partition coefficient, higher is better, 1/C..1),
    PE (partition entropy, lower is better, 0..log C),
    XB (Xie-Beni: compactness / separation, lower is better).
    center_sep is the minimum distance between two centers: ~0 means at least two centers merged.
    If all of them merge every u_ij is 1/C, so PC = 1/C.
    """
    U, n = model.u_, len(X)
    pc = np.sum(U ** 2) / n
    pe = -np.sum(U * np.log(np.fmax(U, 1e-12))) / n
    center_d2 = squared_distances(model.centers_, model.centers_)
    min_sep = center_d2[~np.eye(len(center_d2), dtype=bool)].min()
    xb = model.objective_ / (n * max(min_sep, 1e-12))
    return {"PC": pc, "PE": pe, "XB": xb, "center_sep": np.sqrt(min_sep)}


def run_fcm(X, n_clusters, m, init, tol, max_iter, seed):
    """Fit Fuzzy C-Means on X and return the fitted model (labels_, u_, objective_, n_iter_)."""
    model = FuzzyCMeans(n_clusters=n_clusters, m=m, init=init, tol=tol, max_iter=max_iter, seed=seed)
    return model.fit(X)


if __name__ == "__main__":
    rows = []
    for name in DATASETS:
        X, y = load_arff("data/" + name + ".arff")
        X = preprocess(X)
        print("Processing dataset:", name)

        for n_clusters in N_CLUSTERS:
            for m in M_VALUES:
                for init in INITS:
                    for tol in TOLS:
                        for seed in SEEDS:
                            start = time.time()
                            model = run_fcm(X, n_clusters, m, init, tol, MAX_ITER, seed)
                            elapsed = time.time() - start

                            row = {"dataset": name, "k": n_clusters, "m": m, "init": init,
                                   "tol": tol, "max_iter": MAX_ITER, "seed": seed}
                            row.update(evaluate(X, y, model.labels_))
                            row.update(fuzzy_validity(model, X))
                            row["objective"] = model.objective_
                            row["iterations"] = model.n_iter_
                            row["time"] = elapsed
                            rows.append(row)

    results = pd.DataFrame(rows)
    print(results)

    os.makedirs("results", exist_ok=True)
    results.to_csv("results/fuzzy_cmeans.csv", index=False)
