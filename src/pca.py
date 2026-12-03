import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # save figures without opening a window
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA as SklearnPCA

from parser import load_arff
from preprocessing import preprocess

DATASETS = ["satimage", "kr-vs-kp", "horse-colic"]

VARIANCE_TO_KEEP = 0.90

# satimage: red and near-infrared band of the central pixel (vegetation vs soil).
# kr-vs-kp: the two most balanced attributes (all are binary except one).
# horse-colic: two numerical clinical measures.
PLOT_ATTRIBUTES = {"satimage": ("a18", "a20"),
                   "kr-vs-kp": ("bkxbq", "cntxt"),
                   "horse-colic": ("pulse", "packed_cell_volume")}

FIGURES_DIR = "results/figures"
SUMMARY_CSV = "results/pca_summary.csv"


class PCA:
    def __init__(self, n_components=None):
        self.n_components = n_components

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        n = len(X)
        self.mean_ = X.mean(axis=0)  # step 3
        Xc = X - self.mean_
        self.covariance_ = Xc.T @ Xc / (n - 1)  # step 4, (d, d)

        #eigh gives real eigenvalues (ascending order)
        self.raw_eigenvalues_, self.raw_eigenvectors_ = np.linalg.eigh(self.covariance_)

        #decreasing order. Rank-deficient data (one-hot groups sum to 1) gives eigenvalues that are 0 up to rounding, sometimes slightly negative, so clip them.
        order = np.argsort(self.raw_eigenvalues_)[::-1]
        self.eigenvalues_ = np.clip(self.raw_eigenvalues_[order], 0, None)
        eigenvectors = self.raw_eigenvectors_[:, order]

        signs = np.sign(eigenvectors[np.abs(eigenvectors).argmax(axis=0), range(eigenvectors.shape[1])])
        self.eigenvectors_ = eigenvectors * signs  # (d, d), column i = i-th component

        self.explained_variance_ratio_ = self.eigenvalues_ / self.eigenvalues_.sum()
        self.k_ = self.choose_k()
        self.components_ = self.eigenvectors_[:, :self.k_]  # (d, k)
        return self

    def choose_k(self):
        d = len(self.eigenvalues_)
        if self.n_components is None:
            return d
        if isinstance(self.n_components, float) and 0 < self.n_components < 1:
            cumulative = np.cumsum(self.explained_variance_ratio_)
            return int(np.searchsorted(cumulative, self.n_components) + 1)
        return min(int(self.n_components), d)

    def transform(self, X):
        return (np.asarray(X, dtype=float) - self.mean_) @ self.components_  # step 7, (n, k)

    def inverse_transform(self, Z):
        return Z @ self.components_.T + self.mean_  # step 9, (n, d)


def one_hot_groups(X_raw):
    num_cols = X_raw.select_dtypes(include=[np.number]).columns
    cat_cols = X_raw.select_dtypes(exclude=[np.number]).columns
    groups, start = [], len(num_cols)
    for col in cat_cols:
        size = X_raw[col].nunique()
        groups.append(np.arange(start, start + size))
        start += size
    return groups


def reconstruction_report(X, X_rec, groups):
    report = {"reconstruction_mse": float(np.mean((X - X_rec) ** 2)),
              "relative_error": float(np.sum((X - X_rec) ** 2) / np.sum((X - X.mean(axis=0)) ** 2))}
    if groups:
        hits = [np.mean(X[:, g].argmax(axis=1) == X_rec[:, g].argmax(axis=1)) for g in groups]
        onehot = np.concatenate([X_rec[:, g] for g in groups], axis=1)
        report["category_accuracy"] = float(np.mean(hits))
        report["onehot_outside_0_1"] = float(np.mean((onehot < -0.05) | (onehot > 1.05)))
    return report


def compare_with_sklearn(X, pca):
    sk = SklearnPCA(n_components=pca.k_).fit(X)
    eig_diff = np.max(np.abs(sk.explained_variance_ - pca.eigenvalues_[:pca.k_]))
    cosines = np.abs(np.sum(sk.components_.T * pca.components_, axis=0))
    return float(eig_diff), float(cosines.min())


def print_step(title, value):
    print(f"\n--- {title} ---")
    print(value)


def attribute_values(X_raw, col, rng):
    if pd.api.types.is_numeric_dtype(X_raw[col]):
        return X_raw[col].to_numpy(), None
    codes = pd.Categorical(X_raw[col])
    return codes.codes + rng.uniform(-0.2, 0.2, len(codes)), list(codes.categories)


def scatter_by_class(ax, a, b, y, s=4):
    for cls in sorted(pd.unique(y)):
        mask = (y == cls)
        ax.scatter(a[mask], b[mask], s=s, alpha=0.5, label=str(cls))


def save(fig, file_name):
    os.makedirs(FIGURES_DIR, exist_ok=True)
    path = os.path.join(FIGURES_DIR, file_name)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print("Figure saved to:", path)


if __name__ == "__main__":
    np.set_printoptions(precision=3, suppress=True, linewidth=140, threshold=200, edgeitems=4)
    rng = np.random.default_rng(0)
    rows = []
    fig_orig, ax_orig = plt.subplots(1, len(DATASETS), figsize=(5 * len(DATASETS), 4.5))
    fig_sub, ax_sub = plt.subplots(1, len(DATASETS), figsize=(5 * len(DATASETS), 4.5))
    fig_var, ax_var = plt.subplots(1, len(DATASETS), figsize=(5 * len(DATASETS), 4))

    for i, name in enumerate(DATASETS):
        print("\n" + "=" * 30, name, "=" * 30)
        # Step 1
        X_raw, y = load_arff("data/" + name + ".arff")
        X = preprocess(X_raw)
        y = y.to_numpy()
        print_step(f"Step 1: data matrix (class removed), shape {X.shape}", X)

        # Step 2
        col_a, col_b = PLOT_ATTRIBUTES[name]
        a, a_ticks = attribute_values(X_raw, col_a, rng)
        b, b_ticks = attribute_values(X_raw, col_b, rng)
        scatter_by_class(ax_orig[i], a, b, y)
        if a_ticks:
            ax_orig[i].set_xticks(range(len(a_ticks)), a_ticks)
        if b_ticks:
            ax_orig[i].set_yticks(range(len(b_ticks)), b_ticks)
        ax_orig[i].set(title=name, xlabel=col_a, ylabel=col_b)
        ax_orig[i].legend(title="class", markerscale=3, fontsize=8)

        # Steps 3-6
        pca = PCA(n_components=VARIANCE_TO_KEEP).fit(X)
        print_step("Step 3: mean vector", pca.mean_)
        print_step(f"Step 4: covariance matrix {pca.covariance_.shape}", pca.covariance_)
        print_step("Step 5: eigenvalues (numpy order)", pca.raw_eigenvalues_)
        print_step("Step 5: eigenvectors (columns, numpy order)", pca.raw_eigenvectors_)
        print_step("Step 6: sorted eigenvalues", pca.eigenvalues_)
        print_step("Step 6: sorted eigenvectors (columns)", pca.eigenvectors_)
        cumulative = np.cumsum(pca.explained_variance_ratio_)
        print_step(f"Step 6: k = {pca.k_} components keep {cumulative[pca.k_ - 1]:.1%} of the variance "
                   f"(d = {X.shape[1]}). Projection matrix {pca.components_.shape}", pca.components_)

        # Step 7
        Z = pca.transform(X)
        print_step(f"Step 7: transformed data {Z.shape}", Z)

        # Step 8
        scatter_by_class(ax_sub[i], Z[:, 0], Z[:, 1], y)
        ax_sub[i].set(title=name,
                      xlabel=f"PC1 ({pca.explained_variance_ratio_[0]:.1%})",
                      ylabel=f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
        ax_sub[i].legend(title="class", markerscale=3, fontsize=8)

        # Explained variance and reconstruction error for every k
        ks = np.arange(1, X.shape[1] + 1)
        ax_var[i].bar(ks, pca.explained_variance_ratio_, color="lightgray", label="per component")
        ax_var[i].plot(ks, cumulative, "o-", markersize=3, label="cumulative")
        ax_var[i].axhline(VARIANCE_TO_KEEP, color="red", linestyle="--", linewidth=1)
        ax_var[i].axvline(pca.k_, color="red", linestyle="--", linewidth=1, label=f"k={pca.k_}")
        ax_var[i].set(title=name, xlabel="number of components", ylabel="explained variance ratio")
        ax_var[i].legend(fontsize=8)

        # Step 9
        X_rec = pca.inverse_transform(Z)
        groups = one_hot_groups(X_raw)
        report = reconstruction_report(X, X_rec, groups)
        print_step("Step 9: reconstructed data", X_rec)
        print_step("Step 9: reconstruction", report)

        eig_diff, min_cos = compare_with_sklearn(X, pca)
        print_step("Check against sklearn PCA",
                   f"max |eigenvalue difference| = {eig_diff:.2e}, min |cos(our PC, sklearn PC)| = {min_cos:.6f}")

        row = {"dataset": name, "n_samples": X.shape[0], "n_features": X.shape[1],
               "k": pca.k_, "variance_kept": cumulative[pca.k_ - 1],
               "variance_2_components": cumulative[1], "zero_eigenvalues": int(np.sum(pca.eigenvalues_ < 1e-10))}
        row.update(report)
        row["sklearn_max_eig_diff"] = eig_diff
        row["sklearn_min_abs_cos"] = min_cos
        rows.append(row)

    fig_orig.suptitle("Step 2: original data, two selected attributes (nominal values jittered)")
    save(fig_orig, "pca_original_data.png")
    fig_sub.suptitle("Step 8: data in the subspace of the two largest eigenvectors (our PCA)")
    save(fig_sub, "pca_subspace.png")
    fig_var.suptitle(f"Explained variance (k = smallest number of components with {VARIANCE_TO_KEEP:.0%})")
    save(fig_var, "pca_explained_variance.png")

    summary = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print("\n", summary.to_string(index=False))
    os.makedirs("results", exist_ok=True)
    summary.to_csv(SUMMARY_CSV, index=False)
