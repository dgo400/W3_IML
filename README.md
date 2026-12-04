# Work 3 - IML: Clustering and visualization

This project applies and compares clustering algorithms on three .arff files:
DBSCAN and BIRCH from sklearn, plus our own K-Means, K-Means++ (improved K-Means),
CLARANS and Fuzzy C-Means. It also includes validation
metrics and dimensionality reduction (our own PCA, plus sklearn PCA and Isomap) for visualization.

## Project structure

```
W3_IML/
├── data/              # .arff datasets
├── src/               # Python code (parser.py, ...)
├── results/           # CSVs and figures/ written by the scripts
├── report/            # final report (latex/main.tex) and analysis drafts
├── requirements.txt
└── pyproject.toml
```

## Setup

Requires **Python 3.11**. Run all commands from the `W3_IML/` folder.

**Option A: with [uv](https://docs.astral.sh/uv/)** (installs Python 3.11 if you don't have it):

```bash
uv python install 3.11
uv venv .venv --python 3.11
uv pip install --python .venv -r requirements.txt
```

**Option B: with pip** (Python 3.11 must already be installed):

```bash
py -3.11 -m venv .venv          # Linux/macOS: python3.11 -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Activate the environment and check that it works:

```bash
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
python src/parser.py
```

## Running DBSCAN Experiments

### 1. Full systematic sweep (default)
Executes the sweep across `satimage`, `kr-vs-kp` and `horse-colic`, testing metrics (Euclidean, Manhattan, Cosine), algorithm options (`auto`, `ball_tree`, `kd_tree`, `brute`), and parameter ranges. The data is preprocessed with `preprocess()` and evaluated with `evaluate()` from `src/metrics.py`, the same as every other algorithm (noise points count as one more group in the external metrics). The grids are in `run_experiments()`:

```bash
python src/dbscan.py
```
Results (clusters, noise points, silhouette, Davies-Bouldin, Calinski-Harabasz, ARI, purity, F-measure, and runtime) are saved to:
`results/dbscan_results.csv`

### 2. Single targeted run with custom hyperparameters
To test specific hyperparameters:

```bash
python src/dbscan.py --dataset satimage --eps 1.5 --min-samples 10 --metric euclidean
python src/dbscan.py --dataset kr-vs-kp --eps 2.0 --min-samples 5 --metric euclidean
python src/dbscan.py --dataset horse-colic --eps 0.22 --min-samples 5 --metric cosine
```
*(Note: metric `cosine` automatically enforces `algorithm='brute'`)*

### 3. Generate diagnostic & report plots
To generate the $k$-distance elbow curves and parameter sensitivity curves:

```bash
python src/dbscan.py --plot
```

Figures are saved to `results/figures/`:
- `k_distance_plots.png`: $k$-NN distance distributions across metrics (knee heuristic for $eps$)
- `sensitivity_<dataset>.png`: $eps$ vs clusters, noise ratio, silhouette and ARI for each dataset

## Running the other algorithms

All scripts run from the `W3_IML/` folder, loop over the three datasets and write one CSV per algorithm to `results/`. To change the hyperparameters, edit the constants at the top of each script.

| Script | Algorithm | Hyperparameters (constants) | Output |
|---|---|---|---|
| `python src/birch.py` | BIRCH (sklearn) | `THRESHOLDS`, `BRANCHING_FACTORS`, `N_CLUSTERS` (`None` = no global step) | `results/birch.csv` |
| `python src/kmeans.py` | Our K-Means | `N_CLUSTERS`, `MAX_ITER`, `SEEDS` | `results/kmeans.csv` |
| `python src/kmeans_plusplus.py` | Our K-Means++ | `N_CLUSTERS`, `MAX_ITER`, `SEEDS` | `results/kmeans_plusplus.csv` |
| `python src/clarans.py` | Our CLARANS | `N_CLUSTERS`, `NUMLOCAL`, `MAXNEIGHBOR`, `SEEDS` | `results/clarans.csv` |
| `python src/fuzzy_cmeans.py` | Our Fuzzy C-Means | `N_CLUSTERS`, `M_VALUES`, `INITS`, `TOLS`, `MAX_ITER`, `SEEDS` | `results/fuzzy_cmeans.csv` |

To use one algorithm from code, call its `run_*` function on the preprocessed data, e.g. `run_clarans(X, n_clusters=3, numlocal=2, maxneighbor=250, seed=0)` or `run_fcm(X, n_clusters=6, m=2.0, init="centers", tol=1e-5, max_iter=300, seed=0)` (returns the fitted model: `labels_`, `u_` memberships, `centers_`).

## Analysis scripts

Run them after the algorithm scripts above:

```bash
python src/plot_k_selection.py   # K-Means elbow/silhouette -> results/kmeans_selected_k.csv
python src/plot_k_selection_plusplus.py  # same for K-Means++ -> results/kmeans_plusplus_selected_k.csv
python src/plot_confusion_matrix.py      # K-Means++ classes vs clusters at the selected k (one figure per data set)
python src/compare_kmeans.py     # K-Means vs K-Means++ at the selected k
python src/kmeans_init.py        # K-Means vs K-Means++ initialisation over 20 seeds (about 3 minutes)
python src/plot_confusion_clarans.py  # CLARANS classes vs clusters, three data sets in one figure
python src/plot_sensitivity.py   # BIRCH, CLARANS and Fuzzy C-Means sensitivity figures
python src/summary.py            # mean ± std per configuration and best configurations
python src/compare_algorithms.py # all algorithms compared with several metrics (needs summary.csv)
python src/runtime.py            # execution time vs n, d and k on satimage (about 2 minutes)
```

- `compare_algorithms.py` writes `results/comparison_best.csv` (best configuration of each algorithm by ARI,
  with every metric), `results/comparison_by_metric.csv` (which algorithm and setting each metric picks as the
  best), `results/comparison_selection.csv` (setting each algorithm gets if chosen by Silhouette, without labels),
  `results/comparison_agreement.csv` (ARI between the best partitions of every pair of algorithms, seed 0) and
  `results/figures/comparison_metrics.png`. CLARANS is fixed to its final setting
  (`FIXED_PARAMS`), and the per-metric bests only consider 2–10 clusters and at most 50 % DBSCAN noise
  (`CLUSTER_RANGE`, `MAX_NOISE`).
- `kmeans_init.py` runs both K-Means versions with 20 seeds (`SEEDS`) and records the SSE of the initial
  centroids, the final SSE, iterations and ARI (`results/kmeans_init.csv`, `results/kmeans_init_summary.csv`,
  `results/figures/kmeans_init.png`), plus how far D² sampling is from uniform sampling
  (`results/kmeans_init_d2.csv`). It also checks that both Lloyd loops give the same result from the same start.
- `runtime.py` runs every algorithm with its best satimage setting (BIRCH with k = 6) on row subsets
  (`N_SAMPLES`), column subsets (`N_FEATURES`) and several k (`N_CLUSTERS`), 5 runs each (`SEEDS`), all on the
  same machine, and writes `results/runtime_scaling.csv` (time, iterations and ms per iteration; for CLARANS
  "iterations" are accepted swaps) and `results/figures/runtime.png` (medians). The times in the grid CSVs come from different machines, so use these ones to
  compare algorithms.

## PCA and visualization

```bash
python src/pca.py           # our PCA, steps 1-9 printed in the console for each data set
python src/pca_clarans.py   # CLARANS on the original vs PCA-reduced data
python src/visualize.py     # 2D views with our PCA and Isomap (classes and CLARANS clusters)
```

| Script | What it does | Hyperparameters (constants) | Output |
|---|---|---|---|
| `src/pca.py` | Our PCA (`PCA` class, no sklearn): mean, covariance, eigenvalues/eigenvectors, projection, reconstruction error. Also checks the result against sklearn's PCA | `VARIANCE_TO_KEEP` (choice of k), `PLOT_ATTRIBUTES` (step 2 plot) | `results/pca_summary.csv`, `results/figures/pca_original_data.png`, `pca_subspace.png`, `pca_explained_variance.png` |
| `src/pca_clarans.py` | CLARANS (our best algorithm by ARI) on the original data and on 2, 3, 5, 10, 20 and the 90 % variance number of components; quality, time and stability across seeds | `N_CLUSTERS` (per data set), `NUMLOCAL`, `MAXNEIGHBOR`, `N_COMPONENTS`, `SEEDS` | `results/pca_clarans.csv`, `results/pca_clarans_summary.csv`, `results/figures/pca_clarans.png` |
| `src/visualize.py` | Our PCA and sklearn Isomap in 2D, coloured by class, by CLARANS on the original data and by CLARANS on the PCA-reduced data | `ISOMAP_NEIGHBORS`, `ISOMAP_NEIGHBORS_TESTED`, `SEED` | `results/figures/clusters_<dataset>.png`, `isomap_neighbors.png`, `visualization_overview.png` (all data sets in one figure: PCA and Isomap by class, CLARANS without and with reduction) |

To use our PCA from code: `PCA(n_components=0.9).fit(X)` keeps 90 % of the variance (an int keeps that many components), then `transform(X)` and `inverse_transform(Z)`.

`summary.py` reads every algorithm CSV in `results/` and writes `results/summary.csv` and `results/best_configs.csv` (best configuration per algorithm and dataset by ARI and by Silhouette).

## Report

The report is `report/latex/main.tex` (the compiled `main.pdf` is next to it). It takes its figures from `results/figures/`, so rerun the plotting scripts first if the results change. To build it with [Tectonic](https://tectonic-typesetting.github.io/):

```bash
cd report/latex
tectonic -X compile main.tex
```
