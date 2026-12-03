# Analysis: comparison of all the algorithms (quality and execution time)

Draft text for the report (Work 3). Numbers come from `results/comparison_best.csv`,
`results/comparison_by_metric.csv` and `results/runtime_scaling.csv`, produced by `src/compare_algorithms.py` and
`src/runtime.py`. Figures: `results/figures/comparison_metrics.png` and `results/figures/runtime.png`.

---

## 1. Clustering quality with several metrics — Figure `comparison_metrics.png`

Best configuration of each algorithm by ARI (mean over 5 seeds for the random algorithms; DBSCAN and BIRCH are
deterministic). CLARANS uses its final setting (numlocal=2, maxneighbor=1000), and FCM runs whose centers collapse
(PC = 1/C) are excluded. DBSCAN noise counts as one more group for the external metrics, and the internal metrics
are computed on the non-noise points.

| Data set | Algorithm | clusters | noise | ARI | Purity | F-measure | Silhouette | Davies–Bouldin |
|---|---|---|---|---|---|---|---|---|
| satimage | DBSCAN | 5 | 18 % | 0.344 | 0.534 | 0.586 | 0.057 | 1.109 |
| satimage | BIRCH | 8 | – | **0.578** | **0.815** | **0.744** | 0.277 | 1.227 |
| satimage | K-Means | 6 | – | 0.530 ± 0.001 | 0.741 | 0.716 | **0.352** | **1.026** |
| satimage | K-Means++ | 6 | – | 0.506 ± 0.053 | 0.721 | 0.697 | 0.341 | 1.067 |
| satimage | CLARANS | 6 | – | 0.536 ± 0.004 | 0.748 | 0.713 | 0.348 | 1.038 |
| satimage | FCM | 6 | – | 0.533 ± 0.000 | 0.742 | 0.717 | 0.351 | 1.035 |
| kr-vs-kp | DBSCAN | 31 | 22 % | 0.023 | 0.612 | 0.484 | −0.102 | **1.405** |
| kr-vs-kp | BIRCH | 6 | – | **0.045** | **0.651** | 0.453 | 0.081 | 2.606 |
| kr-vs-kp | K-Means | 4 | – | 0.028 ± 0.002 | 0.611 | 0.436 | 0.093 | 2.622 |
| kr-vs-kp | K-Means++ | 4 | – | 0.030 ± 0.004 | 0.613 | 0.443 | **0.098** | 2.527 |
| kr-vs-kp | CLARANS | 2 | – | 0.033 ± 0.008 | 0.591 | **0.589** | 0.093 | 2.982 |
| kr-vs-kp | FCM | 4 | – | 0.029 ± 0.000 | 0.613 | 0.419 | 0.091 | 2.577 |
| horse-colic | DBSCAN | 2 | 69 % | 0.122 | 0.693 | 0.676 | **0.260** | **1.177** |
| horse-colic | BIRCH | 2 | – | 0.142 | 0.690 | **0.695** | 0.105 | 2.999 |
| horse-colic | K-Means | 6 | – | 0.055 ± 0.028 | 0.704 | 0.503 | 0.086 | 2.504 |
| horse-colic | K-Means++ | 10 | – | 0.046 ± 0.009 | 0.746 | 0.393 | 0.073 | 2.513 |
| horse-colic | CLARANS | 4 | – | **0.159** ± 0.005 | **0.766** | 0.614 | 0.052 | 3.530 |
| horse-colic | FCM | 3 | – | 0.108 ± 0.010 | 0.729 | 0.619 | 0.046 | 4.070 |

- **satimage (numerical).** The four partitional methods (K-Means, K-Means++, CLARANS, FCM) reach almost the same
  partition at k = 6 (ARI 0.51–0.54) and have the best internal metrics. BIRCH with k = 8 gets the best external
  metrics (ARI 0.578), with less compact clusters (Silhouette 0.277). DBSCAN is clearly worse (ARI 0.344, 18 %
  noise), which suggests that the classes are not separated by low-density regions.
- **kr-vs-kp (nominal).** No algorithm recovers the classes (ARI ≤ 0.045), and Purity (0.59–0.65) is only a
  little above the 0.52 of a single cluster. The win/no-win label probably depends on combinations of board
  features rather than on how many one-hot values two positions share, which is what the Euclidean distance
  measures.
- **horse-colic (mixed).** CLARANS is the best by ARI and Purity (0.159, 0.766). BIRCH with k = 2 and DBSCAN give a
  similar F-measure, but DBSCAN marks 69 % of the patients as noise, so its good Silhouette and Davies–Bouldin
  only describe the remaining 31 %.
- K-Means++ is the least stable on satimage (std 0.053 vs ≤ 0.004 for the rest). FCM is the most stable
  (std 0.000 on satimage and kr-vs-kp).

### 1.1 Do the validation metrics pick the same algorithm and setting?
Best setting according to each metric over all the runs (`comparison_by_metric.csv`). Only runs with 2–10 clusters
and ≤ 50 % noise are considered; otherwise Purity and Davies–Bouldin would pick BIRCH without a final k (one cluster
per few points, Purity ≈ 1).

| Data set | ARI | Purity | F-measure | Silhouette | Davies–Bouldin | Calinski–Harabasz |
|---|---|---|---|---|---|---|
| satimage | BIRCH k=8 (0.578) | BIRCH k=8 | BIRCH k=6 (ARI 0.566) | DBSCAN, 2 clusters (ARI 0.102) | DBSCAN, 2 clusters | DBSCAN cosine, 5 clusters (ARI 0.218) |
| kr-vs-kp | BIRCH k=6 (0.045) | BIRCH k=8 (ARI 0.026) | DBSCAN, 2 clusters (ARI 0.001) | DBSCAN, 2 clusters | DBSCAN, 2 clusters | K-Means++ k=2 (ARI 0.000) |
| horse-colic | CLARANS k=4 (0.159) | CLARANS k=10 (ARI 0.082) | BIRCH k=2 (ARI 0.142) | DBSCAN, 2 clusters (ARI −0.027) | DBSCAN, 3 clusters (ARI 0.003) | FCM C=2 (ARI 0.043) |

- **No.** The external metrics agree among themselves on satimage (BIRCH) and partly on horse-colic, but the
  internal metrics pick a different algorithm and setting on every data set, usually DBSCAN or k = 2. Those
  settings have an ARI close to 0.
- Silhouette and Davies–Bouldin reward a few compact, well-separated groups. DBSCAN can produce exactly that by
  leaving the hard points as noise, which the internal metrics do not see.
- Purity grows with the number of clusters (CLARANS k = 10 on horse-colic has the best Purity but half the ARI of
  k = 4), so we use ARI as the main criterion and Purity only as support.

## 2. Execution time — Figure `runtime.png`

The times in the grid CSVs were measured on different machines (K-Means++ was run on another computer and is
about 5 times slower per iteration there), so they cannot be compared across algorithms. `runtime.py` runs every
algorithm with its best satimage setting on the same machine, changing one factor at a time: n (random row
subsets, d = 36, k = 6), d (first d columns, n = 6,435, k = 6) and k (n = 6,435, d = 36), 3 runs each. For DBSCAN
eps is scaled with d (Manhattan eps = 8 · d/36), so the neighbourhoods keep a similar size.

Time on the full satimage (n = 6,435, d = 36, k = 6) and log–log slope of time against each factor:

| Algorithm | time (s) | slope vs n | slope vs d | slope vs k |
|---|---|---|---|---|
| DBSCAN (sklearn) | 0.12 | 1.47 | −0.03 | – |
| BIRCH (sklearn) | 0.11 | 1.14 | 0.71 | 0.02 |
| K-Means (ours) | 0.54 | 1.16 | 0.14 | 1.06 |
| K-Means++ (ours) | 0.06 | 1.09 | 0.27 | 1.79 |
| CLARANS (ours) | 1.87 | 0.93 | 0.04 | 0.67 |
| FCM (ours) | 0.09 | 0.95 | 0.24 | 1.97 |

- **Observations (n).** Every algorithm grows roughly linearly with n (slope 0.9–1.2) in this range. DBSCAN grows
  faster (1.47) because, with a fixed eps, a denser sample puts more points in each neighbourhood. CLARANS is the
  slowest at every n (0.2 s at n = 500, 1.9 s at n = 6,435), since each neighbour it examines costs O(n·k).
- **Attributes (d).** With d ≤ 36 the time barely depends on d (slopes ≤ 0.3), except BIRCH (0.71); with a fixed
  threshold, d changes both the cost of each distance and the size of the CF-tree. For the other methods the per-point overhead (Python loops in our
  K-Means, the n×k distance matrix copy in CLARANS) dominates over the d-dimensional arithmetic.
- **Clusters (k).** BIRCH does not change with k: k only affects the final global clustering of the few
  subclusters. For the iterative methods the time grows with k for two reasons: each iteration costs more
  (FCM 0.7 → 2.9 ms per iteration from k = 2 to 10, K-Means++ 1.0 → 3.4 ms) and more iterations are needed
  (K-Means 15 → 82). Our K-Means costs about 20 ms per iteration for every k, because its loop over the points
  in Python dominates.
- **Implementation matters as much as the algorithm.** K-Means and K-Means++ have the same complexity per
  iteration, but our K-Means++ is about 9 times faster (0.06 vs 0.54 s) because it is vectorised with NumPy.
  The same holds for FCM (0.09 s) even though it updates every center with every point.
- The two sklearn methods (DBSCAN, BIRCH) take about 0.1 s on the full data. DBSCAN's cost depends strongly on
  eps: a large eps makes the neighbourhoods, and the time, grow.
