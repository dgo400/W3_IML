# Analysis: comparison of all the algorithms (quality and execution time)

Draft text for the report (Work 3). Numbers come from `results/comparison_best.csv`,
`results/comparison_by_metric.csv`, `results/comparison_selection.csv` and `results/runtime_scaling.csv`, produced
by `src/compare_algorithms.py` and `src/runtime.py`. Figures: `results/figures/comparison_metrics.png` and `results/figures/runtime.png`.

---

## 1. Clustering quality with several metrics — Figure `comparison_metrics.png`

**How the "best" configuration is used.** The statement does not allow the class attribute in parameter
selection, so we separate two things:
- *External evaluation (this section and 1.1):* the best configuration of each algorithm by ARI. It uses the
  labels, so it is not a parameter choice we could make in practice; it shows the best agreement with the classes
  that each algorithm can reach on our grid (an upper bound).
- *Parameter selection without labels (section 1.2):* the configuration each algorithm would get if we chose it
  by Silhouette, and how far its ARI is from that upper bound.

Best configuration of each algorithm by ARI (mean over 5 seeds for the random algorithms; DBSCAN and BIRCH are
deterministic). CLARANS uses its final setting (numlocal=2, maxneighbor=1000)¹, and FCM runs whose centers
collapse (PC = 1/C) are excluded. DBSCAN noise counts as one more group for the external metrics, and the internal
metrics are computed on the non-noise points. Bold marks the best value of each column per data set, among the
rows with ≤ 50 % noise and 2–10 clusters (the two DBSCAN rows in italics are outside that range)².

| Data set | Algorithm | clusters | noise | ARI | Purity | F-measure | Silhouette | Davies–Bouldin |
|---|---|---|---|---|---|---|---|---|
| satimage | DBSCAN | 5 | 18 % | 0.344 | 0.534 | 0.586 | 0.057 | 1.109 |
| satimage | BIRCH | 8 | – | **0.578** | **0.815** | **0.744** | 0.277 | 1.227 |
| satimage | K-Means | 6 | – | 0.530 ± 0.001 | 0.741 | 0.716 | **0.352** | **1.026** |
| satimage | K-Means++ | 6 | – | 0.506 ± 0.053 | 0.721 | 0.697 | 0.341 | 1.067 |
| satimage | CLARANS | 6 | – | 0.536 ± 0.004 | 0.748 | 0.713 | 0.348 | 1.038 |
| satimage | FCM | 6 | – | 0.533 ± 0.000 | 0.742 | 0.717 | 0.351 | 1.035 |
| *kr-vs-kp* | *DBSCAN* | *31* | *22 %* | *0.023* | *0.612* | *0.484* | *−0.102* | *1.405* |
| kr-vs-kp | BIRCH | 6 | – | **0.045** | **0.651** | 0.453 | 0.081 | 2.606 |
| kr-vs-kp | K-Means | 4 | – | 0.028 ± 0.002 | 0.611 | 0.436 | 0.093 | 2.622 |
| kr-vs-kp | K-Means++ | 4 | – | 0.030 ± 0.004 | 0.613 | 0.443 | **0.098** | **2.527** |
| kr-vs-kp | CLARANS | 2 | – | 0.033 ± 0.008 | 0.591 | **0.589** | 0.093 | 2.982 |
| kr-vs-kp | FCM | 4 | – | 0.029 ± 0.000 | 0.613 | 0.419 | 0.091 | 2.577 |
| *horse-colic* | *DBSCAN* | *2* | *69 %* | *0.122* | *0.693* | *0.676* | *0.260* | *1.177* |
| horse-colic | BIRCH | 2 | – | 0.142 | 0.690 | **0.695** | **0.105** | 2.999 |
| horse-colic | K-Means | 6 | – | 0.055 ± 0.028 | 0.704 | 0.503 | 0.086 | **2.504** |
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
  similar F-measure, but DBSCAN marks 69 % of the patients as noise, so its Silhouette (0.260) and
  Davies–Bouldin (1.177), better than any other row, only describe the remaining 31 %.
- K-Means++ is the least stable on satimage (std 0.053 vs ≤ 0.004 for the rest). FCM is the most stable on
  satimage and kr-vs-kp (std 0.000); on horse-colic CLARANS is (0.005 vs 0.010 for FCM).

¹ CLARANS's best setting by ARI differs only on kr-vs-kp: numlocal=1, maxneighbor=50 gives 0.044 ± 0.048, a tie
with BIRCH (0.045), against 0.033 ± 0.008 with the final setting. We keep the final setting because its std across
seeds is 6 times smaller (`analysis_dbscan_birch_clarans.md`, section 4.2). Without this restriction, the best
Purity on kr-vs-kp would also be CLARANS (k = 8, numlocal=1, maxneighbor=50: 0.662 vs 0.659 for BIRCH).

² The DBSCAN rows of kr-vs-kp (31 clusters, Silhouette −0.102) and horse-colic (69 % noise) are not comparable
with the rest for the internal metrics.

### 1.1 Do the validation metrics pick the same algorithm and setting?
Best setting according to each metric over all the runs (`comparison_by_metric.csv`). Only runs with 2–10 clusters
and ≤ 50 % noise are considered; otherwise Purity and Davies–Bouldin would pick BIRCH without a final k (one cluster
per few points, Purity ≈ 1).

| Data set | ARI | Purity | F-measure | Silhouette | Davies–Bouldin | Calinski–Harabasz |
|---|---|---|---|---|---|---|
| satimage | BIRCH k=8 (0.578) | BIRCH k=8 | BIRCH k=6 (ARI 0.566) | DBSCAN, 2 clusters (ARI 0.102) | DBSCAN, 2 clusters | DBSCAN cosine, 5 clusters (ARI 0.218) |
| kr-vs-kp | BIRCH k=6 (0.045) | BIRCH k=8 (ARI 0.026) | DBSCAN, 2 clusters (ARI 0.001) | DBSCAN, 2 clusters | DBSCAN, 2 clusters | K-Means++ k=2 (ARI 0.000) |
| horse-colic | CLARANS k=4 (0.159) | CLARANS k=10 (ARI 0.082) | BIRCH k=2 (ARI 0.142) | DBSCAN, 2 clusters (ARI −0.027) | DBSCAN, 3 clusters (ARI 0.003) | FCM C=2 (ARI 0.043) |

- **No.** Not even the external metrics agree on the parameter setting:
  - On satimage ARI and Purity pick BIRCH threshold=1, B=100, k=8, and F-measure picks BIRCH threshold=1, B=10,
    k=6 (same algorithm, different setting).
  - On kr-vs-kp each external metric picks a different setting: BIRCH k=6, BIRCH k=8 and DBSCAN.
  - On horse-colic ARI and Purity pick CLARANS, but with k = 4 and k = 10, and F-measure picks BIRCH k = 2.
- The internal metrics pick a different algorithm and setting from the external ones on every data set, usually
  DBSCAN or k = 2, with an ARI well below the best (≤ 0.22 against 0.578, 0.045 and 0.159).
- The DBSCAN settings picked by the internal metrics are, in practice, one big cluster plus a few points: on
  satimage 5,199 + 361 points and 875 noise (Euclidean eps=2), on kr-vs-kp 3,157 + 8 and 31 noise, on horse-colic
  290 + 5 and 73 noise (eps=3.8) or 241 + 4 + 3 and 120 noise (eps=11). Silhouette and Davies–Bouldin reward
  that: one compact group far from a tiny one, with the hard points left as noise, which the internal metrics do
  not see. The Calinski–Harabasz pick on satimage (DBSCAN cosine, ARI 0.218) leaves 49.6 % of the points as noise,
  just under our 50 % limit.
- On kr-vs-kp the classes are almost balanced (52 % / 48 %), and our F-measure (each class matched with its best
  cluster) is maximised by putting almost everything in one cluster, which is what the DBSCAN pick does.
- Purity grows with the number of clusters (CLARANS k = 10 on horse-colic has the best Purity but half the ARI of
  k = 4), so we use ARI as the main external criterion and Purity only as support.

### 1.2 Parameter selection without the class labels
For each algorithm, the setting with the best Silhouette (2–10 clusters, ≤ 50 % noise), next to its best setting
by ARI from section 1 (`comparison_selection.csv`):

| Data set | Algorithm | chosen by Silhouette | its ARI | best ARI (setting) |
|---|---|---|---|---|
| satimage | DBSCAN | Euclidean eps=2, ms=20 (2 clusters, 14 % noise) | 0.102 | 0.344 (Manhattan eps=8, ms=10) |
| satimage | BIRCH | thr=5, B=10, k=2 | 0.063 | 0.578 (thr=1, B=100, k=8) |
| satimage | K-Means | k=3 | 0.294 | 0.530 (k=6) |
| satimage | K-Means++ | k=3 | 0.294 | 0.506 (k=6) |
| satimage | CLARANS | k=3 | 0.295 | 0.536 (k=6) |
| satimage | FCM | C=3, m=1.1 | 0.294 | 0.533 (C=6, m=2) |
| kr-vs-kp | DBSCAN | Manhattan eps=6, ms=10 (2 clusters, 1 % noise) | 0.001 | 0.023 (eps=2, ms=5) |
| kr-vs-kp | BIRCH | thr=2, B=50, k=4 | 0.036 | 0.045 (thr=2, B=10, k=6) |
| kr-vs-kp | K-Means | k=2 | 0.002 | 0.028 (k=4) |
| kr-vs-kp | K-Means++ | k=2 | 0.000 | 0.030 (k=4) |
| kr-vs-kp | CLARANS | k=2 | 0.033 | 0.033 (k=2) |
| kr-vs-kp | FCM | C=2, m=1.2 | 0.000 | 0.029 (C=4, m=1.1) |
| horse-colic | DBSCAN | Euclidean eps=3.8, ms=5 (2 clusters, 20 % noise) | −0.027 | 0.122 (Manhattan eps=8, ms=5) |
| horse-colic | BIRCH | thr=3, B=100, k=2 | −0.012 | 0.142 (thr=0.5, B=50, k=2) |
| horse-colic | K-Means | k=2 | 0.039 | 0.055 (k=6) |
| horse-colic | K-Means++ | k=2 | 0.041 | 0.046 (k=10) |
| horse-colic | CLARANS | k=2 | −0.018 | 0.159 (k=4) |
| horse-colic | FCM | C=2, m=1.1 | 0.043 | 0.108 (C=3, m=1.3) |

- Without labels, Silhouette prefers few clusters: 2 or 3 in 17 of the 18 cases (BIRCH on kr-vs-kp: 4). On
  satimage the four partitional methods then agree on k = 3 (ARI 0.29), about half of what they reach at k = 6.
- On kr-vs-kp the selection by Silhouette costs little in absolute terms because no setting recovers the
  classes anyway. On horse-colic most algorithms lose most of the agreement with the classes (CLARANS 0.159 → −0.018, BIRCH
  0.142 → −0.012), while K-Means and K-Means++ change little because their ARI was low anyway.
- So the good results of section 1 on satimage need a k close to the number of classes (6–8). A label-free procedure
  (Silhouette, elbow) prefers the coarsest compact structure, which in these data sets does not coincide with
  the classes. The report should present the ARI-best settings as an external evaluation, and the Silhouette
  choice as the setting we would use without labels.

## 2. Execution time — Figure `runtime.png`

**Why a separate experiment.** The grid CSVs were not all produced in the same conditions. K-Means++ takes
about 11 ms per iteration in its grid CSV (satimage, k = 6) and about 2 ms here, probably because it was run on another
computer. So the grid times are not compared across algorithms. `runtime.py` runs every algorithm on the same
machine with its best satimage setting (BIRCH with k = 6 instead of 8), changing one factor at a time:
- n: a random subset of rows (d = 36, k = 6);
- d: the first d columns (n = 6,435, k = 6). Satimage has 9 pixels × 4 bands, so this also changes the data, not
  only its size;
- k: n = 6,435, d = 36.

Each point is the median of 5 runs (seeds 0–4 for the initialisation; the row subset is the same for all seeds),
measured with `time.perf_counter`, after a warm-up run. For DBSCAN, eps is scaled with d
(Manhattan eps = 8 · d/36), so the neighbourhoods keep a similar size. The bottom row of the figure shows the time
per iteration (per accepted swap for CLARANS), which separates the cost of one iteration from the number of
iterations.

**Precision.** Even on one machine the times vary: the interquartile range of CLARANS on the full data is 0.66 s
around a median of 2.4 s, and FCM takes 1.8 ms per iteration here but 0.9 ms in its grid run. Only differences of
roughly 2× or more should be read as real, and the slopes below (one decimal) as trends, not exact exponents.

Median time on the full satimage (n = 6,435, d = 36, k = 6) and log–log slope of the median time against each
factor:

| Algorithm | time (s) | slope vs n | slope vs d | slope vs k |
|---|---|---|---|---|
| DBSCAN (sklearn) | 0.12 | 1.4 | no trend | – |
| BIRCH (sklearn) | 0.11 | 1.1 | 0.7 | 0.0 |
| K-Means (ours) | 0.45 | 1.1 | no trend | 1.1 |
| K-Means++ (ours) | 0.06 | 1.2 | 0.4 | 1.6 |
| CLARANS (ours) | 2.4 | 1.0 | no trend | 0.7 |
| FCM (ours) | 0.08 | 1.0 | 0.3 | 2.1 |

"No trend": the curve is not monotonic (CLARANS 1.75 / 1.00 / 1.59 / 2.27 s for d = 4 / 9 / 18 / 36; DBSCAN
0.10 / 0.17 / 0.08 / 0.12 s; K-Means 0.44 / 0.57 / 0.58 / 0.48 s).

- **Observations (n).** Every algorithm grows about linearly with n in this range (slope 1.0–1.2), and so does the
  time per iteration (K-Means 1.7 → 20.6 ms, CLARANS 2.9 → 37.5 ms per accepted swap from n = 500 to 6,435), while
  the number of iterations changes much less. DBSCAN grows faster (1.4): with a fixed eps, a larger sample puts
  more points in each neighbourhood. CLARANS is the slowest at every n (0.15 s at n = 500, 2.4 s at n = 6,435),
  since each neighbour it examines costs O(n·k).
- **Attributes (d).** From d = 4 to 36 (9 times more attributes) the time per iteration grows at most 1.8 times
  (FCM 1.1 → 1.8 ms, K-Means++ 1.2 → 2.2 ms), and our K-Means stays at about 20 ms per iteration for every d. In
  this range the time is dominated by the work per point and per cluster, not by the d-dimensional arithmetic;
  for our K-Means, by its loop over the points in Python. BIRCH is the exception (slope 0.7): with a fixed
  threshold, d changes both the cost of each distance and the size of the CF-tree.
- **Clusters (k).** BIRCH does not change with k: k only affects the final global clustering of the
  subclusters. For the other methods the time grows with k for two reasons, in different proportions:
  - more iterations: K-Means 11 → 54 and CLARANS 21 → 81 accepted swaps from k = 2 to 10, while their time per
    iteration stays constant (K-Means ≈ 21 ms, CLARANS ≈ 36–47 ms);
  - more expensive iterations: FCM 0.7 → 3.0 ms and K-Means++ 1.0 → 3.4 ms per iteration, on top of more
    iterations (FCM 13 → 80).
- **Implementation matters as much as the algorithm.** K-Means and K-Means++ have the same complexity per
  iteration, but our K-Means++ is about 10 times faster per iteration (2.1 vs 20.6 ms) because it computes the
  distances with NumPy instead of looping over the points. FCM is also vectorised and takes 0.08 s, even though
  every point updates every center.
- The two sklearn methods (DBSCAN, BIRCH) take about 0.1 s on the full data.
