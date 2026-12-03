# Analysis: Fuzzy C-Means

Draft text for the report (Work 3). Numbers come from `results/fuzzy_cmeans.csv`, `results/summary.csv`,
`results/best_configs.csv` and the figures `fcm_c_m.png` and `fcm_init_tol.png`. Every setting is run with
seeds 0–4 and reported as mean ± std. Same preprocessing and metrics as the other algorithms
(see `analysis_dbscan_birch_clarans.md`, section 1).

## 1. Algorithm and implementation decisions (`src/fuzzy_cmeans.py`)

Original FCM (Bezdek, 1981). Each point x_j has a membership u_ij ∈ [0, 1] to every cluster i, with
Σ_i u_ij = 1, and the algorithm minimises J_m = Σ_i Σ_j u_ij^m ‖x_j − v_i‖² by alternating:
- v_i = Σ_j u_ij^m x_j / Σ_j u_ij^m (weighted mean),
- u_ij = 1 / Σ_k (d_ij / d_kj)^{2/(m−1)}.

**Representation.** We apply standard FCM to the same numerical representation as K-Means (standardised numerical
attributes and one-hot nominal attributes), so the results can be compared directly. The weighted-mean update is
the exact minimiser of J_m only for squared Euclidean distance, so we keep that distance. On one-hot columns the
center is a vector of weighted category frequencies, not a category, which is the same limitation as K-Means.

**Implementation details.**
- Fully vectorised: each iteration costs O(n·C·d).
- A point lying exactly on a center would give 0^{−p}, so squared distances are clipped at 1e-12.
- Hard labels for the external metrics and Silhouette: the cluster with the highest membership.
- Besides the shared metrics we record fuzzy validity indices that don't use the class:
  partition coefficient PC = Σ u² / n (1/C to 1, higher is crisper), partition entropy PE (lower is better),
  Xie–Beni XB = J_m / (n · min_{i≠k} ‖v_i − v_k‖²) (lower is better), and `center_sep`, the minimum distance between
  two centers, which detects collapsed solutions (section 3).

## 2. Parameters

| Parameter | Values | Meaning |
|---|---|---|
| C (`k`) | 2, 3, 4, 6, 8, 10 | number of clusters, same grid as K-Means |
| m | 1.1, 1.2, 1.3, 1.5, 2, 3 | fuzzy exponent; m → 1 is hard K-Means, large m makes memberships uniform |
| init | `membership`, `centers` | random U normalised per row (Bezdek) / C random points as initial centers |
| tol | 1e-3, 1e-5 | stop when max |U_t − U_{t−1}| < tol |
| max_iter | 300 | safety limit |

720 runs per data set (6 × 6 × 2 × 2 × 5 seeds). The whole grid takes about 7 minutes.

## 3. Main finding: the centers collapse in high dimensions

On kr-vs-kp (73 dimensions after one-hot) and horse-colic (62), the usual m = 2, and even m = 1.5, gives
**all C centers on the data mean** with u_ij = 1/C for every point (PC = 1/C exactly, `center_sep` ≈ 0, right
column of `fcm_c_m.png`). On satimage (36 standardised dimensions) no setting collapses.

| % of settings with collapsed centers | m=1.1 | 1.2 | 1.3 | 1.5 | 2 | 3 |
|---|---|---|---|---|---|---|
| satimage | 0 | 0 | 0 | 0 | 0 | 0 |
| kr-vs-kp | 0 | 0 | 17 | 54 | 63 | 71 |
| horse-colic | 0 | 0 | 54 | 54 | 67 | 79 |

(over C, init and tol; the remaining % at m ≥ 1.5 are runs stopped by tol=1e-3 *on their way* to the mean, with
`center_sep` < 0.06.)

This is a known property of FCM (Winkler, Klawonn & Kruse, 2011): in high dimensions the distances from a point to
the different centers become similar, the ratios d_ij/d_kj tend to 1, the memberships become uniform and the
centers are pulled to the global mean. The phenomenon becomes worse as m grows, because 2/(m−1) shrinks and flattens
the memberships even more. Only m close to 1 (≤ 1.2 for every C, ≤ 1.3 for small C) keeps real clusters, and at
that point FCM behaves almost like hard K-Means (PC > 0.8).

**Consequence for the evaluation.** A collapsed run still produces hard labels (the argmax of nearly equal
memberships), and on horse-colic they give a stable ARI ≈ 0.114 that is *higher* than the non-collapsed runs.
These labels come from rounding noise, not from a partition, so `summary.py` excludes from `best_configs.csv` any
configuration with PC − 1/C < 1e-3. Partial collapse (some centers merge but not all, e.g. horse-colic C=3, m=1.3:
two of the three centers merge) is kept, but it is effectively a solution with fewer clusters.

## 4. Choice of C and m — Figure `fcm_c_m.png`

**satimage.**
- ARI peaks at C = 6 (≈ 0.53 for every m ≤ 2), which matches the 6 classes.
- Silhouette and Xie–Beni both prefer C = 3 (Silhouette 0.437; XB minimum at C = 3 for every m), the same k that
  the elbow/silhouette analysis selected for K-Means. Internal indices see 3 well separated groups, and the
  6 classes split some of them.
- PC and PE always favour small C (PC decreases monotonically with C), a known bias of these indices, so we only
  use them to compare m at fixed C and to detect collapse, not to pick C.
- m barely changes ARI up to m = 2. At m = 3 the centers get closer (`center_sep` drops), Silhouette falls and
  convergence needs 2–4× more iterations.
- **Chosen configuration:** C = 6, m = 2 (ARI 0.533 ± 0.000, Purity 0.742) by ARI. If the class is not available,
  C = 3 by Silhouette/XB.

**kr-vs-kp.** Every non-collapsed setting has ARI < 0.03 and Silhouette ≈ 0.1: the classes (win / no-win of a
chess endgame) are not related to Euclidean groups in the one-hot space, as with every other algorithm. Best by
ARI: C = 4, m = 1.1 (ARI 0.029). XB prefers C = 3.

**horse-colic.** Only m ≤ 1.3 is meaningful. Best non-degenerate settings: C = 2, m = 1.3 (ARI 0.085) and C = 3,
m = 1.3 (ARI 0.108, partially collapsed). Silhouette prefers C = 2, m = 1.1 (0.134).

**Same parameters for every data set?** No. m = 2, the textbook default, is the best setting on satimage but
collapses on the two one-hot data sets, so m has to be chosen per data set according to its dimensionality.

## 5. Initialisation and stopping criterion — Figure `fcm_init_tol.png`

- **Initialisation.** Both initialisations reach the same objective J_m (the curves overlap) and the same ARI
  (satimage C = 6: 0.53 with both). The std over seeds is ≈ 0 for most settings, so FCM is much less sensitive to
  the initial point than K-Means. The soft memberships smooth the objective and remove many of the local minima.
  `membership` init needs more iterations on satimage (e.g. m = 3: 253 vs 150), because a random U starts with all
  centers near the mean.
- **Stopping criterion.** tol = 1e-3 roughly halves the number of iterations and the time compared with 1e-5, with
  the same ARI for m ≤ 2. At m = 3 on satimage, tol = 1e-3 stops too early (ARI 0.504 vs 0.515 with `centers`).
  On the high-dimensional data sets tol = 1e-3 also stops collapsing runs before the centers fully merge, which makes
  the collapse harder to see. We keep **tol = 1e-5** as the final setting.
- **Iterations vs m.** On satimage the number of iterations grows with m (flatter objective). On the other two
  data sets it peaks around m = 1.3–1.5, the point where the clusters are about to merge.

## 6. Comparison with K-Means and computational cost

Best configuration by ARI (mean over seeds):

| Data set | K-Means | K-Means++ | FCM |
|---|---|---|---|
| satimage | 0.530 (k=6) | 0.506 (k=6) | 0.533 (C=6, m=2) |
| kr-vs-kp | 0.028 (k=4) | 0.030 (k=4) | 0.029 (C=4, m=1.1) |
| horse-colic | 0.055 (k=6) | 0.046 (k=10) | 0.108 (C=3, m=1.3, partially collapsed) / 0.085 (C=2, m=1.3) |

- On satimage FCM matches K-Means in quality, and is more stable across seeds (std 0.000 vs 0.001 for K-Means and
  0.053 for K-Means++ at k=6).
- The extra information FCM provides is the membership matrix: a point with a low maximum membership lies
  between clusters, which a hard partition cannot show.
- **Cost.** One iteration is O(n·C·d), like K-Means, but every point updates every center, and FCM needs more
  iterations (satimage C = 6, m = 2: 53 on average over both initialisations and tolerances, vs 32 for K-Means at
  k = 6). In the grid runs our FCM is vectorised and takes 0.05–0.1 s on satimage at C = 6, while our K-Means takes
  0.7 s because it loops over points in Python (same-machine comparison of all the algorithms in
  `analysis_comparison.md`, section 2). The time
  difference comes from the implementation, not the algorithm. Time grows roughly linearly with C
  (satimage, m = 1.1: 0.014 s at C = 2 → 0.24 s at C = 10) and with n (median over the grid: horse-colic ≈ 4 ms, satimage ≈ 0.05 s).

## 7. Limitations

- Assumes spherical clusters of similar size (squared Euclidean distance), like K-Means.
- Collapse in high dimensions: the default m = 2 is unusable on one-hot data, and the m values that work make FCM
  nearly hard.
- On nominal data the centers are mixtures of category frequencies. A fuzzy algorithm designed for mixed data
  (e.g. fuzzy k-prototypes) would be more appropriate for horse-colic and kr-vs-kp.
- C has to be fixed in advance, and PC/PE are biased towards small C.

## References

- Bezdek, J. C. (1981). *Pattern Recognition with Fuzzy Objective Function Algorithms*. Plenum, New York.
- Winkler, R., Klawonn, F., & Kruse, R. (2011). Fuzzy C-Means in High Dimensional Spaces. *International Journal of
  Fuzzy System Applications*, 1(1), 1–16.
- Xie, X. L., & Beni, G. (1991). A validity measure for fuzzy clustering. *IEEE TPAMI*, 13(8), 841–847.
