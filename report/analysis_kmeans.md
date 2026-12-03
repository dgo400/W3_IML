# Analysis: K-Means and K-Means++

Draft text for the report (Work 3). Numbers come from `results/kmeans.csv`, `results/kmeans_plusplus.csv` (grid
runs, 5 seeds), `results/summary.csv`, `results/kmeans_selected_k.csv`, `results/kmeans_plusplus_selected_k.csv`,
`results/kmeans_init*.csv` (20-seed experiment of section 5, `src/kmeans_init.py`), `results/runtime_scaling.csv`
and `results/comparison_agreement.csv`. Same preprocessing and metrics as every other algorithm (see
`analysis_dbscan_birch_clarans.md`, section 1).

## 1. Implementations

### 1.1 K-Means (`src/kmeans.py`)
- **Algorithm:** Lloyd's iterations with squared Euclidean distance. Each point goes to the closest centroid and
  each centroid moves to the mean of its points. For squared Euclidean distance the mean is the exact minimiser
  of the within-cluster SSE, so neither step can increase the SSE and the algorithm reaches, in a finite number of
  steps, a fixed point (a local minimum with respect to the assignment).
- **Initialisation:** k distinct data points chosen at random (`init_random_clusters`).
- **Empty clusters:** a centroid that receives no points keeps its previous position.
- **Stopping:** when the centroids do not change at all between two iterations (`np.array_equal`), which is the
  same as the assignment no longer changing, or after `max_iter` = 100 iterations. The limit was never reached
  in the grid (maximum 69 iterations) and once in the 360 K-Means runs of section 5 (satimage k = 10, seed 6).
- **Output:** final labels with the final centroids, SSE and number of iterations.
- **Cost:** O(n·k·d) per iteration, but the assignment step loops over the points in Python. On satimage this
  costs about 20 ms per iteration for every k and d we measured (`runtime.py`), so the loop, not the arithmetic,
  dominates the time.

### 1.2 K-Means++ (`src/kmeans_plusplus.py`)
- **Seeding (Arthur & Vassilvitskii, 2007):** the first centroid is a random data point; every next centroid is a
  data point drawn with probability proportional to D(x)², the squared distance from x to the closest centroid
  chosen so far. Points far from the current centroids are more likely to be chosen, so the initial centroids
  tend to fall in different groups. This addresses the "centroid definition" issue of the statement.
- This is the basic version (one candidate per step). The greedy variant used, for example, by scikit-learn
  tries several candidates per step and keeps the best; we did not implement it.
- **Lloyd iterations:** the same as K-Means, vectorised with NumPy (all point–centroid distances in one
  operation), with the same empty-cluster rule. It stops when the centroids move less than a tolerance
  (`np.allclose`, rtol = 1e-5) or after 100 iterations (never reached; maximum 97).
- **Check that only the seeding differs.** Started from the same K-Means++ centroids (seed 0), our K-Means loop and
  the K-Means++ loop reach the same SSE (relative difference ≤ 2·10⁻¹⁶) with the same number of iterations in all
  18 data set × k combinations (`kmeans_init.py`, `results/kmeans_init_check.csv`). So every quality difference between the two algorithms below
  comes from the initialisation, and every time difference from the implementation.

## 2. Setup
- k ∈ {2, 3, 4, 6, 8, 10} for K-Means and k = 2…10 for K-Means++, max_iter = 100, seeds 0–4 (grid runs).
- To compare the initialisations with more statistical weight, `kmeans_init.py` repeats both algorithms with
  20 seeds for k ∈ {2, 3, 4, 6, 8, 10} and records the SSE of the initial centroids (before any iteration), the
  final SSE, the iterations and the ARI. A run "reaches the best minimum" if its final SSE is within 0.1 % of the
  lowest SSE found by any run of either algorithm for that data set and k.

## 3. Choice of k — Figures `kmeans_k_selection.png`, `kmeans_plusplus_k_selection.png`

Label-free criteria (mean over 5 seeds) next to the k with the best ARI:

| Data set | classes | elbow (K-Means / K-Means++) | max Silhouette | best ARI (K-Means / K-Means++) |
|---|---|---|---|---|
| satimage | 6 | 3 / 3 | 3 (0.437) | 6 (0.530) / 6 (0.506) |
| kr-vs-kp | 2 | 6 / 5 | 2 (0.112 / 0.115) | 4 (0.028) / 4 (0.030) |
| horse-colic | 2 | 6 / 6 | 2 (0.141 / 0.135) | 6 (0.055) / 10 (0.046) |

- **satimage has a clear elbow at k = 3.** Going from 2 to 3 clusters lowers the SSE by 75,114, and going from 3 to
  4 only by 14,066 (5.3 times less). Silhouette also peaks at 3 (0.437) for both versions. But the classes are
  found at k = 6: ARI 0.294 at k = 3 against 0.530 at k = 6. Three compact groups exist (section 6 shows which
  classes they merge), and the 6 classes are a finer split of them.
- **kr-vs-kp and horse-colic have no elbow.** The SSE decreases smoothly without a distinct bend: on kr-vs-kp
  the third cluster saves 1,958 and the fourth 1,207 (1.6 times less, against 5.3 on satimage); on horse-colic
  the fourth cluster saves about as much as the third (314 vs 263). The chord method of `plot_k_selection.py` always returns some k, so the "elbows" at
  5–6 are not evidence of structure. Silhouette is highest at k = 2, but low (0.11–0.14), which also points to
  weak cluster structure.
- **Conclusion:** without labels we would choose k = 3 on satimage and k = 2 on the other two (this is what the
  scripts select, `kmeans*_selected_k.csv`). That choice is well supported on satimage (elbow and Silhouette
  agree) and weakly supported on the one-hot data sets (no elbow, low Silhouette).

## 4. Effect of k on the quality (K-Means, mean over 5 seeds)

| Data set | k | ARI | Silhouette | Purity | F-measure |
|---|---|---|---|---|---|
| satimage | 2 | 0.162 | 0.372 | 0.385 | 0.439 |
| satimage | 3 | 0.294 | **0.437** | 0.517 | 0.547 |
| satimage | 6 | **0.530** | 0.352 | 0.741 | **0.716** |
| satimage | 10 | 0.433 | 0.269 | **0.798** | 0.644 |
| kr-vs-kp | 2 | 0.002 | **0.112** | 0.527 | **0.520** |
| kr-vs-kp | 4 | **0.028** | 0.093 | 0.611 | 0.436 |
| kr-vs-kp | 10 | 0.022 | 0.091 | **0.649** | 0.271 |
| horse-colic | 2 | 0.039 | **0.141** | 0.630 | **0.627** |
| horse-colic | 6 | **0.055** | 0.086 | 0.704 | 0.503 |
| horse-colic | 10 | 0.052 | 0.065 | **0.749** | 0.399 |

- On satimage ARI and F-measure peak at k = 6 and Silhouette at k = 3. Purity keeps growing with k (0.385 →
  0.798), so it cannot be used to choose k.
- On kr-vs-kp ARI stays ≤ 0.028 for every k. F-measure falls as k grows (0.520 → 0.271), because each class is
  split into more clusters and our F-measure matches each class with a single cluster.
- On horse-colic ARI moves between 0.013 and 0.055 without a clear maximum, and its std over seeds reaches 0.028,
  so the differences between k are within the noise.
- K-Means++ gives the same picture (`summary.csv`); its ARI differs from K-Means by at most 0.032 at every k.

## 5. What does K-Means++ improve? — Figure `kmeans_init.png` (20 seeds)

Selected rows of `kmeans_init_summary.csv` (SSE as a ratio to the lowest SSE found; mean over 20 seeds, rounded
half up):

| Data set | k | algorithm | initial SSE / best | seeds reaching the best | iterations | ARI (mean ± std, min) |
|---|---|---|---|---|---|---|
| satimage | 3 | K-Means | 3.00 | 20/20 | 13.2 | 0.294 ± 0.000 |
| | | K-Means++ | 2.35 | 20/20 | 11.9 | 0.294 ± 0.000 |
| satimage | 6 | K-Means | 2.60 | 20/20 | 32.0 | 0.530 ± 0.000 |
| | | K-Means++ | 1.91 | 17/20 | 28.6 | 0.522 ± 0.027, min 0.411 |
| satimage | 10 | K-Means | 2.34 | 5/20 | 46.4 | 0.441 ± 0.014 |
| | | K-Means++ | 1.80 | 11/20 | 51.2 | 0.458 ± 0.018 |
| kr-vs-kp | 2 | K-Means | 1.95 | 15/20 | 13.2 | 0.007 ± 0.014 |
| | | K-Means++ | 1.91 | 19/20 | 7.8 | 0.002 ± 0.009 |
| kr-vs-kp | 4 | K-Means | 1.88 | 10/20 | 21.3 | 0.028 ± 0.004 |
| | | K-Means++ | 1.77 | 7/20 | 22.5 | 0.027 ± 0.005 |
| horse-colic | 2 | K-Means | 1.84 | 13/20 | 7.5 | 0.036 ± 0.024 |
| | | K-Means++ | 1.79 | 18/20 | 8.3 | 0.040 ± 0.015 |
| horse-colic | 4 | K-Means | 1.75 | 2/20 | 10.6 | 0.034 ± 0.032 |
| | | K-Means++ | 1.76 | 0/20 | 10.1 | 0.029 ± 0.024 |

Over the 18 data set × k combinations, K-Means++ has:

| Measure | K-Means++ better in |
|---|---|
| lower mean initial SSE | 17 of 18 |
| lower std of the initial SSE | 13 of 18 |
| fewer iterations (mean) | 15 of 18 |
| lower mean final SSE | 12 of 18 (one of them, satimage k = 3, only by 10⁻⁶) |
| lower std of the final SSE | 9 of 18 |
| more seeds reaching the best minimum | 9 of 18 (2 ties, 7 worse) |
| higher mean ARI | 7 of 18 (most differences < 0.01) |
| lower ARI std | 6 of 18 |

**1. The seeding is better, as intended, but how much depends on the data.** The initial SSE is lower in 17 of 18
settings. On satimage it is 22–26 % lower for k ≥ 3 (17.5 % at k = 4, 4.5 % at k = 2); on kr-vs-kp only 1.5–5.4 %,
and on horse-colic between −0.8 % and 5.6 % (on these two the initial-SSE distributions of the 20 seeds overlap: Mann–Whitney p < 0.05 only at
kr-vs-kp k = 4). This
is consistent with how different D² sampling is from uniform sampling on each data set (`kmeans_init_d2.csv`,
distances to 20 random first centroids): with uniform sampling the 10 % farthest points would receive 10 % of the
probability; with D² they receive 29 % on satimage but only 15 % on kr-vs-kp and 17 % on horse-colic
(coefficient of variation of D² 0.82 vs 0.28 and 0.34). On one-hot data the points are at more similar distances
from each other, so D² sampling is much closer to uniform sampling than on satimage. We did not test this as a
cause: the diagnostic only describes the draw of the second centroid, and a weak group structure could explain
both the low spread of D² and the small gain of the seeding.

**2. Convergence is slightly faster.** Fewer iterations in 15 of 18 settings, on average 28.6 → 26.6 (satimage),
27.7 → 25.0 (kr-vs-kp) and 11.3 → 10.7 (horse-colic), i.e. about 6–10 % per data set. The direction is consistent,
but per setting the difference is mostly within the noise (from −41 % at kr-vs-kp k = 2 to +11 % at horse-colic
k = 2), and satimage k = 10 needs more (46.4 → 51.2).

**3. The final local minimum is not consistently better.** Lloyd's iterations from a random start already end
close to the best minimum (mean final SSE at most 3.3 % above it for both algorithms), and the better start does
not translate into a consistently better end: K-Means++ reaches the best minimum more often in 9 settings and less
often in 7, and has a lower final-SSE std in 9 of 18. The effect goes both ways:
- In its favour, satimage k = 10: 11 of 20 seeds reach the best minimum against 5 of 20, and its ARI is higher
  (0.458 vs 0.441); horse-colic k = 2: 18 of 20 against 13 of 20.
- Against it, satimage k = 6: all 20 K-Means seeds end at essentially the same minimum (two solutions 0.01 %
  apart), while 3 of the 20 K-Means++ seeds end at worse ones (SSE 55,692–57,155, +14–17 %), one of them with
  ARI 0.411.

Overall the effect is mixed, neither positive nor negative. The guarantee of K-Means++ is on the *expected* SSE of
the seeding (at most 8(ln k + 2) times the optimum, about 30 times for k = 6), not on every run, so it says
nothing about differences of 14–17 % between local minima, and an unlucky D² draw can still lead to a worse one.
(We did not test whether the greedy variant would avoid these runs.)

**4. The clusters are not consistently better.** Higher mean ARI in 7 of 18 settings; the differences are small
(at most 0.017 with 20 seeds) and the only clear one is satimage k = 10, in favour of K-Means++. On satimage, the
only data set where ARI is meaningful, K-Means++ is higher at 4 of the 6 k values (3, 4, 8, 10), but by less than
0.02. On the one-hot data sets the share of seeds that reach the best minimum falls with k for both algorithms
(horse-colic k ≥ 4: at most 2 of 20): from k ≥ 4 on kr-vs-kp and k ≥ 3 on horse-colic almost every seed ends in
a different local minimum (15–20 distinct final SSEs out of 20), all with almost the same SSE, and neither
initialisation helps to find the best one, which is in any case unrelated to the classes.

**5. Five seeds are not enough to compare stability.** In the grid, K-Means++ on satimage k = 6 has ARI 0.506 ±
0.053 because one of its 5 seeds is a bad one; with 20 seeds it is 0.522 ± 0.027, with 3 bad seeds of 20. Both
suggest that K-Means++ is less stable than K-Means at this k, but 3 bad runs out of 20 are not enough to be sure
(Fisher's test against 0 of 20: p = 0.23).

**Time.** On the same machine (`runtime.py`, satimage, k = 6) K-Means++ takes 0.06 s and our K-Means 0.45 s:
2.1 ms vs 20.6 ms per iteration. This 10× difference comes from the vectorised assignment, not from the seeding.
The seeding itself costs k passes over the data, O(n·k·d), about the cost of one Lloyd iteration.

**Answer to the statement ("which aspects do the improvements enhance most effectively? do they lead to better
results?").** K-Means++ improves the starting point, clearly on numerical data with group structure (satimage)
and very little on one-hot data, and saves about 6–10 % of the iterations. It does not lead to consistently better
results on our data sets: the final SSE, the ARI and the stability are better in some settings (satimage k = 10)
and worse in others (satimage k = 6), and equal within the noise in most.

## 6. Agreement with the classes — Figures `<dataset>_kmeans_plusplus_confusion.png`
K-Means++ with the label-free k (seed 0):
- **satimage, k = 3:** one cluster is cotton crop (609 of its 615 points); another groups red soil (1,034), grey
  soil (1,346) and part of damp grey soil (299); the third groups very damp grey soil (1,374), stubble (639), part of red soil (498) and damp grey
  soil (327). These are the three compact groups that the elbow and Silhouette detect.
- **kr-vs-kp, k = 2:** both clusters contain both classes in almost the same proportion (767 nowin / 875 won and
  760 / 794), so the partition carries no information about the class.
- **horse-colic, k = 2:** one cluster is 82 % surgical (113 of 138); the other is mixed (119 surgical, 111 not).
- At their best-ARI k, K-Means and K-Means++ find the same partition on satimage (k = 6, ARI 1.00 between them,
  seed 0); on kr-vs-kp (both k = 4) and horse-colic (k = 6 vs 10) their partitions agree only at ARI 0.50
  (`comparison_agreement.csv`).

## 7. Limitations
- k must be given, and the label-free criteria only support a clear choice on satimage.
- The result is a local minimum that depends on the initialisation; on the one-hot data with k ≥ 3–4 almost every
  seed ends in a different minimum.
- Squared Euclidean distance assumes compact, spherical clusters of similar size and gives large weight to
  outliers.
- On one-hot data a centroid is a vector of category frequencies, not a category, and the distance only counts
  differing attributes; the K-Means family cannot find the kr-vs-kp classes in this representation.
- Our K-Means is about 10× slower than it needs to be because of the Python loop; the algorithm itself is not
  slower than K-Means++.

## 8. Answers to the questions of the statement (K-Means family)
- **Which k produced the best results?** By ARI: k = 6 on satimage (the number of classes), k = 4 on kr-vs-kp and
  k = 6–10 on horse-colic, all with ARI ≤ 0.055 on the last two. Without labels: k = 3 (satimage) and k = 2.
- **Systematic procedure?** Grid over k, elbow (chord method) and Silhouette on the mean of 5 seeds, ARI for the
  external evaluation, and a 20-seed experiment for the initialisation.
- **Most influential parameter?** k. max_iter almost never binds (once in the 360 K-Means runs of section 5); the seed matters on the one-hot data (different local
  minima) and in a few runs on satimage.
- **Same parameters for every data set?** k has to be chosen per data set; the rest is shared.
- **Improvement of K-Means++:** section 5.

## References
- Arthur, D., & Vassilvitskii, S. (2007). k-means++: The advantages of careful seeding. *Proceedings of the 18th
  Annual ACM-SIAM Symposium on Discrete Algorithms*, 1027–1035.
- Lloyd, S. (1982). Least squares quantization in PCM. *IEEE Transactions on Information Theory*, 28(2), 129–137.
