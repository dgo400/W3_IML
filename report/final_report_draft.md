# Work 3 – Clustering and visualisation: draft of the final report

Group: Diego Mallo, David Garcia, Nouman Nazir. Data sets: satimage, kr-vs-kp, horse-colic.

This is a reference draft for the final report, not the report itself. It covers every task and question of the
statement (Appendix A maps each one to a section), puts the results of all the algorithms together, and fixes the
numbers the report should use (Appendix B). The detailed analyses it builds on are in:
- `analysis_dbscan_birch_clarans.md` (common setup, DBSCAN, BIRCH, CLARANS),
- `analysis_kmeans.md` (K-Means and K-Means++),
- `analysis_fuzzy_cmeans.md` (Fuzzy C-Means),
- `analysis_comparison.md` (all the algorithms: several metrics, selection without labels, execution time),
- `analysis_pca_isomap.md` (PCA, PCA + CLARANS, PCA and Isomap visualisation).

The statement allows 12 pages in two columns or 24 in one column, without cover, table of contents and
references. Appendix C proposes which tables and figures to keep.

---

## 1. Introduction

We analyse six clustering algorithms on three UCI data sets: DBSCAN and BIRCH from scikit-learn, and our own
implementations of K-Means, K-Means++ (improved K-Means), CLARANS (k-medoids family) and Fuzzy C-Means. All of
them use the same preprocessing and the same validation metrics, so they can be compared directly. In the second
part we implement PCA, use it to reduce the data before clustering with our best algorithm (CLARANS), and
visualise the data and the clusters with PCA and Isomap.

## 2. Data sets

| Data set | n | attributes | classes | missing values | after preprocessing (d) |
|---|---|---|---|---|---|
| satimage | 6,435 | 36 numerical | 6 (1 red soil, 2 cotton crop, 3 grey soil, 4 damp grey soil, 5 soil with vegetation stubble, 7 very damp grey soil) | – | 36 |
| kr-vs-kp | 3,196 | 36 nominal | 2 (won 52.2 %, nowin 47.8 %) | – | 73 |
| horse-colic | 368 | 7 numerical + 15 nominal | 2 (surgical lesion yes 63 %, no 37 %) | 23.8 % | 62 |

**Justification (Task 8).** satimage and horse-colic are the two data sets of Work 2, and kr-vs-kp is the new one.
With only the Work 2 pair, Task 8 was not met: horse-colic was the only data set with categorical attributes and
satimage the only one with more than 1,000 samples. kr-vs-kp fixes both at once (36 nominal attributes,
3,196 samples), and it has no missing values and almost balanced classes, so it adds a purely nominal case to the
numerical and the mixed one. With the three data sets:
- At least two data sets with categorical or mixed attributes: kr-vs-kp (nominal) and horse-colic (mixed).
  At least one only numerical: satimage.
- At least two data sets with more than 1,000 samples: satimage (6,435, medium) and kr-vs-kp (3,196, medium).
  horse-colic is the small one, and it adds missing values and a mix of attribute types.

## 3. Experimental setup

**Reading the data (Task 1).** `src/parser.py` uses `scipy.io.arff.loadarff`, decodes the nominal values, turns
`?` into missing values and keeps the class (last attribute) apart. The class is never used for clustering or
for the label-free parameter selection, only for external validation.

**Preprocessing (`src/preprocessing.py`), the same for every algorithm.**
- Numerical attributes: median imputation and standardisation (zero mean, unit variance), so that no attribute
  dominates the distance.
- Nominal attributes: mode imputation and one-hot encoding. This is the numerical representation required by
  K-Means, FCM and PCA; we keep it for every algorithm so that the comparison is fair.
- Consequence to keep in mind: on one-hot data the Euclidean distance between two rows only counts how many
  attributes differ (kr-vs-kp: √(2m) for m differing attributes), and a standardised numerical attribute has
  variance 1 while a dummy column has at most 0.25. Several results below come from these two facts.

**Validation metrics (`src/metrics.py`, `evaluate()`).**
We used both internal and external validation metrics to evaluate clustering performance from different perspectives.
  - External metrics: We used Adjusted Rand Index (ARI), Purity and F-measure to measure how closely the clusters match the original classes. 
    ARI was our main external evaluation metric. We also calculated Normalized Mutual Information (NMI) for K-Means++ and Fuzzy C-Means only.
  - Internal metrics: We used Silhouette, Davies–Bouldin and Calinski–Harabasz to evaluate cluster quality without using the original class labels. 
    These metrics were calculated using Euclidean distance on the preprocessed data.
  - Noise handling: For DBSCAN, noise points were treated as a separate group when calculating external metrics. 
    Internal metrics were calculated using only non-noise points and reported alongside the noise ratio.
  - Purity: We used Purity as a supporting metric because its value generally increases with the number of clusters, 
    even when the clustering does not necessarily improve.

**Protocol.**
- Grid search over the parameters of every algorithm (section 4). The random algorithms (K-Means, K-Means++,
  CLARANS, FCM) are run with seeds 0–4 and reported as mean ± std; DBSCAN and BIRCH are deterministic.
- `src/summary.py` aggregates all the runs (`results/summary.csv`, 1,179 configurations).
- Two ways of choosing the "best" configuration, kept apart because the statement forbids using the class for
  parameter selection:
  - *External evaluation:* best configuration by ARI. It shows how close each algorithm can get to the classes
    on our grid (an upper bound), but it is not a choice we could make without labels.
  - *Label-free selection:* best Silhouette (with 2–10 clusters and ≤ 50 % noise), plus elbow/Silhouette curves
    for the choice of k.
- FCM runs whose centers collapse to the data mean (PC = 1/C) are excluded from every "best" table (section 4.6).
- CLARANS is reported with its final search setting (numlocal = 2, maxneighbor = 1000) for stability
  (section 4.5).

## 4. Algorithms

### 4.1 DBSCAN (sklearn)
- **Experimental setup:** We evaluated DBSCAN using Euclidean, Manhattan and Cosine distance alongside all four
  scikit-learn search algorithms (`auto`, `ball_tree`, `kd_tree` and `brute`; Cosine only supports `brute` because
  it does not satisfy the triangle inequality). For `min_samples`, we tested values between 3 and 20 depending on
  the dataset size, and selected an `eps` grid for each dataset and metric from the 5-NN distance curves
  (`k_distance_plots.png`), giving 108 runs per dataset.
- **Effect of `eps` and `min_samples`:** Clustering behaviour is driven almost entirely by these two parameters
  (`sensitivity_<dataset>.png`). Small `eps` values mark most observations as noise and split the remainder into
  small fragments, while large `eps` values merge nearly everything into 1–2 clusters. Raising `min_samples` shifts
  these transitions toward higher noise ratios. Only a narrow band produces meaningful groups—for example, on
  satimage with Euclidean distance and `min_samples=10`, ARI jumps from 0.02 (`eps=1.0`) to 0.31 (`eps=1.5`) and
  drops back to 0.10 (`eps=2.0`).
- **Degenerate runs:** Configurations producing ≤ 1 cluster or > 50 % noise are common across the grid (satimage
  4 % / 26 %, kr-vs-kp 32 % / 20 %, horse-colic 61 % / 31 %), showing that only satimage has a clear density gap
  that DBSCAN can exploit.
- **Effect of metric:** On satimage, all three metrics achieve similar performance, with Manhattan slightly ahead
  (ARI 0.344). On kr-vs-kp, all three produce identical partitions because in one-hot space each distance is a
  monotone function of the number of differing attributes.
- **Effect of `algorithm`:** Changing the search structure does not alter the clusters (apart from a few boundary
  points on kr-vs-kp with `ball_tree` due to floating-point rounding on integer distances), only execution speed: in
  36–73 dimensions, tree methods are 5–30× slower than `brute`, and `auto` selects brute force.
- **Best configurations (by ARI):** satimage Manhattan `eps=8`, `min_samples=10` (ARI 0.344, 5 clusters, 18 % noise);
  horse-colic Manhattan `eps=8`, `min_samples=5` (ARI 0.122, though with 69 % noise); kr-vs-kp ARI 0.023 (31 clusters).
- **Limitations:** `eps` depends directly on the distance scale and does not transfer across datasets or encodings;
  DBSCAN also assumes a single global density threshold, and on one-hot data `eps` reduces to counting differing
  attributes.

### 4.2 BIRCH (sklearn)
- **Parameters tested:** threshold ∈ {0.5, 1, 2, 3, 4, 5}, branching_factor B ∈ {10, 50, 100}, n_clusters
  k ∈ {None, 2, 4, 6, 8}. 90 runs per data set. The first grid (0.1–1.0) gave one subcluster per point on
  standardised data and was moved up.
- **threshold** is the most influential parameter, with or without the final global step. Without it, the
  number of clusters falls exponentially (satimage 5,982 → 9 from threshold 0.5 to 5); with k = 6 on satimage,
  ARI goes from 0.27 (threshold 2) to 0.57 (threshold 1). If the threshold leaves fewer than k subclusters,
  BIRCH returns fewer clusters than asked (kr-vs-kp and horse-colic, threshold ≥ 4).
- **B** hardly changes the quality (std of ARI across B 0.005–0.036) and only affects time (B = 10 is 30–40 %
  slower).
- **Best by ARI:** satimage threshold 1, B = 100, k = 8 (ARI 0.578, the best of all algorithms); kr-vs-kp
  threshold 2, B = 10, k = 6 (0.045); horse-colic threshold 0.5, B = 50, k = 2 (0.142).
- **Limitations:** threshold is a radius in the units of the data (does not transfer); results depend on the
  insertion order; the global step needs k.

### 4.3 K-Means (own) and K-Means++ (own, improved K-Means)
Details in `analysis_kmeans.md`.
- **K-Means (`src/kmeans.py`):** Lloyd's iterations with squared Euclidean distance (the mean is the exact
  minimiser, so the SSE never increases); k random data points as initial centroids; an empty cluster keeps its
  previous centroid; stops when the centroids do not change or after 100 iterations (never reached in the grid,
  once in the 20-seed experiment). The
  assignment loops over the points in Python (≈ 20 ms per iteration on satimage).

- **K-Means++ (`src/kmeans_plusplus.py`, Arthur & Vassilvitskii 2007):** We implemented K-Means++ to improve the way the initial centroids are selected. 
  The first centroid is chosen randomly from the data. Each remaining centroid is selected with a probability proportional to its squared distance from the nearest previously selected centroid. This gives points that are farther away a higher chance of being selected. After initialisation, the algorithm follows the same Lloyd iterations as standard K-Means, using NumPy vectorisation. To verify the implementations, we started both algorithms with the same initial centroids. In all 18 tested combinations, both algorithms produced the same final SSE and required the same number of iterations. This confirms that the observed differences in clustering quality come from the initialisation method.

- **Parameters tested:** k ∈ {2, 3, 4, 6, 8, 10} for K-Means and k = 2…10 for K-Means++, max_iter = 100, 5 seeds,
  plus a 20-seed experiment on the initialisation (`kmeans_init.py`).
- **Choice of k without labels** (`kmeans_k_selection.png`): satimage has a clear elbow and Silhouette peak at
  k = 3 (the SSE drop from 2 to 3 clusters is 5.3× the drop from 3 to 4). kr-vs-kp and horse-colic have no elbow
  (the SSE decreases smoothly without a distinct bend; the chord method still returns 5–6) and a low Silhouette
  maximum at k = 2 (0.11–0.14).
- **Best by ARI:** satimage k = 6 (K-Means 0.530 ± 0.001, K-Means++ 0.506 ± 0.053), kr-vs-kp k = 4 (0.028 /
  0.030), horse-colic K-Means k = 6 (0.055), K-Means++ k = 10 (0.046). On horse-colic the differences between k are
  within the seed noise; on kr-vs-kp only k = 2 is clearly worse, and every k stays ≤ 0.030.

- **What K-Means++ improves (20 seeds, 18 data set × k settings):**   
  - Initial centroid selection: We found that K-Means++ achieved a lower initial SSE in 17 out of 18 settings. The improvement was more noticeable on satimage,
    where the initial SSE decreased by 22–26% for k ≥ 3, except at k = 4, where it decreased by 17.5%. On the one-hot encoded data sets, the improvement was at most 5.6%. The 10% farthest points received 29% of the sampling probability on satimage, compared with 15–17% on the one-hot data sets. This may help explain the smaller improvement, although we did not test this directly.
  - Convergence: K-Means++ required fewer iterations in 15 out of 18 settings. On average, the number of iterations decreased by approximately 6–10% across
    the three data sets. However, the differences for individual settings were generally small compared with the variation between runs.
  - Clustering quality and stability: A better starting point did not always produce better final clusters. K-Means++ reached the best minimum more 
    frequently in 9 out of 18 settings and less frequently in 7. It also achieved a higher mean ARI in 7 settings, with differences no greater than 0.017. For example, on satimage with k = 10, K-Means++ reached the best minimum in 11 out of 20 runs, compared with 5 for standard K-Means. Its ARI was also higher (0.458 compared with 0.441). However, with k = 6, all 20 standard K-Means runs reached approximately the same minimum, while 3 K-Means++ runs produced worse results, with SSE values 14–17% higher and one ARI of 0.411.
  - Execution time: On satimage, K-Means++ took approximately 0.06 seconds, compared with 0.45 seconds for standard K-Means. 
    The approximately 10× improvement in execution time per iteration comes from NumPy vectorisation rather than the centroid initialisation method itself.

- **Limitations:** Both algorithms require the number of clusters (k) to be specified in advance. In our experiments, 
  the elbow and Silhouette methods provided a clear choice only for satimage. The final results also depend on the initial centroids, particularly for the one-hot encoded data sets, where different seeds often lead to different local minima for k ≥ 3–4. Another limitation is that squared Euclidean distance favours compact, spherical clusters and is sensitive to outliers. For categorical data represented using one-hot encoding, the centroids represent category frequencies rather than actual categories.

### 4.4 Confusion matrices (`<dataset>_kmeans_plusplus_confusion.png`, `clarans_confusion.png`)
We generated confusion matrices for K-Means++ using the number of clusters selected without class labels and seed 0.
- satimage (k = 3): One cluster contains almost all the cotton crop samples (609 out of 615). The second cluster mainly contains red soil (1,034), 
  grey soil (1,346) and some damp grey soil (299). The third cluster contains very damp grey soil (1,374), vegetation stubble (639), red soil (498) and damp grey soil (327). These results suggest that the algorithm groups several classes together based on their spectral similarities.
- kr-vs-kp (k = 2): Both clusters contain a similar mixture of the two classes (767/875 and 760/794). Although the selected number of 
  clusters matches the number of actual classes, the algorithm does not successfully separate them.
- horse-colic (k = 2): The first cluster mainly contains surgical cases (113 out of 138, approximately 82%). However, 
  the second cluster contains an almost equal mixture of surgical and non-surgical cases (119 and 111). This shows that the clustering only partially reflects the original classes.

CLARANS with its final setting and the k with the best ARI (seed 0; `clarans_confusion.png`,
`clarans_confusion.csv`):
- satimage, k = 6 (ARI 0.536): grey soil (1,298 of 1,358) and cotton crop (580 of 703) get almost pure clusters;
  red soil is split in two clusters (930 and 559); very damp grey soil is split between a cluster shared with
  stubble (912 with 412) and one shared with damp grey soil (548 with 439). Damp grey soil never gets its own
  cluster.
- kr-vs-kp, k = 2 (ARI 0.031): both clusters contain both classes (589 nowin / 375 won and 938 / 1,294).
- horse-colic, k = 4 (ARI 0.162): two clusters are mostly surgical (108 of 119, 91 %; 66 of 82, 80 %), one is
  mostly non-surgical (74 of 103, 72 %) and one is mixed (35 non-surgical, 29 surgical).

### 4.5 CLARANS (own, k-medoids family)
- **Algorithm (Ng & Han 1994):** randomised search over sets of k medoids. From a random set, try random
  swaps (one medoid replaced by one non-medoid) and move when the cost decreases; after `maxneighbor`
  consecutive failed tries, the set is a local minimum; repeat `numlocal` times and keep the best.
- **Dissimilarity:** Euclidean distance on the preprocessed data (same representation as K-Means), and the cost
  is the sum of distances to the closest medoid (not squared), which makes it less sensitive to outliers.
  Medoids are real points, so any dissimilarity (e.g. Gower) would also be valid.
- **Implementation:** we keep the n × k matrix of distances to the current medoids, so a swap only recomputes one
  column; the n × n matrix of PAM is never built. Checked against exhaustive search on small subsets of
  horse-colic: global optimum in 14 of 15 runs.
- **Parameters tested:** k ∈ {2, 3, 4, 6, 8, 10}, numlocal ∈ {1, 2}, maxneighbor ∈ {50, 250, 1000}, 5 seeds.
  maxneighbor trades quality for time: from 50 to 1000 the cost falls 2–4 %, the std across seeds 3–12×, and the
  time grows about 20×. numlocal = 2 helps less than a larger maxneighbor. **Final: numlocal = 2,
  maxneighbor = 1000**, the most stable.
- **Best by ARI (final setting):** satimage k = 6 (0.536 ± 0.004), kr-vs-kp k = 2 (0.033 ± 0.008), horse-colic
  k = 4 (0.159 ± 0.005, the best of all algorithms on this data set). With numlocal = 1, maxneighbor = 50,
  kr-vs-kp reaches 0.044 but with std 0.048.
- **Limitations:** local minimum that depends on the seed; k must be given; the time grows with n·k per
  neighbour examined; one-hot attributes are treated as 0/1 coordinates.

### 4.6 Fuzzy C-Means (own)
- **Algorithm and representation (`src/fuzzy_cmeans.py`):** We implemented standard Fuzzy C-Means (Bezdek, 1981),
  where each observation has membership degrees $u_{ij} \in [0, 1]$ summing to 1 across clusters. The algorithm
  alternates weighted-mean center updates and membership updates until $\max |\Delta U| < \text{tol}$, taking the
  highest membership (`argmax`) as the hard label. We ran it on the same standardised numerical and one-hot encoded
  representation used for K-Means using squared Euclidean distance (for which the weighted-mean update is exact),
  and recorded label-free fuzzy validity indices (PC, PE, Xie–Beni and minimum center separation).
- **Experimental setup:** We tested $C \in \{2, 3, 4, 6, 8, 10\}$, $m \in \{1.1, 1.2, 1.3, 1.5, 2, 3\}$, both
  initialisations (random memberships and random centers), `tol` $\in \{10^{-3}, 10^{-5}\}$, `max_iter=300` and
  5 seeds, giving 720 runs per dataset.
- **High-dimensional center collapse:** On kr-vs-kp (73 dimensions) and horse-colic (62 dimensions), $m \ge 1.5$
  (and often $m = 1.3$) pulls all centers onto the dataset mean with uniform memberships $u_{ij} = 1/C$, whereas
  no configuration collapses on satimage (36 dimensions). This is a known property of FCM in high dimensions
  (Winkler et al., 2011); only $m \le 1.2$–$1.3$ preserves distinct clusters on the one-hot data, at which point
  FCM behaves almost like hard K-Means ($\text{PC} > 0.8$). Because collapsed runs still yield arbitrary `argmax`
  labels with misleading ARI, they are excluded from the best-configuration summary.
- **Choice of $C$ and $m$:** On satimage, ARI selects $C = 6, m = 2$ ($0.533 \pm 0.000$), while Silhouette and
  Xie–Beni prefer $C = 3$ without labels. On kr-vs-kp, the highest ARI is at $C = 4, m = 1.1$ (0.029). On
  horse-colic, $C = 3, m = 1.3$ reaches ARI 0.108 (partially collapsed: two of the three centers coincide), while
  the best non-collapsed run is $C = 2, m = 1.3$ (0.085). Because PC and PE decrease monotonically with $C$, we
  only used them to compare $m$ at fixed $C$ and to detect collapse.
- **Initialisation and stopping criterion:** Both initialisations converge to the same objective and ARI, with
  near-zero standard deviation across seeds, showing lower sensitivity to starting points than K-Means. Setting
  `tol=1e-3` halves the iteration count with similar ARI for $m \le 2$, but hides center collapse on the
  high-dimensional datasets, so we kept `tol=1e-5` as the final setting.
- **Limitations:** Standard FCM assumes spherical clusters of similar size, suffers from center collapse at the
  default $m = 2$ on high-dimensional one-hot data, and produces centers made of category frequencies rather than
  actual categories (a fuzzy k-prototypes variant would be better suited to horse-colic).

## 5. Comparison of the algorithms

### 5.1 Quality with several metrics (`comparison_metrics.png`, `comparison_best.csv`)

Best configuration of each algorithm by ARI (mean ± std over 5 seeds for the random algorithms):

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
| horse-colic | CLARANS | 4 | – | **0.159 ± 0.005** | **0.766** | 0.614 | 0.052 | 3.530 |
| horse-colic | FCM | 3 | – | 0.108 ± 0.010 | 0.729 | 0.619 | 0.046 | 4.070 |

Bold: best per column and data set among the comparable rows; the two DBSCAN rows in italics (31 clusters, or
69 % noise) are not comparable for the internal metrics.

- **satimage (numerical):** the four partitional methods reach ARI 0.51–0.54 at k = 6 and the best internal
  metrics; BIRCH with k = 8 gets the best external metrics with less compact clusters; DBSCAN is clearly worse.
- **kr-vs-kp (nominal):** no algorithm recovers the classes (ARI ≤ 0.045; Purity 0.59–0.65 against 0.52 for a
  single cluster).
- **horse-colic (mixed):** CLARANS is the best (ARI 0.159, Purity 0.766), followed by BIRCH (0.142) and DBSCAN
  (0.122 with 69 % noise).
- **Stability:** K-Means++ is the least stable on satimage (std 0.053: one of its 5 seeds ends in a worse
  minimum; 3 of 20 in the 20-seed experiment, §4.3); FCM is the most stable on
  satimage and kr-vs-kp (std 0.000), CLARANS on horse-colic (0.005).

### 5.2 Do the algorithms find the same information? (`comparison_agreement.csv`)
ARI between the best partitions of each pair of algorithms (seed 0):
- **satimage:** K-Means, K-Means++, CLARANS and FCM find essentially the same partition (pairwise ARI
  0.87–1.00); BIRCH k = 8 agrees with them at 0.64 and DBSCAN at about 0.30. So on numerical data with compact
  classes the partitional algorithms give the same information, and BIRCH a refinement of it.
- **kr-vs-kp and horse-colic:** the partitions disagree (pairwise ARI between 0.03 and 0.70, mostly below 0.5;
  the highest are FCM vs K-Means++ on kr-vs-kp, 0.70, and K-Means vs K-Means++ on horse-colic, 0.50). Part of this is the different k of each
  best configuration, but it also shows that when there is no clear Euclidean group structure each algorithm
  finds a different, equally weak, partition.

### 5.3 Do the validation metrics pick the same algorithm and setting? (`comparison_by_metric.csv`)
Best setting over all the runs according to each metric (2–10 clusters, ≤ 50 % noise):

| Data set | ARI | Purity | F-measure | Silhouette | Davies–Bouldin | Calinski–Harabasz |
|---|---|---|---|---|---|---|
| satimage | BIRCH k=8 (0.578) | BIRCH k=8 | BIRCH k=6 (ARI 0.566) | DBSCAN, 2 clusters (ARI 0.102) | DBSCAN, 2 clusters | DBSCAN cosine, 5 clusters (ARI 0.218) |
| kr-vs-kp | BIRCH k=6 (0.045) | BIRCH k=8 (ARI 0.026) | DBSCAN, 1 big cluster + 8 points (ARI 0.001) | same DBSCAN | same DBSCAN | K-Means++ k=2 (ARI 0.000) |
| horse-colic | CLARANS k=4 (0.159) | CLARANS k=10 (ARI 0.082) | BIRCH k=2 (ARI 0.142) | DBSCAN, 2 clusters (ARI −0.027) | DBSCAN, 3 clusters (ARI 0.003) | FCM C=2 (ARI 0.043) |

- **No.** Even the external metrics disagree on the setting (satimage: BIRCH k = 8 vs k = 6; kr-vs-kp: three
  different settings; horse-colic: CLARANS k = 4 vs k = 10 vs BIRCH). The internal metrics pick a different
  algorithm and setting on every data set, with an ARI well below the best (≤ 0.22 against 0.578, 0.045 and
  0.159).
- The DBSCAN settings chosen by Silhouette and Davies–Bouldin are one big cluster plus a few points, with the hard
  points left as noise (e.g. satimage 5,199 + 361 points and 875 noise). The internal metrics reward exactly
  that.
- On kr-vs-kp (classes 52 % / 48 %) our F-measure is maximised by putting almost everything in one cluster.
- Purity grows with k (horse-colic: best Purity at k = 10 with half the ARI of k = 4).

### 5.4 Choosing the parameters without labels (`comparison_selection.csv`)
If each algorithm's setting is chosen by Silhouette:
- Silhouette prefers few clusters (2 or 3 in 17 of 18 cases). On satimage the four partitional methods agree on
  k = 3 (ARI 0.29), about half of what they reach at k = 6 (the confusion matrix of section 4.4 shows why: the
  6 classes are merged by spectral similarity).
- On horse-colic most algorithms lose most of their agreement with the classes (CLARANS 0.159 → −0.018,
  BIRCH 0.142 → −0.012). On kr-vs-kp there is little to lose.
- So the good external results of 5.1 need a k close to the number of classes (satimage 6–8). Without labels,
  Silhouette and the elbow find the coarsest compact structure, which in these data sets is not the class
  structure. This is the honest answer to "which value of k produced the best results": k = 6 on satimage by ARI,
  k = 3 by the label-free criteria.

### 5.5 Execution time (`runtime.png`, `runtime_scaling.csv`)
The grid times were not all measured on the same machine (K-Means++ is about 5× slower per iteration in its grid
CSV), so the algorithms are compared with `src/runtime.py`: same machine, satimage, best setting of each
algorithm, changing one factor at a time, median of 5 runs. Times vary up to about 2× between runs on the same
machine, so only larger differences and the trends are meaningful.

| Algorithm | time (s), n = 6,435, d = 36, k = 6 | slope vs n | slope vs d | slope vs k |
|---|---|---|---|---|
| DBSCAN (sklearn) | 0.12 | 1.4 | no trend | – |
| BIRCH (sklearn) | 0.11 | 1.1 | 0.7 | 0.0 |
| K-Means (ours) | 0.45 | 1.1 | no trend | 1.1 |
| K-Means++ (ours) | 0.06 | 1.2 | 0.4 | 1.6 |
| CLARANS (ours) | 2.4 | 1.0 | no trend | 0.7 |
| FCM (ours) | 0.08 | 1.0 | 0.3 | 2.1 |

(log–log slopes of the median time; "no trend": non-monotonic curve.)

- **Observations:** about linear for every algorithm (slope 1.0–1.2), and so is the time per iteration; DBSCAN
  grows faster (1.4) because a fixed eps covers more points when the data are denser.
- **Attributes:** with d ≤ 36 the time per iteration grows at most 1.8× from d = 4 to 36; the work per point and
  per cluster dominates, not the d-dimensional arithmetic. BIRCH is the exception (0.7).
- **Clusters:** BIRCH is flat (k only affects the final global step). K-Means and CLARANS keep a constant time per
  iteration and need more iterations (K-Means 11 → 54, CLARANS 21 → 81 accepted swaps from k = 2 to 10); FCM and
  K-Means++ also have more expensive iterations (FCM 0.7 → 3.0 ms).
- **Implementation matters as much as the algorithm:** our K-Means++ is about 10× faster per iteration than our
  K-Means (2.1 vs 20.6 ms) only because it is vectorised. CLARANS is the slowest at every size, but it never
  builds the n × n matrix that PAM needs.
- Across data sets (grid times): on horse-colic (368 points) every best configuration takes at most 0.12 s, and
  on satimage up to about 1.4 s, consistent with the linear growth in n.

### 5.6 Best algorithm by data type
- **Numerical (satimage):** BIRCH by ARI (0.578, with k = 8) and fast; the four partitional methods are close
  (0.51–0.54) and agree with each other. If k = 6 is fixed and stability matters, FCM or K-Means.
- **Mixed (horse-colic):** CLARANS (0.159). Medoids are real patients, and the sum of distances limits the
  influence of atypical cases; BIRCH k = 2 is second.
- **Categorical (kr-vs-kp):** none. The class (whether white can win) depends on combinations of board features,
  and Euclidean distance on one-hot vectors only counts differing attributes. A dissimilarity designed for
  nominal data (simple matching, k-modes / k-prototypes) would be the next step.
- **Most insight:** on satimage, the partitional methods plus the confusion matrices (which classes are spectrally
  confused); on horse-colic, CLARANS (three of its four clusters have 72–91 % of one class); FCM adds the membership
  degree, which flags points between clusters.

## 6. Answers to the questions of the statement (clustering)

| Question | Answer | Section |
|---|---|---|
| What information does each algorithm give? Is it the same? | Same partition on satimage for the partitional methods (ARI 0.87–1.00 between them); different, weak partitions on kr-vs-kp and horse-colic. | 5.2 |
| Best algorithm for categorical / numerical / mixed data? | Numerical: BIRCH (partitional methods close). Mixed: CLARANS. Categorical: none recovers the class. | 5.6 |
| Differences between algorithms; which gives more insight? | Density (DBSCAN) needs a density gap; BIRCH depends on a radius; partitional methods need k; FCM gives memberships but collapses in high d. | 4, 5.6 |
| Experimental setup of each algorithm? | Same preprocessing and metrics, grid search, 5 seeds for the random ones. | 3, 4 |
| Which k produced the best results? | Based on ARI, k = 6 gave the best results for the K-Means family on satimage, while BIRCH achieved its best result at k = 8. For kr-vs-kp, the best k varied between 2 and 6, and for horse-colic between 2 and 10, depending on the algorithm, although the ARI values remained low. When selecting k without class labels, we chose 3 for satimage and 2 for both kr-vs-kp and horse-colic. | 4.3, 5.4 |
| Most influential parameters? | DBSCAN eps; BIRCH threshold; K-Means family and CLARANS k; FCM m (collapse) and C. | 4 |
| Systematic procedure? | Grid search, elbow and Silhouette for k, 5-seed stability, k-distance plot for eps. | 3, 4 |
| Sensitivity to the main parameters? | High for eps and threshold (narrow useful band), high for m on one-hot data, low for B, `algorithm`, init and tol. | 4 |
| Same parameters for all data sets? | No for DBSCAN, BIRCH (distances depend on d and encoding) and FCM (m = 2 collapses on one-hot data); CLARANS search parameters can be shared. | 4.1, 4.2, 4.6 |
| Best configuration per algorithm? | Table of 5.1. | 5.1 |
| What does the improved K-Means improve? Better results? | Our experiments showed that the main advantage of K-Means++ is better initial centroid selection. It reduced the initial SSE in 17 out of 18 settings and required approximately 6–10% fewer iterations on average across the data sets. However, better initialisation did not always lead to better final clustering quality or stability. For example, it performed better on satimage with k = 10 but worse with k = 6. | 4.3 |
| Do the validation metrics agree? | No. Different validation metrics evaluate different aspects of clustering quality. Even the external metrics sometimes favour different parameter settings, so we considered several metrics rather than relying on a single one. | 5.3 |
| Agreement with the known classes / domain? | satimage yes (cotton and grey soil recovered; damp/very damp grey soil and stubble mixed); horse-colic weakly; kr-vs-kp no. | 4.4, 5.1 |
| Execution time vs observations, attributes, clusters? | About linear in n; weak in d (≤ 36); grows with k except BIRCH. | 5.5 |
| FCM: optimisation of C? | Grid of 6 C values × 6 m; best C = 6 (satimage), 4 (kr-vs-kp), 2–3 (horse-colic); Silhouette/XB prefer 3 on satimage. | 4.6 |

## 7. PCA and Isomap

### 7.1 Our PCA (`src/pca.py`, steps 1–9)
- Steps 1–9 with NumPy only: data matrix without the class, plot of two original attributes, mean vector,
  covariance matrix (divided by n − 1), eigenvalues and eigenvectors with `numpy.linalg.eigh` (the covariance is
  symmetric, so the eigenvalues are real and the eigenvectors orthonormal), sorting by decreasing eigenvalue,
  projection Z = (X − μ)W, plot of the first two components and reconstruction X̂ = ZWᵀ + μ. All the matrices are
  printed in the console (the report should show an excerpt for satimage).
- **Choice of k:** the smallest number of components that keeps 90 % of the variance. Eigenvectors are
  sign-normalised (largest coefficient positive) so the plots are reproducible.
- **Check:** eigenvalues equal to sklearn's PCA within 5·10⁻¹⁵, components equal up to sign.

### 7.2 Can we reduce the dimensionality?

| Data set | d | zero eigenvalues | first eigenvalues | k (90 %) | variance with 2 PCs | relative reconstruction error |
|---|---|---|---|---|---|---|
| satimage | 36 | 0 | 16.33, 14.36, 1.58, 0.89 | **4** | 85.2 % | 7.9 % |
| kr-vs-kp | 73 | 36 | 1.32, 1.07, 0.90, 0.64 | **20** | 25.2 % | 9.7 % |
| horse-colic | 62 | 15 | 2.35, 1.42, 1.30, 0.90 | **26** | 25.2 % | 9.9 % |

- **satimage 36 → 4** (92.1 % of the variance): the 36 attributes are 9 neighbouring pixels × 4 bands and are
  highly correlated. PC1 ≈ brightness (visible bands of every pixel), PC2 ≈ near-infrared (vegetation).
- **kr-vs-kp 73 → 20:** each one-hot attribute adds one zero eigenvalue (its dummies sum to 1), so the real
  rank is 37. The variance is spread out (PC1 13.9 %), and PC1 is almost only the attribute `cntxt`.
- **horse-colic 62 → 26:** PCA is driven by the numerical attributes, because a standardised numerical attribute
  has variance 1 and a dummy at most 0.25.
- **Reconstruction of one-hot data (step 9):** 13.3 % (kr-vs-kp) and 20.1 % (horse-colic) of the reconstructed
  dummies fall outside [−0.05, 1.05], so they cannot be read as categories or probabilities. Decoding each
  attribute by its largest reconstructed dummy recovers 99.0 % and 96.7 % of the values. A principal component
  mixes dummies of different attributes into combinations with no categorical meaning.

### 7.3 Clustering the reduced data (`src/pca_clarans.py`, `pca_clarans.png`)
- **Algorithm and criterion:** CLARANS, chosen by clustering quality (best mean ARI among K-Means, K-Means++ and
  CLARANS, the algorithms the statement allows here). By computational efficiency K-Means++ would win
  (0.06 vs 0.45 vs 2.4 s), by stability K-Means/CLARANS (K-Means++ has some seeds in worse minima on satimage), by interpretability
  CLARANS (medoids are real points).
- k as in 5.1 (6, 2, 4), numlocal = 2, maxneighbor = 1000, 5 seeds; data reduced to 2, 3, 5, 10, 20 PCs and the
  90 % k; metrics always on the original data.

| Data set | data | ARI | ARI vs original partition | stability (ARI between seeds) | time (s) |
|---|---|---|---|---|---|
| satimage | original (36) | 0.536 ± 0.004 | 1 | 0.862 | 1.45 |
| | 3 PCs | **0.538 ± 0.003** | 0.883 | 0.956 | 1.33 |
| | 4 PCs (90 %) | 0.537 ± 0.004 | 0.885 | 0.901 | 1.40 |
| kr-vs-kp | original (73) | **0.033 ± 0.008** | 1 | 0.602 | 0.84 |
| | 2 PCs | 0.001 ± 0.000 | 0.012 | 0.988 | 0.31 |
| | 20 PCs (90 %) | 0.014 ± 0.018 | 0.244 | 0.197 | 0.48 |
| horse-colic | original (62) | **0.159 ± 0.005** | 1 | 0.929 | 0.12 |
| | 26 PCs (90 %) | 0.089 ± 0.001 | 0.434 | 0.932 | 0.10 |

(times from the grid runs of `pca_clarans.py`, same machine.)

- **Similar clusters?** satimage yes: same ARI with 3–4 PCs and partitions as close to the original (0.88) as two
  seeds on the original data are to each other (0.86). kr-vs-kp no: with few PCs CLARANS splits along PC1
  (`cntxt`), very stable but unrelated to the class. horse-colic no: every reduction lowers ARI, because PCA
  under-weights the nominal attributes that carry part of the class signal.
- **Reduction in time?** Small on satimage (d is not the main cost of our CLARANS: one neighbour evaluation goes
  from 185 to 142 µs), 2.8× on kr-vs-kp with 2–3 PCs. Our PCA itself takes about 1 ms.
- **By criterion:** quality improves only on satimage (slightly); efficiency improves a little, more when d is
  large; stability improves clearly with few PCs; interpretability improves on satimage (PCs with a physical
  meaning) and gets worse on the one-hot data.

### 7.4 Visualisation (`visualization_overview.png`, `clusters_<dataset>.png`, `isomap_neighbors.png`, `pca_subspace.png`)
- **Setup:** our PCA (2 components) and sklearn Isomap (n_neighbors = 10, the smallest of {5, 10, 30} that gives
  a connected graph on every data set), each coloured by class, by CLARANS on the original data and by CLARANS on
  the reduced data.
- **satimage:** both embeddings show cotton crop and red soil as separate groups and the grey soils (3, 4, 7) as
  one continuum along PC1, with damp grey soil (4) in the middle. Isomap "unrolls" the structure and separates
  red soil more clearly. This is consistent with the confusion matrices of §4.4: damp grey soil has no cluster of its
  own with CLARANS (k = 6) or K-Means++ (k = 3).
- **kr-vs-kp:** two blocks (`cntxt`) with both classes mixed; Isomap changes a lot with n_neighbors (many ties in
  binary distances). Neither shows class structure, consistent with ARI ≈ 0.
- **horse-colic:** one overlapping cloud; non-surgical cases at low PC1 (lower pulse and packed cell volume).
- **PCA vs Isomap:** same global picture on these data sets. PCA is linear, interpretable through its loadings,
  can reconstruct and project new points, and takes ≈ 1 ms. Isomap follows curved structures but its axes have
  no meaning, depends on n_neighbors and on a connected graph, and takes 6.3 s on satimage (n × n geodesic
  distances); with many neighbours it tends to classical MDS, i.e. to PCA.

### 7.5 Answers to the questions of the statement (visualisation)

| Question | Answer | Section |
|---|---|---|
| Does PCA give more insight into the data? | Yes on satimage (2 PCs = 85 %, brightness and vegetation axes, grey-soil gradient); on the one-hot data it shows why there is no class structure (PC1 = one attribute). | 7.2, 7.4 |
| Does Isomap give more insight? | A clearer separation of red soil and of the grey-soil gradient on satimage; nothing more on the one-hot data, and it is unstable with n_neighbors there. | 7.4 |
| Setup of PCA? | Covariance + `eigh`, 90 % of the variance, sign normalisation, same preprocessing. | 7.1 |
| Can the dimensionality be reduced? How much? | satimage 36 → 4, kr-vs-kp 73 → 20 (rank 37), horse-colic 62 → 26 (rank 47). | 7.2 |
| Similar clusters on the reduced data? Less time? | satimage yes; kr-vs-kp and horse-colic no. Time: small gain, 2.8× on kr-vs-kp. | 7.3 |
| Similarities and differences of PCA and Isomap? | Same global structure; linear and interpretable vs non-linear, parameter-dependent and slower. | 7.4 |

## 8. Conclusions
- On numerical data with compact classes (satimage) the partitional algorithms agree with each other and with
  the classes (ARI ≈ 0.53 at k = 6), BIRCH is slightly better, and PCA keeps everything with 4 of 36 dimensions.
- On one-hot data the Euclidean representation is the limiting factor, more than the algorithm: no method recovers
  the kr-vs-kp classes, FCM collapses unless m ≈ 1, PCA is dominated by single attributes or by the numerical
  columns, and the reconstructed dummies are not categories.
- On mixed data (horse-colic), medoids (CLARANS) are the most robust choice.
- Internal metrics and the label-free choice of k prefer coarser structures than the classes; good external
  results depend on knowing k. ARI is used for evaluation, not for selection.
- Execution time grows about linearly with n for every algorithm on our sizes; the implementation (vectorised
  or not) changes it by an order of magnitude, more than the algorithm.

## 9. How to run
The README explains the setup (Python 3.11, `requirements.txt`) and the order of the scripts; all paths are
relative to the project folder. In short: the algorithm scripts (`dbscan.py`, `birch.py`, `kmeans.py`,
`kmeans_plusplus.py`, `clarans.py`, `fuzzy_cmeans.py`) write `results/<algorithm>.csv`; then `summary.py`,
`compare_algorithms.py`, `runtime.py` and the plotting scripts; and for the second part `pca.py`,
`pca_clarans.py` and `visualize.py`. The hyperparameters are the UPPERCASE constants at the top of each script.

---

## Appendix A. Coverage of the statement

| Statement item | Where | Status |
|---|---|---|
| 1.1 Task 1: read .arff, missing values, class kept apart | §3, `parser.py` | done |
| Task 2: DBSCAN, two+ metrics, `algorithm`, eps, min_samples; clusters, noise, quality | §4.1 | done |
| Task 3: BIRCH, threshold, branching_factor, n_clusters and combinations | §4.2 | done |
| Task 4: own K-Means, squared Euclidean, several k | §4.3 | done (second distance not implemented; optional) |
| Task 5: one improved K-Means (K-Means++) | §4.3 | done |
| Task 6: one of PAM/CLARA/CLARANS/k-prototypes, parameters, limitations, distance explained | §4.5 | done |
| Task 7: own FCM; C, m, initialisation, stopping criterion; justify final configuration | §4.6 | done |
| Task 8a/8b: data set requirements, two data sets from Work 2 plus a new one | §2 | done |
| Task 8: representation of categorical attributes, scaling, same preprocessing | §3 | done |
| Task 8: FCM representation justified | §4.6 | done |
| Task 8: several seeds, mean and variability | §3, all tables | done |
| 1.1.2 item 4: compare with several metrics; parameters, cost, quality, limitations | §4, §5.1, §5.5 | done |
| 1.1.2 item 5: confusion matrix | §4.4 | done (K-Means++ at the label-free k, CLARANS at the best-ARI k) |
| 1.1.2 questions | §6 | answered |
| 1.2 Task 1: own PCA steps 1–9 (console output, plots, reconstruction error, one-hot limitations) | §7.1, §7.2 | done |
| Task 2: PCA on the three data sets | §7.2 | done |
| Task 3: PCA + best algorithm, criterion stated, quality/efficiency/stability/interpretability | §7.3 | done |
| Task 4 and 1.2.2 items 1–3: visualise original data and clusters with PCA and Isomap | §7.4 | done |
| 1.2.2 questions | §7.5 | answered |
| 1.3: README with how to run and change hyperparameters, `requirements.txt`, relative paths | §9, README | done |
| 1.3: zip `<names>_w3.zip`, report ≤ 12/24 pages, cover page | – | to do |

## Appendix B. Numbers the report should use (consistency)
- **Source of every quality number:** `results/summary.csv` through `comparison_best.csv`. CLARANS always with
  numlocal = 2, maxneighbor = 1000 (kr-vs-kp 0.033, not 0.044; footnote the 0.044 ± 0.048). FCM without collapsed
  runs.
- **Times compared across algorithms:** only from `runtime_scaling.csv` (2.4 / 0.45 / 0.06 / 0.08 / 0.11 /
  0.12 s on satimage). Times inside one algorithm's analysis (e.g. CLARANS 1.4 s in its tables, BIRCH by B) are
  grid times and can stay, labelled as such.
- **K-Means++ vs K-Means:** use the 20-seed numbers of `kmeans_init_summary.csv` for the comparison of the
  initialisations; the 5-seed grid numbers (e.g. satimage k = 6: 0.506 ± 0.053) only in the tables of all
  algorithms. Neither version is "more stable" in general: K-Means++ is better at satimage k = 10 and worse at
  k = 6 (3 of 20 seeds in worse minima), and equal within the noise elsewhere.
- **"Best" always with its criterion:** "best by ARI (external evaluation)" or "chosen by Silhouette (without
  labels)". Never "the best configuration" alone.
- **DBSCAN internal metrics** always next to the noise ratio.
- **horse-colic FCM 0.108** always with "partially collapsed" (or use 0.085, C = 2).
- **NMI** only exists for K-Means++ and FCM; do not use it to compare algorithms.

## Appendix C. Proposed figures and tables for the page limit
Figures (in this order of priority):
1. `comparison_metrics.png` (all algorithms × metrics × data sets).
2. `runtime.png` (time vs n, d, k).
3. `visualization_overview.png` (one row per data set: PCA and Isomap by class, CLARANS without and with
   reduction), as in §5.4 of the outline; `clusters_<dataset>.png` add the Isomap view of the clusters if there is
   space.
4. `fcm_c_m.png` (collapse of FCM).
5. `sensitivity_satimage.png` (DBSCAN eps) and `birch_threshold_k.png`.
6. `clarans_k_maxneighbor.png`, `kmeans_k_selection.png` and `kmeans_init.png` (K-Means vs K-Means++).
7. `pca_explained_variance.png` and `pca_clarans.png`.
8. `clarans_confusion.png` (the three data sets in one figure).

Tables: 5.1, 5.3, 5.5, 7.2 and 7.3 are essential; the per-algorithm parameter tables can be shortened to one
line per parameter.

## Open items for the team
- 4.3 (K-Means / K-Means++): Both versions have been reviewed.The corrected version in final_report_draft.md has been
  approved and will be used in the final report.
- Cover page, page count, final zip.

## References
- Arthur, D., & Vassilvitskii, S. (2007). k-means++: The advantages of careful seeding. *SODA '07*, 1027–1035.
- Bezdek, J. C. (1981). *Pattern Recognition with Fuzzy Objective Function Algorithms*. Plenum, New York.
- Ester, M., Kriegel, H.-P., Sander, J., & Xu, X. (1996). A density-based algorithm for discovering clusters in
  large spatial databases with noise. *KDD-96*, 226–231.
- Kaufman, L., & Rousseeuw, P. J. (1990). *Finding Groups in Data: An Introduction to Cluster Analysis*. Wiley.
- Ng, R. T., & Han, J. (1994). Efficient and effective clustering methods for spatial data mining. *VLDB '94*,
  144–155.
- Pearson, K. (1901). On lines and planes of closest fit to systems of points in space. *Philosophical Magazine*,
  2(11), 559–572.
- Tenenbaum, J. B., de Silva, V., & Langford, J. C. (2000). A global geometric framework for nonlinear
  dimensionality reduction. *Science*, 290(5500), 2319–2323.
- Winkler, R., Klawonn, F., & Kruse, R. (2011). Fuzzy C-Means in high dimensional spaces. *International Journal
  of Fuzzy System Applications*, 1(1), 1–16.
- Xie, X. L., & Beni, G. (1991). A validity measure for fuzzy clustering. *IEEE TPAMI*, 13(8), 841–847.
- Zhang, T., Ramakrishnan, R., & Livny, M. (1996). BIRCH: An efficient data clustering method for very large
  databases. *ACM SIGMOD Record*, 25(2), 103–114.
