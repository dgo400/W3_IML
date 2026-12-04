# Work 3: clustering and visualisation (draft of the final report)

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

We analyse six clustering algorithms on three UCI data sets: DBSCAN and BIRCH from scikit-learn, and our own implementations of K-Means, K-Means++ (improved K-Means), CLARANS (k-medoids family) and Fuzzy C-Means. All of them use the same preprocessing and the same validation metrics, so their results can be compared directly. In the second part we implement PCA, use it to reduce the data before clustering with our best algorithm (CLARANS), and visualise the data and the clusters with PCA and Isomap.

## 2. Data sets

| Data set | n | attributes | classes | missing values | after preprocessing (d) |
|---|---|---|---|---|---|
| satimage | 6,435 | 36 numerical | 6 (1 red soil, 2 cotton crop, 3 grey soil, 4 damp grey soil, 5 soil with vegetation stubble, 7 very damp grey soil) | – | 36 |
| kr-vs-kp | 3,196 | 36 nominal | 2 (won 52.2 %, nowin 47.8 %) | – | 73 |
| horse-colic | 368 | 7 numerical + 15 nominal | 2 (surgical lesion yes 63 %, no 37 %) | 23.8 % | 62 |

satimage and horse-colic are the two data sets we used in Work 2, and kr-vs-kp is new (Task 8). The Work 2 pair alone did not meet the requirements of Task 8, because horse-colic was the only data set with categorical attributes and satimage the only one with more than 1,000 samples. kr-vs-kp solves both problems with its 36 nominal attributes and 3,196 samples. It also has no missing values and almost balanced classes, so it adds a purely nominal case to the numerical and the mixed one. With the three data sets the requirements are met:
- At least two data sets with categorical or mixed attributes, kr-vs-kp (nominal) and horse-colic (mixed), and at least one only numerical, satimage.
- At least two data sets with more than 1,000 samples, satimage (6,435, medium) and kr-vs-kp (3,196, medium). horse-colic is the small one, and it adds missing values and a mix of attribute types.

## 3. Experimental setup

### 3.1 Reading the data (Task 1)
`src/parser.py` reads the files with `scipy.io.arff.loadarff`, decodes the nominal values, turns `?` into missing values and keeps the class (the last attribute) apart. We never use the class for clustering or for the label-free parameter selection, only for external validation.

### 3.2 Preprocessing (`src/preprocessing.py`)
Every algorithm uses the same preprocessing. Numerical attributes get median imputation and standardisation (zero mean, unit variance), so that no attribute dominates the distance. Nominal attributes get mode imputation and one-hot encoding. K-Means, FCM and PCA need this numerical representation, and we keep it for the other algorithms too so that the comparison is fair.

Two properties of this representation explain several results below. On one-hot data the Euclidean distance between two rows only counts how many attributes differ (on kr-vs-kp it is √(2m) for m differing attributes). And a standardised numerical attribute has variance 1, while a dummy column has at most 0.25.

### 3.3 Validation metrics (`src/metrics.py`, `evaluate()`)
We used both internal and external validation metrics to evaluate clustering performance from different perspectives.
  - External metrics: We used Adjusted Rand Index (ARI), Purity and F-measure to measure how closely the clusters match the original classes. 
    ARI was our main external evaluation metric. We also calculated Normalized Mutual Information (NMI) for K-Means++ and Fuzzy C-Means only.
  - Internal metrics: We used Silhouette, Davies–Bouldin and Calinski–Harabasz to evaluate cluster quality without using the original class labels. 
    These metrics were calculated using Euclidean distance on the preprocessed data.
  - Noise handling: For DBSCAN, noise points were treated as a separate group when calculating external metrics. 
    Internal metrics were calculated using only non-noise points and reported alongside the noise ratio.
  - Purity: We used Purity as a supporting metric because its value generally increases with the number of clusters, 
    even when the clustering does not necessarily improve.

### 3.4 Protocol
We ran a grid search over the parameters of every algorithm (section 4). The random algorithms (K-Means, K-Means++, CLARANS and FCM) were run with seeds 0–4 and are reported as mean ± std; DBSCAN and BIRCH are deterministic. `src/summary.py` collects all the runs in `results/summary.csv` (1,179 configurations).

The statement does not allow the class to be used for parameter selection, so we keep two ways of choosing the "best" configuration apart. For external evaluation we take the best configuration by ARI. It shows how close each algorithm can get to the classes on our grid (an upper bound), but we could not make that choice without labels. For label-free selection we take the best Silhouette (with 2–10 clusters and at most 50 % noise), together with the elbow and Silhouette curves for the choice of k.

FCM runs whose centers collapse to the data mean (PC = 1/C) are left out of every "best" table (section 4.6). CLARANS is always reported with its final search setting (numlocal = 2, maxneighbor = 1000), which we chose for its stability (section 4.5).

## 4. Algorithms

### 4.1 DBSCAN (sklearn)
- **Experimental setup:** We evaluated DBSCAN (Ester et al. 1996) using Euclidean, Manhattan and Cosine distance alongside all four
  scikit-learn search algorithms (`auto`, `ball_tree`, `kd_tree` and `brute`; Cosine only supports `brute` because
  it does not satisfy the triangle inequality). For `min_samples`, we tested values between 3 and 20 depending on
  the dataset size, and selected an `eps` grid for each dataset and metric from the 5-NN distance curves
  (`k_distance_plots.png`), giving 108 runs per dataset.
- **Effect of `eps` and `min_samples`:** Clustering behaviour is driven almost entirely by these two parameters
  (`sensitivity_<dataset>.png`). Small `eps` values mark most observations as noise and split the remainder into
  small fragments, while large `eps` values merge nearly everything into 1–2 clusters. Raising `min_samples` shifts
  these transitions toward higher noise ratios. Only a narrow band produces meaningful groups. For example, on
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
We tested BIRCH (Zhang et al. 1996) with threshold ∈ {0.5, 1, 2, 3, 4, 5}, branching_factor B ∈ {10, 50, 100} and n_clusters k ∈ {None, 2, 4, 6, 8}, which gives 90 runs per data set. Our first threshold grid (0.1–1.0) produced one subcluster per point on the standardised data, so we moved it up.

The threshold has the largest effect, with or without the final global step. Without the global step the number of clusters falls exponentially as the threshold grows (on satimage, from 5,982 at threshold 0.5 to 9 at threshold 5). With k = 6 on satimage, ARI is 0.57 at threshold 1 and 0.27 at threshold 2. When the threshold leaves fewer than k subclusters, BIRCH returns fewer clusters than requested, which happens on kr-vs-kp and horse-colic for thresholds of 4 and above. B hardly changes the quality (the std of ARI across B is 0.005–0.036) and only affects the time, with B = 10 being 30–40 % slower.

On satimage the best configuration by ARI is threshold 1, B = 100 and k = 8, with ARI 0.578, the best of all the algorithms. On kr-vs-kp it is threshold 2, B = 10, k = 6 (0.045), and on horse-colic threshold 0.5, B = 50, k = 2 (0.142).

Like eps in DBSCAN, the threshold is a radius in the units of the data and does not transfer between data sets. The result also depends on the order in which the points are inserted, and the global step needs k.

### 4.3 K-Means (own) and K-Means++ (own, improved K-Means)
Details in `analysis_kmeans.md`.

Our K-Means (`src/kmeans.py`) uses Lloyd's iterations with squared Euclidean distance. With this distance the mean is the exact minimiser, so the SSE never increases. The initial centroids are k random data points, an empty cluster keeps its previous centroid, and the algorithm stops when the centroids no longer change or after 100 iterations. That limit was never reached in the grid and only once in the 20-seed experiment. The assignment step loops over the points in Python, which takes about 20 ms per iteration on satimage.

- **K-Means++ (`src/kmeans_plusplus.py`, Arthur & Vassilvitskii 2007):** We implemented K-Means++ to improve the way the initial centroids are selected. 
  The first centroid is chosen randomly from the data. Each remaining centroid is selected with a probability proportional to its squared distance from the nearest previously selected centroid. This gives points that are farther away a higher chance of being selected. After initialisation, the algorithm follows the same Lloyd iterations as standard K-Means, using NumPy vectorisation. To verify the implementations, we started both algorithms with the same initial centroids. In all 18 tested combinations, both algorithms produced the same final SSE and required the same number of iterations. This confirms that the observed differences in clustering quality come from the initialisation method.

We tested k ∈ {2, 3, 4, 6, 8, 10} for K-Means and k = 2…10 for K-Means++, with max_iter = 100 and 5 seeds, plus a 20-seed experiment on the initialisation (`kmeans_init.py`).

To choose k without labels we used the elbow and Silhouette curves (`kmeans_k_selection.png`). satimage has a clear elbow and a Silhouette peak at k = 3: the SSE drop from 2 to 3 clusters is 5.3× the drop from 3 to 4. kr-vs-kp and horse-colic have no elbow. Their SSE decreases smoothly without a distinct bend (the chord method still returns 5–6), and the Silhouette has a low maximum at k = 2 (0.11–0.14).

By ARI, the best k is 6 on satimage (K-Means 0.530 ± 0.001, K-Means++ 0.506 ± 0.053) and 4 on kr-vs-kp (0.028 and 0.030). On horse-colic it is 6 for K-Means (0.055) and 10 for K-Means++ (0.046), but there the differences between values of k are within the seed noise. On kr-vs-kp only k = 2 is clearly worse, and no k goes above 0.030.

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

We also computed the confusion matrices of CLARANS with its final setting and the k with the best ARI (seed 0; `clarans_confusion.png`, `clarans_confusion.csv`).
- satimage (k = 6, ARI 0.536): Grey soil (1,298 of 1,358) and cotton crop (580 of 703) get almost pure clusters. Red soil is split into two clusters (930 and 559), and very damp grey soil is split between a cluster it shares with stubble (912 with 412) and one it shares with damp grey soil (548 with 439). Damp grey soil never gets a cluster of its own.
- kr-vs-kp (k = 2, ARI 0.031): Both clusters contain both classes (589 nowin and 375 won in one, 938 nowin and 1,294 won in the other).
- horse-colic (k = 4, ARI 0.162): Two clusters are mostly surgical (108 of 119, 91 %, and 66 of 82, 80 %), one is mostly non-surgical (74 of 103, 72 %) and one is mixed (35 non-surgical, 29 surgical).

### 4.5 CLARANS (own, k-medoids family)
CLARANS (Ng & Han 1994) is a randomised search over sets of k medoids. Starting from a random set, it tries random swaps (one medoid replaced by one non-medoid) and moves whenever the cost decreases. After `maxneighbor` consecutive failed tries the current set is taken as a local minimum. The search is repeated `numlocal` times and the best set is kept.

We use Euclidean distance on the preprocessed data, the same representation as K-Means. The cost is the sum of distances to the closest medoid, without squaring, which makes it less sensitive to outliers. Since the medoids are real points, any dissimilarity (Gower, for example) would also be valid.

Our implementation keeps the n × k matrix of distances to the current medoids, so a swap only recomputes one column, and the n × n matrix that PAM (Kaufman & Rousseeuw 1990) needs is never built. We checked it against exhaustive search on small subsets of horse-colic, where it found the global optimum in 14 of 15 runs.

We tested k ∈ {2, 3, 4, 6, 8, 10}, numlocal ∈ {1, 2} and maxneighbor ∈ {50, 250, 1000}, with 5 seeds. maxneighbor trades quality for time: going from 50 to 1000 lowers the cost by 2–4 % and the std across seeds by a factor of 3–12, while the time grows about 20×. A second local search (numlocal = 2) helps less than a larger maxneighbor. We kept numlocal = 2 and maxneighbor = 1000 as the final setting because it is the most stable.

With this setting the best ARI is 0.536 ± 0.004 on satimage (k = 6), 0.033 ± 0.008 on kr-vs-kp (k = 2) and 0.159 ± 0.005 on horse-colic (k = 4), the best of all the algorithms on this data set. With numlocal = 1 and maxneighbor = 50, kr-vs-kp reaches 0.044, but with a std of 0.048.

CLARANS also ends in a local minimum that depends on the seed, and k must be given. Its time grows with n·k for each neighbour examined, and it treats one-hot attributes as 0/1 coordinates.

### 4.6 Fuzzy C-Means (own)
- **Algorithm and representation (`src/fuzzy_cmeans.py`):** We implemented standard Fuzzy C-Means (Bezdek, 1981),
  where each observation has membership degrees $u_{ij} \in [0, 1]$ summing to 1 across clusters. The algorithm
  alternates weighted-mean center updates and membership updates until $\max |\Delta U| < \text{tol}$, taking the
  highest membership (`argmax`) as the hard label. We ran it on the same standardised numerical and one-hot encoded
  representation used for K-Means using squared Euclidean distance (for which the weighted-mean update is exact),
  and recorded label-free fuzzy validity indices (PC, PE, Xie–Beni (Xie & Beni 1991) and minimum center separation).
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
  the best non-collapsed run is $C = 2, m = 1.3$ (0.085). Because PC decreases and PE increases with $C$ (both favour a small $C$), we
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

On satimage (numerical) the four partitional methods reach ARI 0.51–0.54 at k = 6 and have the best internal metrics. BIRCH with k = 8 has the best external metrics, with less compact clusters, and DBSCAN is clearly worse. On kr-vs-kp (nominal) no algorithm recovers the classes: ARI is at most 0.045, and Purity is 0.59–0.65 against 0.52 for a single cluster. On horse-colic (mixed) CLARANS is the best (ARI 0.159, Purity 0.766), followed by BIRCH (0.142) and DBSCAN (0.122, with 69 % noise).

K-Means++ is the least stable algorithm on satimage (std 0.053), because one of its 5 seeds ends in a worse minimum (3 of 20 in the 20-seed experiment, §4.3). FCM is the most stable on satimage and kr-vs-kp (std 0.000), and CLARANS on horse-colic (0.005).

### 5.2 Do the algorithms find the same information? (`comparison_agreement.csv`)
To compare the partitions we computed the ARI between the best partitions of each pair of algorithms (seed 0). On satimage, K-Means, K-Means++, CLARANS and FCM find almost the same partition (pairwise ARI 0.87–1.00). BIRCH with k = 8 agrees with them at 0.64 and DBSCAN at about 0.30. On numerical data with compact classes the partitional algorithms therefore give the same information, and BIRCH gives a refinement of it.

On kr-vs-kp and horse-colic the partitions disagree. Pairwise ARI is between 0.03 and 0.70 and mostly below 0.5; the highest values are FCM against K-Means++ on kr-vs-kp (0.70) and K-Means against K-Means++ on horse-colic (0.50). Part of the disagreement comes from the different k of each best configuration. It also shows that when there is no clear Euclidean group structure, each algorithm finds a different partition, and all of them are weak.

### 5.3 Do the validation metrics pick the same algorithm and setting? (`comparison_by_metric.csv`)
Best setting over all the runs according to each metric (2–10 clusters, ≤ 50 % noise):

| Data set | ARI | Purity | F-measure | Silhouette | Davies–Bouldin | Calinski–Harabasz |
|---|---|---|---|---|---|---|
| satimage | BIRCH k=8 (0.578) | BIRCH k=8 | BIRCH k=6 (ARI 0.566) | DBSCAN, 2 clusters (ARI 0.102) | DBSCAN, 2 clusters | DBSCAN cosine, 5 clusters (ARI 0.218) |
| kr-vs-kp | BIRCH k=6 (0.045) | BIRCH k=8 (ARI 0.026) | DBSCAN, 1 big cluster + 8 points (ARI 0.001) | same DBSCAN | same DBSCAN | K-Means++ k=2 (ARI 0.000) |
| horse-colic | CLARANS k=4 (0.159) | CLARANS k=10 (ARI 0.082) | BIRCH k=2 (ARI 0.142) | DBSCAN, 2 clusters (ARI −0.027) | DBSCAN, 3 clusters (ARI 0.003) | FCM C=2 (ARI 0.043) |

The metrics do not agree. Even the external ones choose different settings: BIRCH with k = 8 or k = 6 on satimage, three different settings on kr-vs-kp, and CLARANS with k = 4, CLARANS with k = 10 or BIRCH on horse-colic. The internal metrics pick a different algorithm and setting on every data set, with an ARI well below the best (at most 0.22, against 0.578, 0.045 and 0.159).

The DBSCAN settings chosen by Silhouette and Davies–Bouldin consist of one big cluster plus a few points, with the hard points left as noise (on satimage, 5,199 + 361 points and 875 noise points), and the internal metrics give these partitions their best scores. On kr-vs-kp, where the classes are 52 % / 48 %, our F-measure is highest when almost everything is in one cluster. Purity grows with k: on horse-colic the best Purity is at k = 10, with half the ARI of k = 4.

### 5.4 Choosing the parameters without labels (`comparison_selection.csv`)
When the setting of each algorithm is chosen by Silhouette, few clusters win: 2 or 3 in 17 of the 18 cases. On satimage the four partitional methods agree on k = 3, with ARI 0.29, about half of what they reach at k = 6. The confusion matrix in section 4.4 shows why: with 3 clusters the 6 classes are merged by spectral similarity. On horse-colic most algorithms lose most of their agreement with the classes (CLARANS goes from 0.159 to −0.018 and BIRCH from 0.142 to −0.012). On kr-vs-kp there is little to lose.

The good external results of 5.1 therefore need a k close to the number of classes (6–8 on satimage). Without labels, Silhouette and the elbow find the coarsest compact structure, and in these data sets that is not the class structure. Our answer to "which value of k produced the best results" depends on the criterion: k = 6 on satimage by ARI, and k = 3 with the label-free criteria.

### 5.5 Execution time (`runtime.png`, `runtime_scaling.csv`)
The grid times were not all measured on the same machine (in its grid CSV, K-Means++ is about 5× slower per iteration), so we compare the algorithms with `src/runtime.py`. It runs every algorithm on the same machine, on satimage, with its best setting, changes one factor at a time and takes the median of 5 runs. Times vary up to about 2× between runs on the same machine, so only larger differences and the trends are meaningful.

| Algorithm | time (s), n = 6,435, d = 36, k = 6 | slope vs n | slope vs d | slope vs k |
|---|---|---|---|---|
| DBSCAN (sklearn) | 0.12 | 1.4 | no trend | – |
| BIRCH (sklearn) | 0.11 | 1.1 | 0.7 | 0.0 |
| K-Means (ours) | 0.45 | 1.1 | no trend | 1.1 |
| K-Means++ (ours) | 0.06 | 1.2 | 0.4 | 1.6 |
| CLARANS (ours) | 2.4 | 1.0 | no trend | 0.7 |
| FCM (ours) | 0.08 | 1.0 | 0.3 | 2.1 |

(log–log slopes of the median time; "no trend": non-monotonic curve.)

Time grows about linearly with n for every algorithm (slope 1.0–1.2), and so does the time per iteration. DBSCAN grows faster (1.4) because a fixed eps covers more points when the data are denser. The number of attributes matters less. With d ≤ 36 the time per iteration grows at most 1.8× from d = 4 to 36, so most of the cost is the work per point and per cluster rather than the d-dimensional arithmetic. BIRCH is the exception (slope 0.7).

The number of clusters does not change the time of BIRCH, because k only enters the final global step. K-Means and CLARANS keep a constant time per iteration but need more iterations as k grows: from k = 2 to 10, K-Means goes from 11 to 54 iterations and CLARANS from 21 to 81 accepted swaps. For FCM and K-Means++ each iteration also becomes more expensive (for FCM, from 0.7 to 3.0 ms).

Our K-Means++ is about 10× faster per iteration than our K-Means (2.1 vs 20.6 ms) only because it is vectorised, so the implementation affects the time as much as the choice of algorithm. CLARANS is the slowest at every size, although it never builds the n × n matrix that PAM needs. Across data sets the grid times agree with the linear growth in n: on horse-colic (368 points) every best configuration takes at most 0.12 s, and on satimage up to about 1.4 s.

### 5.6 Best algorithm by data type
On numerical data (satimage), BIRCH gives the best ARI (0.578, with k = 8) and is fast. The four partitional methods are close (0.51–0.54) and agree with each other; if k = 6 is fixed and stability matters, FCM or K-Means is the better choice.

On mixed data (horse-colic) CLARANS is the best (0.159). Its medoids are real patients, and the sum of distances limits the influence of atypical cases. BIRCH with k = 2 is second.

On categorical data (kr-vs-kp) none of the algorithms works. The class (whether white can win) depends on combinations of board features, and Euclidean distance on one-hot vectors only counts differing attributes. The next step would be a dissimilarity designed for nominal data, such as simple matching in k-modes or k-prototypes.

On satimage the partitional methods give the most insight together with the confusion matrices, which show which classes are spectrally confused. On horse-colic CLARANS gives the most, since three of its four clusters have 72–91 % of one class. FCM adds the membership degree, which flags points between clusters.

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
Our PCA (Pearson 1901) follows steps 1–9 of the statement using only NumPy. It builds the data matrix without the class, plots two original attributes, computes the mean vector and the covariance matrix (divided by n − 1), and gets the eigenvalues and eigenvectors with `numpy.linalg.eigh`. The covariance matrix is symmetric, so the eigenvalues are real and the eigenvectors orthonormal. The eigenvectors are sorted by decreasing eigenvalue, the data are projected as Z = (X − μ)W, the first two components are plotted, and the data are reconstructed as X̂ = ZWᵀ + μ. All the matrices are printed in the console (the report should show an excerpt for satimage).

We keep the smallest number of components that explains 90 % of the variance. The eigenvectors are sign-normalised (largest coefficient positive) so that the plots are reproducible. Our eigenvalues match those of sklearn's PCA within 5·10⁻¹⁵, and the components match up to sign.

### 7.2 Can we reduce the dimensionality?

| Data set | d | zero eigenvalues | first eigenvalues | k (90 %) | variance with 2 PCs | relative reconstruction error |
|---|---|---|---|---|---|---|
| satimage | 36 | 0 | 16.33, 14.36, 1.58, 0.89 | **4** | 85.2 % | 7.9 % |
| kr-vs-kp | 73 | 36 | 1.32, 1.07, 0.90, 0.64 | **20** | 25.2 % | 9.7 % |
| horse-colic | 62 | 15 | 2.35, 1.42, 1.30, 0.90 | **26** | 25.2 % | 9.9 % |

satimage goes from 36 to 4 dimensions and keeps 92.1 % of the variance. Its 36 attributes are 9 neighbouring pixels × 4 bands, so they are highly correlated. PC1 is roughly the brightness (the visible bands of every pixel) and PC2 the near-infrared (vegetation).

kr-vs-kp goes from 73 to 20 dimensions. Each one-hot attribute adds one zero eigenvalue, because its dummies sum to 1, so the real rank is 37. The variance is spread out (PC1 explains 13.9 %), and PC1 is almost only the attribute `cntxt`. horse-colic goes from 62 to 26, and here PCA is driven by the numerical attributes, because a standardised numerical attribute has variance 1 and a dummy at most 0.25.

The reconstruction of the one-hot data (step 9) cannot be read directly: 13.3 % (kr-vs-kp) and 20.1 % (horse-colic) of the reconstructed dummies fall outside [−0.05, 1.05], so they are neither categories nor probabilities. Decoding each attribute by its largest reconstructed dummy recovers 99.0 % and 96.7 % of the values. A principal component mixes dummies of different attributes into combinations with no categorical meaning.

### 7.3 Clustering the reduced data (`src/pca_clarans.py`, `pca_clarans.png`)
We chose CLARANS for this part by clustering quality, since it has the best mean ARI among K-Means, K-Means++ and CLARANS, the algorithms the statement allows here. Other criteria would lead to other choices. K-Means++ is the most efficient (0.06 vs 0.45 vs 2.4 s), K-Means and CLARANS are the most stable (K-Means++ has some seeds in worse minima on satimage), and CLARANS is the easiest to interpret because its medoids are real points.

We used the k of 5.1 (6, 2 and 4), numlocal = 2, maxneighbor = 1000 and 5 seeds, on data reduced to 2, 3, 5, 10 and 20 PCs and to the 90 % k. The metrics are always computed on the original data.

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

On satimage the clusters stay similar. With 3–4 PCs the ARI is the same, and the partitions are as close to the original one (0.88) as two seeds on the original data are to each other (0.86). On kr-vs-kp they change: with few PCs CLARANS splits the data along PC1 (`cntxt`), which is very stable but unrelated to the class. On horse-colic every reduction lowers ARI, because PCA under-weights the nominal attributes that carry part of the class signal.

The time gain is small on satimage, because d is not the main cost of our CLARANS (one neighbour evaluation goes from 185 to 142 µs). On kr-vs-kp it is 2.8× with 2–3 PCs. Our PCA itself takes about 1 ms.

Quality improves only on satimage, and only slightly. Efficiency improves a little, more when d is large, and stability improves clearly with few PCs. Interpretability improves on satimage, where the PCs have a physical meaning, and gets worse on the one-hot data.

### 7.4 Visualisation (`visualization_overview.png`, `clusters_<dataset>.png`, `isomap_neighbors.png`, `pca_subspace.png`)
We visualise the data with our PCA (2 components) and with sklearn's Isomap (Tenenbaum et al. 2000), using n_neighbors = 10, the smallest value of {5, 10, 30} that gives a connected graph on every data set. Each embedding is coloured by class, by CLARANS on the original data and by CLARANS on the reduced data.

On satimage both embeddings show cotton crop and red soil as separate groups, and the grey soils (3, 4, 7) as one continuum along PC1 with damp grey soil (4) in the middle. Isomap "unrolls" the structure and separates red soil more clearly. This agrees with the confusion matrices of §4.4, where damp grey soil has no cluster of its own with CLARANS (k = 6) or K-Means++ (k = 3).

On kr-vs-kp both embeddings show two blocks (`cntxt`) with the two classes mixed, and Isomap changes a lot with n_neighbors because binary distances have many ties. Neither shows class structure, which is consistent with ARI ≈ 0. horse-colic is one overlapping cloud, with the non-surgical cases at low PC1 (lower pulse and packed cell volume).

On these data sets PCA and Isomap give the same global picture. PCA is linear and can be interpreted through its loadings. It can also reconstruct and project new points, and it takes ≈ 1 ms. Isomap follows curved structures, but its axes have no meaning, it depends on n_neighbors and on a connected graph, and it takes 6.3 s on satimage because of the n × n geodesic distances. With many neighbours it tends to classical MDS, and therefore to PCA.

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
On numerical data with compact classes (satimage), the partitional algorithms agree with each other and with the classes (ARI ≈ 0.53 at k = 6), and BIRCH is slightly better. Clustering on 4 of the 36 principal components gives the same result as on the original data.

On one-hot data the Euclidean representation limits the results more than the choice of algorithm does. No method recovers the kr-vs-kp classes, FCM collapses unless m ≈ 1, PCA is dominated by single attributes or by the numerical columns, and the reconstructed dummies are not categories.

On mixed data (horse-colic), the medoids of CLARANS gave the best and most stable results.

The internal metrics and the label-free choice of k prefer coarser structures than the classes, so the good external results depend on knowing k. We use ARI to evaluate the algorithms and never to select their parameters.

Execution time grows about linearly with n for every algorithm at our sizes. Vectorising the implementation changes it by an order of magnitude, as much as most of the differences between the algorithms.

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
- 4.3 (K-Means / K-Means++): Both versions have been reviewed. The corrected version in final_report_draft.md has been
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
