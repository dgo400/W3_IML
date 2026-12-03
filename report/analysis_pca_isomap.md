# Analysis: PCA, clustering on reduced data and visualisation with PCA and Isomap

Draft text for the report (Work 3). Numbers come from `results/pca_summary.csv`, `results/pca_clarans.csv`,
`results/pca_clarans_summary.csv` and the console output of `src/pca.py`. Figures are in `results/figures/`.
Same preprocessing as the clustering part (standardised numerical attributes, one-hot nominal attributes, see
`analysis_dbscan_birch_clarans.md`, section 1).

## 1. Our PCA (`src/pca.py`)

### 1.1 Setup
The `PCA` class follows steps 1–9 of the statement using only NumPy:
1. Read the .arff file, drop the class and preprocess it into an n × d matrix.
2. Plot two selected original attributes (`pca_original_data.png`).
3. Mean vector μ.
4. Covariance matrix Σ = (X − μ)ᵀ(X − μ) / (n − 1), d × d.
5. Eigenvalues and eigenvectors with `numpy.linalg.eigh`. Σ is symmetric, so `eigh` is the right routine: it
   returns real eigenvalues and orthonormal eigenvectors. `eig` can return tiny imaginary parts.
6. Sort by decreasing eigenvalue and keep the k largest. **k is the smallest number of components that keeps
   90 % of the variance** (`VARIANCE_TO_KEEP`), read from the cumulative explained variance
   (`pca_explained_variance.png`). The sign of each eigenvector is arbitrary, so we make its largest coefficient
   positive, which keeps the plots reproducible.
7. Project: Z = (X − μ) W, with W the d × k matrix of eigenvectors.
8. Plot the first two components (`pca_subspace.png`).
9. Reconstruct X̂ = Z Wᵀ + μ and report the reconstruction error.

All the intermediate matrices are printed in the console (summarised by NumPy when they are large).

**Validation.** On the three data sets our eigenvalues match sklearn's PCA to within 5·10⁻¹⁵, and every
component has |cos| = 1.000000 with sklearn's (equal up to sign).

**Step 2 (original data).** satimage: red (a18) and near-infrared (a20) bands of the central pixel. These are the
classic bands to tell vegetation from soil. kr-vs-kp: every attribute is binary, so we plot the two most balanced
ones (`bkxbq`, `cntxt`) with jitter. The plot shows 4 blobs with both classes mixed, which is why a pair of
original attributes is useless for this data set. horse-colic: two numerical clinical measures (`pulse`,
`packed_cell_volume`).

### 1.2 Results

| Data set | n | d (encoded) | zero eigenvalues | k (90 %) | variance with 2 PCs | relative reconstruction error |
|---|---|---|---|---|---|---|
| satimage | 6,435 | 36 | 0 | **4** | 85.2 % | 7.9 % |
| kr-vs-kp | 3,196 | 73 | 36 | **20** | 25.2 % | 9.7 % |
| horse-colic | 368 | 62 | 15 | **26** | 25.2 % | 9.9 % |

(relative error = ‖X − X̂‖² / ‖X − μ‖², which is 1 − variance kept.)

**Can we reduce the dimensionality? Yes, but by very different amounts.**
- **satimage: 36 → 4 features** (−89 %) keeping 92.1 % of the variance, and the first two components alone keep
  85.2 %. The 36 attributes are 9 pixels × 4 spectral bands, and neighbouring pixels are highly correlated (the
  covariance matrix has many entries > 0.8). The loadings are easy to interpret: PC1 has equal weights (≈ 0.2) on
  the visible bands of all pixels (overall brightness), and PC2 on the near-infrared band (a16, a20, a24, a32…).
  So the PCA plane is essentially the red vs near-infrared plot of step 2, averaged over the 9 pixels, which is
  why both figures look alike.
- **kr-vs-kp: 73 → 20.** The one-hot encoding creates exact linear dependencies: the dummies of one attribute
  always sum to 1, so each of the 36 attributes adds one zero eigenvalue. The real rank is 37, so the reduction
  is 37 → 20 effective dimensions. The variance is spread out (the first PC has only 13.9 %), and PC1 is almost
  only the attribute `cntxt`, which splits the data into the two blocks seen in the plots.
- **horse-colic: 62 → 26** (rank 47, 15 nominal attributes). PC1 is dominated by the numerical attributes
  `pulse`, `packed_cell_volume` and `respiratory_rate`, and PC2 by `total_protein` and `nasogastric_reflux_PH`.
  After standardisation a numerical attribute has variance 1, while a one-hot column has at most 0.25
  (p(1 − p)), so **PCA on this encoding is driven by the numerical attributes**.

**Reconstruction of encoded categorical data (step 9).** The reconstructed one-hot columns are no longer 0/1:
13.3 % (kr-vs-kp) and 20.1 % (horse-colic) of them fall outside [−0.05, 1.05], negative values and values
above 1 included. They can't be read as probabilities or categories directly. If we decode each attribute as
the dummy with the largest reconstructed value, the right category is recovered for 99.0 % (kr-vs-kp) and 96.7 %
(horse-colic) of the values. The information is mostly kept, but only through this argmax decoding. PCA also
treats the dummies as continuous, independent directions, so a principal component mixes categories of
different attributes into linear combinations that have no categorical meaning.

## 2. Clustering on PCA-reduced data (`src/pca_clarans.py`)

### 2.1 Which "best" algorithm and why
We use **CLARANS**, chosen by **clustering quality (ARI)**: among the algorithms allowed here (K-Means,
K-Means++, CLARANS) it has the best mean ARI on the three data sets (`summary.csv`: satimage 0.536 vs
0.530/0.506, horse-colic 0.159 vs 0.055/0.046, kr-vs-kp 0.033 vs 0.028/0.030, with the final CLARANS setting
numlocal=2, maxneighbor=1000). FCM is not in the list of the statement, and it would not change the choice (ARI
0.533, 0.108 and 0.029). Under the other criteria:
- **Computational efficiency:** K-Means++ would win (on the same machine, satimage k=6: 0.06 s vs 0.45 s
  for K-Means and 2.4 s for CLARANS, see `analysis_comparison.md`, section 2).
- **Stability across seeds:** K-Means and CLARANS are close, and K-Means++ is the least stable on satimage at k=6.
- **Interpretability:** CLARANS's centers are real data points (medoids), which is easier to explain than a mean
  of one-hot columns.

Parameters: k with the best ARI for each data set (satimage 6, kr-vs-kp 2, horse-colic 4) and the more thorough
search (numlocal = 2, maxneighbor = 1000), 5 seeds. It runs on the original data and on the first 2, 3, 5, 10 and
20 PCs plus the 90 % k. All the metrics are computed on the original data (so Silhouette and Davies–Bouldin are
comparable across reductions). Three extra measures:
- `ARI_vs_original`: ARI between the reduced-data labels and the original-data labels with the same seed.
- `seed_agreement` (stability): mean ARI between the labels of every pair of seeds.
- time = PCA time + CLARANS time.

### 2.2 Results — Figure `pca_clarans.png`

| Data set | Data | ARI | Silhouette | ARI vs original | Stability | Time (s) |
|---|---|---|---|---|---|---|
| satimage | original (d=36) | 0.536 ± 0.004 | 0.348 | 1 | 0.862 | 1.45 |
| | 2 PCs (85 %) | 0.525 ± 0.000 | 0.348 | 0.854 | **0.967** | 1.44 |
| | 3 PCs (90 %) | **0.538 ± 0.003** | 0.351 | 0.883 | 0.956 | 1.33 |
| | 4 PCs (92 %, chosen k) | 0.537 ± 0.004 | 0.350 | 0.885 | 0.901 | 1.40 |
| kr-vs-kp | original (d=73) | **0.033 ± 0.008** | 0.093 | 1 | 0.602 | 0.84 |
| | 2 PCs (25 %) | 0.001 ± 0.000 | 0.114 | 0.012 | 0.988 | **0.31** |
| | 20 PCs (90 %, chosen k) | 0.014 ± 0.018 | 0.099 | 0.244 | 0.197 | 0.48 |
| horse-colic | original (d=62) | **0.159 ± 0.005** | 0.052 | 1 | 0.929 | 0.12 |
| | 2 PCs (25 %) | 0.054 ± 0.002 | 0.061 | 0.373 | 0.980 | 0.08 |
| | 10 PCs (64 %) | 0.135 ± 0.062 | 0.053 | 0.428 | 0.783 | 0.08 |
| | 26 PCs (90 %, chosen k) | 0.089 ± 0.001 | 0.049 | 0.434 | 0.932 | 0.10 |

**Do we get similar clusters?**
- **satimage: yes.** With 3–4 PCs the ARI equals the original one (0.537 vs 0.536), and the partitions agree with
  the original ones at ARI ≈ 0.88. Two different seeds on the original data agree only at 0.86, so the reduced
  data gives partitions as close to the original as the original runs are to each other. Discarding the 8 % of
  variance in the small components removes noise without removing structure.
- **kr-vs-kp: no.** With few PCs CLARANS splits the data along PC1 (the `cntxt` attribute): the two halves are
  very stable (stability 0.99) and have a better Silhouette (0.114 vs 0.093), but they are unrelated to the class
  (ARI 0.001) and to the original partition (ARI vs original 0.01). On the original data CLARANS splits along other
  attributes (PC2 direction, `blxwp`/`bkxcr`, see `clusters_kr-vs-kp.png`). The class depends on combinations of
  many attributes, and PCA keeps the directions of largest variance, not the ones that matter for the class.
- **horse-colic: no.** Every reduction lowers the ARI (0.159 → 0.03–0.135) and the partitions agree with the
  original only at ARI ≈ 0.35–0.43. The class signal is partly in the nominal attributes, which PCA under-weights
  (section 1.2).

**Is there a reduction in time?** Only a small one, because d is not the main cost of our CLARANS. Each neighbour
evaluation computes the distances to one candidate medoid (O(n·d)) and then copies and takes the row minimum of
the n × k distance matrix (O(n·k)). Measured on satimage, one evaluation goes from 185 µs (d = 36) to 142 µs
(d = 2), only 23 % less, because the n × k part and the per-call overhead don't depend on d. On top of that,
with 2 PCs CLARANS accepts slightly more swaps (64 vs 58), so it evaluates more neighbours, and the total time
stays at about 1.4 s. On kr-vs-kp, where d = 73 is larger, the time drops from 0.84 s to 0.30 s with 2–3 PCs
(2.8×). Computing our PCA itself costs ≈ 1 ms.

**Stability.** Reducing to very few components makes CLARANS much more stable (satimage 0.86 → 0.97, kr-vs-kp
0.60 → 0.99, horse-colic 0.93 → 0.98), probably because in 2–3 dimensions there are fewer competing local
minima. On kr-vs-kp
and horse-colic that stability comes from a partition that is easy to find but uninformative.

**Conclusion by criterion.** Quality: PCA helps only on satimage, with 3–4 PCs (and slightly). Efficiency: a small
gain, larger when d is large. Stability: clearly better with few PCs. Interpretability: better on satimage, where
PC1/PC2 are brightness/near-infrared, but worse for the one-hot data sets, where a PC is a mix of dummies.

## 3. Visualisation with PCA and Isomap (`src/visualize.py`)

### 3.1 Setup
- **PCA:** our implementation, first two components.
- **Isomap:** sklearn `Isomap(n_neighbors=10, n_components=2)` on the same preprocessed data. Isomap builds the
  k-nearest-neighbour graph, approximates geodesic distances by shortest paths on that graph and embeds them with
  classical MDS.
- **`n_neighbors`:** we tested 5, 10 and 30 (`isomap_neighbors.png`). With 5, the kr-vs-kp graph splits into
  3 connected components (sklearn warns and joins them artificially), so 10 is the smallest value that gives a
  connected graph on every data set.
- **Figures:** `clusters_<dataset>.png` shows, for each embedding, the known classes, CLARANS on the original data
  and CLARANS on the PCA-reduced data (90 % k), all with seed 0.

### 3.2 What the plots show
**satimage.**
- **PCA:** cotton crop (class 2) forms a separate arm with high PC2 (near-infrared, i.e. vegetation), and red soil
  (class 1) a separate band. The three grey-soil classes (3 grey, 4 damp grey, 7 very damp grey) lie on a single
  continuum along PC1 (brightness), with class 4 in between and overlapping both neighbours.
- **Isomap:** keeps the same global picture but "unrolls" it. Red soil becomes a clearly separate strand, cotton
  crop spreads out more, and the grey soils still form one line ordered 3 → 4 → 7. Both methods agree that
  classes 3/4/7 are a gradient of humidity rather than separate groups, so class 4 is hard to separate for any
  distance-based algorithm.
- **Clusters:** CLARANS reproduces classes 1 and 2 well and cuts the grey-soil continuum into pieces at different
  positions than the class borders. The clusters on the original and on the reduced data are visually almost
  identical (ARI vs original 0.885).

**kr-vs-kp.** PCA shows two blocks (`cntxt` = t/f) with both classes mixed inside each. Isomap shows a similar
block structure plus some extra substructure, and its shape changes a lot with `n_neighbors` (a graph on binary
data has many ties in the distances). Neither embedding separates the classes, which agrees with ARI ≈ 0 for every
algorithm. The clustering plots make the difference of section 2.2 visible: on the original data CLARANS splits
top/bottom (PC2), and on the reduced data left/right (PC1).

**horse-colic.** Both embeddings show a large overlapping cloud. The non-surgical cases (`no`) concentrate at low PC1
(lower pulse and packed cell volume, i.e. less severe cases), and a few outliers stand out along PC2. With few
points (368), Isomap with 5 neighbours gives a scattered layout, while with 30 neighbours it looks like PCA.

### 3.3 PCA vs Isomap
- **Similarities:** on these data sets both give the same global structure (the same groups and gradients), and
  neither separates classes that overlap in the original space.
- **Differences:**
  - PCA is linear: its axes have a meaning (loadings), and our PCA can reconstruct the data and project new
    points. Isomap is non-linear: it follows curved structures (the unrolled satimage arms), but its axes have no
    direct meaning, and it depends on `n_neighbors` and on the graph being connected.
  - With many neighbours the geodesic distances tend to the Euclidean ones and Isomap tends to classical MDS,
    which is equivalent to PCA. That's why horse-colic with 30 neighbours looks like PCA.
- **Cost:** our PCA takes ≈ 1 ms on every data set (d × d eigenproblem). Isomap takes 6.3 s on satimage, 1.6 s on
  kr-vs-kp and 0.02 s on horse-colic: it needs the n × n geodesic distance matrix (≈ 330 MB for satimage) and
  shortest paths on the graph, so it grows roughly with n².
- **Which gives more insight?** For satimage PCA is enough and easier to interpret (2 PCs = 85 % of the variance,
  with a physical meaning). Isomap adds a clearer view of the separation of red soil and of the grey-soil gradient.
  For the one-hot data sets neither shows class structure. PCA at least explains why (PC1 = a single attribute).

## References
- Pearson, K. (1901). On lines and planes of closest fit to systems of points in space. *Philosophical Magazine*,
  2(11), 559–572.
- Tenenbaum, J. B., de Silva, V., & Langford, J. C. (2000). A global geometric framework for nonlinear
  dimensionality reduction. *Science*, 290(5500), 2319–2323.
- scikit-learn Isomap: https://scikit-learn.org/stable/modules/generated/sklearn.manifold.Isomap.html
