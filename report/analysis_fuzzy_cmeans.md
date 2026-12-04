# Analysis: Fuzzy C-Means

This section summarises the Fuzzy C-Means experiments based on `results/fuzzy_cmeans.csv`, `results/summary.csv`,
`results/best_configs.csv` and the figures `fcm_c_m.png` and `fcm_init_tol.png`. Every parameter combination was run
with seeds 0–4 and reported as mean ± std. We used the same preprocessing and validation metrics as the rest of the
algorithms (see `analysis_dbscan_birch_clarans.md`, section 1).

## 1. Algorithm and implementation decisions (`src/fuzzy_cmeans.py`)

We implemented the original Fuzzy C-Means (FCM) algorithm from Bezdek (1981). Instead of assigning each point to a
single cluster, every observation $x_j$ gets a membership degree $u_{ij} \in [0, 1]$ for each cluster $i$ such that
$\sum_i u_{ij} = 1$. The algorithm minimises $J_m = \sum_i \sum_j u_{ij}^m \|x_j - v_i\|^2$ by alternating between
updating the cluster centers as weighted means ($v_i = \sum_j u_{ij}^m x_j / \sum_j u_{ij}^m$) and updating the
memberships ($u_{ij} = 1 / \sum_k (d_{ij} / d_{kj})^{2/(m-1)}$).

**Representation.** We ran standard FCM on the same numerical representation used for K-Means, where numerical
attributes are standardised and nominal attributes are one-hot encoded. This keeps the comparison across algorithms
consistent. Since the weighted-mean update only minimises $J_m$ exactly under squared Euclidean distance, we used
squared Euclidean distance throughout. As in K-Means, a cluster center on one-hot encoded columns represents a
vector of weighted category frequencies rather than an actual category.

**Implementation details.**
- The distance, center and membership updates are vectorised in NumPy, so each iteration runs in $O(n \cdot C \cdot d)$.
- Because a point lying directly on a center would produce $0^{-p}$ in the membership formula, squared distances are
  clipped at `1e-12`.
- To compute the shared external metrics and Silhouette, each point is assigned a hard label corresponding to its
  highest membership (`argmax`).
- In addition to the shared metrics, we recorded fuzzy validity indices that do not rely on class labels: the
  partition coefficient ($\text{PC} = \sum u^2 / n$, ranging from $1/C$ to $1$, where higher values mean crisper
  clusters), partition entropy (PE, lower is better), Xie–Beni index ($\text{XB} = J_m / (n \cdot \min_{i \neq k} \|v_i - v_k\|^2)$,
  lower is better) and `center_sep`, the smallest distance between any pair of centers, which we use to spot
  collapsed solutions (Section 3).

## 2. Parameters

| Parameter | Values | Meaning |
|---|---|---|
| C (`k`) | 2, 3, 4, 6, 8, 10 | number of clusters, same grid as K-Means |
| m | 1.1, 1.2, 1.3, 1.5, 2, 3 | fuzzy exponent; m → 1 is hard K-Means, large m makes memberships uniform |
| init | `membership`, `centers` | random U normalised per row (Bezdek) / C random points as initial centers |
| tol | 1e-3, 1e-5 | stop when max |U_t − U_{t−1}| < tol |
| max_iter | 300 | safety limit |

Evaluating the full grid ($6 \times 6 \times 2 \times 2 \times 5$ seeds) gave 720 runs per data set and took about
7 minutes in total.

## 3. Main finding: the centers collapse in high dimensions

On kr-vs-kp (73 dimensions after one-hot encoding) and horse-colic (62 dimensions), the standard choice $m = 2$—and
frequently even $m = 1.5$—causes **all C centers to collapse onto the global data mean**, leaving every point with
uniform membership $u_{ij} = 1/C$ ($\text{PC} = 1/C$ and `center_sep` $\approx 0$, as seen in the right column of
`fcm_c_m.png`). In contrast, none of the configurations collapsed on satimage (36 standardised dimensions).

| % of settings with collapsed centers | m=1.1 | 1.2 | 1.3 | 1.5 | 2 | 3 |
|---|---|---|---|---|---|---|
| satimage | 0 | 0 | 0 | 0 | 0 | 0 |
| kr-vs-kp | 0 | 0 | 17 | 54 | 63 | 71 |
| horse-colic | 0 | 0 | 54 | 54 | 67 | 79 |

(Percentages are averaged over C, `init` and `tol`; the remaining non-collapsed runs at $m \ge 1.5$ were simply
stopped early by `tol=1e-3` on their way to the mean, with `center_sep` < 0.06.)

This behaviour is documented in the FCM literature (Winkler, Klawonn & Kruse, 2011): as dimensionality grows, the
distances from a sample to different centers concentrate around similar values, pushing the ratios $d_{ij} / d_{kj}$
towards 1. As a result, memberships flatten out and all centers drift to the dataset mean. Increasing $m$ accelerates
this effect because the exponent $2/(m-1)$ shrinks. Consequently, only values of $m$ close to 1 ($\le 1.2$ for all
$C$, and $\le 1.3$ for small $C$) avoid collapse on the one-hot datasets, at which point FCM behaves almost like hard
K-Means ($\text{PC} > 0.8$).

**Consequence for the evaluation.** Even when a run collapses, taking the `argmax` of nearly identical memberships
still yields hard labels—on horse-colic these collapsed runs happen to produce a stable ARI $\approx 0.114$ that beats
the non-collapsed ones. Since those labels reflect floating-point rounding noise rather than real clusters,
`summary.py` filters out any setting with $\text{PC} - 1/C < 10^{-3}$ from `best_configs.csv`. Partially collapsed
runs (where only some centers merge, such as horse-colic at $C=3, m=1.3$ where two of the three centers coincide) are
retained, though they effectively behave as solutions with fewer clusters.

## 4. Choice of C and m — Figure `fcm_c_m.png`

On **satimage**, ARI reaches its peak at $C = 6$ ($\approx 0.53$ for every $m \le 2$), matching the six true classes.
Without using class labels, both Silhouette (0.437) and Xie–Beni reach their optimum at $C = 3$ across all $m$,
agreeing with the $k = 3$ choice from our K-Means elbow/silhouette analysis. This confirms that the internal indices
detect three well-separated groups while the six classes subdivide some of them. Because PC and PE decrease
monotonically as $C$ increases, we only used them to compare $m$ at fixed $C$ and to flag collapsed runs, not to pick
$C$. Varying $m$ up to 2 barely affects ARI, whereas at $m = 3$ the centers pull closer together (`center_sep` drops),
Silhouette declines and convergence takes 2–4× more iterations. We therefore selected **$C = 6, m = 2$** (ARI
$0.533 \pm 0.000$, Purity $0.742$) when optimising ARI, or $C = 3$ when relying on Silhouette/XB without labels.

On **kr-vs-kp**, every non-collapsed configuration obtains $\text{ARI} < 0.03$ and $\text{Silhouette} \approx 0.1$,
confirming again that the chess endgame classes do not align with Euclidean distance clusters in the one-hot space.
The highest ARI is at $C = 4, m = 1.1$ (0.029), while Xie–Beni favours $C = 3$.

On **horse-colic**, only runs with $m \le 1.3$ avoid full collapse. The best non-degenerate results are $C = 2, m = 1.3$
(ARI 0.085) and $C = 3, m = 1.3$ (ARI 0.108, partially collapsed), while Silhouette peaks at $C = 2, m = 1.1$ (0.134).

These results show that the same parameters cannot be reused across all three data sets: the textbook default $m = 2$
works well on satimage but causes collapse on both high-dimensional one-hot data sets, so $m$ must be tuned per
dataset.

## 5. Initialisation and stopping criterion — Figure `fcm_init_tol.png`

Both initialisation strategies converge to essentially the same objective $J_m$ and ARI (for example, 0.53 on satimage
at $C = 6$ for both). The standard deviation across the five seeds is close to zero in most configurations, showing
that FCM is far less sensitive to random initialisation than K-Means because soft memberships smooth the objective
surface and eliminate many poor local minima. Random `membership` initialisation takes more iterations on satimage
(e.g. 253 vs 150 at $m = 3$), since uniform random rows initially place all centers near the data mean.

Reducing the stopping threshold to `tol=1e-3` roughly cuts the iteration count and runtime in half compared to `1e-5`,
without changing ARI for $m \le 2$. However, at $m = 3$ on satimage it stops slightly too early (ARI 0.504 vs 0.515 with
`centers`), and on the high-dimensional datasets it masks center collapse by halting before the centers fully merge.
For this reason, we selected **`tol=1e-5`** as our final stopping criterion. Across $m$, the number of iterations grows
with $m$ on satimage (as the objective flattens), whereas on kr-vs-kp and horse-colic it peaks around $m = 1.3$–$1.5$
just before the clusters collapse.

## 6. Comparison with K-Means and computational cost

Best configuration by ARI (mean over seeds):

| Data set | K-Means | K-Means++ | FCM |
|---|---|---|---|
| satimage | 0.530 (k=6) | 0.506 (k=6) | 0.533 (C=6, m=2) |
| kr-vs-kp | 0.028 (k=4) | 0.030 (k=4) | 0.029 (C=4, m=1.1) |
| horse-colic | 0.055 (k=6) | 0.046 (k=10) | 0.108 (C=3, m=1.3, partially collapsed) / 0.085 (C=2, m=1.3) |

On satimage, FCM matches K-Means in clustering quality while showing better seed stability (std 0.000 vs 0.001 for
K-Means and 0.053 for K-Means++ at $k=6$). Beyond hard labels, the membership matrix provides useful extra insight,
as samples with low maximum membership indicate boundary cases lying between clusters.

In terms of computational cost, one iteration of FCM takes $O(n \cdot C \cdot d)$ operations like K-Means, though
every sample contributes to every center update and convergence requires more iterations (an average of 53 iterations
on satimage at $C=6, m=2$ across `init` and `tol`, compared with 32 for K-Means at $k=6$). Because our FCM code is
vectorised in NumPy, a run at $C=6$ on satimage takes 0.05–0.1 s in the grid experiments, compared with 0.7 s for our
non-vectorised Python loop in K-Means (the same-machine benchmark is reported in `analysis_comparison.md`, section 2).
As expected, runtime grows approximately linearly with $C$ (on satimage at $m=1.1$, from 0.014 s at $C=2$ to 0.24 s
at $C=10$) and with the number of samples $n$ (median across the grid: $\approx 4\text{ ms}$ on horse-colic vs
$\approx 0.05\text{ s}$ on satimage).

## 7. Limitations

- Because it uses squared Euclidean distance, standard FCM assumes compact, spherical clusters of similar size, just
  like K-Means.
- High-dimensional collapse makes the standard $m = 2$ setting unusable on our one-hot encoded datasets, and lowering
  $m$ to 1.1–1.3 leaves the memberships nearly crisp.
- On nominal features, centers represent weighted category frequencies rather than valid categories; a fuzzy extension
  for mixed data (such as fuzzy k-prototypes) would fit horse-colic and kr-vs-kp better.
- The number of clusters $C$ must be chosen beforehand, and internal fuzzy indices such as PC and PE are biased toward
  small $C$.

## References

- Bezdek, J. C. (1981). *Pattern Recognition with Fuzzy Objective Function Algorithms*. Plenum, New York.
- Winkler, R., Klawonn, F., & Kruse, R. (2011). Fuzzy C-Means in High Dimensional Spaces. *International Journal of
  Fuzzy System Applications*, 1(1), 1–16.
- Xie, X. L., & Beni, G. (1991). A validity measure for fuzzy clustering. *IEEE TPAMI*, 13(8), 841–847.
