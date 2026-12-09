# ATDC common specification — version 1.0

ATDC (A Toolkit for Density Clustering) is one specification with two
implementations: the Python package (`ATDC-py`) and the R package (`ATDC-r`).
This file is the single reference for both. It is kept **byte-identical** in
the two repositories and is installed with each package, together with the
message table `messages.json` (`src/atdc/spec/` in ATDC-py, `inst/spec/` in
ATDC-r); the conformance data are identical files in the test directories
(`tests/conformance/` and `tests/testthat/conformance/`). Neither package is
a port of the other; where the two languages would otherwise have to guess,
this text fixes the answer.

Version 1.0 supersedes the Phase A draft 0.1 and its section 17 (kept in the
`ATDC-experiments` repository as a record). The differences are listed in
appendix A.

## 0. What this is and what is not new

ATDC estimates the **density cluster tree** of a data set from a uniform
subsample and gives the tools to read it: which density peaks exist, how
prominent each is, at which pass two groups join, and how the partition
changes when the prominence threshold moves.

None of the ingredients is new, and neither package may say otherwise:

* the tree is the 0-dimensional superlevel persistence of a kNN log-density
  on a neighbourhood graph, and the partition rule is that of ToMATo
  (Chazal, Guibas, Oudot, Skraba 2013);
* computing the density of a subsample against all rows is the idea of
  DBSCAN++ (Jang & Jiang 2019);
* a prominence of a log-density is a density ratio (DPA, d'Errico et al.
  2021; densityCut, Ding et al. 2016);
* the intrinsic dimension is the estimator of Levina & Bickel (2005) with the
  averaging of MacKay & Ghahramani (2005);
* the number of principal components is chosen by parallel analysis (Horn
  1965; Buja & Eyuboglu 1992; Glorfeld 1995) or by the evidence of
  probabilistic PCA (Minka 2000);
* the reference threshold applies the idea of the gap statistic (Tibshirani,
  Walther, Hastie 2001) and of SigClust (Liu et al. 2008) to prominences;
* the stability path is resampling stability (Ben-Hur et al. 2002; Hennig
  2007).

What the software adds is the combination: the same analysis in R and in
Python, fast on large tables, with the tree, the prominence path, the
diagnostics and the stated limits in one place.

## 1. Notation and pipeline

`X`: the n × d input. `F`: the n × p **feature matrix**, i.e. the matrix in
which all distances are measured (`F = X` unless a preprocessing step is
requested). `V`: the m **vertices**, a subset of the rows. `K`: neighbours
for the density. `k_graph`: neighbours for the graph. `f(v)`: estimated
log-density of vertex v. `τ`: a prominence threshold.

```
X ──(standardize)──(pca)──► F ──► vertices V ──► density f on V (against all rows of F)
  ──► kNN graph on V ──► merge tree ──► threshold τ ──► clusters of vertices ──► labels of rows
```

Indices in this document are 1-based. R uses 1-based indices everywhere.
Python uses 0-based indices in memory (rows, vertices, peaks, cluster
labels); **exported files are 1-based in both languages** and therefore
identical.

## 2. Input

* `X` is a real matrix with n ≥ 20 rows (observations) and d ≥ 1 columns. A
  data frame with only numeric columns is accepted and converted. A vector
  (one-dimensional array) is an error: the caller must say whether it is one
  column or one row.
* Missing, NaN or infinite values: **error**. There is no imputation.
* Fewer than 20 rows: error (`too_few_rows`).
* Constant columns are allowed (they do not change distances).
* Duplicate rows are allowed (section 6.4).
* The distance is Euclidean in the feature matrix. Nothing is rescaled unless
  `standardize` is set (section 4).

## 3. Parameters

The argument names are **the same in both languages**; only the seed follows
the convention of each (`random_state` in Python, `seed` in R).

| Argument | Meaning | Default |
|---|---|---|
| `n_neighbors` | K, neighbours for the density estimate | `min(100, max(10, floor(n / 20)))` |
| `n_vertices` | m, number of vertices | `min(n, 4000)` |
| `n_graph_neighbors` | k_graph, neighbours for the vertex graph | 10 |
| `dim` | dimension in the density formula: `"auto"`, `"ambient"` or a positive number | `"auto"` |
| `threshold` | prominence threshold of the reported partition: `"noise_floor"`, `"reference"` or a positive number | `"noise_floor"` |
| `n_clusters` | alternative to `threshold`: number of clusters of the reported partition | none |
| `pca` | `"none"`, `"parallel"`, `"mle"` or `"manual"` | `"none"` |
| `n_components` | number of principal components; required with and only allowed with `pca = "manual"` | none |
| `standardize` | divide every column by its standard deviation before anything else | false |
| `n_permutations` | null draws of the parallel analysis | 20 |
| `n_reference` | reference samples for `threshold = "reference"` | 10 |
| `vertices` | explicit vertex rows (overrides `n_vertices` and the random draw) | none |
| `random_state` / `seed` | integer seed (section 15) | none |

Rules:

* `n_neighbors`: integer with 2 ≤ K ≤ n − 1, otherwise error
  (`bad_n_neighbors`).
* `n_vertices`: integer ≥ `min(n_graph_neighbors + 2, n)`, otherwise error;
  a value above n means n.
* `n_graph_neighbors`: integer ≥ 1; the graph uses `min(k_graph, m − 1)`.
* `threshold` given as a number must be positive and finite. A non-default
  `threshold` together with `n_clusters`: error (`threshold_and_n_clusters`).
* `pca = "manual"` without `n_components`: error. `n_components` with any
  other mode: error (`n_components_not_allowed`); there is no silent
  precedence.
* `vertices`: distinct row indices; at least `min(n_graph_neighbors + 2, n)`
  of them; they are used in increasing order.

## 4. Preprocessing: standardising and principal components

Preprocessing is **never applied unless requested**: with the defaults
(`pca = "none"`, `standardize = false`) the feature matrix is `X` itself.

### 4.1 Centring and standardising

`μ_j`: mean of column j. With `standardize`, `s_j` is the standard deviation
of column j (denominator n − 1); otherwise `s_j = 1`. A constant column
(largest entry equal to the smallest) is given `s_j = 1`, so that it stays
at zero, and the note `constant_columns` is recorded. `Z = (X − μ) / s`.

With `pca = "none"`: `F = Z` if `standardize`, else `F = X`.

Standardising is a modelling decision and not a safe default: when the
columns that carry structure have the larger variance, giving every column
the same variance removes exactly the advantage that makes the structure
visible (measured: adjusted Rand index 0.78 → 0.08 for three clusters in
twenty dimensions; `ATDC-experiments`, high-dimension report, section 2).

### 4.2 Decomposition

`S = ZᵀZ / (n − 1)`. Its eigenvalues `λ_1 ≥ λ_2 ≥ …` and unit eigenvectors
`v_1, v_2, …` are computed from the symmetric eigen-decomposition of `S`
(d ≤ n) or, for d > n, of `ZZᵀ / (n − 1)` (`v_k = Zᵀu_k / sqrt((n − 1) λ_k)`).
Eigenvalues not larger than `1e-12 · λ_1` are zero; the **rank** r is the
number of non-zero eigenvalues (r ≤ min(n − 1, d)).

Sign: every eigenvector is multiplied by ±1 so that its entry of largest
absolute value is positive (the first such entry on ties). Scores:
`T = Z · [v_1 … v_q]`, and `F = T`. Recorded for every component:
`eigenvalue`, `explained_variance_ratio = λ_k / Σ_j λ_j`, and its cumulative
sum.

### 4.3 `pca = "manual"`

`q = n_components`, an integer with 1 ≤ q ≤ r; otherwise error
(`bad_n_components`).

### 4.4 `pca = "parallel"` — parallel analysis

The version implemented is the permutation form (Buja & Eyuboglu 1992) with
the 95 % quantile (Glorfeld 1995) and sequential retention, on the same
matrix that is decomposed (the covariance matrix of the columns by default,
the correlation matrix with `standardize`):

1. For b = 1 … B (`n_permutations`): permute the entries of every column of
   `Z` by an independent uniform random permutation of the n rows; compute the
   eigenvalues `λ^(b)_1 ≥ λ^(b)_2 ≥ …` of the covariance matrix of the
   permuted matrix as in 4.2.
2. `t_k` = the 0.95 quantile of `λ^(1)_k, …, λ^(B)_k` (linear interpolation
   between order statistics: R `quantile(type = 7)`, NumPy `quantile`
   default).
3. `q` = the largest k such that `λ_j > t_j` for **all** j ≤ k (0 if
   `λ_1 ≤ t_1`).

`q = 0` is a failed selection (section 4.6).

**Null model.** Permuting the columns independently keeps the distribution
(and the variance) of every column and removes every dependence between
columns. The null hypothesis is therefore "the columns are independent";
a component is retained when it has more variance than independent columns
with the same marginal distributions would give to the component of the same
rank. What follows from this definition and must be in the documentation:

* It detects **dependence between columns**, not variance. Structure that
  lives in single columns which are uncorrelated with all the others is not
  retained. Input whose columns are already uncorrelated — for instance
  principal component scores computed elsewhere — gives q = 0.
* After a dominant first component the rule is conservative: the permuted
  data spread the variance of that component over all ranks, which raises
  the thresholds of the following ones (Turner 1998). A second signal
  direction of moderate variance can be lost.
* On the covariance scale (the default) the null eigenvalue of rank k is
  close to the k-th largest column variance. When the columns have unequal
  variances the rule is therefore conservative beyond the first component.
  With `standardize` it is the classical form on the correlation matrix, in
  which every null eigenvalue is close to 1.
* The quantile is taken over B draws; with small n and B = 20 the selection
  can change with the seed. The seed and B are recorded.

### 4.5 `pca = "mle"` — evidence of probabilistic PCA (Minka 2000)

Model: `x = W z + μ + ε`, `z ∼ N(0, I_k)`, `ε ∼ N(0, v I_d)`, i.e. k
directions of larger variance plus **isotropic Gaussian noise**. For
k = 1 … d − 1 the Laplace approximation of the log evidence is (Minka 2000,
eq. 30; the same expression as scikit-learn's `PCA(n_components="mle")`):

```
ℓ(k) = log p(U) − (n/2) Σ_{i≤k} log λ_i − (n (d−k) / 2) log v̂ + ((m+k)/2) log(2π)
       − (1/2) log|A_z| − (k/2) log n

log p(U)  = −k log 2 + Σ_{i=1..k} [ lgamma((d−i+1)/2) − ((d−i+1)/2) log π ]
v̂         = ( Σ_{j>k} λ_j ) / (d − k)
m         = d k − k (k+1) / 2
log|A_z|  = Σ_{i=1..k} Σ_{j=i+1..d} [ log(λ_i − λ_j) + log(1/λ̂_j − 1/λ̂_i) + log n ]
λ̂_j       = λ_j (j ≤ k),  v̂ (j > k)
```

`q` = the k with the largest ℓ(k) (the smallest such k on an exact tie).

Conditions. If one of them fails the selection has **failed** (section 4.6);
no number is returned:

* d ≥ 2;
* the covariance matrix has full rank, r = d (this needs n > d);
* the d eigenvalues are distinct.

By construction 1 ≤ q ≤ d − 1: the rule cannot answer "no component" or
"all components". If q = d − 1 the warning `pca_mle_boundary` is recorded:
the model found no isotropic noise subspace, and the reduction removes one
direction only. On data without such a subspace (structure in every
coordinate, or one Gaussian) the answer is not meaningful.

### 4.6 A selection that fails

`"parallel"` with q = 0, and `"mle"` when a condition of 4.5 does not hold.
The estimator (`fit`) stops with an **error** of class
`PCASelectionError` (Python) / `atdc_pca_selection_error` (R) that carries the
reason and the diagnostics of 4.7. The stand-alone function `pca_select`
returns the diagnostics object with `status = "failed"`, the reason, no
number of components and no scores, and signals a warning. In neither case is
a number of components made up, and the data are never passed on unreduced
under the name of a reduction.

### 4.7 What is recorded

`method`, `standardize`, `n_features_in` (d), `n_components` (q), `rank`,
`mean`, `scale`, `components` (d × q), `eigenvalues` (all r),
`explained_variance_ratio`, `cumulative_variance_ratio`, `status`
(`"ok"` / `"failed"`), `reason`; for `"parallel"`: `null_quantiles` (t_k),
`n_permutations`, `quantile` (0.95), the seed; for `"mle"`: `log_evidence`
(ℓ(1) … ℓ(d − 1)); the elapsed time. The scores are the feature matrix of
the fit and can be retrieved. The transformation is reusable:
`transform(new) = ((new − μ) / s) · [v_1 … v_q]`; `predict` (section 9.3)
applies it.

### 4.8 Limits that the documentation must state

* Neither parallel analysis nor the evidence of probabilistic PCA estimates
  the number of components that is best for recovering a density cluster
  tree. They answer their own questions (4.4, 4.5). The packages never call
  the selected number "optimal for clustering".
* Principal components keep directions of large variance. Cluster structure
  in directions of **small** variance is discarded by every mode, including
  `"manual"`. (Measured: when the noise coordinates have sixteen times the
  variance of the cluster scale, both automatic rules retain the noise
  directions and the tree of the reduced data does not contain the clusters.)
* A reduction changes the density that is estimated. The tree of the scores
  is the tree of the projected data.

## 5. Vertices

If m ≥ n every row is a vertex, in row order. Otherwise m distinct rows are
drawn uniformly without replacement by the language's generator and sorted
increasingly. The two languages do not share a generator; identical results
across languages are obtained by passing the same `vertices`. Every fitted
object stores the vertex rows, so any fit can be reproduced exactly in the
other language.

**Resolution statement**, printed by `summary` and in the report: a cluster
can only be found if clearly more than `k_graph` vertices fall into it; with
m vertices this needs a share of the rows of about `3 · k_graph / m` (0.75 %
at the defaults). Measured with `k_graph = 10`: 12 vertices suffice in two
dimensions, 15–20 are needed in five and 20–30 in ten. Smaller groups are
absorbed by a neighbour, silently and reproducibly; a stable partition is
not a complete one.

## 6. Density

### 6.1 Neighbours

For a vertex v, `r_j(v)` is the Euclidean distance in `F` from v to its j-th
nearest **other** row (the row of v itself is excluded; a different row with
the same coordinates is not). Neighbours are searched among **all** n rows.
The search is exact; an implementation may use a k-d tree or blocked matrix
products, which must give the same neighbours up to ties (argument
`algorithm`: `"auto"`, `"kd_tree"`, `"brute"`; it does not change results). The K-th distance
is computed from coordinate differences (not from the expanded squared
norm), so that it is accurate when the radius is small compared with the
norm of the rows.

### 6.2 Log-density

```
f(v) = digamma(K) − log(n − 1) − log V_D − D · log r_K(v),     V_D = π^(D/2) / Γ(D/2 + 1)
```

`D` is the value of `dim`: the number of columns of `F` (`"ambient"`), a
number given by the caller, or (`"auto"`) the intrinsic-dimension estimate of
6.3. If that estimate is not finite or below 1, the number of columns of `F`
is used and the warning `dim_fallback` is recorded.

For any D > 0, f is a decreasing function of `r_K`: which vertices are
peaks, which peak merges into which and in what order, and every partition
obtained by keeping the j most prominent peaks are **the same for every D**.
D sets the unit of heights and prominences. With the true local dimension the
standard error of f(v) is `sqrt(trigamma(K))` in any dimension; with the
number of columns of data that lie near a lower-dimensional set it is larger
by the factor d / D, and so is every prominence. f is a biased estimate (an
average over a ball of radius r_K); trees for different K are different
estimates, not refinements of one another.

### 6.3 Intrinsic dimension

```
D̂ = 1 / mean_v [ (1 / (K − 1)) · Σ_{j=1..K−1} log( r_K(v) / r_j(v) ) ]
```

over the vertices, with the distances of 6.1 (terms with `r_j = 0` are
skipped and the divisor is the number of terms kept; vertices whose sum is 0
or not finite are left out of the mean). It is computed **always**, whatever
`dim` is, and recorded with the method name and K. It is the dimension of
the feature matrix near the vertices at the scale of the K-neighbour ball; it
is neither the number of columns nor a property of the population.

### 6.4 Degenerate radii

If `r_K(v) = 0` (more than K rows coincide with v) the radius is replaced by
the smallest positive `r_K` among the vertices and the warning
`duplicates_capped` is recorded. If every radius is 0: error.

## 7. Graph

Undirected graph on the vertices: {u, v} is an edge if v is among the
`min(k_graph, m − 1)` nearest **other vertices** of u, or u among those of
v. Edge weight `w(u, v) = min(f(u), f(v))`.

Equal distances (duplicates, lattices) make the neighbour set ambiguous. The
specification does not fix the choice; results are guaranteed identical
across languages only for data without such ties, or when values and edges
are supplied to the low-level entry points (section 14). If the graph has
more than one connected component the note `graph_disconnected` is recorded
with their number; each component is a cluster at every threshold.

## 8. Merge tree

### 8.1 Order

Vertices are ranked by decreasing f, ties by increasing vertex index;
"higher" always means earlier in this order. Edges are processed by
decreasing weight; ties by the rank of the lower endpoint (higher first),
then by the rank of the higher endpoint (higher first).

### 8.2 Algorithm (reference; any implementation with the same output is valid)

Union–find over the vertices, each component remembering its highest vertex,
its **peak**. For each edge in order: if the endpoints are in different
components A and B with peaks a higher than b, record the **merge event**
`(dying = b, surviving = a, level = w, edge = (u, v))` and unite them (peak
a). Vertices that never die are the **roots**, one per connected component.

### 8.3 Peaks, saddles, prominence

* A **peak** is a vertex with no higher neighbour. Every root is a peak.
* The **saddle level** of a non-root peak p is the level of the event in
  which p dies; its **parent** is that event's surviving peak. Roots have
  saddle level −∞ and no parent.
* **Prominence** `prom(p) = f(p) − saddle(p)`; +∞ for roots. As f is a
  log-density, `exp(prom(p))` is the ratio between the density at the peak
  and at the pass that connects it to higher ground (`density_ratio`). The
  prominence of a parent is never smaller than that of its child.
* A vertex that is not a peak dies at its own level; these events are not
  part of the tree.
* `basin(v)`: follow from v the edge to its highest higher neighbour until a
  peak is reached.

Caveat wherever saddles are shown: the saddle level is the best pass **on
the graph of the m vertices** for the estimated density. The graph can lack a
vertex at the pass (level too low) and a long edge can jump a valley (level
too high), and the estimate is smoothed over the K-neighbour ball.

## 9. Partition

### 9.1 At a threshold

For τ > 0 replay the events of the non-root peaks in decreasing level (ties:
the order of 8.1) with a union–find over the peaks. For an event with saddle
edge (u, v): let A, B be the current clusters of basin(u) and basin(v), a
higher than b their highest peaks. If A ≠ B and `f(b) − level < τ`, B is
merged into A (ToMATo's rule). Then:

* the clusters correspond one-to-one to the roots and the peaks of
  prominence ≥ τ;
* a vertex has the cluster of its basin; a row has the cluster of its
  nearest vertex in `F` (ties by smaller vertex index);
* clusters are numbered 1 … k by **decreasing peak height** (ties by vertex
  index). No row is left unlabelled; there is no noise label.

Partitions for increasing τ are nested.

One consequence of the edge order of 8.1 is worth stating, because ToMATo
leaves it open. The weight of an edge is the value of its lower endpoint, so
all edges from one vertex to higher neighbours have the same weight. When the
component of a peak that is merged reaches, at one vertex, two clusters that
are both kept, it joins the cluster of the **higher of the two neighbours**
(the edge to it comes first). Another order gives the same peaks, the same
prominences and the same number of clusters, but can assign the rows of such
a merged peak to the other cluster. Implementations must use the order of
8.1; the conformance data contain this configuration.

### 9.2 A number of clusters

`n_clusters = k`: the partition at the largest τ that yields at least k
clusters, i.e. τ = the (k − number of roots)-th largest finite prominence.
Error if k is smaller than the number of roots (`n_clusters_below_roots`);
warning `n_clusters_unattainable` if k exceeds the number of peaks (all peaks
are then kept) or if prominences tie at the cut (more than k clusters).

### 9.3 New rows

`predict(new)`: apply the stored preprocessing (4.7) and give each new row
the cluster of its nearest vertex. This is an assignment; the tree is not
re-estimated.

## 10. Thresholds

### 10.1 Noise floor (`threshold = "noise_floor"`, the default)

`τ₀ = 3.5 · sqrt(2 · trigamma(K))` (0.50 for K = 100): 3.5 standard errors of
the difference of two independent kNN log-density estimates when `dim` is
the true local dimension. It is a rule of thumb, not a test: peak and saddle
are a maximum and a minimum over many vertices, the estimates share
neighbours, and many peaks are examined. It needs no extra computation and
no random numbers.

### 10.2 Reference floor (`threshold = "reference"`)

From about ten dimensions the peaks that arise from sampling alone have
prominences above τ₀ (one 20-dimensional Gaussian with 20 000 rows is split
in nine cases of ten). The reference floor measures how large such
prominences are for **one Gaussian of the same size and covariance**:

1. `γ_1 … γ_p`: the eigenvalues of the covariance matrix of `F` (if `F` is a
   matrix of principal component scores these are `λ_1 … λ_q`); zero
   eigenvalues are dropped.
2. For b = 1 … B (`n_reference`): draw an n-row matrix with independent
   columns, column j from `N(0, γ_j)` — a rotated sample of the Gaussian with
   the mean and covariance of `F`; the tree does not depend on the rotation.
   Fit it as the data: m vertices drawn uniformly, K, k_graph, and `dim`
   **fixed to the value D used for the data**. `g_b` = the largest finite
   prominence of that fit (0 if there is none).
3. `reference_floor = max_b g_b`; the threshold is
   `max(τ₀, reference_floor)`.

Recorded: the B values `g_b`, B, the seed, the elapsed time, the eigenvalues
used, and the name of the reference model (`"single Gaussian with the
covariance of the feature matrix"`). The cost is B additional fits.

What it is and is not, in the documentation of both packages:

* It is a calibration against **one** reference model. It is not a test with
  a stated level, and it is **not a guarantee for unimodal distributions in
  general**: a unimodal distribution with heavy tails, a skewed one or one
  with a flat top can have larger sampling peaks than a Gaussian of the same
  covariance.
* It does not improve resolution. It removes clusters that a population
  without structure also produces, including true ones whose prominence has
  sunk to that level.
* The noise floor and a threshold given as a number remain available.

### 10.3 Manual

A positive number is used as given; `n_clusters` as in 9.2. The fitted
object always records the numeric threshold in use and how it was obtained
(`"noise_floor"`, `"reference"`, `"manual"`, `"n_clusters"`).

## 11. Tables of the fitted tree

### 11.1 Peaks (the prominence path table)

One row per peak, sorted by decreasing prominence (roots first, by decreasing
height; ties by vertex index):

`peak` (rank in this table), `vertex`, `row` (data row of the vertex),
`height`, `saddle`, `prominence`, `density_ratio`, `parent` (peak rank of the
parent; missing for roots), `n_clusters` (number of clusters when the
threshold equals this prominence), `cluster` (cluster number of the peak in
the reported partition), `size_vertices`, `size_rows` (vertices in the basin
of the peak; rows whose nearest vertex lies in it).

### 11.2 Prominence path

The step function τ ↦ number of clusters: a table `threshold`, `n_clusters`
with one row per distinct finite prominence (increasing), the count being
the number of clusters for a threshold equal to that prominence, plus the
plot (section 16).

### 11.3 Cut table

For a list of cluster counts `k_1 > k_2 > …` (default: from the reported
number of clusters down to the number of roots, at most ten values): one row
per cluster of the finest cut, with its size in rows and its cluster number
in every coarser cut. Because the partitions are nested this shows which
clusters are united when the threshold is raised.

## 12. Diagnostics: the intrinsic dimension

`D̂` (6.3) is printed by `summary` and written to the report together with
the number of input columns and the number of feature columns; the three
are never to be confused. Messages (wording in `messages.json`):

* 5 < D̂ ≤ 10 — note `intrinsic_dim_moderate`: shallow clusters may be lost
  and peaks that come from sampling become more likely; consider
  `threshold = "reference"` and, if most directions are noise, a PCA mode.
* D̂ > 10 — warning `intrinsic_dim_high`: at this intrinsic dimension the
  density tree is not reliable (the noise floor does not cover sampling
  peaks, graph edges cross valleys); the partition should not be reported
  without the reference threshold and a comparison with a reduced
  representation.

The values 5 and 10 are **empirical guides** from simulations with 20 000
rows, K = 100 and m = 4 000 (the tree was accurate up to five dimensions,
the threshold failed from about ten, the graph from about twenty). They are
not universal constants, the estimate itself has an error, and a fit is
**never refused** because of them. Notes and warnings are recorded in the
fitted object separately from the results and are shown under their own
heading; warnings are also signalled through the language's warning
mechanism.

## 13. Stability under resampling (optional, kept from Phase A)

`stability_path`: B replicates (default 20). Replicate b draws
`ceil(fraction · n)` rows without replacement (default 0.8) and, in them,
vertices as in section 5; fits the tree in the **same feature matrix** with
the same K, k_graph and D; labels all n rows by nearest vertex. For each
threshold of a grid (default 25 values, geometric from τ₀ / 2 to the larger
of 2 τ₀ and the largest finite prominence of the fit, together with the
threshold in use): `n_clusters` of the original fit, `stability` = mean
adjusted Rand index over the pairs (b, b + 1 mod B), `count_mode` and
`count_agreement` = the most frequent number of clusters among the
replicates (the smallest on ties) and its share.

`stable_thresholds`: the grid values τ ≥ τ₀ whose partition has at least two
clusters and stability ≥ 0.8, finest first. The reported partition is never
replaced. 0.8 is a convention, not a test. A stable partition is not a
complete one (section 5), and with a PCA mode the stability is that of the
tree **given** the representation: the components are not re-selected in the
replicates. Choosing the number of components by stability is not part of
this specification.

`compare_labels(labels)`: adjusted Rand index (Hubert & Arabie 1985),
normalised mutual information (arithmetic normalisation) and the contingency
table between the reported partition and a partition supplied by the caller.
Agreement with another method is information, not the criterion of success:
k-means separates groups that no density valley separates and cuts through
regions of uniform density.

## 14. Low-level entry points

`merge_tree(values, edges)` builds the tree of sections 8–9 from vertex
values and an edge list; `cut_tree(tree, threshold)` returns the cluster of
every vertex; `pca_select(X, method, …)` runs section 4 alone;
`parallel_analysis(Z, permutations)` and `reference_floor(…, samples)` accept
the random objects explicitly. With these inputs fixed the two languages
agree as stated in section 18.

## 15. Random numbers and reproducibility

Random numbers are used in three places: the draw of the vertices, the
permutations of the parallel analysis and the reference samples (and in the
replicates of the optional stability path).

* Python: `random_state` is `None` or a non-negative integer. A
  `numpy.random.SeedSequence` is built from it; the stages use spawned
  children in the fixed order (vertices, parallel analysis, reference,
  stability). With `None` fresh entropy is used and **recorded**; passing the
  recorded value as `random_state` reproduces the fit.
* R: `seed` is `NULL` or an integer. With `NULL` one integer is drawn from
  the session generator (so `set.seed()` works as usual) and recorded.
  From the seed four stage seeds are derived; each stage runs under its own
  seed, and the state of the session generator is restored afterwards.
* A stage's random numbers do not depend on whether another stage runs: the
  vertices are the same with and without a PCA mode or a reference
  threshold.
* The same seed gives the same result within a language and version. It does
  **not** give the same vertices in the other language. Equality across
  languages is obtained by passing `vertices` (and, for tests, permutations
  and reference samples).

Every fitted object records what is needed to repeat it: all arguments, the
derived values (K, m, D, τ₀, the threshold), the seed, the vertex rows, the
package version and the specification version.

## 16. Plots

Static figures; both languages draw the same content with the same layout
rules, so that a figure from R and one from Python can stand next to each
other. Plot functions draw with the language's standard graphics (Matplotlib
axes are returned in Python; R draws on the current device and returns the
data of the figure invisibly) and never open a file by themselves.

* **Merge tree** (`plot_tree`). One vertical segment per displayed peak, from
  its height down to its saddle level, joined there by a horizontal segment
  to the line of its parent; roots extend to the bottom of the figure.
  Displayed: the peaks with prominence ≥ τ₀ (at most the 50 most prominent;
  the number left out is printed). Horizontal position: depth-first order
  from the highest root, the children of a peak in decreasing saddle level
  to its right — with this order no connector crosses a branch. Peaks kept
  at the threshold are coloured and labelled with their cluster number and
  size; the others are drawn thin and grey. Vertical axis: log-density.
* **Prominence path** (`plot_path`). Number of clusters against the
  threshold (step function, logarithmic threshold axis), with vertical lines
  at the noise floor, at the reference floor when it was computed, and at
  the threshold in use, and a rug of the peak prominences.
* **Clusters** (`plot_clusters`). Scatter plot of the rows coloured by
  cluster, the peaks marked. With two feature columns these are the axes.
  With more, the **display coordinates** are the first two principal
  components of the feature matrix, computed for display only, or
  coordinates supplied by the caller (`embedding`); the axis labels and the
  caption name the display coordinates and state the number of feature
  columns in which the clustering was done. At most 20 000 rows are drawn (a
  uniform sample; stated in the caption).
* **PCA** (`plot_pca`). Eigenvalues by rank (logarithmic axis) with the null
  quantiles (`"parallel"`) or the log evidence (`"mle"`) and the selected
  number.
* **Stability path** (`plot_stability`), when computed.

## 17. Summary and report

`summary` prints, under separate headings: data (rows, input columns,
feature columns); preprocessing (standardising, PCA mode, components kept
and the variance they explain); estimator (vertices, K, k_graph, distance,
`dim` and D̂); threshold (value, how obtained, noise floor, reference floor
with B and seed); clusters (number and sizes, number of peaks, number of
graph components); resolution (section 5); notes and warnings; how to
reproduce (seed, versions).

`report(dir)` writes, with the same names and columns in both languages
(numbers with ten significant digits, infinite values as `inf` / `-inf`,
missing values as empty fields):

| File | Content |
|---|---|
| `report.md`, `report.html` | the summary with the figures; the HTML file is self-contained |
| `parameters.json` | every argument and derived value, the seed, versions, timings, notes and warnings |
| `peaks.csv` | table 11.1 |
| `prominence_path.csv` | table 11.2 |
| `labels.csv` | `row`, `cluster` |
| `vertices.csv` | `vertex`, `row`, `radius`, `density`, `basin` (peak rank), `cluster` |
| `pca.csv` | `component`, `eigenvalue`, `explained_variance_ratio`, `cumulative_variance_ratio`, `null_quantile` / `log_evidence` (only with a PCA mode) |
| `merge_tree.png`, `prominence_path.png`, `clusters.png`, `pca.png` | the figures (`pca.png` only with a PCA mode) |
| `methods.md` | a Methods paragraph generated from `parameters.json`; it states what was computed and nothing else |

## 18. Agreement between the languages

* Given the same values and edge list: peaks, parents, events and labels are
  **identical**; levels and prominences agree to 1e-12.
* Given the same `X` and `vertices`, without distance ties: `r_K` to a
  relative 1e-10, f to an absolute 1e-9, `D̂` to a relative 1e-9; the graph
  is identical; the tree is identical unless two vertex densities differ by
  less than 1e-9, which the conformance data avoid.
* PCA: eigenvalues to a relative 1e-10; scores to an absolute
  `1e-8 · sqrt(λ_1)` when the retained eigenvalues are separated from one
  another and from λ_{q+1}; in general the **distances between rows in the
  feature matrix** agree to that tolerance when λ_q and λ_{q+1} are
  separated. The log evidence agrees to a relative 1e-9; the selected number
  is identical. With the same permutations the null quantiles agree to a
  relative 1e-10 and the selected number is identical.
* With the same reference samples (and every row a vertex) the reference
  floor agrees to 1e-9.
* With different random draws results agree statistically only: the adjusted
  Rand index between the two languages lies within the spread between
  replicates of one language.
* Cluster numbers follow 9.1 in both languages, so labels can be compared
  directly; tests nevertheless compare partitions (adjusted Rand index 1),
  not label vectors, wherever numbering could differ through ties.

The conformance data (`*.json` in the directories named at the top) contain inputs and expected
outputs for three layers: the tree on given values and edges (exact,
including hand-checked small graphs and a brute-force reference that shares
no code with either package); the pipeline on given data and vertices (the
tolerances above); and the behaviour (errors, warnings, default rules, file
and column names). Both packages test against the same files in continuous
integration. An expected value changes only with a new specification
version and a changelog entry.

## 19. Errors, warnings and notes

Codes; the wording is in `messages.json` and is the same in both languages.

| Code | Kind | Condition |
|---|---|---|
| `not_numeric`, `not_matrix`, `non_finite` | error | input is not a real matrix; contains NaN, missing or infinite values |
| `too_few_rows` | error | n < 20 |
| `bad_n_neighbors`, `bad_n_vertices`, `bad_n_graph_neighbors`, `bad_dim`, `bad_threshold`, `bad_vertices`, `bad_pca`, `bad_n_components` | error | argument outside the ranges of section 3 |
| `threshold_and_n_clusters`, `n_components_required`, `n_components_not_allowed` | error | contradictory arguments |
| `pca_selection_failed` | error (fit) / failed result (`pca_select`) | section 4.6 |
| `all_radii_zero` | error | every vertex has more than K exact duplicates |
| `n_clusters_below_roots` | error | fewer clusters requested than graph components |
| `duplicates_capped` | warning | 6.4 |
| `dim_fallback` | warning | 6.2 |
| `intrinsic_dim_high` | warning | D̂ > 10 |
| `pca_mle_boundary` | warning | 4.5 |
| `n_clusters_unattainable` | warning | 9.2 |
| `intrinsic_dim_moderate` | note | 5 < D̂ ≤ 10 |
| `graph_disconnected` | note | section 7 |
| `constant_columns` | note | 4.1 |
| `scale_ratio` | note | without `standardize`: the largest column standard deviation is more than 100 times the smallest non-zero one; distances are dominated by the widest columns |
| `reference_above_noise` | note | the reference floor exceeds τ₀: peaks below it also occur in one Gaussian of this size and covariance |

## 20. Out of scope for version 1

Other distances; approximate neighbour search (measured in Phase A: an index
on all rows costs more than the m exact queries it would replace); adaptive
bandwidths, other density estimates and other graphs (measured in the
high-dimension study: no gain); the choice of the number of components or of
a representation by stability; non-linear reductions inside the package
(UMAP coordinates can be passed as input by the caller, and as display
coordinates to `plot_clusters`; a tree of an embedding describes the
embedding); confidence sets for the tree; interactive interfaces;
distributed computation; constrained clustering.

## Appendix A. Changes from the Phase A draft 0.1

| Topic | Draft 0.1 (and its section 17) | Version 1.0 |
|---|---|---|
| Argument names | different in R and Python | the same in both (section 3) |
| Minimum input | n ≥ 2K + 2 | n ≥ 20 and K ≤ n − 1 |
| Density constant | open: `log n` or `log(n − 1)` | `log(n − 1)` |
| Threshold names | `"auto"` (noise floor) | `"noise_floor"` (default), `"reference"`, number |
| Reference floor | proposal 17.1; the default was an open question | adopted as an explicit option; the default stays the noise floor; samples drawn in the eigenbasis |
| Dimension messages | proposal 17.2 | adopted (section 12): note above 5, warning above 10, never a refusal |
| Reduction | proposal 17.3: separate helper, Marchenko–Pastur count with a guard | part of the estimator, **off by default**, four modes: none, parallel, mle, manual; the Marchenko–Pastur rule is not offered |
| Failed selection | data returned unchanged | error in `fit`, diagnosed failure in `pca_select` (4.6) |
| Standardising | the caller's business | explicit option `standardize`, off by default |
| Intrinsic dimension | computed for `dim = "auto"` | always computed and recorded |
| Seed in R | `set.seed()` only | `seed` argument, recorded; `set.seed()` still works |
| Comparison with another partition | central use case (section 11 of the draft: split/merge flags, fixed interpretation text) | a small utility (`compare_labels`); not the purpose of the software |
| Stability rule | `recommend` | `stable_thresholds`; unchanged in content |
| Tables | peaks | peaks, prominence path, cut table |
| Plots | path, tree, stability | tree, path, clusters (with explicit display coordinates), PCA, stability |
| Exported files | CSV, JSON, PDF/PNG, `methods.md` | the same plus `report.md`, `report.html`, `prominence_path.csv`, `pca.csv` |
| Repositories | one repository proposed | two (`ATDC-py`, `ATDC-r`), the specification identical in both |

The measurements behind the definition of 4.4 and 4.5 are in
`ATDC-experiments` (`benchmarks/35_pca_selection_dev.py`, development seeds).

## References

Ben-Hur, Elisseeff, Guyon (2002) Pacific Symposium on Biocomputing 7.
Buja, Eyuboglu (1992) Multivariate Behavioral Research 27(4).
Chazal, Guibas, Oudot, Skraba (2013) Journal of the ACM 60(6).
d'Errico, Facco, Laio, Rodriguez (2021) Information Sciences 560.
Ding, Shah, Condon (2016) Bioinformatics 32(17).
Glorfeld (1995) Educational and Psychological Measurement 55(3).
Hennig (2007) Computational Statistics & Data Analysis 52(1).
Horn (1965) Psychometrika 30(2).
Hubert, Arabie (1985) Journal of Classification 2.
Jang, Jiang (2019) ICML, PMLR 97.
Levina, Bickel (2005) Advances in Neural Information Processing Systems 17.
Liu, Hayes, Nobel, Marron (2008) Journal of the American Statistical Association 103(483).
MacKay, Ghahramani (2005) Comments on "Maximum likelihood estimation of intrinsic dimension".
Minka (2000) Automatic choice of dimensionality for PCA, NIPS 13.
Tibshirani, Walther, Hastie (2001) Journal of the Royal Statistical Society B 63(2).
Turner (1998) Educational and Psychological Measurement 58(4).
