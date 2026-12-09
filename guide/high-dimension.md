# High-dimensional data

A density is hard to estimate in many dimensions, and a density cluster tree
inherits the difficulty. ATDC does three things about it: it **tells you**
(the intrinsic-dimension diagnostic), it lets you **calibrate the threshold**
against a reference without structure, and it lets you **reduce the
dimension** by principal components when you ask for it. None of the three
is applied silently, and none makes a density tree work on data whose
structure fills many dimensions.

The examples use the second example data set: the five groups of the quick
start with ten columns of Gaussian noise appended and all twelve columns
rotated, so that every column mixes structure and noise.

## The dimension diagnostic

```python
from atdc import ATDC, load_example

X = load_example("noisy")
raw = ATDC(random_state=0).fit(X)
print("input columns:", raw.n_features_in_)
print("estimated intrinsic dimension:", round(raw.intrinsic_dim_, 1))
print("clusters:", raw.n_clusters_)
for item in raw.diagnostics_:
    print(f"[{item['level']}] {item['code']}: {item['message']}")
```
```r
library(atdc)

x <- load_example("noisy")
raw <- atdc(x, seed = 0)
cat("input columns:", raw$n_features_in, "\n")
cat("estimated intrinsic dimension:", round(raw$intrinsic_dim, 1), "\n")
cat("clusters:", raw$n_clusters, "\n")
raw$diagnostics
```
<!-- output -->

The intrinsic dimension is estimated from the nearest-neighbour distances
that the density step needs anyway (Levina & Bickel 2005, with the averaging
of MacKay & Ghahramani 2005). It describes the data near the vertices at the
scale of the neighbourhoods. It is **not the number of columns**: a plane
embedded in thirty columns has intrinsic dimension two and raises nothing.

* above about **5**: a *note* is recorded — shallow clusters may be lost and
  peaks that come from sampling become more likely;
* above about **10**: a *warning* is signalled — the partition should not be
  reported without the reference threshold and a comparison with a reduced
  representation.

These two values are empirical guides from simulations (20 000 rows, default
settings), not tests and not universal constants. A fit is never refused
because of them. Notes and warnings are kept apart from the results
<!-- python -->
(`model.diagnostics_`) and shown under their own heading in `summary()`.
<!-- /python -->
<!-- r -->
(`fit$diagnostics`) and shown under their own heading in `summary()`.
<!-- /r -->

In the example the estimate is about 8 and the fit reports six clusters
where there are five: one of them is a sampling peak.

## The reference threshold

```python
ref = ATDC(threshold="reference", random_state=0).fit(X)
r = ref.reference_
print("noise floor:", round(ref.noise_floor_, 3))
print("reference floor:", round(r.floor, 3), "from", r.n_reference, "samples, seed", r.seed)
print("threshold in use:", round(ref.threshold_, 3), "->", ref.n_clusters_, "clusters")
```
```r
ref <- atdc(x, threshold = "reference", seed = 0)
r <- ref$reference
cat("noise floor:", round(ref$noise_floor, 3), "\n")
cat("reference floor:", round(r$floor, 3), "from", r$n_reference, "samples, seed", r$seed, "\n")
cat("threshold in use:", round(ref$threshold, 3), "->", ref$n_clusters, "clusters\n")
```
<!-- output -->

The default threshold, the noise floor, accounts for the error of one
density estimate. In many dimensions, peaks that arise from sampling alone
have larger prominences than that. The reference floor measures how large:
`n_reference` samples (default 10) are drawn from **one Gaussian with the
number of rows and the covariance of the data**, each is fitted with the
same settings, and the largest prominence found among them is the reference
floor. The threshold is the larger of the noise floor and the reference
floor. The values of all samples, their number, the seed and the time are
recorded.

What it is, and what it is not:

* It is a calibration against **one reference model**. It is not a test with
  a stated error rate, and it is **not a guarantee for unimodal distributions
  in general**: a unimodal distribution with heavy tails, a skewed one or one
  with a flat top can produce larger sampling peaks than a Gaussian with the
  same covariance.
* It does not improve resolution. It removes clusters that a population
  without structure also produces — including true ones whose prominence has
  sunk to that level.
* It costs `n_reference` additional fits.
* The noise floor and a threshold given as a number remain available.

## Principal components

```python
for mode in ("mle", "parallel"):
    model = ATDC(pca=mode, random_state=0).fit(X)
    print(mode, "->", model.pca_.n_components, "of", model.pca_.n_features_in, "components,",
          model.n_clusters_, "clusters, intrinsic dimension", round(model.intrinsic_dim_, 1))
manual = ATDC(pca="manual", n_components=2, random_state=0).fit(X)
print("manual ->", manual.n_clusters_, "clusters")
```
```r
for (mode in c("mle", "parallel")) {
  model <- atdc(x, pca = mode, seed = 0)
  cat(mode, "->", model$pca$n_components, "of", model$pca$n_features_in, "components,",
      model$n_clusters, "clusters, intrinsic dimension", round(model$intrinsic_dim, 1), "\n")
}
manual <- atdc(x, pca = "manual", n_components = 2, seed = 0)
cat("manual ->", manual$n_clusters, "clusters\n")
```
<!-- output -->

The argument `pca` has exactly four values.

| `pca` | What it does |
|---|---|
| `"none"` (default) | No reduction. The data are used as given. |
| `"parallel"` | Parallel analysis chooses the number of components. |
| `"mle"` | The evidence of probabilistic PCA (Minka 2000) chooses it. |
| `"manual"` | You give `n_components`. |

The columns are centred. They are **not** divided by their standard
deviations unless `standardize` is set: when the columns that carry the
structure have the larger variance, giving every column the same variance
removes exactly what makes the structure visible. `n_components` is required
with `"manual"` and is an error with any other value.

### What the two automatic rules assume

**Parallel analysis** (`"parallel"`) compares every eigenvalue with the
eigenvalues obtained after each column has been shuffled independently (20
shuffles by default; a component is kept while its eigenvalue exceeds the
95 % quantile of the shuffled ones). Shuffling keeps every column as it is
and destroys every relation between columns. The rule therefore asks: *is
there more common variation between the columns than independent columns
would show?*

* It detects **dependence between columns**, not variance. Columns that are
  already uncorrelated — principal component scores from another program, for
  instance — give no component at all.
* It is conservative after a dominant first component, and, without
  `standardize`, when the columns have unequal variances.

**The evidence of probabilistic PCA** (`"mle"`) assumes a few directions of
larger variance plus **noise of the same variance in every direction**, and
chooses the number of directions with the largest evidence.

* It needs more rows than columns and a covariance matrix of full rank.
* It always answers between 1 and the number of columns minus 1: it cannot
  say "no component", and on data without a noise subspace its answer is not
  meaningful (a warning is given when it keeps all but one direction).

In the example the two differ: the evidence keeps the two directions of the
structure; parallel analysis keeps one, because the first direction (the
distance between the two large groups) dominates, and the tree of that one
component shows three clusters instead of five. Look at the eigenvalues
before trusting either:

```python
ATDC(pca="parallel", random_state=0).fit(X).plot_pca()
```
```r
plot_pca(atdc(x, pca = "parallel", seed = 0))
```
<!-- figure: pca_parallel -->

```python
model = ATDC(pca="mle", random_state=0).fit(X)
print(model.pca_.table().head(4).round(3).to_string(index=False))
```
```r
model <- atdc(x, pca = "mle", seed = 0)
print(head(as.data.frame(model$pca), 4), digits = 4, row.names = FALSE)
```
<!-- output -->

<!-- python -->
Everything about the step is recorded in `model.pca_`: the mode, the number
of components, the eigenvalues, the explained and cumulative variance, the
null quantiles or the log evidence, the seed. The scores are
`model.features_`. The transformation is reused by `model.predict(new_rows)`
and is available as `model.pca_.transform(new_rows)`. `pca_select(X,
method=...)` runs the step on its own.
<!-- /python -->
<!-- r -->
Everything about the step is recorded in `fit$pca`: the mode, the number of
components, the eigenvalues, the explained and cumulative variance, the null
quantiles or the log evidence, the seed. The scores are `fit$features`. The
transformation is reused by `predict(fit, new_rows)` and is available as
`predict(fit$pca, new_rows)`. `pca_select(x, method = ...)` runs the step on
its own.
<!-- /r -->

### When a rule cannot decide

An automatic rule that cannot select a number does not make one up, and the
data are never passed on unreduced under the name of a reduction. The fit
stops with an error that says why:

```python
import numpy as np
from atdc import PCASelectionError

rng = np.random.default_rng(0)
independent = rng.standard_normal((500, 6)) * np.arange(1, 7)
try:
    ATDC(pca="parallel", random_state=0).fit(independent)
except PCASelectionError as err:
    print(err)
```
```r
set.seed(0)
independent <- matrix(rnorm(3000), 500) %*% diag(1:6)
err <- tryCatch(atdc(independent, pca = "parallel", seed = 0),
                atdc_pca_selection_error = function(e) e)
cat(strwrap(conditionMessage(err), 78), sep = "\n")
```
<!-- output -->

<!-- python -->
`pca_select` returns the diagnostics of the failed attempt instead
(`status == "failed"`, `reason`, the eigenvalues and null quantiles) and
gives a warning.
<!-- /python -->
<!-- r -->
`pca_select()` returns the diagnostics of the failed attempt instead
(`status = "failed"`, `reason`, the eigenvalues and null quantiles) and
gives a warning.
<!-- /r -->

### Limits of every mode

* Neither rule estimates the number of components that is **best for
  finding clusters**. Each answers its own question, stated above. ATDC
  never calls the selected number optimal.
* Principal components keep directions of large variance. Cluster structure
  in directions of **small** variance is discarded by every mode, including
  `"manual"`. When the noise is larger than the separation between the
  clusters, both automatic rules keep the noise.
* A reduction changes the density that is estimated: the tree of the scores
  is the tree of the projected data.
* Data whose structure itself fills many dimensions — sentence embeddings
  are an example — are not repaired by any of this. Non-linear embeddings
  such as UMAP are not part of ATDC: a tree of an embedding describes the
  embedding. Coordinates computed elsewhere can be passed to
<!-- python -->
  `plot_clusters(embedding=...)` for display only; the caption then says so.
<!-- /python -->
<!-- r -->
  `plot_clusters(fit, embedding = ...)` for display only; the caption then
  says so.
<!-- /r -->

## A sensible order of work

1. Fit with the defaults and read the summary.
2. If a note or warning about the dimension appears, fit again with
   `threshold="reference"`, and — if most directions can be noise — with a
   `pca` mode. Compare the prominence paths.
3. Report which representation and which threshold were used. The report
   files and the generated Methods paragraph state both.
