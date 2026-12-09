# Reading the merge tree and the prominence path

## What is estimated

Think of the density of the data as a landscape. A **peak** is a local
maximum. Lower the water level from the top: islands appear at the peaks and
grow; when two islands touch, the pass between them has been reached. The
**merge tree** records this: for every peak, the level of the pass (its
**saddle**) at which its island joins an island with a higher peak (its
**parent**).

The **prominence** of a peak is its height above that pass. ATDC works with
the logarithm of the density, so a prominence is the logarithm of the ratio
between the density at the peak and at the pass: a prominence of 0.69 means
the peak is twice as dense as the pass, 2.3 means ten times.

A **cluster** is a peak whose prominence reaches the threshold, together
with everything that climbs to it. Raising the threshold removes the least
prominent peaks first, so the partitions for different thresholds are nested.

The tree is an estimate: the density is estimated from the distance to the
K-th nearest neighbour, on a subsample of rows (the *vertices*), and the
passes are searched on the nearest-neighbour graph of these vertices. This
is the method of ToMATo (Chazal et al. 2013) with the density of the
subsample computed against all rows.

## The peaks table

```python
from atdc import ATDC, load_example

model = ATDC(random_state=0).fit(load_example())
print(model.peaks_.head(7).round(3).to_string(index=False))
```
```r
library(atdc)

fit <- atdc(load_example(), seed = 0)
print(head(fit$peaks, 7), digits = 4, row.names = FALSE)
```
<!-- output -->

| Column | Meaning |
|---|---|
| `peak` | rank of the peak by prominence |
| `vertex`, `row` | the vertex at the peak and its row in the data |
| `height` | estimated log-density at the peak |
| `saddle` | log-density at the pass where the peak joins a higher one; minus infinity for the highest peak of a connected component |
| `prominence` | `height - saddle` |
| `density_ratio` | `exp(prominence)`: density at the peak divided by density at the pass |
| `parent` | the peak it joins |
| `n_clusters` | number of clusters if the threshold is set to this prominence |
| `cluster` | cluster of the peak in the reported partition |
| `size_vertices`, `size_rows` | vertices and rows that climb to this peak |

## The merge tree figure

```python
model.plot_tree()
```
```r
plot_tree(fit)
```
<!-- figure: tree_default -->

* The top of a vertical line is the height of a peak, the bottom is its
  pass. A long line is a prominent peak.
* The horizontal connector leads to the parent. Its height on the axis is
  the level of the pass: two groups are separated by a deep valley when the
  connector is far below both tops.
* Coloured lines are the clusters of the reported partition, with their
  number and the number of rows. Thin grey lines are peaks that were merged
  into a neighbour; peaks below the noise floor are not drawn.

The figure can be drawn for any other partition of the same tree:

```python
model.plot_tree(n_clusters=2)
```
```r
plot_tree(fit, n_clusters = 2)
```
<!-- figure: tree_two -->

## The prominence path

```python
model.plot_path()
print(model.prominence_path().tail(6).round(3).to_string(index=False))
```
```r
plot_path(fit)
print(tail(prominence_path(fit), 6), digits = 4, row.names = FALSE)
```
<!-- output -->
<!-- figure: path -->

The number of clusters as a function of the threshold. The ticks at the
bottom are the prominences of the peaks.

* A **long flat stretch** means that the partition does not depend on the
  exact threshold there. Such partitions are the ones worth reporting.
* Many steps close together at the left are sampling noise: every estimate
  of a density has small bumps.
* Several flat stretches are several levels of structure. They are all
  results; the documentation never calls one of them "the" number of
  clusters.

## Choosing a threshold

| Setting | Meaning |
|---|---|
| `threshold="noise_floor"` (default) | 3.5 standard errors of the difference of two density estimates: `3.5 * sqrt(2 * trigamma(K))`, 0.50 for K = 100. A rule of thumb, not a test. |
| `threshold="reference"` | the larger of the noise floor and the largest prominence found in samples of one Gaussian with the covariance of the data; see [High-dimensional data](high-dimension.md). |
| `threshold=1.2` | a number you choose, for instance from a flat stretch of the path. |
| `n_clusters=4` | the partition with that many clusters. |

## Which clusters are united

```python
print(model.cut_table().to_string(index=False))
```
```r
cut_table(fit)
```
<!-- output -->

## Stability under resampling (optional)

```python
stab = model.stability_path(n_replicates=10)
print(stab.stable_thresholds().round(3).to_string(index=False))
stab.plot()
```
```r
stab <- stability_path(fit, n_replicates = 10)
print(stable_thresholds(stab), digits = 3, row.names = FALSE)
plot(stab)
```
<!-- output -->
<!-- figure: stability -->

Each replicate redraws 80 % of the rows and the vertices and fits again; the
stability of a threshold is the mean adjusted Rand index between
replicates. A partition that changes when the rows are redrawn should not be
reported as structure. The converse does not hold: a group that is too small
for the number of vertices is missed in every replicate, and the partition
without it is perfectly stable. **Stable is not complete.**

## What to keep in mind

* **Resolution.** A cluster is found only if clearly more than
  `n_graph_neighbors` vertices fall into it. With the default 4 000 vertices
  and 10 graph neighbours that is about 0.75 % of the rows. Smaller groups
  are absorbed by a neighbour, silently and reproducibly; raise `n_vertices`
  if small groups matter.
* **Bandwidth.** `n_neighbors` sets the scale at which the density is
  estimated. Trees for different values are different estimates, not
  refinements of one another.
* **Passes on a graph.** A saddle level is the best pass on the graph of the
  vertices for the estimated density. The graph can lack a vertex at the
  pass (level too low), and a long edge can jump a valley (level too high).
* **Elongated groups.** Along a curved or elongated group the estimated
  density has several bumps of its own. At the default threshold such a
  group can be split; the prominence path shows whether a slightly larger
  threshold removes the split.
* **A density tree is not k-means.** K-means separates groups that no density
  valley separates and cuts through regions of uniform density; the two
  answer different questions.
