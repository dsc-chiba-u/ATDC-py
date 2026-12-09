# Quick start

ATDC estimates the density cluster tree of a table of numbers and lets you
read it: which density peaks exist, how prominent each one is, at which pass
two groups join, and how the partition changes with the threshold. This page
runs a complete analysis on the example data shipped with the package (3 000
rows, 2 columns, five groups).

## Fit

```python
from atdc import ATDC, load_example

X = load_example()
model = ATDC(random_state=0).fit(X)
print(model.n_clusters_)
print(model.labels_[:10])
```
```r
library(atdc)

x <- load_example()
fit <- atdc(x, seed = 0)
fit$n_clusters
fit$labels[1:10]
```
<!-- output -->

<!-- python -->
`fit` needs a two-dimensional array (or a data frame with numeric columns)
with at least 20 rows and no missing values. Clusters are numbered from 0 by
decreasing height of their density peak.
<!-- /python -->
<!-- r -->
`atdc()` needs a numeric matrix (or a data frame with numeric columns) with
at least 20 rows and no missing values. Clusters are numbered from 1 by
decreasing height of their density peak.
<!-- /r -->
Nothing is rescaled and no dimension is reduced unless you ask for it.

## Look at the tree

```python
model.plot_tree()
```
```r
plot_tree(fit)
```
<!-- figure: quickstart_tree -->

Every vertical line is a density peak; its top is the (log) density at the
peak. The horizontal connector is the pass at which the peak joins a higher
one. Here clusters 3 and 4 join cluster 1 at shallow passes, cluster 5 joins
cluster 2, and the two groups join each other at the lowest pass: the data
have two levels of structure.

```python
model.plot_path()
```
```r
plot_path(fit)
```
<!-- figure: quickstart_path -->

The prominence path shows the number of clusters for every threshold. Five
clusters hold over a wide range around the default threshold, the noise
floor; the next flat stretch is the coarser partition into two groups.

```python
model.plot_clusters()
```
```r
plot_clusters(fit)
```
<!-- figure: quickstart_clusters -->

## The numbers behind the figures

```python
cols = ["peak", "row", "height", "saddle", "prominence", "parent", "cluster", "size_rows"]
print(model.peaks_[cols].head(6).round(3).to_string(index=False))
```
```r
cols <- c("peak", "row", "height", "saddle", "prominence", "parent", "cluster", "size_rows")
print(head(fit$peaks[, cols], 6), digits = 4, row.names = FALSE)
```
<!-- output -->

One row per density peak, by decreasing prominence. `prominence` is the
difference between the log-density at the peak and at its pass, i.e. the
logarithm of a density ratio; `parent` is the peak it joins. Peaks below the
threshold (from the sixth row on) are sampling noise and belong to the
cluster of a neighbour.

## Change the granularity

The tree is estimated once. Other partitions are read from it without
fitting again.

```python
import numpy as np

coarse = model.get_labels(n_clusters=2)
print(np.bincount(coarse))
print(model.cut_table().to_string(index=False))
```
```r
coarse <- get_labels(fit, n_clusters = 2)
table(coarse)
cut_table(fit)
```
<!-- output -->

`cut_table` has one row per cluster of the reported partition and one column
per coarser partition: reading across a row shows which clusters are united
when the threshold is raised.

## Summary and report

```python
print(model.summary())
```
```r
summary(fit)
```
<!-- output -->

```python no-run
model.report("atdc_report")
```
```r no-run
report(fit, "atdc_report")
```

The report directory contains `report.html` and `report.md` (summary,
figures, a Methods paragraph), the tables as CSV files, the figures as PNG
files and `parameters.json`, which holds everything needed to repeat the fit,
including the rows that were used as vertices. The files have the same names
and columns in R and in Python.

## New rows and reproducibility

```python
print(model.predict(np.array([[0.0, 0.0], [7.8, 4.3]])))
```
```r
predict(fit, rbind(c(0, 0), c(7.8, 4.3)))
```
<!-- output -->

<!-- python -->
`predict` gives a new row the cluster of its nearest vertex; the tree is not
estimated again. `random_state` fixes the draw of the vertices; with
`random_state=None` fresh entropy is used and recorded in `model.seed_`, so
that the fit can be repeated. R and Python do not share a random number
generator: to obtain the same fit in R, pass the vertex rows
(`model.vertex_indices_ + 1`) as `vertices`.
<!-- /python -->
<!-- r -->
`predict()` gives a new row the cluster of its nearest vertex; the tree is
not estimated again. `seed` fixes the draw of the vertices; with `seed =
NULL` one integer is drawn from the session generator (so `set.seed()` works
as usual) and recorded in `fit$seed`. R and Python do not share a random
number generator: to obtain the same fit in Python, pass the vertex rows
(`fit$vertex_indices - 1`) as `vertices`.
<!-- /r -->

## Next

* [Reading the merge tree and the prominence path](reading-the-tree.md)
* [High-dimensional data](high-dimension.md): the dimension diagnostic, the
  reference threshold, principal components
* [When to use ATDC, and when not](when-to-use.md)
