<!-- Generated from guide/quickstart.md by tools/render_guide.py. Edit the source, not this file. -->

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

```text
5
[2 2 1 1 0 0 0 1 0 0]
```

`fit` needs a two-dimensional array (or a data frame with numeric columns)
with at least 20 rows and no missing values. Clusters are numbered from 0 by
decreasing height of their density peak.
Nothing is rescaled and no dimension is reduced unless you ask for it.

## Look at the tree

```python
model.plot_tree()
```

![quickstart_tree](figures/quickstart_tree.png)

Every vertical line is a density peak; its top is the (log) density at the
peak. The horizontal connector is the pass at which the peak joins a higher
one. Here clusters 3 and 4 join cluster 1 at shallow passes, cluster 5 joins
cluster 2, and the two groups join each other at the lowest pass: the data
have two levels of structure.

```python
model.plot_path()
```

![quickstart_path](figures/quickstart_path.png)

The prominence path shows the number of clusters for every threshold. Five
clusters hold over a wide range around the default threshold, the noise
floor; the next flat stretch is the coarser partition into two groups.

```python
model.plot_clusters()
```

![quickstart_clusters](figures/quickstart_clusters.png)

## The numbers behind the figures

```python
cols = ["peak", "row", "height", "saddle", "prominence", "parent", "cluster", "size_rows"]
print(model.peaks_[cols].head(6).round(3).to_string(index=False))
```

```text
 peak  row  height  saddle  prominence  parent  cluster  size_rows
    0  208  -2.332    -inf         inf    <NA>        0         32
    1 2359  -2.635  -5.111       2.476       0        1        232
    2 2440  -2.686  -4.265       1.579       0        2        144
    3 2801  -2.967  -4.422       1.454       0        3        486
    4 1495  -3.819  -5.058       1.239       1        4        138
    5 1754  -2.335  -2.433       0.098       0        0        248
```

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

```text
[2100  900]
 cluster  size_rows  n_clusters_4  n_clusters_3  n_clusters_2  n_clusters_1
       0        912             0             0             0             0
       1        601             1             1             1             0
       2        702             2             2             0             0
       3        486             3             0             0             0
       4        299             1             1             1             0
```

`cut_table` has one row per cluster of the reported partition and one column
per coarser partition: reading across a row shows which clusters are united
when the threshold is raised.

## Summary and report

```python
print(model.summary())
```

```text
ATDC 0.9.1 (Python), specification 1.0

Data
  rows: 3000
  input columns: 2
  feature columns (used for distances): 2

Preprocessing
  standardize: no
  pca: none

Estimator
  vertices: 3000
  n_neighbors (density): 100
  n_graph_neighbors: 10
  distance: Euclidean
  estimated intrinsic dimension: 2.02
  dimension in the density formula: 2.02 (dim = auto)

Threshold
  prominence threshold: 0.496 (noise_floor)
  noise floor: 0.496
  reference floor: not computed

Clusters
  clusters: 5
  sizes (rows): 912, 601, 702, 486, 299
  density peaks in the tree: 30
  connected components of the vertex graph: 1

Resolution
  A cluster is found only if clearly more than n_graph_neighbors = 10 vertices fall into it: with 3000 vertices that is about 1 % of the rows (about 30 rows). Smaller groups are absorbed by a neighbour; a stable partition is not a complete one.

Notes and warnings
  none

Reproduce
  seed: 0
  the vertex rows and all arguments are in parameters.json of the report
```

```python
model.report("atdc_report")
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

```text
[0 4]
```

`predict` gives a new row the cluster of its nearest vertex; the tree is not
estimated again. `random_state` fixes the draw of the vertices; with
`random_state=None` fresh entropy is used and recorded in `model.seed_`, so
that the fit can be repeated. R and Python do not share a random number
generator: to obtain the same fit in R, pass the vertex rows
(`model.vertex_indices_ + 1`) as `vertices`.

## Next

* [Reading the merge tree and the prominence path](reading-the-tree.md)
* [High-dimensional data](high-dimension.md): the dimension diagnostic, the
  reference threshold, principal components
* [When to use ATDC, and when not](when-to-use.md)
