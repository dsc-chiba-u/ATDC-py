<!-- Generated from guide/reading-the-tree.md by tools/render_guide.py. Edit the source, not this file. -->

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

```text
 peak  vertex  row  height  saddle  prominence  density_ratio  parent  n_clusters  cluster  size_vertices  size_rows
    0     208  208  -2.332    -inf         inf            inf    <NA>           1        0             32         32
    1    2359 2359  -2.635  -5.111       2.476         11.893       0           2        1            232        232
    2    2440 2440  -2.686  -4.265       1.579          4.848       0           3        2            144        144
    3    2801 2801  -2.967  -4.422       1.454          4.282       0           4        3            486        486
    4    1495 1495  -3.819  -5.058       1.239          3.454       1           5        4            138        138
    5    1754 1754  -2.335  -2.433       0.098          1.103       0           6        0            248        248
    6    1953 1953  -2.730  -2.794       0.064          1.066       2           7        2            107        107
```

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

![tree_default](figures/tree_default.png)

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

![tree_two](figures/tree_two.png)

## The prominence path

```python
model.plot_path()
print(model.prominence_path().tail(6).round(3).to_string(index=False))
```

```text
 threshold  n_clusters
     0.064           7
     0.098           6
     1.239           5
     1.454           4
     1.579           3
     2.476           2
```

![path](figures/path.png)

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

```text
 cluster  size_rows  n_clusters_4  n_clusters_3  n_clusters_2  n_clusters_1
       0        912             0             0             0             0
       1        601             1             1             1             0
       2        702             2             2             0             0
       3        486             3             0             0             0
       4        299             1             1             1             0
```

## Stability under resampling (optional)

```python
stab = model.stability_path(n_replicates=10)
print(stab.stable_thresholds().round(3).to_string(index=False))
stab.plot()
```

```text
 threshold  n_clusters  stability  count_mode  count_agreement
     0.496           5      0.993           5              1.0
     0.534           5      0.993           5              1.0
     0.588           5      0.993           5              1.0
     0.647           5      0.993           5              1.0
     0.712           5      0.993           5              1.0
     0.784           5      0.993           5              1.0
     0.863           5      0.993           5              1.0
     0.949           5      0.993           5              1.0
     1.045           5      0.993           5              1.0
     1.150           5      0.928           4              0.5
     1.266           4      0.906           4              0.9
     1.393           4      0.884           3              0.8
     1.687           2      0.999           2              1.0
     1.857           2      0.999           2              1.0
     2.044           2      0.999           2              1.0
     2.476           2      0.800           1              0.9
```

![stability](figures/stability.png)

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
