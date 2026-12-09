<!-- Generated from guide/when-to-use.md by tools/render_guide.py. Edit the source, not this file. -->

# When to use ATDC, and when not

ATDC answers one question: *what are the peaks of the density of these data,
how prominent are they, and how do they join?* It is the right tool when
that is your question and the data allow a density to be estimated. This
page says when both are true, when they are not, and what to do then. The
numbers come from the benchmarks of the project
([ATDC-experiments](https://github.com/dsc-chiba-u/ATDC-experiments)); the
reference in those benchmarks is the tree of the *true* density of data with
a known generating process, not the result of another method.

## Use it when

* **Clusters are regions of high density separated by lower density.**
  Compact groups are recovered well, whether they are of equal or of very
  unequal size and density, and whether they form one level or a hierarchy.
* **You do not know the number of clusters, or there are several levels.**
  The prominence path shows every partition of the tree; a single Gaussian or
  uniform noise in a few dimensions is reported as one cluster.
* **Small groups matter**, as long as they are above the resolution of the
  fit (see below).
* **The table is large.** The work grows linearly with the number of rows;
  the tree itself is built on 4 000 vertices whatever the size of the table.
* **You need the same analysis in R and in Python**, or a result that can be
  repeated from a parameter file.

## Take care, or use something else, when

### The table is small

A density estimate needs neighbours. Below about a thousand rows, or below a
few hundred rows per group, the neighbourhoods are too large for the groups
and peaks disappear. ATDC refuses fewer than 20 rows; between 20 and about
a thousand it runs but should not be trusted. Model-based clustering or
k-means are better choices for small tables.

### A group is smaller than the resolution

A cluster is found only if clearly more than `n_graph_neighbors` vertices
fall into it — about 0.75 % of the rows with the default 4 000 vertices (12
vertices suffice in two dimensions, 20 to 30 are needed in ten). A smaller
group is absorbed by a neighbour, in every run: the partition is stable and
incomplete. Raise `n_vertices` when small groups matter (the cost grows with
it), and remember that the summary prints this limit.

### The intrinsic dimension is high

Up to an intrinsic dimension of about 5 the tree is accurate. Between 5 and
10 it loses shallow clusters and gains sampling peaks. From about 10 the
default threshold no longer covers the sampling peaks (one 20-dimensional
Gaussian is split in nine runs of ten), and from about 20 the neighbour
graph crosses valleys; more rows do not help, because the neighbourhood
radius shrinks only like n^(-1/D). ATDC records a note above 5 and warns
above 10.

* If the structure lies in a **few directions of large variance** and the
  rest is noise, a PCA mode brings the tree back (0.98–0.99 with a hundred
  columns in the benchmarks).
* If the structure has the **smaller variance**, PCA keeps the noise, in
  every mode.
* If the structure itself **fills many dimensions** — sentence embeddings
  had an intrinsic dimension of about 22 — a density tree is the wrong tool.
  Graph-based community detection or k-means on the embedding are the usual
  choices there. A tree of a UMAP embedding describes the embedding, not the
  data, and a fifth of its partition changed with the seed of the embedding.
* The reference threshold removes false clusters in these regimes; it does
  not restore the lost resolution.

See [High-dimensional data](high-dimension.md).

### Groups are elongated or curved

Along a curved band the estimated density has bumps of its own, and at the
default threshold a moon or a ring can be split in two. The
prominence path shows the split as a short step before a long flat stretch;
`n_clusters` or a larger `threshold` removes it. HDBSCAN, which follows
density-connected sets rather than peaks, handles such shapes better at its
usual settings and is the better first choice for them.

### Groups are not separated by a density valley

Two overlapping groups whose pass is nearly as high as the lower peak are
one density cluster, by definition. k-means with the right number of
clusters separates them; a density tree does not, and should not be expected
to. For the same reason ATDC is **not a validator of a k-means analysis**:
on sixteen public tables the comparison was informative on three.

### The columns are on different scales

Distances are Euclidean in the columns as given. A column in metres and one
in millimetres do not contribute equally. ATDC notes when the column
standard deviations differ by more than a factor of 100, and `standardize`
rescales — but standardising is a modelling decision, not a safe default:
it gives noise columns the same weight as the columns that carry the
structure.

### Many rows are identical

Exact duplicates make a density infinite. ATDC caps the density of vertices
with more than `n_neighbors` duplicates and warns. Heavily discretised data
(counts, ratings) are not what the method is for.

## How it relates to other methods

| | Question it answers | Needs | Typical failure |
|---|---|---|---|
| **ATDC** | Which density peaks exist, how prominent, how do they join? | about a thousand rows or more; low intrinsic dimension | elongated groups at the default threshold; high dimension |
| **ToMATo on all rows** (GUDHI) | the same | the same; time and memory grow faster with the number of rows | the same |
| **HDBSCAN** | Which sets are density-connected at which scale; which points are noise? | a minimum cluster size suited to the data | compact overlapping groups and hierarchies are merged; many dimensions |
| **k-means** | Where are k centres that minimise the squared distances? | the number k; roughly spherical groups | curved groups; cannot answer "one"; splits uniform regions |

ATDC and ToMATo estimate the same object; in the benchmarks they agree
closely, and ATDC reaches the accuracy of the tree on all rows from 4 000
vertices. ATDC does not claim to be more accurate than either ToMATo or
HDBSCAN: what it adds is the subsample for large tables, the diagnostics,
the report, and the same implementation in R and Python.

## Before you report a partition

1. Read the summary: rows, feature columns, intrinsic dimension, notes and
   warnings, the size of the smallest group that could have been found.
2. Look at the prominence path: is the partition on a flat stretch?
3. If the dimension is flagged, compare with `threshold="reference"` and with
   a reduced representation.
4. State the threshold and how it was obtained, the number of vertices and
   the seed. `report` writes a Methods paragraph and a parameter file that
   contain them.
