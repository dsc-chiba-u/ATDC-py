# ATDC-py

**ATDC (A Toolkit for Density Clustering)** — Python package.

ATDC estimates the *density cluster tree* of a data set from a uniform
subsample and gives the tools to read it: which density peaks exist, how
prominent each one is, at which pass two groups join, and how the partition
changes when the prominence threshold moves. The R package
[ATDC-r](https://github.com/dsc-chiba-u/ATDC-r) implements the same
specification and gives the same results.

> Status: under development (version 0.9.0, not yet on PyPI). The
> specification is `src/atdc/spec/specification.md`.

```python
from atdc import ATDC, load_example

X = load_example()                    # 3 000 rows, 2 columns
model = ATDC(random_state=0).fit(X)

model.n_clusters_                     # 5
model.labels_                         # cluster of every row
model.peaks_                          # density peaks: height, saddle, prominence
model.plot_tree()                     # which groups join at which pass
model.plot_path()                     # number of clusters against the threshold
model.plot_clusters()
print(model.summary())
model.report("atdc_report")           # tables, figures, parameters, Methods paragraph
```

Nothing in the estimator is a new method: the tree and the partition rule
are those of ToMATo (Chazal et al. 2013), the density of a subsample against
all rows is the idea of DBSCAN++ (Jang & Jiang 2019). What the package adds
is the combination — the same analysis in R and Python, fast on large tables,
with the diagnostics and the stated limits in one place.

Development install:

```sh
python -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest tests
```

License: MIT.
