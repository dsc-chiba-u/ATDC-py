# ATDC-py

[![DOI](https://zenodo.org/badge/1477354254.svg)](https://doi.org/10.5281/zenodo.25032582)
[![Companion: ATDC-experiments DOI](https://zenodo.org/badge/1463543432.svg)](https://doi.org/10.5281/zenodo.25033077)
[![PyPI version](https://img.shields.io/pypi/v/atdc.svg)](https://pypi.org/project/atdc/)
[![CI](https://github.com/dsc-chiba-u/ATDC-py/actions/workflows/ci.yml/badge.svg)](https://github.com/dsc-chiba-u/ATDC-py/actions/workflows/ci.yml)
[![DockerHub/GHCR](https://github.com/dsc-chiba-u/ATDC-py/actions/workflows/build_test_push.yml/badge.svg)](https://github.com/dsc-chiba-u/ATDC-py/actions/workflows/build_test_push.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/dsc-chiba-u/ATDC-py/blob/main/LICENSE)

**ATDC (A Toolkit for Density Clustering)** — Python package `atdc`.

ATDC estimates the *density cluster tree* of a table of numbers and gives
you the tools to read it: which density peaks exist, how prominent each one
is, at which pass two groups join, and how the partition changes when the
threshold moves. It is fast on large tables (the tree is built on a uniform
subsample, with densities estimated against all rows), it does not need the
number of clusters in advance, and it says when its result should not be
trusted. The R package [ATDC-r](https://github.com/dsc-chiba-u/ATDC-r)
implements the same specification and returns the same results.

## Install

```sh
pip install atdc
```

The development version is installed from GitHub:

```sh
pip install git+https://github.com/dsc-chiba-u/ATDC-py
```

Python 3.10 or later; depends on numpy (1.24 or later), scipy, scikit-learn,
pandas and matplotlib. No compiler is needed. Details:
[Installation](https://github.com/dsc-chiba-u/ATDC-py/blob/main/docs/install.md).

### Docker

A container image with `atdc` and its dependencies is published to two
registries (the same image under two names):

| Registry | Image |
| --- | --- |
| GitHub Container Registry | `ghcr.io/dsc-chiba-u/atdc-py` |
| Docker Hub | `koki/atdc-py` |

Tags: `latest` (the most recent successful build of the `main` branch), the
short commit SHA of every published build, and `X.Y.Z` and `X.Y` for a
release tag `vX.Y.Z`.

```sh
docker pull ghcr.io/dsc-chiba-u/atdc-py:latest          # or: koki/atdc-py:latest

# the example analyses, compared with the documented results
docker run --rm ghcr.io/dsc-chiba-u/atdc-py python /opt/atdc/smoke_test.py

# processor, versions, and a check of the linear algebra library on this machine
docker run --rm ghcr.io/dsc-chiba-u/atdc-py python /opt/atdc/environment.py --check

# interactive Python
docker run --rm -it ghcr.io/dsc-chiba-u/atdc-py

# your own script on your own data (the working directory is /work)
docker run --rm -v "$PWD":/work ghcr.io/dsc-chiba-u/atdc-py python analysis.py
```

The image is based on the official `python:3.13-slim` image, runs as an
unprivileged user (uid 1000) and holds only the installed package and its
runtime dependencies. To build it yourself: `docker build -t atdc-py .` (the
build runs both checks and fails if one of them fails). The R package has an
image of its own, `ghcr.io/dsc-chiba-u/atdc-r`, whose smoke test checks the
same numbers.

## Quick start

```python
from atdc import ATDC, load_example

X = load_example()                    # 3 000 rows, 2 columns, five groups
model = ATDC(random_state=0).fit(X)

print(model.n_clusters_)              # 5
labels = model.labels_                # cluster of every row, from 0

model.plot_tree()                     # which groups join at which pass
model.plot_path()                     # number of clusters against the threshold
model.plot_clusters()                 # the rows, coloured by cluster
print(model.summary())                # data, settings, clusters, notes and warnings
model.report("atdc_report")           # tables, figures, parameters, Methods paragraph
```

| Merge tree | Prominence path | Clusters |
|---|---|---|
| ![merge tree](https://raw.githubusercontent.com/dsc-chiba-u/ATDC-py/main/docs/figures/quickstart_tree.png) | ![prominence path](https://raw.githubusercontent.com/dsc-chiba-u/ATDC-py/main/docs/figures/quickstart_path.png) | ![clusters](https://raw.githubusercontent.com/dsc-chiba-u/ATDC-py/main/docs/figures/quickstart_clusters.png) |

The tree is estimated once; other partitions are read from it:

```python
two = model.get_labels(n_clusters=2)          # a coarser partition of the same tree
fine = model.get_labels(threshold=0.3)        # or any prominence threshold
print(model.cut_table())                      # which clusters are united when the partition gets coarser
print(model.peaks_.head())                    # every density peak: height, saddle, prominence, parent
```

For data with many columns:

```python
X12 = load_example("noisy")                   # the same groups plus ten columns of noise, rotated

raw = ATDC(random_state=0).fit(X12)
print(round(raw.intrinsic_dim_, 1))           # 8.4: a note about the dimension is recorded
print(raw.diagnostics_[0]["code"])            # intrinsic_dim_moderate

calibrated = ATDC(threshold="reference", random_state=0).fit(X12)   # threshold calibrated on a Gaussian reference
reduced = ATDC(pca="mle", random_state=0).fit(X12)                  # principal components, number chosen by evidence
print(reduced.pca_.n_components, reduced.n_clusters_)               # 2 5
```

## The interface in one place

```python
from atdc import ATDC

ATDC(
    n_neighbors=None,          # neighbours of the density estimate; default min(100, max(10, n // 20))
    n_vertices=None,           # rows used as vertices of the tree; default min(n, 4000)
    n_graph_neighbors=10,      # neighbours of the vertex graph
    dim="auto",                # dimension in the density formula: "auto", "ambient" or a number
    threshold="noise_floor",   # "noise_floor", "reference" or a positive number (prominence)
    n_clusters=None,           # alternatively: the number of clusters to report
    pca="none",                # "none", "parallel", "mle" or "manual"; never applied unless asked
    n_components=None,         # only with pca="manual"
    standardize=False,         # divide every column by its standard deviation
    n_permutations=20,         # null draws of pca="parallel"
    n_reference=10,            # reference samples of threshold="reference"
    vertices=None,             # explicit vertex rows (to repeat a fit, also one made in R)
    random_state=None,         # integer seed
)
```

After `model.fit(X)`: `labels_`, `n_clusters_`, `threshold_`, `peaks_`,
`vertices_`, `tree_`, `intrinsic_dim_`, `diagnostics_`, `pca_`,
`reference_`, `seed_`; methods `get_labels`, `predict`, `prominence_path`,
`cut_table`, `reference_floor`, `stability_path`, `compare_labels`,
`plot_tree`, `plot_path`, `plot_clusters`, `plot_pca`, `summary`, `report`.
Errors are `atdc.ATDCError` with a `code`; warnings are `atdc.ATDCWarning`.

## Documentation

* [Installation](https://github.com/dsc-chiba-u/ATDC-py/blob/main/docs/install.md)
* [Quick start](https://github.com/dsc-chiba-u/ATDC-py/blob/main/docs/quickstart.md)
* [Reading the merge tree and the prominence path](https://github.com/dsc-chiba-u/ATDC-py/blob/main/docs/reading-the-tree.md)
* [High-dimensional data](https://github.com/dsc-chiba-u/ATDC-py/blob/main/docs/high-dimension.md): the dimension diagnostic,
  the reference threshold, the four PCA modes
* [When to use ATDC, and when not](https://github.com/dsc-chiba-u/ATDC-py/blob/main/docs/when-to-use.md)
* [R and Python side by side](https://github.com/dsc-chiba-u/ATDC-py/blob/main/docs/r-python.md)
* [API reference](https://github.com/dsc-chiba-u/ATDC-py/blob/main/docs/api.md)
* [Specification](https://github.com/dsc-chiba-u/ATDC-py/blob/main/src/atdc/spec/specification.md), shared with the R package

## What ATDC is, and is not

* **Not a new method.** The tree and the partition rule are those of ToMATo
  (Chazal, Guibas, Oudot, Skraba 2013); estimating the density of a subsample
  against all rows is the idea of DBSCAN++ (Jang & Jiang 2019); the number of
  principal components is chosen by parallel analysis or by Minka's evidence;
  the reference threshold applies the idea of the gap statistic to
  prominences. The contribution is the combination: the same analysis in R
  and Python from one specification, fast on large tables, with the tree,
  the diagnostics and the limits in one place.
* **A density tree, not k-means.** A cluster is a density peak that stands
  out from its surroundings. ATDC does not try to reproduce a k-means
  partition and is not a validator of one.
* **Limited to what a density estimate can do.** It needs about a thousand
  rows or more, finds groups down to about 1 % of the rows at the default
  settings, and loses reliability above an intrinsic dimension of about ten.
  It tells you when that happens. See
  [When to use ATDC, and when not](https://github.com/dsc-chiba-u/ATDC-py/blob/main/docs/when-to-use.md).
* **Fast for a density tree, not faster than k-means.** On one core, a
  million rows took 23 s in ten columns and 47 s in fifty (the R package: 44 s
  and 95 s); k-means with the number of clusters given needed 3 s and 8 s.
  For 100 000 rows in fifty columns ATDC needed 5 s, ToMATo on all rows
  22 minutes and HDBSCAN 7 minutes.

## Development

```sh
python -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest tests
.venv/bin/python tools/render_guide.py      # rebuilds docs/ from guide/ by running the code
```

`guide/`, the specification and the conformance data are shared with
ATDC-r; `tools/check_sync.sh` verifies that they are identical.

Benchmarks and the record of the measurements quoted here are in a separate
repository: <https://github.com/dsc-chiba-u/ATDC-experiments>
([10.5281/zenodo.25033077](https://doi.org/10.5281/zenodo.25033077)).

## Citation

A software paper is in preparation. Until it appears, please cite the
software itself (metadata in `CITATION.cff`). It is archived on Zenodo: use
[10.5281/zenodo.25032582](https://doi.org/10.5281/zenodo.25032582) for the
package in general (all versions; resolves to the latest) or the DOI of the
version you used (0.9.1:
[10.5281/zenodo.25032583](https://doi.org/10.5281/zenodo.25032583)).

## License

MIT — see [LICENSE](https://github.com/dsc-chiba-u/ATDC-py/blob/main/LICENSE).
