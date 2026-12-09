<!-- Generated from guide/r-python.md by tools/render_guide.py. Edit the source, not this file. -->

# R and Python side by side

The R package and the Python package implement one specification. Argument
names, defaults and the meaning of every result are the same; this page is
the dictionary between the two.

Two rules cover most of it:

* a fitted attribute `model.name_` in Python is the list element `fit$name`
  in R;
* a method `model.verb(...)` in Python is a function `verb(fit, ...)` in R.

## Arguments

The arguments of `ATDC(...)` (Python) and `atdc(x, ...)` (R) have the same
names and defaults.

| Argument | Default | Meaning |
|---|---|---|
| `n_neighbors` | `min(100, max(10, n // 20))` | neighbours of the density estimate |
| `n_vertices` | `min(n, 4000)` | rows used as vertices of the tree |
| `n_graph_neighbors` | `10` | neighbours of the vertex graph |
| `dim` | `"auto"` | dimension in the density formula: `"auto"`, `"ambient"` or a number |
| `threshold` | `"noise_floor"` | `"noise_floor"`, `"reference"` or a positive number |
| `n_clusters` | none | number of clusters instead of a threshold |
| `pca` | `"none"` | `"none"`, `"parallel"`, `"mle"`, `"manual"` |
| `n_components` | none | only with `pca = "manual"` |
| `standardize` | false | divide every column by its standard deviation |
| `n_permutations` | `20` | null draws of the parallel analysis |
| `n_reference` | `10` | reference samples for `threshold = "reference"` |
| `vertices` | none | explicit vertex rows |
| `algorithm` | `"auto"` | exact neighbour search: `"auto"`, `"kd_tree"`, `"brute"` |
| seed | none | **Python: `random_state`; R: `seed`** |

## Tasks

| Task | Python | R |
|---|---|---|
| fit | `model = ATDC(random_state=0).fit(X)` | `fit <- atdc(x, seed = 0)` |
| cluster of every row | `model.labels_` (from 0) | `fit$labels` (from 1) |
| number of clusters | `model.n_clusters_` | `fit$n_clusters` |
| threshold in use | `model.threshold_`, `model.threshold_method_` | `fit$threshold`, `fit$threshold_method` |
| density peaks | `model.peaks_` | `fit$peaks` |
| vertices | `model.vertices_`, `model.vertex_indices_` | `fit$vertices`, `fit$vertex_indices` |
| another threshold | `model.get_labels(threshold=1.0)` | `get_labels(fit, threshold = 1)` |
| another number of clusters | `model.get_labels(n_clusters=2)` | `get_labels(fit, n_clusters = 2)` |
| prominence path (table) | `model.prominence_path()` | `prominence_path(fit)` |
| which clusters are united | `model.cut_table()` | `cut_table(fit)` |
| merge tree figure | `model.plot_tree()` | `plot_tree(fit)` or `plot(fit)` |
| prominence path figure | `model.plot_path()` | `plot_path(fit)` or `plot(fit, type = "path")` |
| cluster figure | `model.plot_clusters()` | `plot_clusters(fit)` or `plot(fit, type = "clusters")` |
| display coordinates of your own | `model.plot_clusters(embedding=E)` | `plot_clusters(fit, embedding = E)` |
| intrinsic dimension | `model.intrinsic_dim_` | `fit$intrinsic_dim` |
| notes and warnings | `model.diagnostics_` | `fit$diagnostics` |
| reference threshold in the fit | `ATDC(threshold="reference")` | `atdc(x, threshold = "reference")` |
| reference floor afterwards | `model.reference_floor()` | `fit$reference <- reference_floor(fit)` |
| principal components in the fit | `ATDC(pca="mle")` | `atdc(x, pca = "mle")` |
| the PCA step | `model.pca_` | `fit$pca` |
| eigenvalues and diagnostics | `model.pca_.table()`, `model.plot_pca()` | `as.data.frame(fit$pca)`, `plot_pca(fit)` |
| feature matrix (scores) | `model.features_` | `fit$features` |
| transform new rows | `model.pca_.transform(X_new)` | `predict(fit$pca, x_new)` |
| the PCA step on its own | `pca_select(X, method="mle")` | `pca_select(x, method = "mle")` |
| cluster of new rows | `model.predict(X_new)` | `predict(fit, x_new)` |
| stability path | `stab = model.stability_path()` | `stab <- stability_path(fit)` |
| stable thresholds | `stab.stable_thresholds()` | `stable_thresholds(stab)` |
| compare with other labels | `model.compare_labels(labels)` | `compare_labels(fit, labels)` |
| summary | `print(model.summary())` | `summary(fit)` |
| report files | `model.report("dir")` | `report(fit, "dir")` |
| everything needed to repeat the fit | `model.parameters()` | `parameters(fit)` |
| tree of your own values and edges | `merge_tree(values, edges)`, `cut_tree(tree, threshold)` | the same |
| example data | `load_example()`, `load_example("noisy")` | the same |
| default rules | `default_n_neighbors(n)`, `default_n_vertices(n)`, `noise_floor(K)` | the same |

## Differences that are intended

* **Indices.** Python counts rows, vertices, peaks and clusters from 0, R
  from 1. Every file written by `report` counts from 1 in both languages,
  so the files are the same.
* **Seeds.** The two languages have different random number generators: the
  same seed does not give the same vertices. To repeat a fit in the other
  language, pass its vertex rows: `atdc(x, vertices = py_vertex_indices + 1)`
  in R, `ATDC(vertices=r_vertex_indices - 1)` in Python. With the same
  vertices the two packages return the same tree and the same labels.
* **Seed handling.** Python: `random_state=None` uses fresh entropy, recorded
  in `model.seed_`. R: `seed = NULL` draws one integer from the session
  generator, so `set.seed()` works as usual; it is recorded in `fit$seed`. A
  seed that is given leaves the session generator untouched.
* **Errors and warnings.** The wording is the same. Python raises
  `ATDCError` (`PCASelectionError` for a failed automatic selection) and
  warns with `ATDCWarning`; R signals conditions of class `atdc_error`
  (`atdc_pca_selection_error`) and `atdc_warning`. Both carry a `code`.
* **Figures.** Python returns Matplotlib axes. R draws with base graphics on
  the current device. The figures show the same content with the same
  layout.

## What is guaranteed to agree

Both packages are tested against the same conformance data. Given the same
data and the same vertices: nearest-neighbour radii agree to a relative
1e-10, densities to 1e-9, the graph, the tree and the labels are identical.
Given the same permutations, parallel analysis selects the same number of
components; the evidence of probabilistic PCA selects the same number; with
the same reference samples the reference floor agrees to 1e-9. Details are
in the specification, section 18.
