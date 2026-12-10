# CLAUDE.md — ATDC-py

## What this repository is

The Python package `atdc` (ATDC, A Toolkit for Density Clustering). Its twin
is the R package in `../ATDC-r`. Both implement **one specification**,
`src/atdc/spec/specification.md` (version 1.0), and must give the same
results. Research record and benchmarks are in `../ATDC-experiments`, not
here.

## Rules

- **The specification decides.** A behaviour that the specification does not
  describe is added to the specification first, in both repositories.
- The following files are **byte-identical** in the two repositories;
  `tools/check_sync.sh` verifies it. Change them here, copy them to ATDC-r,
  commit both.
  - `src/atdc/spec/*` ↔ `ATDC-r/inst/spec/*` (specification, `messages.json`)
  - `tests/conformance/*.json` ↔ `ATDC-r/tests/testthat/conformance/*.json`
  - `src/atdc/data/*.csv` ↔ `ATDC-r/inst/extdata/*.csv`
- Conformance data are written by `tools/make_conformance.py`. An expected
  value changes only with a specification change; the script refuses to
  overwrite without `--force`. Thresholds in the cases lie between
  prominences, never at one. On another machine the generator differs from
  the committed files in the last digits (other BLAS, other library
  versions); that is expected and is why the tests compare with the
  tolerances of the specification and CI does not regenerate the files.
- Every message shown to the user comes from `messages.json` (same wording
  in R). Do not write message text in the code.
- Neither package is a port of the other. Argument names, defaults and the
  meaning of every result are the same; the seed follows each language
  (`random_state` here, `seed` in R). Indices are 0-based in memory here and
  1-based in every exported file.
- Nothing in the estimator is a new method (ToMATo, DBSCAN++, Levina–Bickel,
  parallel analysis, Minka's evidence, gap-statistic idea). Never write
  otherwise in code comments or documents. Never call a selected number of
  components "optimal for clustering", and never describe the reference
  threshold as a guarantee for unimodal distributions.
- PCA modes are exactly `none` (default), `parallel`, `mle`, `manual`. No
  `stability` mode; no other graphs, density estimates, distances or
  non-linear reductions (measured, no gain; see ATDC-experiments).
- No compiled code of our own.

## Commands

```sh
python -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest tests            # 177 tests
.venv/bin/ruff check src tests tools
MPLBACKEND=Agg .venv/bin/python tools/make_conformance.py    # prints "unchanged" on the machine that wrote the files
tools/check_sync.sh                         # shared files identical in ATDC-r
tools/cross_language.sh PYTHON RSCRIPT          # same analyses in both languages: report files must be identical
```

## Layout

`src/atdc/`: `_estimator.py` (class `ATDC`), `_tree.py` (merge tree, cuts,
tables), `_neighbors.py`, `_density.py`, `_pca.py`, `_stability.py`,
`_plots.py`, `_report.py`, `_validate.py`, `_messages.py`, `datasets.py`,
`spec/`, `data/`. `tests/`: one file per layer of the specification's
section 18 plus functional tests. `tools/`: conformance generator, example
data generator, sync check.

## Dependencies and the BLAS

- The lower bounds in `pyproject.toml` are tested in CI (job "oldest
  supported dependencies"). NumPy starts at 1.24: the OpenBLAS 0.3.20 of the
  NumPy 1.23 wheels returned wrong matrix products on an Intel Xeon 6975P-C
  runner (its Cooperlake kernels), which showed as wrong neighbours from the
  matrix search in one CI run of three. Found on 9 December 2026 with
  `.github/workflows/blas-check.yml` (started by hand): 1.23.5 wrong on that
  processor, 1.24.4 and 2.0.2 correct on it, all versions correct on AMD
  runners. That run (48242184031) is red on purpose and is the record of the
  finding; the workflow now runs the supported versions only, so a red run
  of it means a fault in a supported version. The red CI run of commit
  20dfa78 is the same fault (NumPy 1.23 was still pinned there).
- If CI fails only in tests of the matrix search, look first at
  `tests/test_environment.py` and at the output of `tools/environment.py`
  in the log: a failure there is the installation, not the package.

## Release and container image

- The version is in `src/atdc/_version.py`, `CITATION.cff` and the README.
  The two packages carry the same version number. A version number is used
  once: an upload to PyPI cannot be replaced.
- `git tag vX.Y.Z && git push origin vX.Y.Z` is the release. It starts
  `publish.yml` (tag must equal the package version; builds, tests the
  wheel, uploads to PyPI by trusted publishing, environment `pypi`) and
  `build_test_push.yml` (images `X.Y.Z` and `X.Y`). A manual run of
  `publish.yml` uploads to TestPyPI instead (environment `testpypi`). PyPI
  and TestPyPI must list this repository, `publish.yml` and the environment
  as a trusted publisher; that is set by the owner of the PyPI account.
- A GitHub Release on the tag is archived by Zenodo (integration enabled by
  the owner); the DOI goes into the README badge and `CITATION.cff`
  afterwards. `CITATION.cff` supplies the metadata of the record: keep it
  valid (`cffconvert --validate`).
- `build_test_push.yml` publishes the image of every push to `main` as
  `latest` and by short commit SHA to `ghcr.io/dsc-chiba-u/atdc-py` and
  `koki/atdc-py` (secrets `DOCKER_USERNAME`, `DOCKER_PASSWORD`); pull
  requests only build and test. The image keeps `tools/environment.py` and
  `docker/smoke_test.py` under `/opt/atdc/`; the R image checks the same
  numbers in its smoke test, so change them together.
- Links and images in the README are absolute URLs: PyPI shows the README
  outside the repository.
- Released: 0.9.1 on 10 December 2026 (tag `v0.9.1`; PyPI; images `0.9.1`
  and `0.9`; GitHub Release; Zenodo 10.5281/zenodo.25032583, all versions
  10.5281/zenodo.25032582). The first upload was refused with
  `invalid-publisher` until the pending publisher for the project `atdc` had
  been registered on pypi.org; the failed job was then run again.
