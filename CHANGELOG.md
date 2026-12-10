# Changelog

## Unreleased

* Zenodo DOIs in `README.md` and `CITATION.cff` (all versions:
  10.5281/zenodo.25032582; version 0.9.1: 10.5281/zenodo.25032583). They were
  added after the release, so the page of 0.9.1 on PyPI does not show them.

## 0.9.1 (2026-12-10)

First release on PyPI.

* The exact matrix search for the densities reads a large table once, in
  blocks of rows, instead of once per block of queries (more than 250 000
  rows; many columns, where the k-d tree is not used). A fit of a million
  rows in 50 columns takes 47 s instead of 79 s on one core (the density
  step 30 s instead of 62 s), and ten times the rows now cost at most nine
  times the time (before: fifteen). Results are unchanged: the same
  neighbours are found, and smaller tables take the same path as before.
* NumPy 1.24 or later is required (before: 1.23). The BLAS bundled with the
  NumPy 1.23 wheels (OpenBLAS 0.3.20) returned wrong matrix products on an
  Intel Xeon 6975P-C in the continuous integration, and with them wrong
  neighbours from the matrix search; NumPy 1.24 (OpenBLAS 0.3.21) and later
  are correct on the same processor. `tools/environment.py --check` and
  `tests/test_environment.py` compare matrix products with plain sums, so
  that a faulty installation is recognised as such.
* Container image (`Dockerfile`, `docker/smoke_test.py`), built, tested and
  published to GHCR (`ghcr.io/dsc-chiba-u/atdc-py`) and Docker Hub
  (`koki/atdc-py`) by `.github/workflows/build_test_push.yml`. The image
  keeps the smoke test and `environment.py`, so that both can be run on the
  machine on which the container runs.
* The package is published to PyPI when a tag `vX.Y.Z` is pushed (TestPyPI
  on a manual run), by trusted publishing; the workflow tests the built
  wheel before the upload.

## 0.9.0 (not released)

First implementation of the common specification 1.0: uniform subsample
density cluster tree, prominence path, cut table, noise floor and reference
threshold, intrinsic-dimension diagnostic, principal component step with four
modes (none, parallel, mle, manual), stability path, plots, report.
