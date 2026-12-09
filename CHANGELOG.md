# Changelog

## 0.9.1 (unreleased)

* The exact matrix search for the densities reads a large table once, in
  blocks of rows, instead of once per block of queries (more than 250 000
  rows; many columns, where the k-d tree is not used). A fit of a million
  rows in 50 columns takes 47 s instead of 79 s on one core (the density
  step 30 s instead of 62 s), and ten times the rows now cost at most nine
  times the time (before: fifteen). Results are unchanged: the same
  neighbours are found, and smaller tables take the same path as before.

## 0.9.0 (unreleased)

First implementation of the common specification 1.0: uniform subsample
density cluster tree, prominence path, cut table, noise floor and reference
threshold, intrinsic-dimension diagnostic, principal component step with four
modes (none, parallel, mle, manual), stability path, plots, report.
