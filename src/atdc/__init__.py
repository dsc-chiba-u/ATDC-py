"""ATDC: a toolkit for density clustering.

Density cluster trees from a uniform subsample, with the tools to read them:
merge tree, prominence path, thresholds calibrated against a reference
model, an intrinsic-dimension diagnostic and an optional principal component
step. The R package ``atdc`` implements the same specification.

>>> from atdc import ATDC, load_example
>>> model = ATDC(random_state=0).fit(load_example())
>>> model.n_clusters_
5
"""
from ._density import default_n_neighbors, default_n_vertices, intrinsic_dimension, noise_floor
from ._estimator import ATDC, ReferenceResult
from ._messages import SPEC_VERSION, ATDCError, ATDCWarning, PCASelectionError
from ._pca import PCAResult, minka_log_evidence, parallel_analysis, pca_select
from ._plots import plot_clusters, plot_path, plot_pca, plot_stability, plot_tree
from ._stability import Comparison, StabilityResult, compare_labels, stability_path
from ._tree import MergeTree, cut_tree, merge_tree
from ._version import __version__
from .datasets import load_example

__all__ = [
    "ATDC", "ATDCError", "ATDCWarning", "Comparison", "MergeTree", "PCAResult", "PCASelectionError",
    "ReferenceResult", "SPEC_VERSION", "StabilityResult", "__version__", "compare_labels", "cut_tree",
    "default_n_neighbors", "default_n_vertices", "intrinsic_dimension", "load_example", "merge_tree",
    "minka_log_evidence", "noise_floor", "parallel_analysis", "pca_select", "plot_clusters", "plot_path",
    "plot_pca", "plot_stability", "plot_tree", "stability_path",
]
