"""Checks of the input and of the arguments (specification, sections 2 and 3)."""
from __future__ import annotations

import numbers

import numpy as np

from ._messages import ATDCError

PCA_MODES = ("none", "parallel", "mle", "manual")
THRESHOLD_MODES = ("noise_floor", "reference")
MIN_ROWS = 20


def _is_int(value) -> bool:
    return isinstance(value, (numbers.Integral, np.integer)) and not isinstance(value, (bool, np.bool_))


def _is_number(value) -> bool:
    return isinstance(value, (numbers.Real, np.floating, np.integer)) and not isinstance(value, (bool, np.bool_))


def check_X(X, min_rows: int = MIN_ROWS) -> np.ndarray:
    """A C-contiguous float64 matrix, or an error of the specification."""
    try:
        import pandas as pd

        if isinstance(X, pd.DataFrame):
            bad = [str(c) for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])
                   or pd.api.types.is_bool_dtype(X[c])]
            if bad:
                raise ATDCError("not_numeric", what="non-numeric column(s) " + ", ".join(bad[:5]))
            X = X.to_numpy()
    except ImportError:  # pragma: no cover
        pass
    if hasattr(X, "toarray") and hasattr(X, "nnz"):
        raise ATDCError("not_matrix", what="a sparse matrix (convert it to a dense array first)")
    try:
        arr = np.asarray(X)
    except Exception:
        raise ATDCError("not_numeric", what=type(X).__name__) from None
    if arr.dtype.kind not in "fiu":
        raise ATDCError("not_numeric", what=f"values of type {arr.dtype}")
    if arr.ndim != 2:
        raise ATDCError("not_matrix", what=f"an array with {arr.ndim} dimension(s)")
    if arr.shape[1] < 1:
        raise ATDCError("not_matrix", what="an array without columns")
    arr = np.ascontiguousarray(arr, dtype=float)
    bad = int(arr.size - np.count_nonzero(np.isfinite(arr)))
    if bad:
        raise ATDCError("non_finite", count=bad)
    if arr.shape[0] < min_rows:
        raise ATDCError("too_few_rows", n=arr.shape[0])
    return arr


def check_count(name: str, value) -> int:
    if not _is_int(value) or value < 1:
        raise ATDCError("bad_count", name=name, value=value)
    return int(value)


def check_pca_arguments(pca, n_components, standalone: bool = False) -> None:
    modes = PCA_MODES[1:] if standalone else PCA_MODES
    if not isinstance(pca, str) or pca not in modes:
        raise ATDCError("bad_pca", value=pca)
    if pca == "manual" and n_components is None:
        raise ATDCError("n_components_required")
    if pca != "manual" and n_components is not None:
        raise ATDCError("n_components_not_allowed", value=pca)


def check_threshold(threshold, allow_reference: bool = True):
    """Returns the mode name or the number."""
    if isinstance(threshold, str):
        if threshold in THRESHOLD_MODES and (allow_reference or threshold != "reference"):
            return threshold
        raise ATDCError("bad_threshold", value=threshold)
    if not _is_number(threshold) or not np.isfinite(threshold) or threshold <= 0:
        raise ATDCError("bad_threshold", value=threshold)
    return float(threshold)


def check_dim(dim):
    if isinstance(dim, str):
        if dim in ("auto", "ambient"):
            return dim
        raise ATDCError("bad_dim", value=dim)
    if not _is_number(dim) or not np.isfinite(dim) or dim <= 0:
        raise ATDCError("bad_dim", value=dim)
    return float(dim)


def check_n_clusters(n_clusters):
    if n_clusters is None:
        return None
    if not _is_int(n_clusters) or n_clusters < 1:
        raise ATDCError("bad_n_clusters", value=n_clusters)
    return int(n_clusters)


def check_sizes(n, n_neighbors, n_vertices, n_graph_neighbors):
    """Resolved (K, m, k_graph) for n rows."""
    from ._density import default_n_neighbors, default_n_vertices

    if not _is_int(n_graph_neighbors) or n_graph_neighbors < 1:
        raise ATDCError("bad_n_graph_neighbors", value=n_graph_neighbors)
    k_graph = int(n_graph_neighbors)
    if n_neighbors is None:
        K = default_n_neighbors(n)
    elif not _is_int(n_neighbors) or not 2 <= n_neighbors <= n - 1:
        raise ATDCError("bad_n_neighbors", max=n - 1, value=n_neighbors)
    else:
        K = int(n_neighbors)
    if n_vertices is None:
        m = default_n_vertices(n)
    elif not _is_int(n_vertices) or n_vertices < min(k_graph + 2, n):
        raise ATDCError("bad_n_vertices", min=min(k_graph + 2, n), value=n_vertices)
    else:
        m = int(min(n_vertices, n))
    return K, m, k_graph


def check_vertices(vertices, n: int, k_graph: int) -> np.ndarray:
    arr = np.asarray(vertices)
    need = min(k_graph + 2, n)
    if arr.ndim != 1 or arr.dtype.kind not in "iu":
        raise ATDCError("bad_vertices", min=need, problem="they must be a vector of integers")
    if arr.size < need:
        raise ATDCError("bad_vertices", min=need, problem=f"got {arr.size}")
    if arr.min() < 0 or arr.max() >= n:
        raise ATDCError("bad_vertices", min=need, problem="some are outside the rows of X")
    out = np.unique(arr.astype(np.int64))
    if out.size != arr.size:
        raise ATDCError("bad_vertices", min=need, problem="some are repeated")
    return out


def seed_sequence(random_state):
    """(recorded seed, four spawned children: vertices, parallel analysis, reference, stability)."""
    if random_state is None:
        ss = np.random.SeedSequence()
    elif _is_int(random_state) and random_state >= 0:
        ss = np.random.SeedSequence(int(random_state))
    else:
        raise ATDCError("bad_seed", value=random_state)
    return int(ss.entropy), ss.spawn(4)
