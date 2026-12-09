"""Exact nearest-neighbour searches (specification, sections 6.1, 7 and 9.1).

Two exact back-ends: a k-d tree for few columns and blocked matrix products
otherwise. Both return the same neighbours up to ties. Approximate search is
not offered: only m queries are made, so an index on all n rows costs more
than the exact queries it would replace (measured in Phase A).

The matrix search has two forms with the same result. For tables of moderate
size the queries are taken in blocks, each against all rows. For large
tables that form reads the whole table once per block of a few queries, and
its time grows faster than the number of rows; there the rows are taken in
blocks instead, each read once, and only candidates below a query's current
k-th best distance are looked at.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

# Work arrays of the matrix search stay below this many elements (64 MB of doubles).
_BLOCK = 8_000_000
# The density search goes over blocks of rows when a block of queries would hold fewer than this
# many queries (more than 250 000 rows); measured: equal at 100 000 rows, 1.3 times faster at
# 300 000 and 2.2 times at a million rows in 50 columns.
_MIN_QUERIES_PER_BLOCK = 32


def _use_tree(p: int, algorithm: str, n: int = 0, step: str = "density") -> bool:
    """Which exact search is the faster one (measured; the result is the same).

    ``step="density"``: a few thousand queries among all n rows. A k-d tree
    wins up to 6 columns, and up to 10 columns for very large tables, where
    the matrix search grows with n and the tree hardly does.
    ``step="assign"``: every row against the vertices (and the vertex graph):
    a k-d tree on the vertices wins up to about 8 columns.
    """
    if algorithm != "auto":
        return algorithm == "kd_tree"
    if step == "density":
        return p <= 6 or (p <= 10 and n >= 500_000)
    return p <= 8


def _brute_knn(Q, X, k, exclude=None):
    """Indices of the k nearest rows of X for every row of Q (unsorted
    candidates are sorted by the expanded squared distance)."""
    x2 = np.einsum("ij,ij->i", X, X)
    out = np.empty((len(Q), k), dtype=np.int64)
    step = max(1, int(_BLOCK / max(len(X), 1)))
    for s in range(0, len(Q), step):
        q = Q[s:s + step]
        d2 = q @ X.T
        d2 *= -2.0
        d2 += x2[None, :]
        if exclude is not None:
            d2[np.arange(len(q)), exclude[s:s + step]] = np.inf
        if k < d2.shape[1]:
            part = np.argpartition(d2, k - 1, axis=1)[:, :k]
        else:
            part = np.broadcast_to(np.arange(d2.shape[1]), d2.shape).copy()
        dd = np.take_along_axis(d2, part, axis=1)
        out[s:s + step] = np.take_along_axis(part, np.argsort(dd, axis=1, kind="stable"), axis=1)
    return out


def _brute_knn_rows(Q, X, k, exclude=None):
    """The same neighbours as :func:`_brute_knn`, with the rows of X read once, in blocks.

    The first block gives every query k candidates. From then on an entry of
    a block matters only if it is below the query's current k-th best value;
    these few entries are merged into the kept candidates. Needs k < len(X).
    """
    m, n = len(Q), len(X)
    size = max(k + 1, int(_BLOCK / max(m, 1)))
    rows = np.arange(m)
    best_v = best_i = bound = None
    for s in range(0, n, size):
        Xb = X[s:s + size]
        d2 = Q @ Xb.T
        d2 *= -2.0
        d2 += np.einsum("ij,ij->i", Xb, Xb)[None, :]
        if exclude is not None:
            inside = (exclude >= s) & (exclude < s + len(Xb))
            d2[rows[inside], exclude[inside] - s] = np.inf
        if best_v is None:                                   # first block (more than k rows): k candidates per query
            best_i = np.argpartition(d2, k - 1, axis=1)[:, :k].astype(np.int64)
            best_v = np.take_along_axis(d2, best_i, axis=1)
            bound = best_v.max(axis=1)
            continue
        r, c = np.nonzero(d2 < bound[:, None])               # row-major: r is sorted
        if not len(r):
            continue
        count = np.bincount(r, minlength=m)
        hit = np.flatnonzero(count)
        first = np.concatenate([[0], np.cumsum(count)[:-1]])
        column = k + np.arange(len(r)) - first[r]            # position of a candidate among its query's
        slot = np.searchsorted(hit, r)
        v = np.full((len(hit), k + int(count.max())), np.inf)
        i = np.zeros(v.shape, dtype=np.int64)
        v[:, :k], i[:, :k] = best_v[hit], best_i[hit]
        v[slot, column], i[slot, column] = d2[r, c], c + s
        keep = np.argpartition(v, k - 1, axis=1)[:, :k]
        best_v[hit], best_i[hit] = np.take_along_axis(v, keep, axis=1), np.take_along_axis(i, keep, axis=1)
        bound[hit] = best_v[hit].max(axis=1)
    return np.take_along_axis(best_i, np.argsort(best_v, axis=1, kind="stable"), axis=1)


def _distances(X, Q, ind):
    """Distances from Q[i] to X[ind[i]] from coordinate differences."""
    out = np.empty(ind.shape)
    step = max(1, int(_BLOCK / max(ind.shape[1] * X.shape[1], 1)))
    for s in range(0, len(Q), step):
        diff = X[ind[s:s + step]] - Q[s:s + step, None, :]
        out[s:s + step] = np.sqrt(np.einsum("ijk,ijk->ij", diff, diff))
    return out


def knn_other_rows(F, rows, k, algorithm="auto"):
    """Sorted distances from the rows ``rows`` of F to their k nearest OTHER rows of F.

    The row itself is excluded; a different row with the same coordinates is not.
    """
    Q = F[rows]
    if _use_tree(F.shape[1], algorithm, len(F), "density"):
        dist, ind = cKDTree(F).query(Q, k + 1)
        own = ind == np.asarray(rows)[:, None]
        # drop the row itself; if it is not among the k + 1 (more than k exact
        # duplicates precede it) drop the last entry: all kept distances are 0
        own[~own.any(axis=1), -1] = True
        first = np.argmax(own, axis=1)
        own[:] = False
        own[np.arange(len(Q)), first] = True
        return dist[~own].reshape(len(Q), k)
    by_rows = _BLOCK // max(len(F), 1) < _MIN_QUERIES_PER_BLOCK
    ind = (_brute_knn_rows if by_rows else _brute_knn)(Q, F, k, exclude=np.asarray(rows))
    return np.sort(_distances(F, Q, ind), axis=1)


def knn_graph_edges(V, k, algorithm="auto"):
    """Undirected edges {u, v}: v among the k nearest other vertices of u, or u among those of v."""
    m = len(V)
    k = min(int(k), m - 1)
    if _use_tree(V.shape[1], algorithm, m, "assign"):
        ind = cKDTree(V).query(V, k + 1)[1]
        own = ind == np.arange(m)[:, None]
        own[~own.any(axis=1), -1] = True
        first = np.argmax(own, axis=1)
        own[:] = False
        own[np.arange(m), first] = True
        ind = ind[~own].reshape(m, k)
    else:
        ind = _brute_knn(V, V, k, exclude=np.arange(m))
    src = np.repeat(np.arange(m), k)
    dst = ind.ravel()
    a, b = np.minimum(src, dst), np.maximum(src, dst)
    key = np.unique(a * m + b)
    return np.stack([key // m, key % m], axis=1)


def nearest_vertex(F, V, algorithm="auto"):
    """Index of the nearest row of V for every row of F."""
    if _use_tree(V.shape[1], algorithm, len(F), "assign"):
        return cKDTree(V).query(F, 1)[1].astype(np.int64)
    half = 0.5 * np.einsum("ij,ij->i", V, V)
    out = np.empty(len(F), dtype=np.int64)
    step = max(1, int(_BLOCK / max(len(V), 1)))
    for s in range(0, len(F), step):
        score = F[s:s + step] @ V.T
        score -= half[None, :]
        out[s:s + step] = np.argmax(score, axis=1)
    return out
