"""Merge tree of vertex values on a graph (specification, sections 8, 9 and 11).

The tree is the 0-dimensional superlevel persistence of the values on the
graph, and the partition rule is that of ToMATo (Chazal et al. 2013).
Nothing here is new; the module fixes the orders and the tie rules so that
two implementations give the same tree.

Vertices are numbered from 0 in this module.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ._messages import ATDCError


def _find(parent: list, x: int) -> int:
    root = x
    while parent[root] != root:
        root = parent[root]
    while parent[x] != root:
        parent[x], x = root, parent[x]
    return root


class MergeTree:
    """The merge tree of ``values`` on the undirected graph ``edges``.

    Attributes
    ----------
    values : ndarray (m,)
    edges : ndarray (E, 2), undirected, without loops and repetitions
    rank : ndarray (m,)
        Position of every vertex in the order "higher first" (decreasing
        value, ties by index).
    basin : ndarray (m,)
        The peak (vertex) reached from every vertex by steepest ascent.
    peak_vertex : ndarray (P,)
        The peaks in the order of the peaks table: roots first by decreasing
        height, then by decreasing prominence (ties by height order).
    height, saddle, prominence : ndarray (P,)
        Saddle level is ``-inf`` and prominence ``inf`` for roots.
    parent : ndarray (P,)
        Table position of the peak that survives the merge; -1 for roots.
    saddle_edge : ndarray (P, 2)
        The edge (two vertices) at which the peak dies; -1 for roots.
    n_roots : int
        Number of connected components of the graph.
    """

    def __init__(self, values, edges):
        f = np.asarray(values, dtype=float)
        if f.ndim != 1 or f.size == 0:
            raise ATDCError("bad_tree_input", problem="values must be a non-empty vector")
        if not np.all(np.isfinite(f)):
            raise ATDCError("bad_tree_input", problem="values must be finite")
        m = f.size
        e = np.asarray(edges)
        if e.size == 0:
            e = np.empty((0, 2), dtype=np.int64)
        if e.ndim != 2 or e.shape[1] != 2:
            raise ATDCError("bad_tree_input", problem="edges must have two columns")
        if e.size and (not np.all(e == np.floor(e)) or e.min() < 0 or e.max() >= m):
            raise ATDCError("bad_tree_input", problem="edges refer to vertices that do not exist")
        e = e.astype(np.int64)
        a, b = np.minimum(e[:, 0], e[:, 1]), np.maximum(e[:, 0], e[:, 1])
        keep = a != b
        key = np.unique(a[keep] * m + b[keep])
        e = np.stack([key // m, key % m], axis=1)

        order = np.lexsort((np.arange(m), -f))          # highest first, ties by index
        rank = np.empty(m, dtype=np.int64)
        rank[order] = np.arange(m)

        # steepest ascent: every vertex points to its highest higher neighbour
        up = np.arange(m)
        if len(e):
            src = np.concatenate([e[:, 0], e[:, 1]])
            dst = np.concatenate([e[:, 1], e[:, 0]])
            higher = rank[dst] < rank[src]
            src, dst = src[higher], dst[higher]
            o = np.lexsort((rank[dst], src))
            src, dst = src[o], dst[o]
            first = np.ones(len(src), dtype=bool)
            first[1:] = src[1:] != src[:-1]
            up[src[first]] = dst[first]
        basin = up.copy()
        while True:
            nxt = basin[basin]
            if np.array_equal(nxt, basin):
                break
            basin = nxt
        peaks = np.flatnonzero(up == np.arange(m))

        # Kruskal over the edges that join two basins, in the edge order of 8.1.
        # Sorting by (rank of the lower endpoint, rank of the higher endpoint)
        # is that order: the weight of an edge is the value of its lower endpoint.
        dying, surviving, level, edge_u, edge_v = [], [], [], [], []
        if len(e):
            r0, r1 = rank[e[:, 0]], rank[e[:, 1]]
            lo, hi = np.maximum(r0, r1), np.minimum(r0, r1)
            crossing = np.flatnonzero(basin[e[:, 0]] != basin[e[:, 1]])
            o = crossing[np.lexsort((hi[crossing], lo[crossing]))]
            ba, bb = basin[e[o, 0]], basin[e[o, 1]]
            pair = np.minimum(ba, bb) * m + np.maximum(ba, bb)
            _, first = np.unique(pair, return_index=True)   # best edge of every pair of basins
            o = o[np.sort(first)]
            comp = list(range(m))                           # union-find over peaks; root = highest peak
            rk = rank.tolist()
            for u, v, w in zip(e[o, 0].tolist(), e[o, 1].tolist(), f[order[lo[o]]].tolist()):
                pa, pb = _find(comp, int(basin[u])), _find(comp, int(basin[v]))
                if pa == pb:
                    continue
                if rk[pa] > rk[pb]:
                    pa, pb = pb, pa
                comp[pb] = pa
                dying.append(pb)
                surviving.append(pa)
                level.append(w)
                edge_u.append(u)
                edge_v.append(v)
        dying = np.asarray(dying, dtype=np.int64)
        died = np.zeros(m, dtype=bool)
        died[dying] = True
        roots = peaks[~died[peaks]]
        roots = roots[np.argsort(rank[roots])]

        prom = f[dying] - np.asarray(level, dtype=float)
        o = np.lexsort((rank[dying], -prom))                # decreasing prominence, ties by height order
        self.values, self.edges, self.rank, self.basin = f, e, rank, basin
        self.n_vertices, self.n_roots = m, len(roots)
        self.peak_vertex = np.concatenate([roots, dying[o]])
        P = len(self.peak_vertex)
        self.height = f[self.peak_vertex]
        self.saddle = np.concatenate([np.full(len(roots), -np.inf), np.asarray(level, dtype=float)[o]])
        self.prominence = self.height - self.saddle
        position = np.full(m, -1, dtype=np.int64)
        position[self.peak_vertex] = np.arange(P)
        self._position = position
        self.parent = np.concatenate([np.full(len(roots), -1, dtype=np.int64),
                                      position[np.asarray(surviving, dtype=np.int64)[o]]])
        sedge = np.stack([np.asarray(edge_u, dtype=np.int64), np.asarray(edge_v, dtype=np.int64)], axis=1)
        self.saddle_edge = np.concatenate([np.full((len(roots), 2), -1, dtype=np.int64),
                                           sedge.reshape(-1, 2)[o]])
        # replay order of 9.1: table position of the peak that dies in the i-th event
        inverse = np.empty(len(o), dtype=np.int64)
        inverse[o] = np.arange(len(o))
        self._event_order = len(roots) + inverse

    # ------------------------------------------------------------------ cuts

    @property
    def n_peaks(self) -> int:
        return len(self.peak_vertex)

    def n_clusters(self, threshold: float) -> int:
        """Number of clusters at a threshold: roots and peaks of prominence >= threshold."""
        return int(np.sum(self.prominence >= threshold))

    def threshold_for(self, n_clusters: int):
        """Threshold of the partition with ``n_clusters`` clusters (specification 9.2).

        Returns ``(threshold, reason)``; ``reason`` is ``None`` or the code of
        why the number cannot be met exactly.
        """
        k = int(n_clusters)
        if k < self.n_roots:
            raise ATDCError("n_clusters_below_roots", value=k, roots=self.n_roots)
        finite = self.prominence[self.n_roots:]
        if k == self.n_roots:
            top = float(finite[0]) if len(finite) else 1.0
            return float(np.nextafter(top, np.inf)) if len(finite) else top, None
        if k > self.n_peaks:
            return float(finite[-1]) if len(finite) else 1.0, "n_clusters_too_many"
        tau = float(finite[k - self.n_roots - 1])
        return tau, ("n_clusters_ties" if self.n_clusters(tau) != k else None)

    def cut_peaks(self, threshold: float) -> np.ndarray:
        """For every peak (table order), the table position of the peak whose
        cluster it belongs to at ``threshold`` (ToMATo's rule, specification 9.1)."""
        P = self.n_peaks
        comp = list(range(P))                               # union-find over peaks; root = highest peak
        pos, rank = self._position, self.rank
        peak_rank = rank[self.peak_vertex].tolist()
        height = self.height.tolist()
        for t in self._event_order.tolist():
            u, v = self.saddle_edge[t]
            a = _find(comp, int(pos[self.basin[u]]))
            b = _find(comp, int(pos[self.basin[v]]))
            if a == b:
                continue
            if peak_rank[a] > peak_rank[b]:
                a, b = b, a
            if height[b] - self.saddle[t] < threshold:
                comp[b] = a
        return np.asarray([_find(comp, i) for i in range(P)], dtype=np.int64)

    def cut(self, threshold: float) -> np.ndarray:
        """Cluster of every vertex at ``threshold``: integers from 0, numbered
        by decreasing height of the cluster's peak."""
        owner = self.cut_peaks(threshold)
        kept = np.unique(owner)
        kept = kept[np.argsort(self.rank[self.peak_vertex[kept]])]
        number = np.full(self.n_peaks, -1, dtype=np.int64)
        number[kept] = np.arange(len(kept))
        return number[owner][self._position[self.basin]]

    # ---------------------------------------------------------------- tables

    def peaks_table(self, threshold: float | None = None, vertex_rows=None, nearest=None) -> pd.DataFrame:
        """The prominence path table (specification 11.1), 0-based."""
        P = self.n_peaks
        basin_pos = self._position[self.basin]
        table = pd.DataFrame({
            "peak": np.arange(P),
            "vertex": self.peak_vertex,
            "height": self.height,
            "saddle": self.saddle,
            "prominence": self.prominence,
            "density_ratio": np.exp(self.prominence),
            "parent": pd.array(np.where(self.parent < 0, pd.NA, self.parent), dtype="Int64"),
            "n_clusters": [self.n_clusters(p) for p in self.prominence],
            "size_vertices": np.bincount(basin_pos, minlength=P),
        })
        if vertex_rows is not None:
            table.insert(2, "row", np.asarray(vertex_rows)[self.peak_vertex])
        if threshold is not None:
            table.insert(table.columns.get_loc("size_vertices"), "cluster",
                         self.cut(threshold)[self.peak_vertex])
        if nearest is not None:
            table["size_rows"] = np.bincount(basin_pos[np.asarray(nearest)], minlength=P)
        return table

    def path_table(self) -> pd.DataFrame:
        """Number of clusters for a threshold equal to each distinct finite prominence."""
        finite = np.unique(self.prominence[np.isfinite(self.prominence)])
        return pd.DataFrame({"threshold": finite, "n_clusters": [self.n_clusters(t) for t in finite]})


def merge_tree(values, edges) -> MergeTree:
    """Merge tree of vertex ``values`` on the undirected graph given by ``edges``.

    Parameters
    ----------
    values : array of shape (m,)
        One finite value per vertex (for ATDC: the log-density).
    edges : array of shape (E, 2)
        Vertex indices from 0. Direction, repetitions and loops are ignored.

    Returns
    -------
    MergeTree
    """
    return MergeTree(values, edges)


def cut_tree(tree: MergeTree, threshold: float) -> np.ndarray:
    """Cluster of every vertex of ``tree`` at a prominence ``threshold`` (from 0)."""
    threshold = float(threshold)
    if not threshold > 0:
        raise ATDCError("bad_threshold", value=threshold)
    return tree.cut(threshold)
