"""Stability under resampling and comparison of partitions (specification, section 13).

Resampling stability is an existing idea (Ben-Hur et al. 2002; Hennig 2007).
A stable partition is not a complete one: a group too small for the chosen
number of vertices is missed in every replicate.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from . import _validate as V
from ._messages import ATDCError
from ._neighbors import nearest_vertex

MIN_STABILITY = 0.8


@dataclass
class StabilityResult:
    """Stability path: one row per threshold.

    ``table`` has the columns ``threshold``, ``n_clusters`` (of the original
    fit), ``stability`` (mean adjusted Rand index between consecutive
    replicates), ``count_mode`` and ``count_agreement``.
    """

    table: pd.DataFrame
    n_replicates: int
    fraction: float
    noise_floor: float
    threshold: float
    seed: int

    @property
    def at_threshold(self) -> float:
        """Stability of the reported partition."""
        i = int(np.argmin(np.abs(self.table["threshold"].to_numpy() - self.threshold)))
        return float(self.table["stability"].iloc[i])

    def stable_thresholds(self, min_stability: float = MIN_STABILITY) -> pd.DataFrame:
        """Thresholds at or above the noise floor whose partition has at least
        two clusters and a stability of at least ``min_stability``, finest first.

        An empty table means that no partition into several clusters is
        stable at this resolution. 0.8 is a convention, not a test.
        """
        t = self.table
        keep = (t["threshold"] >= self.noise_floor) & (t["n_clusters"] >= 2) & (t["stability"] >= min_stability)
        return t[keep].sort_values("threshold").reset_index(drop=True)

    def plot(self, ax=None):
        """The stability path figure; see :func:`atdc.plot_stability`."""
        from ._plots import plot_stability

        return plot_stability(self, ax)


def default_thresholds(model, n_grid: int = 25) -> np.ndarray:
    """25 values, geometric from half the noise floor to the larger of twice
    the noise floor and the largest finite prominence, plus the threshold in use."""
    tau0 = model.noise_floor_
    finite = model.tree_.prominence[np.isfinite(model.tree_.prominence)]
    top = max(float(finite.max()) if finite.size else 0.0, 2.0 * tau0)
    return np.unique(np.r_[np.geomspace(tau0 / 2.0, top, n_grid), model.threshold_])


def stability_path(model, n_replicates: int = 20, fraction: float = 0.8, thresholds=None,
                   random_state=None) -> StabilityResult:
    """Stability of the partitions of a fitted model under resampling of the rows.

    Each replicate draws ``ceil(fraction * n)`` rows without replacement,
    draws vertices among them, fits the tree in the same feature matrix with
    the same settings, and labels all rows by their nearest vertex. Needs
    ``n_replicates`` additional fits.

    Parameters
    ----------
    model : fitted ATDC
    n_replicates : int, default 20
    fraction : float in (0, 1), default 0.8
    thresholds : array, optional
        Default: :func:`default_thresholds`.
    random_state : int, optional
        Default: the stream derived from the seed of the fit.

    Returns
    -------
    StabilityResult

    Notes
    -----
    With a PCA mode the stability is that of the tree given the
    representation: the components are not selected again in the replicates.
    """
    from ._estimator import _core_tree, _draw_vertices

    model._check_fitted()
    B = V.check_count("n_replicates", n_replicates)
    if B < 2:
        raise ATDCError("bad_count", name="n_replicates", value=n_replicates)
    if not V._is_number(fraction) or not 0 < fraction < 1:
        raise ATDCError("bad_argument", name="fraction", problem="must be a number between 0 and 1")
    if random_state is None:
        seed, child = model.seed_, model._children[3]
    else:
        seed, children = V.seed_sequence(random_state)
        child = children[3]
    rng = np.random.default_rng(child)
    taus = default_thresholds(model) if thresholds is None else np.unique(
        [V.check_threshold(float(t), allow_reference=False) for t in np.atleast_1d(thresholds)])
    F, n = model._F, model.n_samples_
    K, m, k_graph = model.n_neighbors_, model.n_vertices_, model.n_graph_neighbors_
    ns = int(np.ceil(fraction * n))
    if ns < k_graph + 2:
        raise ATDCError("bad_argument", name="fraction", problem="too few rows remain in a replicate")
    T = len(taus)
    ari = np.zeros(T)
    counts = np.empty((B, T), dtype=np.int64)
    first = previous = None
    for b in range(B):
        rows = np.sort(rng.choice(n, size=ns, replace=False))
        Fb = F[rows]
        vrows = _draw_vertices(ns, m, rng)
        tree = _core_tree(Fb, vrows, min(K, ns - 1), k_graph, model.dim_, model.algorithm)
        nearest = nearest_vertex(F, Fb[vrows], model.algorithm)
        labels = np.empty((T, n), dtype=np.int32)
        for j, tau in enumerate(taus):
            vertex_labels = tree.cut(tau)
            counts[b, j] = vertex_labels.max() + 1
            labels[j] = vertex_labels[nearest]
        if previous is not None:
            ari += [adjusted_rand_score(previous[j], labels[j]) for j in range(T)]
        else:
            first = labels
        previous = labels
    ari += [adjusted_rand_score(previous[j], first[j]) for j in range(T)]
    mode, agreement = [], []
    for j in range(T):
        values, freq = np.unique(counts[:, j], return_counts=True)
        mode.append(int(values[np.argmax(freq)]))
        agreement.append(float(freq.max() / B))
    table = pd.DataFrame({"threshold": taus, "n_clusters": [model.tree_.n_clusters(t) for t in taus],
                          "stability": ari / B, "count_mode": mode, "count_agreement": agreement})
    return StabilityResult(table, B, float(fraction), model.noise_floor_, model.threshold_, seed)


@dataclass
class Comparison:
    """Agreement between two partitions of the same rows.

    Attributes
    ----------
    ari : float
        Adjusted Rand index (Hubert and Arabie 1985).
    nmi : float
        Normalised mutual information, arithmetic normalisation.
    contingency : DataFrame
        Rows: clusters; columns: the reference labels.
    """

    ari: float
    nmi: float
    contingency: pd.DataFrame

    def __str__(self) -> str:
        return (f"adjusted Rand index {self.ari:.3f}, normalised mutual information {self.nmi:.3f}\n"
                f"{self.contingency.to_string()}")


def compare_labels(labels, reference) -> Comparison:
    """Adjusted Rand index, normalised mutual information (arithmetic
    normalisation) and contingency table of two label vectors.

    Agreement with another method is information, not the criterion of
    success of a density tree: k-means separates groups that no density
    valley separates, and cuts through regions of uniform density.
    """
    a, b = np.asarray(labels), np.asarray(reference)
    if a.ndim != 1 or b.ndim != 1 or len(a) != len(b):
        raise ATDCError("bad_labels", n=len(a), value=b.shape[0] if b.ndim else 0)
    table = pd.crosstab(pd.Series(a, name="cluster"), pd.Series(b, name="reference"))
    return Comparison(float(adjusted_rand_score(b, a)), float(normalized_mutual_info_score(b, a)), table)
