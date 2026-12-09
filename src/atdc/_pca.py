"""Centring, standardising and principal components (specification, section 4).

Four modes: none, parallel (parallel analysis, permutation form), mle
(evidence of probabilistic PCA, Minka 2000) and manual. Both automatic rules
are existing methods; neither estimates the number of components that is
best for a density cluster tree.
"""
from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.special import gammaln

from ._messages import ATDCError, ATDCWarning, PCASelectionError, text

PCA_MODES = ("none", "parallel", "mle", "manual")
QUANTILE = 0.95
RANK_TOLERANCE = 1e-12


# ------------------------------------------------------------ decomposition

def center_scale(X, standardize: bool):
    """Column means, scales (1 unless ``standardize``) and the number of constant columns."""
    mean = X.mean(axis=0)
    if not standardize:
        return mean, np.ones(X.shape[1]), 0
    constant = X.max(axis=0) == X.min(axis=0)
    scale = np.where(constant, 1.0, X.std(axis=0, ddof=1))
    return mean, scale, int(constant.sum())


def _eigenvalues(Z):
    """Eigenvalues of the covariance matrix of the centred matrix Z, decreasing."""
    n, d = Z.shape
    M = (Z.T @ Z if d <= n else Z @ Z.T) / (n - 1.0)
    ev = np.linalg.eigvalsh(M)[::-1]
    return np.maximum(ev[:min(n, d)], 0.0)


def decompose(Z):
    """Eigenvalues (decreasing), eigenvectors (columns) and rank of the covariance of Z.

    Sign rule: the entry of largest absolute value of every eigenvector is
    positive (the first such entry on ties).
    """
    n, d = Z.shape
    if d <= n:
        ev, vec = np.linalg.eigh(Z.T @ Z / (n - 1.0))
        ev, vec = ev[::-1], vec[:, ::-1]
    else:
        ev, u = np.linalg.eigh(Z @ Z.T / (n - 1.0))
        ev, u = ev[::-1], u[:, ::-1]
        with np.errstate(divide="ignore", invalid="ignore"):
            vec = (Z.T @ u) / np.sqrt((n - 1.0) * np.maximum(ev, 0.0))[None, :]
    ev = np.maximum(ev, 0.0)
    rank = int(np.sum(ev > RANK_TOLERANCE * ev[0])) if ev[0] > 0 else 0
    ev, vec = ev[:rank].copy(), np.array(vec[:, :rank])
    pivot = np.argmax(np.abs(vec), axis=0)
    vec *= np.sign(vec[pivot, np.arange(rank)])[None, :]
    return ev, vec, rank


# ------------------------------------------------------- parallel analysis

def parallel_analysis(Z, n_permutations: int = 20, rng=None, permutations=None):
    """Null eigenvalues of the permutation form of parallel analysis.

    Every column of the centred matrix ``Z`` is permuted independently; the
    eigenvalues of the covariance matrix of the permuted matrix are returned
    for every draw (rows) and rank (columns).

    Parameters
    ----------
    Z : array (n, d), centred (and scaled if requested)
    n_permutations : int
    rng : numpy.random.Generator, optional
    permutations : array (B, n, d) of row indices from 0, optional
        Explicit permutations (``permuted[:, j] = Z[permutations[b][:, j], j]``);
        for tests of agreement between implementations.

    Returns
    -------
    ndarray (B, min(n, d))
    """
    Z = np.asarray(Z, dtype=float)
    if permutations is not None:
        permutations = np.asarray(permutations)
        return np.array([_eigenvalues(np.take_along_axis(Z, p, axis=0)) for p in permutations])
    rng = np.random.default_rng() if rng is None else rng
    return np.array([_eigenvalues(rng.permuted(Z, axis=0)) for _ in range(int(n_permutations))])


# ------------------------------------------------------------ Minka's rule

def minka_log_evidence(eigenvalues, n: int):
    """Laplace approximation of the log evidence of probabilistic PCA with
    k = 1 .. d - 1 components (Minka 2000, eq. 30; the expression used by
    scikit-learn's ``PCA(n_components="mle")``).

    ``eigenvalues``: all d eigenvalues of the covariance matrix, decreasing,
    positive and distinct. Returns an array of length d - 1.
    """
    ev = np.asarray(eigenvalues, dtype=float)
    d = len(ev)
    ks = np.arange(1, d)
    i = np.arange(1, d + 1)
    log_pu = -ks * np.log(2.0) + np.cumsum(gammaln((d - i + 1) / 2.0) - np.log(np.pi) * (d - i + 1) / 2.0)[:-1]
    log_pl = -0.5 * n * np.cumsum(np.log(ev))[:-1]
    v = np.cumsum(ev[::-1])[::-1][1:] / (d - ks)            # mean of the eigenvalues after the k-th
    log_pv = -0.5 * n * (d - ks) * np.log(v)
    m = d * ks - ks * (ks + 1) / 2.0
    log_pp = np.log(2.0 * np.pi) * (m + ks) / 2.0
    upper = np.triu(np.ones((d, d), dtype=bool), 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        diff = np.where(upper, np.log(ev[:, None] - ev[None, :]), 0.0)
        inv = np.where(upper, np.log(1.0 / ev[None, :] - 1.0 / ev[:, None]), 0.0)
    a1 = np.cumsum(diff.sum(axis=1))[:-1]                   # pairs i <= k < or >= j: log(l_i - l_j)
    a2 = np.cumsum(inv.sum(axis=0))[:-1]                    # pairs i < j <= k
    a3 = np.array([(d - k) * np.sum(np.log(1.0 / v[k - 1] - 1.0 / ev[:k])) for k in ks])
    log_az = a1 + a2 + a3 + m * np.log(n)
    return log_pu + log_pl + log_pv + log_pp - 0.5 * log_az - 0.5 * ks * np.log(n)


# ------------------------------------------------------------------ result

@dataclass
class PCAResult:
    """What the preprocessing step did (specification 4.7).

    ``n_components`` is ``None`` and ``status`` is ``"failed"`` when an
    automatic rule could not select a number; ``reason`` says why.
    """

    method: str
    standardize: bool
    n_features_in: int
    n_samples: int
    n_components: int | None
    rank: int
    mean: np.ndarray
    scale: np.ndarray
    components: np.ndarray | None
    eigenvalues: np.ndarray
    explained_variance_ratio: np.ndarray
    cumulative_variance_ratio: np.ndarray
    status: str = "ok"
    reason: str | None = None
    null_quantiles: np.ndarray | None = None
    n_permutations: int | None = None
    quantile: float | None = None
    log_evidence: np.ndarray | None = None
    seed: int | None = None
    elapsed: float = 0.0
    scores: np.ndarray | None = field(default=None, repr=False)

    def transform(self, X):
        """Scores of new rows: ``((X - mean) / scale) @ components``."""
        if self.components is None:
            raise ATDCError("pca_selection_failed", method=self.method, reason=self.reason or "")
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features_in:
            raise ATDCError("bad_new_data", d=self.n_features_in, value=X.shape[-1] if X.ndim else 0)
        return ((X - self.mean) / self.scale) @ self.components

    def table(self) -> pd.DataFrame:
        """One row per component: eigenvalue, variance ratios and the selection diagnostics."""
        r = len(self.eigenvalues)
        out = pd.DataFrame({
            "component": np.arange(1, r + 1),
            "eigenvalue": self.eigenvalues,
            "explained_variance_ratio": self.explained_variance_ratio,
            "cumulative_variance_ratio": self.cumulative_variance_ratio,
        })
        if self.null_quantiles is not None:
            out["null_quantile"] = self.null_quantiles[:r]
        if self.log_evidence is not None:
            out["log_evidence"] = np.r_[self.log_evidence, np.full(r - len(self.log_evidence), np.nan)]
        return out

    def summary(self) -> str:
        """One line: the mode, the number of components kept and the variance they carry."""
        if self.status != "ok":
            return f"PCA ({self.method}): failed - {self.reason}"
        share = self.cumulative_variance_ratio[self.n_components - 1]
        return (f"PCA ({self.method}{', standardized' if self.standardize else ''}): "
                f"{self.n_components} of {self.n_features_in} components, "
                f"{100 * share:.1f} % of the variance")


def run_pca(X, method, n_components=None, standardize=False, n_permutations=20, rng=None, seed=None,
            permutations=None, keep_scores=True) -> PCAResult:
    """Section 4 for ``method`` in parallel / mle / manual. Never raises for a
    failed selection: the result has ``status == "failed"``."""
    t0 = time.perf_counter()
    X = np.asarray(X, dtype=float)
    n, d = X.shape
    mean, scale, _ = center_scale(X, standardize)
    Z = (X - mean) / scale
    ev, vec, rank = decompose(Z)
    total = ev.sum()
    ratio = ev / total if total > 0 else np.zeros_like(ev)
    res = PCAResult(method=method, standardize=bool(standardize), n_features_in=d, n_samples=n, n_components=None,
                    rank=rank, mean=mean, scale=scale, components=None, eigenvalues=ev,
                    explained_variance_ratio=ratio, cumulative_variance_ratio=np.cumsum(ratio), seed=seed)
    q = None
    if method == "manual":
        ok = isinstance(n_components, (int, np.integer)) and not isinstance(n_components, bool)
        if not ok or not 1 <= int(n_components) <= rank:
            raise ATDCError("bad_n_components", max=rank, value=n_components)
        q = int(n_components)
    elif method == "parallel":
        null = parallel_analysis(Z, n_permutations, rng, permutations)
        thresholds = np.quantile(null, QUANTILE, axis=0)
        thresholds = thresholds[:rank]                       # one per reported eigenvalue
        res.null_quantiles, res.n_permutations, res.quantile = thresholds, len(null), QUANTILE
        above = ev > thresholds
        q = int(rank if above.all() else np.argmin(above))
        if q == 0:
            ev1 = float(ev[0]) if rank else 0.0
            res.status, res.reason, q = "failed", text("reasons", "pca_parallel_none", ev=ev1,
                                                       null=float(thresholds[0]) if rank else 0.0), None
    elif method == "mle":
        if d < 2:
            res.status, res.reason = "failed", text("reasons", "pca_mle_dim")
        elif rank < d:
            res.status, res.reason = "failed", text("reasons", "pca_mle_rank", rank=rank, d=d, n=n)
        elif np.any(np.diff(ev) >= 0):
            res.status, res.reason = "failed", text("reasons", "pca_mle_ties")
        else:
            res.log_evidence = minka_log_evidence(ev, n)
            q = int(np.argmax(res.log_evidence)) + 1
    else:
        raise ATDCError("bad_pca", value=method)
    if q is not None:
        res.n_components = q
        res.components = vec[:, :q].copy()
        if keep_scores:
            res.scores = Z @ res.components
    res.elapsed = time.perf_counter() - t0
    return res


def pca_select(X, method="parallel", n_components=None, standardize=False, n_permutations=20,
               random_state=None, permutations=None) -> PCAResult:
    """Run the principal component step of ATDC on its own.

    Parameters
    ----------
    X : array (n, d)
    method : {"parallel", "mle", "manual"}
        ``"parallel"``: parallel analysis, permutation form, 95 % quantile,
        sequential retention. ``"mle"``: evidence of probabilistic PCA
        (Minka 2000). ``"manual"``: ``n_components`` as given.
    n_components : int, only with ``method="manual"``
    standardize : bool
        Divide every column by its standard deviation (correlation matrix).
    n_permutations : int
        Null draws of the parallel analysis.
    random_state : int or None
    permutations : array (B, n, d), optional
        Explicit permutations for the parallel analysis.

    Returns
    -------
    PCAResult
        With ``status == "failed"`` (and a warning) when an automatic rule
        cannot select a number; no number is made up in that case.

    Notes
    -----
    Neither rule estimates the number of components that is best for
    clustering, and principal components discard structure in directions of
    small variance.
    """
    from ._validate import check_count, check_pca_arguments, check_X, seed_sequence

    X = check_X(X)
    check_pca_arguments(method, n_components, standalone=True)
    check_count("n_permutations", n_permutations)
    seed, children = seed_sequence(random_state)
    res = run_pca(X, method, n_components, bool(standardize), n_permutations,
                  np.random.default_rng(children[1]), seed, permutations)
    if res.status != "ok":
        warnings.warn(text("warnings", "pca_selection_failed", method=method, reason=res.reason), ATDCWarning,
                      stacklevel=2)
    elif method == "mle" and res.n_components == res.n_features_in - 1:
        warnings.warn(text("warnings", "pca_mle_boundary", q=res.n_components, d=res.n_features_in), ATDCWarning,
                      stacklevel=2)
    return res


__all__ = ["PCAResult", "pca_select", "parallel_analysis", "minka_log_evidence", "PCASelectionError"]
