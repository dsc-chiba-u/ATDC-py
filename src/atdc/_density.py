"""kNN log-density, intrinsic dimension, default rules (specification, sections 3, 6 and 10.1)."""
from __future__ import annotations

import numpy as np
from scipy.special import digamma, gammaln, polygamma


def default_n_neighbors(n: int) -> int:
    """K = min(100, max(10, floor(n / 20)))."""
    return int(min(100, max(10, n // 20)))


def default_n_vertices(n: int) -> int:
    """m = min(n, 4000)."""
    return int(min(n, 4000))


def noise_floor(n_neighbors: int) -> float:
    """3.5 * sqrt(2 * trigamma(K)): 3.5 standard errors of the difference of two
    independent kNN log-density estimates. A rule of thumb, not a test."""
    return float(3.5 * np.sqrt(2.0 * polygamma(1, n_neighbors)))


def log_density(radius, n_neighbors: int, n: int, dim: float):
    """f = digamma(K) - log(n - 1) - log V_D - D log r_K, with V_D the volume of the unit D-ball."""
    log_unit_ball = 0.5 * dim * np.log(np.pi) - gammaln(0.5 * dim + 1.0)
    return digamma(n_neighbors) - np.log(n - 1.0) - log_unit_ball - dim * np.log(radius)


def intrinsic_dimension(dist) -> float:
    """Levina-Bickel maximum-likelihood estimate with the averaging of MacKay
    and Ghahramani, from sorted distances to the K nearest other rows.

    Terms with a zero distance are skipped; points whose sum is zero or not
    finite are left out of the mean.
    """
    dist = np.asarray(dist, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        lr = np.log(dist[:, -1:] / dist[:, :-1])
    ok = np.isfinite(lr)
    s = np.where(ok, lr, 0.0).sum(axis=1) / np.maximum(ok.sum(axis=1), 1)
    s = s[np.isfinite(s) & (s > 0)]
    return float(1.0 / s.mean()) if s.size else float("nan")
