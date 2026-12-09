"""The numerical library underneath the package.

These tests do not exercise ATDC. They compare the operations the exact
matrix search relies on with slower forms that do not use the linear algebra
library. If one of them fails, the installation is at fault — for example a
BLAS that miscomputes matrix products on this processor — and failures of
other tests follow from it; ``python tools/environment.py`` prints what to
report.
"""
import numpy as np
import pytest

SHAPES = [(60, 500, 3), (250, 400, 8), (500, 500, 12), (100, 2000, 30), (7, 5000, 50), (2, 300, 2), (300, 300, 9)]


@pytest.mark.parametrize("m, n, d", SHAPES)
def test_matrix_products_agree_with_plain_sums(m, n, d):
    rng = np.random.default_rng(m + n + d)
    Q, X = rng.standard_normal((m, d)), rng.standard_normal((n, d))
    plain = np.einsum("ik,jk->ij", Q, X, optimize=False)         # loops of einsum, no BLAS
    np.testing.assert_allclose(Q @ X.T, plain, rtol=0, atol=1e-10)
    np.testing.assert_allclose(Q[: m // 2 + 1] @ X[: n // 2].T, plain[: m // 2 + 1, : n // 2], rtol=0, atol=1e-10)
    np.testing.assert_allclose(np.einsum("ij,ij->i", X, X), (X * X).sum(axis=1), rtol=1e-12)


@pytest.mark.parametrize("m, n, k", [(60, 500, 10), (500, 500, 100), (40, 300, 299), (8, 100000, 100)])
def test_partition_agrees_with_sort(m, n, k):
    values = np.random.default_rng(m + n + k).standard_normal((m, n))
    part = np.argpartition(values, k - 1, axis=1)[:, :k]
    chosen = np.sort(np.take_along_axis(values, part, axis=1), axis=1)
    np.testing.assert_array_equal(chosen, np.sort(values, axis=1)[:, :k])
