"""Pipeline on given data and vertices: the tolerances of specification 18."""
import warnings

import numpy as np
import pytest

from atdc import ATDC
from atdc import _neighbors as neighbors
from conftest import load_cases

CASES = load_cases("pipeline")


def _fit(case, **extra):
    args = dict(case["arguments"])
    if "vertices" in args:
        args["vertices"] = np.asarray(args["vertices"]) - 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ATDC(**args, **extra).fit(np.asarray(case["X"]))


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
@pytest.mark.parametrize("algorithm", ["auto", "kd_tree", "brute"])
def test_conformance(case, algorithm):
    _check(_fit(case, algorithm=algorithm), case["expected"])


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_conformance_with_the_search_over_blocks_of_rows(case, monkeypatch):
    # the form used for large tables, forced here, with blocks small enough that there are several
    monkeypatch.setattr(neighbors, "_MIN_QUERIES_PER_BLOCK", 10 ** 12)
    monkeypatch.setattr(neighbors, "_BLOCK", 3000)
    _check(_fit(case, algorithm="brute"), case["expected"])


def _check(model, exp):
    assert model.n_neighbors_ == exp["n_neighbors"] and model.n_vertices_ == exp["n_vertices"]
    np.testing.assert_allclose(model.noise_floor_, exp["noise_floor"], rtol=1e-12)
    np.testing.assert_allclose(model.vertices_["radius"], exp["radius"], rtol=1e-10)
    np.testing.assert_allclose(model.vertices_["density"], exp["density"], rtol=0, atol=1e-9)
    np.testing.assert_allclose(model.intrinsic_dim_, exp["intrinsic_dim"], rtol=1e-9)
    np.testing.assert_allclose(model.dim_, exp["dim"], rtol=1e-9)
    assert (model.tree_.edges + 1).tolist() == exp["edges"]
    tree = model.tree_
    assert (tree.peak_vertex + 1).tolist() == [p["vertex"] for p in exp["peaks"]]
    assert (model.peaks_["row"] + 1).tolist() == [p["row"] for p in exp["peaks"]]
    np.testing.assert_allclose(tree.height, [p["height"] for p in exp["peaks"]], rtol=0, atol=1e-9)
    finite = [p["saddle"] for p in exp["peaks"] if p["saddle"] is not None]
    np.testing.assert_allclose(tree.saddle[np.isfinite(tree.saddle)], finite, rtol=0, atol=1e-9)
    assert [(-1 if p["parent"] is None else p["parent"] - 1) for p in exp["peaks"]] == tree.parent.tolist()
    assert model.n_clusters_ == exp["n_clusters"]
    assert (model.labels_ + 1).tolist() == exp["labels"]
    for cut in exp["cuts"]:
        assert (model.get_labels(threshold=cut["threshold"]) + 1).tolist() == cut["labels"]
    assert sorted(set(item["code"] for item in model.diagnostics_)) == exp["diagnostics"]


def test_backends_agree_in_higher_dimension():
    rng = np.random.default_rng(3)
    X = np.r_[rng.standard_normal((400, 9)), rng.standard_normal((400, 9)) + 4.0]
    a = ATDC(n_vertices=300, random_state=1, algorithm="kd_tree").fit(X)
    b = ATDC(n_vertices=300, random_state=1, algorithm="brute").fit(X)
    np.testing.assert_allclose(a.vertices_["radius"], b.vertices_["radius"], rtol=1e-10)
    assert np.array_equal(a.tree_.edges, b.tree_.edges) and np.array_equal(a.labels_, b.labels_)


@pytest.mark.parametrize("n, d, m, k, block", [(500, 3, 60, 10, 4000), (500, 12, 500, 100, 20000),
                                               (300, 5, 40, 299, 2000), (2000, 30, 100, 25, 10 ** 7),
                                               (64, 2, 64, 5, 100)])
def test_search_over_blocks_of_rows_finds_the_nearest_rows(n, d, m, k, block, monkeypatch):
    rng = np.random.default_rng(n + d)
    X = rng.standard_normal((n, d))
    X[n // 2:n // 2 + 8] = X[0]                               # exact duplicates of a row
    rows = np.sort(rng.choice(n, m, replace=False))
    rows[0] = 0
    full = np.sqrt(((X[rows][:, None, :] - X[None, :, :]) ** 2).sum(axis=2))
    full[np.arange(m), rows] = np.inf
    expected = np.sort(full, axis=1)[:, :k]
    monkeypatch.setattr(neighbors, "_BLOCK", block)
    for search in (neighbors._brute_knn_rows, neighbors._brute_knn):
        ind = search(X[rows], X, k, exclude=rows)
        assert not (ind == rows[:, None]).any() and all(len(set(row)) == k for row in ind.tolist())
        found = np.sort(neighbors._distances(X, X[rows], ind), axis=1)
        np.testing.assert_allclose(found, expected, rtol=1e-9, atol=1e-12)


def test_large_tables_use_the_search_over_blocks_of_rows(monkeypatch):
    rng = np.random.default_rng(5)
    X = np.r_[rng.standard_normal((700, 12)), rng.standard_normal((700, 12)) + 3.0]
    a = ATDC(n_vertices=400, random_state=2, algorithm="brute").fit(X)
    called = []
    original = neighbors._brute_knn_rows
    monkeypatch.setattr(neighbors, "_brute_knn_rows", lambda *args, **kw: called.append(1) or original(*args, **kw))
    monkeypatch.setattr(neighbors, "_BLOCK", 20000)            # 14 queries per block of queries: below the limit
    b = ATDC(n_vertices=400, random_state=2, algorithm="brute").fit(X)
    assert called
    np.testing.assert_allclose(a.vertices_["radius"], b.vertices_["radius"], rtol=1e-10)
    assert np.array_equal(a.tree_.edges, b.tree_.edges) and np.array_equal(a.labels_, b.labels_)
