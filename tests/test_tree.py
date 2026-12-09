"""Merge tree on given values and edges: conformance (exact) and properties."""
import numpy as np
import pytest

from atdc import ATDCError, cut_tree, merge_tree
from conftest import load_cases

CASES = load_cases("tree")


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_conformance(case):
    exp = case["expected"]
    edges = np.asarray(case["edges"], dtype=np.int64).reshape(-1, 2) - 1
    tree = merge_tree(case["values"], edges)
    assert tree.n_roots == exp["n_roots"]
    assert (tree.peak_vertex + 1).tolist() == [p["vertex"] for p in exp["peaks"]]
    np.testing.assert_allclose(tree.height, [p["height"] for p in exp["peaks"]], rtol=0, atol=1e-12)
    saddle = [(-np.inf if p["saddle"] is None else p["saddle"]) for p in exp["peaks"]]
    np.testing.assert_allclose(tree.saddle, saddle, rtol=0, atol=1e-12)
    parent = [(-1 if p["parent_vertex"] is None else p["parent_vertex"] - 1) for p in exp["peaks"]]
    got = [(-1 if p < 0 else int(tree.peak_vertex[p])) for p in tree.parent]
    assert got == parent
    assert (tree.basin + 1).tolist() == exp["basin"]
    for cut in exp["cuts"]:
        labels = cut_tree(tree, cut["threshold"])
        assert (labels + 1).tolist() == cut["labels"]
        assert tree.n_clusters(cut["threshold"]) == cut["n_clusters"]


def test_hand_checked_path():
    tree = merge_tree([1, 3, 2, 0.5, 2.5, 4, 1.5], [(i, i + 1) for i in range(6)])
    assert tree.peak_vertex.tolist() == [5, 1]
    assert tree.saddle[1] == 0.5 and tree.prominence[1] == 2.5 and tree.parent.tolist() == [-1, 0]
    assert cut_tree(tree, 2.5).tolist() == [1, 1, 1, 0, 0, 0, 0]       # kept: prominence >= threshold; the
    # lowest vertex (index 3) climbs to its highest neighbour (index 4), so it belongs to the root
    assert cut_tree(tree, 2.6).tolist() == [0] * 7


def _random_tree(seed, m=300, k=5):
    rng = np.random.default_rng(seed)
    pts = rng.standard_normal((m, 2))
    d2 = ((pts[:, None] - pts[None]) ** 2).sum(-1)
    np.fill_diagonal(d2, np.inf)
    nn = np.argsort(d2, axis=1)[:, :k]
    edges = np.array([(u, v) for u in range(m) for v in nn[u]])
    return merge_tree(rng.standard_normal(m), edges)


@pytest.mark.parametrize("seed", range(5))
def test_properties(seed):
    tree = _random_tree(seed)
    finite = np.isfinite(tree.prominence)
    assert np.all(np.diff(tree.prominence[finite]) <= 0)                 # table sorted by prominence
    child = np.flatnonzero(tree.parent >= 0)
    assert np.all(tree.prominence[tree.parent[child]] >= tree.prominence[child])
    assert np.all(tree.height[tree.parent[child]] >= tree.height[child])
    previous = None
    for tau in np.r_[np.unique(tree.prominence[finite]), 1e9]:
        labels = tree.cut(tau)
        assert labels.max() + 1 == tree.n_clusters(tau)                  # one cluster per kept peak
        if previous is not None:                                         # partitions are nested
            assert len(set(zip(previous.tolist(), labels.tolist()))) == previous.max() + 1
        previous = labels
    # clusters are numbered by decreasing peak height
    labels = tree.cut(float(np.median(tree.prominence[finite])))
    tops = [tree.values[labels == c].max() for c in range(labels.max() + 1)]
    assert tops == sorted(tops, reverse=True)


def test_threshold_for():
    tree = _random_tree(11)
    for k in range(tree.n_roots, min(tree.n_peaks, tree.n_roots + 6) + 1):
        tau, reason = tree.threshold_for(k)
        assert reason is None and tree.n_clusters(tau) == k
    tau, reason = tree.threshold_for(tree.n_peaks + 5)
    assert reason == "n_clusters_too_many" and tree.n_clusters(tau) == tree.n_peaks
    tied = merge_tree([5, 1, 4, 2, 3, 0, 1], [(i, i + 1) for i in range(6)])   # two peaks of prominence 1
    tau, reason = tied.threshold_for(3)
    assert reason == "n_clusters_ties" and tied.n_clusters(tau) == 4
    two = merge_tree([1, 2, 3, 4], [(0, 1), (2, 3)])
    with pytest.raises(ATDCError) as err:
        two.threshold_for(1)
    assert err.value.code == "n_clusters_below_roots"


def test_bad_input():
    for values, edges in (([], []), ([1.0, np.nan], [(0, 1)]), ([1.0, 2.0], [(0, 2)]), ([1.0, 2.0], [(0, 1, 1)])):
        with pytest.raises(ATDCError) as err:
            merge_tree(values, edges)
        assert err.value.code == "bad_tree_input"
    with pytest.raises(ATDCError):
        cut_tree(merge_tree([1.0, 2.0], [(0, 1)]), 0.0)
