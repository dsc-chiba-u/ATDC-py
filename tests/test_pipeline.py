"""Pipeline on given data and vertices: the tolerances of specification 18."""
import warnings

import numpy as np
import pytest

from atdc import ATDC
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
    exp = case["expected"]
    model = _fit(case, algorithm=algorithm)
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
