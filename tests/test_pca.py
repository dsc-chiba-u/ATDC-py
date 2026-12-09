"""Principal component step: conformance, the two selection rules, failures, reuse."""
import warnings

import numpy as np
import pytest

from atdc import ATDC, ATDCError, ATDCWarning, PCASelectionError, minka_log_evidence, parallel_analysis, pca_select
from conftest import blobs, load_cases

CASES = load_cases("pca")


def _quiet(*args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pca_select(*args, **kwargs)


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_conformance(case):
    X, exp, std = np.asarray(case["X"]), case["expected"], case["standardize"]
    perms = np.asarray(case["permutations"]) - 1
    par = _quiet(X, "parallel", standardize=std, permutations=perms)
    assert par.rank == exp["rank"]
    np.testing.assert_allclose(par.eigenvalues, exp["eigenvalues"], rtol=1e-10)
    np.testing.assert_allclose(par.explained_variance_ratio, exp["explained_variance_ratio"], rtol=1e-10)
    np.testing.assert_allclose(par.null_quantiles, exp["null_quantiles"], rtol=1e-10)
    assert (par.status, par.n_components) == (exp["parallel"]["status"], exp["parallel"]["n_components"])
    mle = _quiet(X, "mle", standardize=std)
    assert (mle.status, mle.n_components) == (exp["mle"]["status"], exp["mle"]["n_components"])
    if exp["mle"]["log_evidence"] is not None:
        np.testing.assert_allclose(mle.log_evidence, exp["mle"]["log_evidence"], rtol=1e-9)
    man = pca_select(X, "manual", n_components=exp["manual"]["n_components"], standardize=std)
    scale = 1e-8 * np.sqrt(par.eigenvalues[0])
    np.testing.assert_allclose(man.scores[:8], exp["manual"]["scores_first_rows"], rtol=0, atol=scale)
    np.testing.assert_allclose(man.transform(X[:8]), exp["manual"]["transform_first_rows"], rtol=0, atol=scale)
    dist = np.sqrt(((man.scores[:8, None] - man.scores[None, :8]) ** 2).sum(-1))
    np.testing.assert_allclose(dist, exp["manual"]["distances_first_rows"], rtol=0, atol=scale)


def _signal(seed, n=600, d=10, q=3, noise=1.0):
    rng = np.random.default_rng(seed)
    W = np.linalg.qr(rng.standard_normal((d, d)))[0][:, :q] * np.array([6.0, 4.0, 3.0])[:q]
    return rng.standard_normal((n, q)) @ W.T + noise * rng.standard_normal((n, d))


def test_minka_matches_scikit_learn():
    from sklearn.decomposition import PCA
    from sklearn.decomposition._pca import _assess_dimension

    for seed, (n, d, q) in enumerate([(600, 10, 3), (300, 6, 2), (2000, 25, 3), (80, 12, 1)]):
        X = _signal(seed, n, d, q)
        res = pca_select(X, "mle")
        assert res.n_components == PCA(n_components="mle", svd_solver="full").fit(X).n_components_
        ref = [_assess_dimension(res.eigenvalues, k, n) for k in range(1, d)]
        np.testing.assert_allclose(res.log_evidence, ref, rtol=1e-10)
        np.testing.assert_allclose(res.log_evidence, minka_log_evidence(res.eigenvalues, n))


def test_scores_match_scikit_learn_up_to_sign():
    from sklearn.decomposition import PCA

    X = _signal(5)
    res = pca_select(X, "manual", n_components=4)
    ref = PCA(n_components=4, svd_solver="full").fit(X)
    np.testing.assert_allclose(res.eigenvalues[:4], ref.explained_variance_, rtol=1e-10)
    np.testing.assert_allclose(np.abs(res.scores), np.abs(ref.transform(X)), atol=1e-8)
    np.testing.assert_allclose(res.explained_variance_ratio[:4], ref.explained_variance_ratio_, rtol=1e-10)
    assert np.all(res.components[np.argmax(np.abs(res.components), axis=0), np.arange(4)] > 0)   # sign rule


def test_parallel_analysis_rule():
    X = _signal(7, n=800, d=10, q=3)
    res = pca_select(X, "parallel", standardize=True, random_state=0)
    assert res.status == "ok" and res.n_components == 3 and res.n_permutations == 20 and res.quantile == 0.95
    again = pca_select(X, "parallel", standardize=True, random_state=0)
    np.testing.assert_array_equal(res.null_quantiles, again.null_quantiles)       # reproducible from the seed
    other = pca_select(X, "parallel", standardize=True, random_state=1)
    assert not np.array_equal(res.null_quantiles, other.null_quantiles)
    q = res.n_components
    assert np.all(res.eigenvalues[:q] > res.null_quantiles[:q]) and res.eigenvalues[q] <= res.null_quantiles[q]
    null = parallel_analysis((X - X.mean(0)) / X.std(0, ddof=1), 5, np.random.default_rng(0))
    assert null.shape == (5, 10) and np.all(np.diff(null, axis=1) <= 0)
    np.testing.assert_allclose(null.sum(axis=1), 10.0)                            # permutation keeps the variances


def test_parallel_fails_on_independent_columns():
    X = np.random.default_rng(0).standard_normal((500, 6)) * np.arange(1, 7)
    with pytest.warns(ATDCWarning, match="could not select"):
        res = pca_select(X, "parallel", random_state=0)
    assert res.status == "failed" and res.n_components is None and res.scores is None and "no eigenvalue" in res.reason
    assert res.null_quantiles is not None                                         # the diagnostics are there
    with pytest.raises(PCASelectionError) as err:
        ATDC(pca="parallel", random_state=0).fit(X)
    assert err.value.code == "pca_selection_failed" and err.value.result.status == "failed"
    with pytest.raises(ATDCError):
        res.transform(X)


def test_scores_given_as_input_have_no_dependence_left():
    scores = pca_select(_signal(2), "manual", n_components=6).scores
    with pytest.warns(ATDCWarning):
        assert pca_select(scores, "parallel", random_state=0).status == "failed"


def test_mle_conditions():
    rng = np.random.default_rng(0)
    cases = {
        "rank": rng.standard_normal((25, 40)),                                    # fewer rows than columns
        "rank2": np.c_[rng.standard_normal((100, 3)), np.zeros(100)],             # a constant column
        "dim": rng.standard_normal((100, 1)),
    }
    for name, X in cases.items():
        with pytest.warns(ATDCWarning):
            res = pca_select(X, "mle")
        assert res.status == "failed" and res.n_components is None, name
        with pytest.raises(PCASelectionError):
            ATDC(pca="mle").fit(X)
    dup = rng.standard_normal((100, 3))
    with pytest.warns(ATDCWarning):
        assert pca_select(np.c_[dup, dup[:, 0]], "mle").status == "failed"        # exactly dependent columns


def test_mle_boundary_warning():
    X = blobs(0, [[0] * 4, [6] * 4], [300, 300])
    X = X * np.array([1.0, 1.3, 1.7, 2.2])                                         # no isotropic noise subspace
    res = _quiet(X, "mle")
    if res.n_components == X.shape[1] - 1:
        with pytest.warns(ATDCWarning, match="no isotropic noise subspace"):
            model = ATDC(pca="mle", random_state=0).fit(X)
        assert "pca_mle_boundary" in [d["code"] for d in model.diagnostics_]
    assert 1 <= res.n_components <= X.shape[1] - 1                                 # never 0, never all


def test_argument_rules():
    X = _signal(1)
    for kwargs, code in (({"pca": "manual"}, "n_components_required"),
                         ({"pca": "parallel", "n_components": 2}, "n_components_not_allowed"),
                         ({"pca": "mle", "n_components": 2}, "n_components_not_allowed"),
                         ({"pca": "none", "n_components": 2}, "n_components_not_allowed"),
                         ({"pca": "stability"}, "bad_pca"), ({"pca": "auto"}, "bad_pca"),
                         ({"pca": "manual", "n_components": 0}, "bad_n_components"),
                         ({"pca": "manual", "n_components": 11}, "bad_n_components"),
                         ({"pca": "manual", "n_components": 2.5}, "bad_n_components"),
                         ({"standardize": "yes"}, "bad_standardize")):
        with pytest.raises(ATDCError) as err:
            ATDC(**kwargs).fit(X)
        assert err.value.code == code, kwargs
    with pytest.raises(ATDCError):
        pca_select(X, "none")


def test_default_is_no_pca_and_no_scaling():
    X = blobs(1, [[0, 0], [600, 6]], [200, 200]) * np.array([100.0, 1.0])
    model = ATDC(random_state=0).fit(X)
    assert model.pca_ is None and model.n_features_ == 2 and model._F is not None
    np.testing.assert_array_equal(model._F, X)                                    # the data as given
    assert "scale_ratio" in [d["code"] for d in model.diagnostics_]               # a note, not a rescaling


def test_estimator_with_pca_records_and_reuses_the_transformation():
    from atdc import load_example

    X, y = load_example("noisy", return_labels=True)
    model = ATDC(pca="mle", random_state=0).fit(X)
    p = model.pca_
    assert (p.method, p.n_components, p.n_features_in, model.n_features_in_, model.n_features_) == ("mle", 2, 12, 12, 2)
    assert p.status == "ok" and p.eigenvalues.shape == (12,) and np.isclose(p.cumulative_variance_ratio[-1], 1.0)
    assert p.table().columns.tolist()[:4] == ["component", "eigenvalue", "explained_variance_ratio",
                                              "cumulative_variance_ratio"]
    np.testing.assert_allclose(p.transform(X), p.scores, atol=1e-10)
    assert model.features_ is p.scores and model.features_.shape == (3000, 2)
    np.testing.assert_array_equal(model.predict(X), model.labels_)               # nearest vertex after the transform
    assert model.n_clusters_ == 5
    manual = ATDC(pca="manual", n_components=2, random_state=0).fit(X)
    np.testing.assert_array_equal(manual.labels_, model.labels_)                 # same components, same vertices
    std = ATDC(pca="manual", n_components=2, standardize=True, random_state=0).fit(X)
    assert std.pca_.standardize and np.allclose(std.pca_.eigenvalues.sum(), 12.0)


def test_more_columns_than_rows():
    rng = np.random.default_rng(0)
    low = np.r_[rng.standard_normal((30, 2)), rng.standard_normal((30, 2)) + 8.0]
    X = low @ rng.standard_normal((2, 100)) + 0.05 * rng.standard_normal((60, 100))
    res = pca_select(X, "manual", n_components=2)
    assert res.rank <= 59 and res.scores.shape == (60, 2)
    model = ATDC(pca="manual", n_components=2, random_state=0).fit(X)
    assert model.n_clusters_ == 2
