"""Stability path and comparison with other labels (specification 13)."""
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pytest

from atdc import ATDC, ATDCError, compare_labels, stability_path
from conftest import load_cases

B = load_cases("behaviour")


def test_stability_path(example, fitted):
    res = fitted.stability_path(n_replicates=6)
    t = res.table
    assert t.columns.tolist() == B["columns"]["stability"] and len(t) == 26
    assert t["threshold"].is_monotonic_increasing and fitted.threshold_ in t["threshold"].to_numpy()
    assert t["stability"].between(-1, 1).all() and t["count_agreement"].between(0, 1).all()
    assert res.at_threshold > 0.95 and res.n_replicates == 6 and res.noise_floor == fitted.noise_floor_
    stable = res.stable_thresholds()
    assert (stable["threshold"] >= fitted.noise_floor_).all() and (stable["n_clusters"] >= 2).all()
    assert (stable["stability"] >= 0.8).all() and stable["threshold"].is_monotonic_increasing
    assert 5 in stable["n_clusters"].to_numpy()
    again = stability_path(fitted, n_replicates=6)
    np.testing.assert_array_equal(t["stability"], again.table["stability"])       # reproducible from the seed
    other = stability_path(fitted, n_replicates=6, random_state=99)
    assert not np.array_equal(t["stability"], other.table["stability"])
    custom = fitted.stability_path(n_replicates=3, thresholds=[0.5, 2.0])
    assert custom.table["threshold"].tolist() == [0.5, 2.0] and custom.table["n_clusters"].tolist() == [5, 2]
    plt.close(res.plot().figure)


def test_single_cluster_is_never_listed():
    X = np.random.default_rng(0).standard_normal((1500, 2))
    res = ATDC(random_state=0).fit(X).stability_path(n_replicates=4)
    assert res.stable_thresholds().empty


def test_stability_uses_the_representation_of_the_fit():
    from atdc import load_example

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ATDC(pca="manual", n_components=2, random_state=0).fit(load_example("noisy"))
    assert model.stability_path(n_replicates=4).at_threshold > 0.9


def test_arguments(fitted):
    for kwargs in ({"n_replicates": 1}, {"fraction": 1.0}, {"fraction": 0}, {"thresholds": [0.0]}):
        with pytest.raises(ATDCError):
            fitted.stability_path(**kwargs)


def test_compare_labels(example, fitted):
    cmp = fitted.compare_labels(example[1])
    assert cmp.ari > 0.95 and cmp.nmi > 0.9 and cmp.contingency.shape == (5, 5)
    assert "adjusted Rand index" in str(cmp)
    assert fitted.compare_labels(example[1], n_clusters=2).contingency.shape == (2, 5)
    assert compare_labels([0, 0, 1, 1], ["a", "a", "b", "b"]).ari == 1.0
    with pytest.raises(ATDCError):
        fitted.compare_labels(example[1][:10])
