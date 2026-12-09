"""Functional tests of the estimator (the list of section 10 of the development plan)."""
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.metrics import adjusted_rand_score

from atdc import ATDC, ATDCError, ATDCWarning, load_example, noise_floor

# ------------------------------------------------------------------ input

@pytest.mark.parametrize("X, code", [
    (np.arange(40.0), "not_matrix"),                                   # a vector
    (np.zeros((5, 4, 3)), "not_matrix"),
    (np.zeros((30, 0)), "not_matrix"),
    (np.array([["a", "b"]] * 30), "not_numeric"),
    (pd.DataFrame({"x": np.arange(30.0), "g": ["a"] * 30}), "not_numeric"),
    (np.zeros((19, 2)), "too_few_rows"),
])
def test_invalid_input(X, code):
    with pytest.raises(ATDCError) as err:
        ATDC().fit(X)
    assert err.value.code == code


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_missing_and_infinite_values_are_an_error(bad):
    X = np.random.default_rng(0).standard_normal((50, 3))
    X[7, 1] = bad
    with pytest.raises(ATDCError, match="does not impute") as err:
        ATDC().fit(X)
    assert err.value.code == "non_finite"


def test_accepts_data_frames_lists_and_integers(example):
    X = example[0][:400]
    a = ATDC(random_state=0).fit(X)
    b = ATDC(random_state=0).fit(pd.DataFrame(X, columns=["u", "v"]))
    c = ATDC(random_state=0).fit(X.tolist())
    assert np.array_equal(a.labels_, b.labels_) and np.array_equal(a.labels_, c.labels_)
    ints = np.random.default_rng(0).integers(0, 1000, (200, 2))
    assert ATDC(random_state=0).fit(ints).n_samples_ == 200


@pytest.mark.parametrize("kwargs, code", [
    ({"n_neighbors": 1}, "bad_n_neighbors"), ({"n_neighbors": 3000}, "bad_n_neighbors"),
    ({"n_neighbors": 10.5}, "bad_n_neighbors"), ({"n_vertices": 5}, "bad_n_vertices"),
    ({"n_graph_neighbors": 0}, "bad_n_graph_neighbors"), ({"dim": "intrinsic"}, "bad_dim"), ({"dim": -1}, "bad_dim"),
    ({"threshold": 0}, "bad_threshold"), ({"threshold": "auto"}, "bad_threshold"),
    ({"threshold": float("nan")}, "bad_threshold"), ({"n_clusters": 0}, "bad_n_clusters"),
    ({"threshold": 1.0, "n_clusters": 3}, "threshold_and_n_clusters"),
    ({"threshold": "reference", "n_clusters": 3}, "threshold_and_n_clusters"),
    ({"vertices": [0, 1, 2]}, "bad_vertices"), ({"vertices": list(range(20)) + [0]}, "bad_vertices"),
    ({"vertices": list(range(2990, 3010))}, "bad_vertices"), ({"random_state": -1}, "bad_seed"),
    ({"random_state": 1.5}, "bad_seed"), ({"n_reference": 0}, "bad_count"), ({"n_permutations": 0}, "bad_count"),
    ({"algorithm": "hnsw"}, "bad_argument"),
])
def test_invalid_arguments(example, kwargs, code):
    with pytest.raises(ATDCError) as err:
        ATDC(**kwargs).fit(example[0])
    assert err.value.code == code


def test_neighbours_beyond_the_sample():
    X = np.random.default_rng(0).standard_normal((30, 2))
    with pytest.raises(ATDCError, match="between 2 and n - 1 = 29"):
        ATDC(n_neighbors=30).fit(X)
    assert ATDC(n_neighbors=29).fit(X).n_neighbors_ == 29
    assert ATDC(n_vertices=10 ** 6).fit(X).n_vertices_ == 30              # more vertices than rows: all rows
    model = ATDC(n_graph_neighbors=100, n_vertices=102).fit(np.random.default_rng(1).standard_normal((60, 2)))
    assert model.n_vertices_ == 60                                        # graph uses min(k, m - 1) neighbours


def test_smallest_sample():
    X = np.random.default_rng(0).standard_normal((20, 2))
    model = ATDC().fit(X)
    assert (model.n_neighbors_, model.n_vertices_, model.n_clusters_) == (10, 20, 1)


# ------------------------------------------------------------- behaviour

def test_one_cluster():
    X = np.random.default_rng(0).standard_normal((2000, 2))
    model = ATDC(random_state=0).fit(X)
    assert model.n_clusters_ == 1 and set(model.labels_) == {0}
    assert model.prominence_path()["n_clusters"].min() >= 1


def test_several_clusters(example, fitted):
    X, y = example
    assert fitted.n_clusters_ == 5 and adjusted_rand_score(y, fitted.labels_) > 0.95
    assert fitted.labels_.shape == (3000,) and fitted.labels_.min() == 0
    heights = fitted.peaks_.loc[fitted.peaks_["prominence"] >= fitted.threshold_].sort_values("cluster")["height"]
    assert heights.is_monotonic_decreasing                                # clusters numbered by peak height
    assert fitted.threshold_ == pytest.approx(noise_floor(100)) and fitted.threshold_method_ == "noise_floor"
    assert fitted.tree_.n_roots == 1 and fitted.intrinsic_dim_ == pytest.approx(2.0, abs=0.2)
    assert fitted.peaks_["size_rows"].sum() == 3000 and fitted.peaks_["size_vertices"].sum() == fitted.n_vertices_


def test_duplicates():
    rng = np.random.default_rng(0)
    X = np.r_[rng.standard_normal((300, 2)), np.tile([[5.0, 5.0]], (150, 1))]
    with pytest.warns(ATDCWarning, match="exact duplicates"):
        model = ATDC(n_neighbors=20, random_state=0).fit(X)
    assert "duplicates_capped" in [d["code"] for d in model.diagnostics_]
    assert np.all(np.isfinite(model.vertices_["density"])) and model.labels_.shape == (450,)
    X2 = np.r_[X[:300], X[:300]]                                         # every row twice: no zero radius
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ATDC(random_state=0).fit(X2)
    with pytest.raises(ATDCError) as err:
        ATDC(n_neighbors=5).fit(np.ones((40, 2)))
    assert err.value.code == "all_radii_zero"


def test_high_dimension_is_flagged_but_not_refused():
    rng = np.random.default_rng(0)
    with pytest.warns(ATDCWarning, match="not reliable"):
        high = ATDC(random_state=0).fit(rng.standard_normal((3000, 30)))
    assert high.intrinsic_dim_ > 10 and "intrinsic_dim_high" in [d["code"] for d in high.diagnostics_]
    assert high.labels_.shape == (3000,)                                  # a result is still returned
    with warnings.catch_warnings():
        warnings.simplefilter("error")                                    # a note is not a warning
        mid = ATDC(random_state=0).fit(rng.standard_normal((3000, 7)))
    assert 5 < mid.intrinsic_dim_ <= 10
    assert [d for d in mid.diagnostics_ if d["code"] == "intrinsic_dim_moderate"][0]["level"] == "note"
    # the number of columns is not the intrinsic dimension: a plane in 30 columns raises nothing
    plane = rng.standard_normal((3000, 2)) @ rng.standard_normal((2, 30))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        low = ATDC(random_state=0).fit(plane)
    assert low.intrinsic_dim_ < 3 and low.n_features_ == 30 and not low.diagnostics_


def test_dim_argument_changes_the_unit_not_the_tree(example):
    X = example[0]
    a = ATDC(random_state=0, n_clusters=5).fit(X)
    b = ATDC(random_state=0, n_clusters=5, dim="ambient").fit(X)
    c = ATDC(random_state=0, n_clusters=5, dim=7.5).fit(X)
    assert np.array_equal(a.labels_, b.labels_) and np.array_equal(a.labels_, c.labels_)
    assert (b.dim_, c.dim_) == (2.0, 7.5) and a.dim_ == a.intrinsic_dim_ == c.intrinsic_dim_
    ratio = c.peaks_["prominence"][1:5].to_numpy() / b.peaks_["prominence"][1:5].to_numpy()
    np.testing.assert_allclose(ratio, 7.5 / 2.0)


# ------------------------------------------------------------ thresholds

def test_manual_threshold_and_number_of_clusters(example, fitted):
    X = example[0]
    coarse = ATDC(random_state=0, threshold=2.0).fit(X)
    assert coarse.n_clusters_ == 2 and coarse.threshold_ == 2.0 and coarse.threshold_method_ == "manual"
    assert np.array_equal(coarse.labels_, fitted.get_labels(threshold=2.0))
    three = ATDC(random_state=0, n_clusters=3).fit(X)
    assert three.n_clusters_ == 3 and three.threshold_method_ == "n_clusters"
    assert np.array_equal(three.labels_, fitted.get_labels(n_clusters=3))
    assert np.array_equal(fitted.get_labels(), fitted.labels_)
    assert np.array_equal(fitted.get_labels(threshold="noise_floor"), fitted.labels_)
    with pytest.raises(ATDCError):
        fitted.get_labels(threshold=1.0, n_clusters=2)
    with pytest.warns(ATDCWarning, match="cannot be met exactly"):
        many = ATDC(random_state=0, n_clusters=10 ** 4).fit(X)
    assert many.n_clusters_ == many.tree_.n_peaks


def test_partitions_are_nested(fitted):
    table = fitted.cut_table()
    assert table.columns.tolist() == ["cluster", "size_rows", "n_clusters_4", "n_clusters_3", "n_clusters_2",
                                      "n_clusters_1"]
    assert table["size_rows"].sum() == 3000 and table["n_clusters_1"].eq(0).all()
    for k in (4, 3, 2):
        fine, coarse = fitted.get_labels(n_clusters=k + 1), fitted.get_labels(n_clusters=k)
        assert len(set(zip(fine.tolist(), coarse.tolist()))) == k + 1
    assert fitted.cut_table(n_clusters=[5, 2]).columns.tolist() == ["cluster", "size_rows", "n_clusters_2"]


def test_reference_threshold():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((3000, 12))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plain = ATDC(random_state=0).fit(X)
        ref = ATDC(random_state=0, threshold="reference").fit(X)
        again = ATDC(random_state=0, threshold="reference").fit(X)
        other = ATDC(random_state=1, threshold="reference").fit(X)
    r = ref.reference_
    assert r.n_reference == 10 and r.values.shape == (10,) and r.floor == r.values.max() and r.seed == 0
    assert r.threshold == max(r.noise_floor, r.floor) == ref.threshold_ and ref.threshold_method_ == "reference"
    assert r.elapsed > 0 and "Gaussian" in r.model and r.eigenvalues.shape == (12,)
    assert ref.threshold_ >= plain.threshold_ and ref.n_clusters_ <= plain.n_clusters_
    np.testing.assert_array_equal(r.values, again.reference_.values)             # reproducible from the seed
    assert not np.array_equal(r.values, other.reference_.values)
    np.testing.assert_array_equal(ref.vertex_indices_, plain.vertex_indices_)    # stages do not disturb each other
    if r.floor > r.noise_floor:
        assert "reference_above_noise" in [d["code"] for d in ref.diagnostics_]
    # computed afterwards, with another number of samples and an explicit seed
    late = plain.reference_floor(n_reference=3, random_state=5)
    assert late.n_reference == 3 and plain.reference_ is late and plain.threshold_ == plain.noise_floor_
    assert np.array_equal(plain.get_labels(threshold="reference"), plain.get_labels(threshold=late.threshold))
    assert "reference" in plain.timings_


def test_reference_requires_a_computed_floor(fitted):
    fresh = ATDC(random_state=0).fit(np.random.default_rng(0).standard_normal((200, 2)))
    with pytest.raises(ATDCError) as err:
        fresh.get_labels(threshold="reference")
    assert err.value.code == "reference_missing"


def test_reference_in_two_dimensions_stays_below_the_noise_floor(example):
    model = ATDC(random_state=0, threshold="reference", n_reference=5).fit(example[0])
    assert model.reference_.floor < model.noise_floor_ and model.threshold_ == model.noise_floor_
    assert model.n_clusters_ == 5


# ------------------------------------------------------- reproducibility

def test_seed(example):
    X = np.r_[example[0], example[0] + 0.01]                            # 6 000 rows: vertices are drawn
    a, b = ATDC(random_state=3).fit(X), ATDC(random_state=3).fit(X)
    c = ATDC(random_state=4).fit(X)
    assert a.n_vertices_ == 4000 and np.array_equal(a.vertex_indices_, b.vertex_indices_)
    assert np.array_equal(a.labels_, b.labels_) and not np.array_equal(a.vertex_indices_, c.vertex_indices_)
    assert np.all(np.diff(a.vertex_indices_) > 0)
    free = ATDC().fit(X)
    assert free.seed_ >= 0
    replay = ATDC(random_state=free.seed_).fit(X)                        # the recorded entropy repeats the fit
    assert np.array_equal(free.vertex_indices_, replay.vertex_indices_)
    given = ATDC(vertices=a.vertex_indices_).fit(X)
    assert np.array_equal(given.labels_, a.labels_)
    shuffled = ATDC(vertices=a.vertex_indices_[::-1]).fit(X)
    assert np.array_equal(shuffled.labels_, a.labels_)                   # used in increasing order


def test_scikit_learn_interface(example):
    X = example[0]
    model = ATDC(n_neighbors=50, random_state=0)
    assert model.get_params()["n_neighbors"] == 50 and clone(model).get_params() == model.get_params()
    assert model.set_params(threshold=1.0).threshold == 1.0
    labels = clone(model).fit_predict(X)
    assert labels.shape == (3000,)
    with pytest.raises(ATDCError) as err:
        ATDC().predict(X)
    assert err.value.code == "not_fitted"


def test_predict(example, fitted):
    X = example[0]
    assert np.array_equal(fitted.predict(X), fitted.labels_)
    assert fitted.predict(np.array([[0.0, 0.0], [7.8, 4.3]])).tolist() == [
        fitted.labels_[np.argmin(((X - [0, 0]) ** 2).sum(1))],
        fitted.labels_[np.argmin(((X - [7.8, 4.3]) ** 2).sum(1))]]
    with pytest.raises(ATDCError) as err:
        fitted.predict(np.zeros((3, 5)))
    assert err.value.code == "bad_new_data"
    std = ATDC(standardize=True, random_state=0).fit(X * np.array([1.0, 50.0]))
    assert np.array_equal(std.predict(X * np.array([1.0, 50.0])), std.labels_)


def test_standardize(example):
    X = example[0] * np.array([1.0, 1000.0])
    raw = ATDC(random_state=0).fit(X)
    std = ATDC(random_state=0, standardize=True).fit(X)
    assert "scale_ratio" in [d["code"] for d in raw.diagnostics_]
    assert "scale_ratio" not in [d["code"] for d in std.diagnostics_]
    assert std.n_clusters_ == 5
    const = np.c_[example[0], np.full(3000, 2.0)]
    model = ATDC(random_state=0, standardize=True).fit(const)
    assert "constant_columns" in [d["code"] for d in model.diagnostics_] and model.n_clusters_ == 5


def test_tables(fitted):
    peaks = fitted.peaks_
    assert peaks.columns.tolist() == ["peak", "vertex", "row", "height", "saddle", "prominence", "density_ratio",
                                      "parent", "n_clusters", "cluster", "size_vertices", "size_rows"]
    assert peaks["prominence"].iloc[0] == np.inf and pd.isna(peaks["parent"].iloc[0])
    assert np.allclose(peaks["density_ratio"].iloc[1:], np.exp(peaks["prominence"].iloc[1:]))
    path = fitted.prominence_path()
    assert path["threshold"].is_monotonic_increasing and path["n_clusters"].is_monotonic_decreasing
    assert path["n_clusters"].iloc[0] == fitted.tree_.n_peaks
    v = fitted.vertices_
    assert v.columns.tolist() == ["vertex", "row", "radius", "density", "basin", "cluster"] and len(v) == 3000
    assert load_example("noisy").shape == (3000, 12)
