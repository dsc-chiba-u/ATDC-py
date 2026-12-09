"""Plots, summary and report files (specification 16 and 17)."""
import json
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from atdc import ATDC, ATDCError, load_example, pca_select, plot_pca
from atdc._plots import display_coordinates, path_steps, tree_layout
from conftest import load_cases

B = load_cases("behaviour")


@pytest.fixture(scope="module")
def noisy():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ATDC(pca="mle", threshold="reference", random_state=0).fit(load_example("noisy"))


def test_tree_layout(fitted):
    lay = tree_layout(fitted)
    assert lay["shown"].tolist() == [0, 2, 3, 1, 4] and lay["x"].tolist() == [0, 1, 2, 3, 4]
    assert lay["kept"].tolist() == [0, 2, 3, 1, 4] and lay["size"].sum() == 3000
    assert lay["hidden"] == fitted.tree_.n_peaks - 5 and lay["threshold"] == fitted.threshold_
    assert np.all(lay["bottom"] < lay["top"]) and np.isnan(lay["parent_x"][0])
    # no connector crosses a branch: children sit to the right of the parent, later children lower
    tree, order = fitted.tree_, lay["shown"]
    pos = {p: i for i, p in enumerate(order)}
    for p in order[1:]:
        assert pos[tree.parent[p]] < pos[p]
        between = [q for q in order if pos[tree.parent[p]] < pos[q] < pos[p]]
        assert all(tree.saddle[q] >= tree.saddle[p] for q in between)
    coarse = tree_layout(fitted, n_clusters=2)
    assert sorted(k for k in coarse["kept"] if k >= 0) == [0, 1] and coarse["hidden"] == lay["hidden"]
    assert len(tree_layout(fitted, threshold=0.05, max_peaks=8)["shown"]) == 8


def test_path_steps(fitted):
    x, y, lo, hi = path_steps(fitted)
    assert len(x) == len(y) and np.all(np.diff(x) > 0) and np.all(np.diff(y) <= 0) and y[-1] == 1
    for xi, yi in zip(x[1:-1], y[1:-1]):
        assert fitted.tree_.n_clusters(np.nextafter(xi, np.inf)) == yi
    assert lo < fitted.noise_floor_ < hi


def test_plots_run(fitted, noisy):
    for draw in (fitted.plot_tree, fitted.plot_path, fitted.plot_clusters, noisy.plot_tree, noisy.plot_path,
                 noisy.plot_clusters, noisy.plot_pca, lambda: fitted.plot_tree(n_clusters=2),
                 lambda: fitted.plot_clusters(threshold=2.0, max_points=500)):
        ax = draw()
        assert ax.figure is not None
        plt.close(ax.figure)
    fig, ax = plt.subplots()
    assert fitted.plot_path(ax=ax) is ax
    plt.close(fig)
    with pytest.raises(ATDCError):
        fitted.plot_pca()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = pca_select(load_example("noisy"), "parallel", random_state=0)
    plt.close(plot_pca(res).figure)


def test_display_coordinates_are_named(fitted, noisy):
    xy, names, caption = display_coordinates(fitted)
    assert xy.shape == (3000, 2) and names == ("feature column 1", "feature column 2")
    raw = ATDC(random_state=0, threshold=5.0).fit(load_example("noisy")[:, :5])
    xy, names, caption = display_coordinates(raw)
    assert names == ("display PC1", "display PC2") and "5 feature columns" in caption and "display" in caption
    emb = np.random.default_rng(0).standard_normal((3000, 2))
    xy, names, caption = display_coordinates(raw, emb)
    assert xy is not None and "supplied by the caller" in caption
    with pytest.raises(ATDCError):
        display_coordinates(raw, emb[:10])
    one = ATDC(random_state=0).fit(load_example()[:, :1])
    assert display_coordinates(one)[0].shape == (3000, 2)
    plt.close(one.plot_clusters().figure)


def test_summary(fitted, noisy):
    text = fitted.summary()
    for heading in ("Data", "Preprocessing", "Estimator", "Threshold", "Clusters", "Resolution",
                    "Notes and warnings", "Reproduce"):
        assert f"\n{heading}\n" in text
    assert "rows: 3000" in text and "clusters: 5" in text and "pca: none" in text and "seed: 0" in text
    text = noisy.summary()
    assert "input columns: 12" in text and "feature columns (used for distances): 2" in text
    assert "pca: mle, 2 of 12 components kept" in text and "reference floor:" in text and "10 samples" in text


def test_report(tmp_path, fitted, noisy):
    for model, extra in ((fitted, []), (noisy, B["report_files_with_pca"])):
        out = tmp_path / ("pca" if extra else "plain")
        path = model.report(out)
        assert path.endswith("report.md")
        assert sorted(p.name for p in out.iterdir()) == sorted(B["report_files"] + extra)
        for name in ("peaks", "prominence_path", "labels", "vertices") + (("pca",) if extra else ()):
            table = pd.read_csv(out / f"{name}.csv")
            assert table.columns.tolist()[:len(B["columns"][name])] == B["columns"][name]
        peaks, labels = pd.read_csv(out / "peaks.csv"), pd.read_csv(out / "labels.csv")
        vertices = pd.read_csv(out / "vertices.csv")
        # exported indices start at one
        assert peaks["peak"].tolist() == list(range(1, len(peaks) + 1)) and peaks["cluster"].min() == 1
        assert labels["row"].tolist() == list(range(1, 3001)) and labels["cluster"].min() == 1
        assert np.array_equal(labels["cluster"] - 1, model.labels_) and vertices["basin"].min() == 1
        assert peaks["parent"].iloc[1] >= 1 and pd.isna(peaks["parent"].iloc[0])
        params = json.loads((out / "parameters.json").read_text())
        assert list(params) == B["parameters_json_keys"]
        assert params["estimator"]["vertex_rows"][0] >= 1 and params["estimator"]["seed"] == 0
        assert params["software"]["specification"] == "1.0" and params["result"]["n_clusters"] == model.n_clusters_
        html = (out / "report.html").read_text()
        assert "data:image/png;base64," in html and "<h2>Methods</h2>" in html
        assert "## Summary" in (out / "report.md").read_text()
    methods = (tmp_path / "pca" / "methods.md").read_text()
    assert "first 2 of 12 principal components" in methods and "probabilistic PCA (Minka 2000)" in methods
    assert "single Gaussian" in methods and "{" not in methods
    plain = (tmp_path / "plain" / "methods.md").read_text()
    assert "No dimension reduction was applied." in plain and "All 3000 rows were used as vertices." in plain
    assert "noise floor 3.5 sqrt(2 trigamma(K))" in plain and "{" not in plain
    ref = json.loads((tmp_path / "pca" / "parameters.json").read_text())["reference"]
    assert ref["n_reference"] == 10 and len(ref["values"]) == 10 and ref["seed"] == 0


def test_reported_run_can_be_repeated(tmp_path, example):
    X = np.r_[example[0], example[0] + 0.02]
    model = ATDC(random_state=11).fit(X)
    model.report(tmp_path)
    params = json.loads((tmp_path / "parameters.json").read_text())
    again = ATDC(vertices=np.asarray(params["estimator"]["vertex_rows"]) - 1).fit(X)
    assert np.array_equal(again.labels_, model.labels_)
