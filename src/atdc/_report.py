"""Summary text, parameters and report files (specification, section 17).

Exported tables use 1-based indices (rows, vertices, peaks, clusters), so the
files written by the R package and by this package are the same.
"""
from __future__ import annotations

import base64
import html
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd

from ._messages import SPEC_VERSION, text
from ._version import __version__

LANGUAGE = "Python"


def _versions() -> dict:
    import matplotlib
    import scipy
    import sklearn

    return {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__, "pandas": pd.__version__, "matplotlib": matplotlib.__version__}


def resolution(model) -> dict:
    share = 3.0 * model.n_graph_neighbors_ / model.n_vertices_
    return {"share": min(share, 1.0), "rows": int(np.ceil(min(share, 1.0) * model.n_samples_))}


def parameters(model) -> dict:
    """Everything needed to repeat the fit."""
    model._check_fitted()
    ref, pca = model.reference_, model.pca_
    out = {
        "software": {"name": "ATDC", "language": LANGUAGE, "version": __version__,
                     "specification": SPEC_VERSION, "dependencies": _versions()},
        "arguments": {
            "n_neighbors": model.n_neighbors, "n_vertices": model.n_vertices,
            "n_graph_neighbors": model.n_graph_neighbors, "dim": model.dim, "threshold": model.threshold,
            "n_clusters": model.n_clusters, "pca": model.pca, "n_components": model.n_components,
            "standardize": bool(model.standardize), "n_permutations": model.n_permutations,
            "n_reference": model.n_reference, "vertices": "given" if model.vertices is not None else None,
            "seed": model.random_state, "algorithm": model.algorithm,
        },
        "data": {"n_samples": model.n_samples_, "n_features_in": model.n_features_in_,
                 "n_features": model.n_features_, "distance": text("texts", "distance")},
        "estimator": {
            "n_neighbors": model.n_neighbors_, "n_vertices": model.n_vertices_,
            "n_graph_neighbors": model.n_graph_neighbors_, "dim": model.dim_,
            "intrinsic_dim": model.intrinsic_dim_,
            "intrinsic_dim_method": text("texts", "intrinsic_dim_method"),
            "seed": model.seed_, "vertex_rows": (model.vertex_indices_ + 1).tolist(),
        },
        "threshold": {"value": model.threshold_, "method": model.threshold_method_,
                      "noise_floor": model.noise_floor_},
        "result": {"n_clusters": model.n_clusters_, "n_peaks": model.tree_.n_peaks,
                   "n_graph_components": model.tree_.n_roots,
                   "cluster_sizes": np.bincount(model.labels_, minlength=model.n_clusters_).tolist(),
                   "resolution_share": resolution(model)["share"], "resolution_rows": resolution(model)["rows"]},
        "pca": None, "reference": None,
        "diagnostics": list(model.diagnostics_),
        "timings_seconds": {k: float(v) for k, v in model.timings_.items()},
    }
    if pca is not None:
        out["pca"] = {
            "method": pca.method, "standardize": pca.standardize, "n_components": pca.n_components,
            "rank": pca.rank, "n_permutations": pca.n_permutations, "quantile": pca.quantile,
            "explained_variance": float(pca.cumulative_variance_ratio[pca.n_components - 1]),
            "elapsed_seconds": float(pca.elapsed),
        }
    if ref is not None:
        out["reference"] = {"floor": ref.floor, "values": ref.values.tolist(), "n_reference": ref.n_reference,
                            "seed": ref.seed, "model": ref.model, "elapsed_seconds": float(ref.elapsed)}
    return out


def _g(x) -> str:
    return format(float(x), ".3g")


def summary_text(model) -> str:
    """The summary of specification 17: the same headings in both languages."""
    model._check_fitted()
    pca, ref, res = model.pca_, model.reference_, resolution(model)
    sizes = np.bincount(model.labels_, minlength=model.n_clusters_)
    lines = [f"ATDC {__version__} ({LANGUAGE}), specification {SPEC_VERSION}", "", "Data",
             f"  rows: {model.n_samples_}", f"  input columns: {model.n_features_in_}",
             f"  feature columns (used for distances): {model.n_features_}", "", "Preprocessing",
             f"  standardize: {'yes' if model.standardize else 'no'}"]
    if pca is None:
        lines.append("  pca: none")
    else:
        lines.append(f"  pca: {pca.method}, {pca.n_components} of {pca.n_features_in} components kept, "
                     f"{100 * pca.cumulative_variance_ratio[pca.n_components - 1]:.1f} % of the variance")
        if pca.method == "parallel":
            lines.append(f"       {pca.n_permutations} column permutations, 95 % quantile, seed {model.seed_}")
    lines += ["", "Estimator", f"  vertices: {model.n_vertices_}", f"  n_neighbors (density): {model.n_neighbors_}",
              f"  n_graph_neighbors: {model.n_graph_neighbors_}", f"  distance: {text('texts', 'distance')}",
              f"  estimated intrinsic dimension: {_g(model.intrinsic_dim_)}",
              f"  dimension in the density formula: {_g(model.dim_)} (dim = {model.dim})", "", "Threshold",
              f"  prominence threshold: {_g(model.threshold_)} ({model.threshold_method_})",
              f"  noise floor: {_g(model.noise_floor_)}"]
    if ref is not None:
        lines.append(f"  reference floor: {_g(ref.floor)} ({ref.n_reference} samples of a {ref.model}, "
                     f"seed {ref.seed}, {ref.elapsed:.1f} s)")
    else:
        lines.append("  reference floor: not computed")
    lines += ["", "Clusters", f"  clusters: {model.n_clusters_}",
              "  sizes (rows): " + ", ".join(str(int(s)) for s in sizes),
              f"  density peaks in the tree: {model.tree_.n_peaks}",
              f"  connected components of the vertex graph: {model.tree_.n_roots}", "", "Resolution",
              "  " + text("texts", "resolution", k=model.n_graph_neighbors_, m=model.n_vertices_,
                          share=_g(100 * res["share"]), rows=res["rows"]), "", "Notes and warnings"]
    if model.diagnostics_:
        lines += [f"  [{item['level']}] {item['code']}: {item['message']}" for item in model.diagnostics_]
    else:
        lines.append("  none")
    lines += ["", "Reproduce", f"  seed: {model.seed_}",
              "  the vertex rows and all arguments are in parameters.json of the report"]
    return "\n".join(lines)


def methods_text(model) -> str:
    """A Methods paragraph that states what was computed and nothing else."""
    pca, ref = model.pca_, model.reference_
    t = lambda code, **kw: text("methods", code, **kw)                      # noqa: E731
    out = [t("intro", version=__version__, language=LANGUAGE, spec=SPEC_VERSION)]
    if model.standardize:
        out.append(t("standardize"))
    if pca is None:
        out.append(t("pca_none"))
    else:
        out.append(t("pca_" + pca.method, q=pca.n_components, d=pca.n_features_in,
                     share=format(100 * pca.cumulative_variance_ratio[pca.n_components - 1], ".1f"),
                     B=pca.n_permutations, seed=model.seed_))
    n, m = model.n_samples_, model.n_vertices_
    if model.vertices is not None:
        out.append(t("vertices_given", n=n, m=m))
    elif m >= n:
        out.append(t("vertices_all", n=n))
    else:
        out.append(t("vertices_drawn", n=n, m=m, seed=model.seed_))
    how = "dim_" + (model.dim if isinstance(model.dim, str) else "manual")
    out.append(t("density", K=model.n_neighbors_, D=_g(model.dim_), dim_how=t(how), dhat=_g(model.intrinsic_dim_)))
    out.append(t("tree", k=model.n_graph_neighbors_, tau=_g(model.threshold_)))
    if model.threshold_method_ == "reference":
        out.append(t("threshold_reference", noise=_g(model.noise_floor_), B=ref.n_reference, floor=_g(ref.floor),
                     seed=ref.seed))
    else:
        out.append(t("threshold_" + model.threshold_method_))
    out.append(t("labels", k=model.n_clusters_))
    return " ".join(out)


def export_tables(model) -> dict:
    """The tables of the report with 1-based indices (name -> DataFrame)."""
    peaks = model.peaks_.copy()
    for col in ("peak", "vertex", "row", "parent", "cluster"):
        peaks[col] = peaks[col] + 1
    vertices = model.vertices_.copy()
    for col in ("vertex", "row", "basin", "cluster"):
        vertices[col] = vertices[col] + 1
    out = {"peaks": peaks, "prominence_path": model.prominence_path(),
           "labels": pd.DataFrame({"row": np.arange(1, model.n_samples_ + 1), "cluster": model.labels_ + 1}),
           "vertices": vertices}
    if model.pca_ is not None:
        out["pca"] = model.pca_.table()
    return out


def _jsonable(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(type(obj).__name__)


def write_report(model, directory, embedding=None) -> str:
    """Write the files of specification 17 into ``directory`` and return the path of ``report.md``."""
    import matplotlib.pyplot as plt

    model._check_fitted()
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    (out / "parameters.json").write_text(json.dumps(parameters(model), indent=2, default=_jsonable) + "\n",
                                         encoding="utf-8")
    tables = export_tables(model)
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False, float_format="%.10g")
    figures = [("merge_tree", lambda: model.plot_tree()), ("prominence_path", lambda: model.plot_path()),
               ("clusters", lambda: model.plot_clusters(embedding=embedding))]
    if model.pca_ is not None:
        figures.append(("pca", lambda: model.plot_pca()))
    for name, draw in figures:
        ax = draw()
        ax.figure.savefig(out / f"{name}.png", dpi=150)
        plt.close(ax.figure)
    methods = methods_text(model)
    (out / "methods.md").write_text(methods + "\n", encoding="utf-8")
    summary = summary_text(model)
    names = [name for name, _ in figures]
    peaks = tables["peaks"]
    top = peaks[peaks["prominence"] >= min(model.threshold_, model.noise_floor_)].head(30)
    md = ["# ATDC report", "", "## Summary", "", "```", summary, "```", "", "## Methods", "", methods, "",
          "## Density peaks", "",
          f"Peaks with a prominence of at least {_g(min(model.threshold_, model.noise_floor_))} "
          f"(at most 30; all peaks are in `peaks.csv`).", "", _markdown_table(top), "", "## Figures", ""]
    md += [f"![{name}]({name}.png)\n" for name in names]
    md += ["## Files", "", "`parameters.json`, `peaks.csv`, `prominence_path.csv`, `labels.csv`, `vertices.csv`"
           + (", `pca.csv`" if model.pca_ is not None else "") + ", `methods.md`, " +
           ", ".join(f"`{name}.png`" for name in names) + "."]
    (out / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    images = "\n".join(
        f'<figure><img alt="{name}" src="data:image/png;base64,'
        f'{base64.b64encode((out / (name + ".png")).read_bytes()).decode("ascii")}"></figure>' for name in names)
    page = ("<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\"><title>ATDC report</title>\n"
            "<style>body{font-family:sans-serif;max-width:60em;margin:2em auto;padding:0 1em;line-height:1.45}"
            "pre{background:#f4f4f4;padding:1em;overflow-x:auto}table{border-collapse:collapse;font-size:90%}"
            "td,th{border:1px solid #ccc;padding:.25em .6em;text-align:right}img{max-width:100%}</style></head>\n"
            f"<body><h1>ATDC report</h1>\n<h2>Summary</h2>\n<pre>{html.escape(summary)}</pre>\n"
            f"<h2>Methods</h2>\n<p>{html.escape(methods)}</p>\n<h2>Density peaks</h2>\n{_html_table(top)}\n"
            f"<h2>Figures</h2>\n{images}\n</body></html>\n")
    (out / "report.html").write_text(page, encoding="utf-8")
    return str(out / "report.md")


def _cell(value) -> str:
    if value is None or value is pd.NA or (isinstance(value, float) and np.isnan(value)):
        return ""
    if isinstance(value, (float, np.floating)):
        return format(float(value), ".4g")
    return str(value)


def _markdown_table(table: pd.DataFrame) -> str:
    head = "| " + " | ".join(table.columns) + " |"
    rule = "|" + "|".join("---:" for _ in table.columns) + "|"
    rows = ["| " + " | ".join(_cell(v) for v in row) + " |" for row in table.itertuples(index=False)]
    return "\n".join([head, rule, *rows])


def _html_table(table: pd.DataFrame) -> str:
    head = "<tr>" + "".join(f"<th>{html.escape(str(c))}</th>" for c in table.columns) + "</tr>"
    rows = ["<tr>" + "".join(f"<td>{html.escape(_cell(v))}</td>" for v in row) + "</tr>"
            for row in table.itertuples(index=False)]
    return "<table>\n" + "\n".join([head, *rows]) + "\n</table>"
