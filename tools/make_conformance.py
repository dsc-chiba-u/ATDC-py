"""Writes the conformance data that both packages test against (tests/conformance/*.json).

Three layers (specification, section 18):

  tree.json       values and edges -> peaks, basins, partitions. The expected
                  output comes from ``reference_tree`` below, a literal
                  transcription of specification 8-9 with explicit sets (no
                  union-find, no reduction to basins) that shares no code with
                  either package. Some cases are small enough to check by hand.
  pipeline.json   data and vertices -> radii, densities, intrinsic dimension,
                  edges, peaks, labels.
  pca.json        principal components, parallel analysis with given
                  permutations, the evidence of probabilistic PCA.
  reference.json  reference floor with given reference samples.
  behaviour.json  default rules, number formats, agreement indices, file and
                  column names.

Indices in the files are 1-based. An expected value changes only with a new
specification version; this script refuses to overwrite files unless
``--force`` is given, and prints which values would change.

usage: python tools/make_conformance.py [--force]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent.parent / "tests" / "conformance"


# ------------------------------------------------- literal reference (layer 1)

def reference_tree(values, edges, thresholds):
    """Specification 8-9, word for word. ``edges``: 0-based pairs."""
    f = [float(v) for v in values]
    m = len(f)
    es = sorted({(min(u, v), max(u, v)) for u, v in edges if u != v})
    order = sorted(range(m), key=lambda v: (-f[v], v))
    rank = {v: i for i, v in enumerate(order)}
    nb = {v: set() for v in range(m)}
    for u, v in es:
        nb[u].add(v)
        nb[v].add(u)

    def lower(e):          # the endpoint that is lower in the vertex order
        return e[0] if rank[e[0]] > rank[e[1]] else e[1]

    def higher(e):
        return e[0] if rank[e[0]] < rank[e[1]] else e[1]

    es.sort(key=lambda e: (-min(f[e[0]], f[e[1]]), rank[lower(e)], rank[higher(e)]))
    comp = {v: {v} for v in range(m)}                  # vertex -> its component (shared set objects)
    peak_of = {id(comp[v]): v for v in range(m)}
    events = []
    for u, v in es:
        A, B = comp[u], comp[v]
        if A is B:
            continue
        a, b = peak_of[id(A)], peak_of[id(B)]
        if rank[a] > rank[b]:
            A, B, a, b = B, A, b, a
        events.append((b, a, min(f[u], f[v]), (u, v)))
        A |= B
        for w in B:
            comp[w] = A
        peak_of[id(A)] = a
    is_peak = [all(rank[w] > rank[v] for w in nb[v]) for v in range(m)]
    died = {b for b, _, _, _ in events}
    roots = sorted((v for v in range(m) if v not in died), key=lambda v: rank[v])
    peak_events = [e for e in events if is_peak[e[0]]]

    def basin(v):
        while not is_peak[v]:
            v = min((w for w in nb[v] if rank[w] < rank[v]), key=lambda w: rank[w])
        return v

    basins = [basin(v) for v in range(m)]
    info = {b: (lv, a) for b, a, lv, _ in peak_events}
    table = roots + sorted(info, key=lambda b: (-(f[b] - info[b][0]), rank[b]))
    peaks = [{"vertex": p + 1, "height": f[p],
              "saddle": None if p not in info else info[p][0],
              "prominence": None if p not in info else f[p] - info[p][0],
              "parent_vertex": None if p not in info else info[p][1] + 1} for p in table]

    cuts = []
    for tau in thresholds:
        cluster = {p: {p} for p in table}              # peak -> set of peaks of its cluster
        for _, _, lv, (u, v) in peak_events:           # already in decreasing level, ties as in 8.1
            A, B = cluster[basins[u]], cluster[basins[v]]
            if A is B:
                continue
            ha, hb = min(A, key=lambda p: rank[p]), min(B, key=lambda p: rank[p])
            if rank[ha] > rank[hb]:
                A, B, ha, hb = B, A, hb, ha
            if f[hb] - lv < tau:
                A |= B
                for p in B:
                    cluster[p] = A
        tops = sorted({min(c, key=lambda p: rank[p]) for c in cluster.values()}, key=lambda p: rank[p])
        number = {p: i + 1 for i, p in enumerate(tops)}
        labels = [number[min(cluster[basins[v]], key=lambda p: rank[p])] for v in range(m)]
        cuts.append({"threshold": tau, "n_clusters": len(tops), "labels": labels})
    return {"n_roots": len(roots), "peaks": peaks, "basin": [b + 1 for b in basins], "cuts": cuts}


def tree_cases():
    rng = np.random.default_rng(20261209)
    cases = []

    def add(name, values, edges, thresholds, note=""):
        cases.append({"name": name, "note": note, "values": [float(v) for v in values],
                      "edges": [[u + 1, v + 1] for u, v in edges],
                      "expected": reference_tree(values, edges, thresholds)})

    path = [(i, i + 1) for i in range(6)]
    add("path_two_peaks", [1, 3, 2, 0.5, 2.5, 4, 1.5], path, [0.4, 1.0, 2.5, 3.0],
        "by hand: peaks at vertices 6 (root) and 2; vertex 2 dies at 0.5, prominence 2.5")
    add("path_three_peaks", [5, 1, 4, 2, 3, 0, 1], path, [0.5, 1.5, 2.5, 5.0],
        "by hand: peaks 1 (root), 3 (saddle 1, prominence 3), 5 (saddle 2, prominence 1), 7 (saddle 0, prominence 1)")
    add("plateau", [2, 2, 2, 1, 2, 2], [(i, i + 1) for i in range(5)], [0.5, 1.5],
        "equal values: the order is by index; peaks are vertices 1 and 5")
    add("disconnected", [3, 1, 2, 5, 4, 0.5], [(0, 1), (1, 2), (3, 4)], [0.5, 1.5, 3.0],
        "three components (vertex 6 is isolated): three roots at every threshold")
    add("star", [1, 5, 4, 3, 2], [(0, 1), (0, 2), (0, 3), (0, 4)], [0.5, 2.5, 3.5],
        "centre lowest: leaves 3, 4, 5 die at the centre level 1")
    add("single_vertex", [0.7], [], [1.0])
    add("no_edges", [1, 2, 3], [], [1.0], "every vertex is a root")
    add("tied_weights", [4, 1, 3, 1, 2, 1, 5], [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (1, 5)],
        [0.5, 1.5, 2.5],
        "three edges of weight 1 join four components: the edge order of 8.1 decides the parents")
    add("duplicate_and_loop_edges", [1, 3, 2, 4], [(0, 1), (1, 0), (2, 2), (1, 2), (2, 3), (2, 3)], [0.5, 1.5])
    # vertex 6 (value 1) lies in the basin of the small peak 5 (height 3) and has two more higher neighbours:
    # vertex 2 (value 2.5) in the basin of peak 1 (height 9) and vertex 4 (value 2) in the basin of peak 3 (height 8)
    add("saddle_vertex_between_two_kept_clusters", [9, 2.5, 8, 2.0, 3, 1], [(0, 1), (2, 3), (4, 5), (5, 1), (5, 3)],
        [0.5, 2.5, 7.5],
        "by hand: both edges from vertex 6 have weight 1; the edge to vertex 2, the higher neighbour, comes first, "
        "so peak 5 dies into the component of peak 1 (prominence 2) and peak 3 dies next at the same level "
        "(prominence 7). At a threshold of 2.5 vertices 5 and 6 belong to the cluster of peak 1: labels 1 1 2 2 1 1. "
        "The other order would give 1 1 2 2 2 2 with the same peaks and prominences.")
    for i, (m, k, ties) in enumerate([(30, 3, False), (60, 4, False), (120, 5, False), (200, 6, False),
                                      (80, 4, True), (150, 3, True), (400, 8, False)]):
        pts = rng.standard_normal((m, 2))
        vals = -np.sum((pts - rng.choice([-1.5, 1.5], size=(m, 2))) ** 2, axis=1) + 0.3 * rng.standard_normal(m)
        if ties:
            vals = np.round(vals, 0)
        d2 = ((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1)
        np.fill_diagonal(d2, np.inf)
        nn = np.argsort(d2, axis=1)[:, :k]
        edges = [(u, int(v)) for u in range(m) for v in nn[u]]
        span = float(vals.max() - vals.min())
        add(f"random_{i + 1}{'_ties' if ties else ''}", vals, edges, [0.02 * span, 0.1 * span, 0.3 * span, 2 * span])
    return cases


# ------------------------------------------------------------ layers 2 and 3

def blobs(rng, centres, sizes, sd):
    return np.concatenate([np.asarray(c) + s * rng.standard_normal((n, len(c)))
                           for c, n, s in zip(centres, sizes, np.broadcast_to(sd, len(sizes)))])


def pipeline_cases():
    from atdc import ATDC

    rng = np.random.default_rng(20261210)
    data = {
        "one_gaussian": (rng.standard_normal((200, 2)), {}),
        "three_gaussians": (blobs(rng, [[0, 0], [5, 0], [2.5, 4.5]], [120, 100, 80], 0.8), {}),
        "unequal_density": (blobs(rng, [[0, 0], [4, 0]], [220, 80], [0.4, 1.2]), {}),
        "hierarchy": (blobs(rng, [[0, 0], [2.6, 0], [9, 0], [9, 3]], [100, 100, 100, 60], 0.6), {}),
        "five_columns": (blobs(rng, [[0] * 5, [4] * 5], [150, 150], 1.0), {"n_neighbors": 20}),
        "eight_columns_matrix_search": (blobs(rng, [[0] * 8, [5] * 8], [130, 120], 1.0), {"n_neighbors": 15}),
        "subset_of_vertices": (blobs(rng, [[0, 0], [6, 0], [3, 5]], [150, 150, 100], 0.9),
                               {"vertices": np.sort(rng.choice(400, 120, replace=False)), "n_neighbors": 30,
                                "n_graph_neighbors": 6}),
        "ambient_dimension": (blobs(rng, [[0, 0, 0], [5, 0, 0]], [150, 100], 1.0), {"dim": "ambient"}),
        "constant_column": (np.c_[blobs(rng, [[0, 0], [5, 0]], [120, 120], 0.8), np.full(240, 3.0)], {}),
        "scales": (blobs(rng, [[0, 0], [5, 0]], [120, 120], 0.8) * np.array([1.0, 500.0]), {}),
        "minimum_rows": (rng.standard_normal((20, 2)), {}),
    }
    t = np.linspace(0, np.pi, 150)
    moons = np.r_[np.c_[np.cos(t), np.sin(t)], np.c_[1 - np.cos(t), 0.5 - np.sin(t)]]
    data["two_moons"] = (moons + 0.07 * rng.standard_normal(moons.shape), {"n_neighbors": 12})
    cases = []
    for name, (X, args) in data.items():
        model = ATDC(**args).fit(X)
        tree = model.tree_
        finite = np.sort(tree.prominence[np.isfinite(tree.prominence)])
        # thresholds between two distinct prominences, never at one (a tie would depend on the last digit)
        pairs = [(a, b) for a, b in zip(finite[:-1], finite[1:]) if b > a * (1 + 1e-6)][-3:]
        taus = sorted({model.noise_floor_, *(float(np.sqrt(a * b)) for a, b in pairs)})
        assert finite.size == 0 or all(abs(finite - t).min() > 1e-6 * t for t in taus), name
        params = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in args.items()}
        if "vertices" in params:
            params["vertices"] = [v + 1 for v in params["vertices"]]
        cases.append({
            "name": name, "X": X.tolist(), "arguments": params,
            "expected": {
                "n_neighbors": model.n_neighbors_, "n_vertices": model.n_vertices_,
                "noise_floor": model.noise_floor_, "intrinsic_dim": model.intrinsic_dim_, "dim": model.dim_,
                "radius": model.vertices_["radius"].tolist(), "density": model.vertices_["density"].tolist(),
                "edges": (tree.edges + 1).tolist(),
                "peaks": [{"vertex": int(v) + 1, "row": int(model.vertex_indices_[v]) + 1, "height": float(h),
                           "saddle": None if not np.isfinite(s) else float(s),
                           "parent": None if p < 0 else int(p) + 1}
                          for v, h, s, p in zip(tree.peak_vertex, tree.height, tree.saddle, tree.parent)],
                "n_clusters": model.n_clusters_, "labels": (model.labels_ + 1).tolist(),
                "cuts": [{"threshold": tau, "labels": (model.get_labels(threshold=tau) + 1).tolist()}
                         for tau in taus],
                "diagnostics": sorted(set(item["code"] for item in model.diagnostics_)),
            }})
    return cases


def pca_cases():
    from atdc import pca_select
    from atdc._pca import QUANTILE, center_scale, decompose, minka_log_evidence, parallel_analysis

    rng = np.random.default_rng(20261211)
    cases = []
    n, d = 150, 6
    W = rng.standard_normal((d, 2)) * np.array([3.0, 1.5])
    base = rng.standard_normal((n, 2)) @ W.T + 0.5 * rng.standard_normal((n, d))
    wide = rng.standard_normal((12, 30))
    for name, X, std in (("two_factors", base, False), ("two_factors_standardized", base * np.arange(1, d + 1), True),
                         ("independent_columns", rng.standard_normal((120, 5)) * np.array([1, 2, 3, 4, 5.0]), False),
                         ("more_columns_than_rows", np.r_[wide, wide + 0.1 * rng.standard_normal((12, 30))], False)):
        nn, dd = X.shape
        mean, scale, _ = center_scale(X, std)
        Z = (X - mean) / scale
        ev, vec, rank = decompose(Z)
        perms = np.array([np.column_stack([rng.permutation(nn) for _ in range(dd)]) for _ in range(20)])
        null = parallel_analysis(Z, permutations=perms)
        par = pca_select_quiet(X, "parallel", standardize=std, permutations=perms)
        mle = pca_select_quiet(X, "mle", standardize=std)
        q_manual = min(2, rank)
        man = pca_select(X, "manual", n_components=q_manual, standardize=std)
        rows = list(range(8))
        dist = np.sqrt(((man.scores[rows][:, None, :] - man.scores[rows][None, :, :]) ** 2).sum(-1))
        cases.append({
            "name": name, "X": X.tolist(), "standardize": std, "permutations": (perms + 1).tolist(),
            "expected": {
                "rank": rank, "eigenvalues": ev.tolist(), "explained_variance_ratio": (ev / ev.sum()).tolist(),
                "null_quantiles": np.quantile(null, QUANTILE, axis=0)[:rank].tolist(),
                "parallel": {"status": par.status, "n_components": par.n_components},
                "mle": {"status": mle.status, "n_components": mle.n_components,
                        "log_evidence": None if mle.log_evidence is None else mle.log_evidence.tolist()},
                "manual": {"n_components": q_manual, "scores_first_rows": man.scores[rows].tolist(),
                           "distances_first_rows": dist.tolist(),
                           "transform_first_rows": man.transform(X[rows]).tolist()},
            }})
        if mle.log_evidence is not None:
            assert np.allclose(mle.log_evidence, minka_log_evidence(ev, nn))
    return cases


def pca_select_quiet(*args, **kwargs):
    import warnings

    from atdc import pca_select

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pca_select(*args, **kwargs)


def reference_cases():
    from atdc import ATDC

    rng = np.random.default_rng(20261212)
    cases = []
    for name, X, args in (
            ("five_columns", blobs(rng, [[0] * 5, [4] * 5], [150, 150], 1.0), {"n_neighbors": 20}),
            ("with_manual_pca", blobs(rng, [[0] * 6, [3] * 6], [160, 140], 1.0) @ rng.standard_normal((6, 6)),
             {"n_neighbors": 20, "pca": "manual", "n_components": 3})):
        model = ATDC(**args).fit(X)
        samples = [rng.standard_normal((len(X), model.n_features_)) * np.sqrt(
            np.linspace(2.0, 0.5, model.n_features_)) for _ in range(4)]
        ref = model.reference_floor(samples=samples)
        own = model.reference_floor(n_reference=3, random_state=1)
        cases.append({"name": name, "X": X.tolist(), "arguments": args, "samples": [s.tolist() for s in samples],
                      "expected": {"values": ref.values.tolist(), "floor": ref.floor, "threshold": ref.threshold,
                                   "noise_floor": ref.noise_floor, "dim": model.dim_,
                                   "eigenvalues": own.eigenvalues.tolist()}})
    return cases


def behaviour():
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    from atdc import default_n_neighbors, default_n_vertices, noise_floor
    from atdc._density import intrinsic_dimension, log_density
    from atdc._messages import fmt

    rng = np.random.default_rng(20261213)
    numbers = [0.000123456, 0.496, 1.0, 2.5, 12.345, 123.456, 1234.5, 99999.0, 1e-7, 123456789.0, 0.1 + 0.2]
    pairs = []
    for k1, k2, n in ((2, 2, 30), (3, 4, 60), (5, 5, 200), (1, 3, 40), (4, 1, 40)):
        a, b = rng.integers(1, k1 + 1, n), rng.integers(1, k2 + 1, n)
        pairs.append({"a": a.tolist(), "b": b.tolist(), "ari": float(adjusted_rand_score(a, b)),
                      "nmi": float(normalized_mutual_info_score(a, b))})
    a = rng.integers(1, 4, 50)
    pairs.append({"a": a.tolist(), "b": ((a % 3) + 1).tolist(), "ari": 1.0, "nmi": 1.0})
    dist = np.sort(rng.uniform(0.1, 1.0, (6, 8)), axis=1)
    return {
        "default_n_neighbors": [{"n": n, "value": default_n_neighbors(n)} for n in (20, 150, 199, 200, 1000, 1999,
                                                                                  2000, 5000, 10 ** 6)],
        "default_n_vertices": [{"n": n, "value": default_n_vertices(n)} for n in (20, 3999, 4000, 4001, 10 ** 6)],
        "noise_floor": [{"n_neighbors": k, "value": noise_floor(k)} for k in (2, 10, 20, 50, 100, 400)],
        "log_density": [{"radius": r, "n_neighbors": k, "n": n, "dim": dd, "value": float(log_density(r, k, n, dd))}
                        for r, k, n, dd in ((0.5, 10, 200, 2.0), (1.3, 100, 20000, 7.5), (0.01, 20, 1000, 1.0),
                                            (2.0, 50, 5000, 20.0))],
        "intrinsic_dimension": {"distances": dist.tolist(), "value": intrinsic_dimension(dist)},
        "number_format": [{"value": v, "text": fmt(v)} for v in numbers] + [{"value": 12, "text": "12"}],
        "agreement": pairs,
        "report_files": ["report.md", "report.html", "parameters.json", "peaks.csv", "prominence_path.csv",
                         "labels.csv", "vertices.csv", "methods.md", "merge_tree.png", "prominence_path.png",
                         "clusters.png"],
        "report_files_with_pca": ["pca.csv", "pca.png"],
        "columns": {
            "peaks": ["peak", "vertex", "row", "height", "saddle", "prominence", "density_ratio", "parent",
                      "n_clusters", "cluster", "size_vertices", "size_rows"],
            "prominence_path": ["threshold", "n_clusters"],
            "labels": ["row", "cluster"],
            "vertices": ["vertex", "row", "radius", "density", "basin", "cluster"],
            "pca": ["component", "eigenvalue", "explained_variance_ratio", "cumulative_variance_ratio"],
            "stability": ["threshold", "n_clusters", "stability", "count_mode", "count_agreement"],
        },
        "parameters_json_keys": ["software", "arguments", "data", "estimator", "threshold", "result", "pca",
                                 "reference", "diagnostics", "timings_seconds"],
    }


def _clean(obj):
    """JSON without NaN or infinities (they are written as null)."""
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return float(obj) if math.isfinite(obj) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="overwrite files whose content would change")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    files = {"tree.json": tree_cases, "pipeline.json": pipeline_cases, "pca.json": pca_cases,
             "reference.json": reference_cases, "behaviour.json": behaviour}
    for name, make in files.items():
        text = json.dumps({"specification_version": "1.0", "cases": _clean(make())}, separators=(",", ":"),
                          allow_nan=False) + "\n"
        path = OUT / name
        if path.exists() and path.read_text() != text and not args.force:
            print(f"{name}: content would CHANGE; not written (use --force after a specification change)")
            continue
        state = "unchanged" if path.exists() and path.read_text() == text else "written"
        path.write_text(text)
        print(f"{name}: {state}, {len(text) / 1024:.0f} kB")
