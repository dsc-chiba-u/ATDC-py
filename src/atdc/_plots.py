"""Static figures (specification, section 16).

The layout rules are part of the specification, so that the figures of the
R package and of this package show the same thing in the same place.
"""
from __future__ import annotations

import numpy as np

from ._messages import ATDCError, text
from ._pca import decompose

# Okabe-Ito colours in a fixed order; cluster k (from 0) uses PALETTE[k % 8].
PALETTE = ("#0072B2", "#D55E00", "#009E73", "#E69F00", "#CC79A7", "#56B4E9", "#000000", "#F0E442")
GREY = "#9A9A9A"


def cluster_color(k: int) -> str:
    return PALETTE[int(k) % len(PALETTE)]


def _axes(ax, figsize=(6.4, 4.4)):
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    return ax


def _log_axis(ax):
    """Threshold axis: logarithmic, ticks at 1-2-5, plain numbers."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    ax.set_xscale("log")
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0), numticks=20))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())


def tree_layout(model, threshold=None, n_clusters=None, max_peaks=50):
    """Positions of the merge tree figure (specification 16), shared by tests and plots.

    Returns a dict: ``shown`` (table positions of the displayed peaks),
    ``x`` (their horizontal positions 0, 1, ...), ``top`` and ``bottom`` of
    their vertical segments, ``parent_x``, ``kept`` (cluster number or -1),
    ``size`` (rows of the cluster), ``hidden`` (number of peaks not shown),
    ``floor`` (smallest prominence that is displayed) and ``threshold``.
    """
    tree = model.tree_
    tau = model._resolve_threshold(threshold, n_clusters)
    floor = min(model.noise_floor_, tau)
    P = tree.n_peaks
    shown = np.flatnonzero(tree.prominence >= floor)[:max(int(max_peaks), tree.n_roots)]
    is_shown = np.zeros(P, dtype=bool)
    is_shown[shown] = True
    children = {int(p): [] for p in shown}
    for p in shown[tree.n_roots:]:
        children[int(tree.parent[p])].append(int(p))
    order = []
    stack = list(range(tree.n_roots))[::-1]
    while stack:                                   # depth first; children by decreasing saddle level
        p = stack.pop()
        order.append(p)
        stack.extend(sorted(children[p], key=lambda c: (tree.saddle[c], -c)))
    x = np.empty(P)
    x[order] = np.arange(len(order))
    finite = tree.saddle[shown][np.isfinite(tree.saddle[shown])]
    low = float(finite.min()) if finite.size else float(tree.height[shown].min())
    span = float(tree.height[shown].max()) - low
    base = low - 0.08 * (span if span > 0 else 1.0)
    owner = tree.cut_peaks(tau)
    vertex_labels = tree.cut(tau)
    number = vertex_labels[tree.peak_vertex]
    sizes = np.bincount(vertex_labels[model._nearest], minlength=int(vertex_labels.max()) + 1)
    kept = np.where(owner == np.arange(P), number, -1)
    return {
        "shown": np.asarray(order), "x": x[order], "top": tree.height[order],
        "bottom": np.where(np.isfinite(tree.saddle[order]), tree.saddle[order], base),
        "parent_x": np.array([x[tree.parent[p]] if tree.parent[p] >= 0 else np.nan for p in order]),
        "kept": kept[order], "size": np.where(kept[order] >= 0, sizes[np.maximum(kept[order], 0)], 0),
        "hidden": int(P - len(order)), "floor": float(floor), "threshold": float(tau), "base": base,
    }


def plot_tree(model, ax=None, threshold=None, n_clusters=None, max_peaks=50):
    """Merge tree of the density peaks.

    One vertical segment per peak, from its height down to the saddle level
    at which it joins a higher peak (horizontal connector). Peaks kept at the
    threshold are coloured and labelled with their cluster number and the
    number of rows; the others are thin and grey. The vertical axis is the
    estimated log-density, so the height of a connector is the level of the
    pass between two groups.

    The saddle level is the best pass on the graph of the vertices for the
    estimated density, not the saddle of the continuous density.

    Returns the matplotlib Axes.
    """
    lay = tree_layout(model, threshold, n_clusters, max_peaks)
    ax = _axes(ax)
    for x, top, bottom, px, k in zip(lay["x"], lay["top"], lay["bottom"], lay["parent_x"], lay["kept"]):
        style = dict(color=cluster_color(k), lw=2.0) if k >= 0 else dict(color=GREY, lw=0.8)
        ax.plot([x, x], [bottom, top], solid_capstyle="butt", zorder=2 if k >= 0 else 1, **style)
        if np.isfinite(px):
            ax.plot([px, x], [bottom, bottom], color=GREY, lw=0.8, zorder=1)
    kept = lay["kept"] >= 0
    ax.scatter(lay["x"][kept], lay["top"][kept], s=28, c=[cluster_color(k) for k in lay["kept"][kept]], zorder=3)
    for x, top, k, size in zip(lay["x"][kept], lay["top"][kept], lay["kept"][kept], lay["size"][kept]):
        ax.annotate(f"{k + 1}\n(n={size})", (x, top), xytext=(0, 5), textcoords="offset points", ha="center",
                    va="bottom", fontsize=8)
    ax.set_xticks([])
    ax.set_xlim(-0.7, len(lay["x"]) - 0.3)
    top = float(lay["top"].max())
    ax.set_ylim(lay["base"], top + 0.16 * (top - lay["base"]))
    ax.set_ylabel("log-density (kNN estimate)")
    note = f"threshold {lay['threshold']:.3g}: {int(kept.sum())} cluster(s)"
    if lay["hidden"]:
        note += f"; {lay['hidden']} peak(s) with prominence below {lay['floor']:.3g} not shown"
    ax.set_title("Merge tree of the density peaks", loc="left", fontsize=10)
    ax.set_xlabel(note, fontsize=8)
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    return ax


def path_steps(model):
    """The step function of the prominence path figure: x (thresholds), y
    (clusters from x on), and the axis limits."""
    tree = model.tree_
    tau0, tau = model.noise_floor_, model.threshold_
    finite = np.sort(tree.prominence[np.isfinite(tree.prominence)])
    lo = min(tau0, tau) / 4.0
    hi = 2.0 * max(float(finite.max()) if finite.size else tau0, tau, tau0)
    inside = finite[finite >= lo]
    x = np.r_[lo, inside, hi]
    y = np.r_[tree.n_clusters(lo), [int(np.sum(tree.prominence > p)) for p in inside]]
    return x, np.r_[y, y[-1]], lo, hi


def plot_path(model, ax=None):
    """Prominence path: number of clusters against the prominence threshold.

    Vertical lines mark the noise floor, the reference floor (when it was
    computed) and the threshold in use; the ticks at the bottom are the
    prominences of the peaks. A long flat stretch means that the number of
    clusters does not depend on the exact threshold there.

    Returns the matplotlib Axes.
    """
    model._check_fitted()
    ax = _axes(ax)
    x, y, lo, hi = path_steps(model)
    from matplotlib.ticker import MaxNLocator

    ax.step(x, y, where="post", color="#333333", lw=1.6)
    _log_axis(ax)
    if y.max() > 20:
        ax.set_yscale("log")
    else:
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.axvline(model.noise_floor_, color=GREY, ls=":", lw=1.2, label=f"noise floor {model.noise_floor_:.3g}")
    if model.reference_ is not None:
        ax.axvline(model.reference_.floor, color=PALETTE[1], ls="--", lw=1.2,
                   label=f"reference floor {model.reference_.floor:.3g}")
    ax.axvline(model.threshold_, color=PALETTE[0], lw=1.6,
               label=f"threshold {model.threshold_:.3g}: {model.n_clusters_} cluster(s)")
    inside = x[1:-1]
    ax.plot(inside, np.full(len(inside), 0.0), "|", color="#333333", ms=7, transform=ax.get_xaxis_transform(),
            clip_on=False)
    ax.set_xlim(lo, hi)
    ax.set_xlabel("prominence threshold (log-density ratio)")
    ax.set_ylabel("number of clusters")
    ax.set_title("Prominence path", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    return ax


def display_coordinates(model, embedding=None):
    """Two display coordinates per row, the axis labels and the caption (specification 16)."""
    F, p, n = model._F, model.n_features_, model.n_samples_
    if embedding is not None:
        E = np.asarray(embedding, dtype=float)
        if E.shape != (n, 2):
            raise ATDCError("bad_argument", name="embedding", problem=f"must have {n} rows and 2 columns")
        return E, ("display coordinate 1", "display coordinate 2"), text("texts", "display_embedding", p=p)
    if p == 2:
        names = ("PC1", "PC2") if model.pca_ is not None else ("feature column 1", "feature column 2")
        return F, names, text("texts", "display_direct")
    if p == 1:
        density = model.vertices_["density"].to_numpy()[model._nearest]
        return np.c_[F[:, 0], density], ("feature column 1", "log-density of the nearest vertex"), text(
            "texts", "display_direct").replace("two feature columns", "one feature column")
    if model.pca_ is not None:
        return F[:, :2], ("PC1", "PC2"), text("texts", "display_pca", p=p)
    Z = F - F.mean(axis=0)
    _, vec, _ = decompose(Z)
    return Z @ vec[:, :2], ("display PC1", "display PC2"), text("texts", "display_pca", p=p)


def plot_clusters(model, ax=None, embedding=None, threshold=None, n_clusters=None, max_points=20000):
    """Scatter plot of the rows coloured by cluster, with the peaks marked.

    With two feature columns these are the axes. With more, the display
    coordinates are the first two principal components of the feature matrix
    (for display only) or ``embedding`` (n x 2, for example UMAP coordinates
    computed by the caller). The caption says which, and in how many feature
    columns the clustering was done: a display projection can show clusters
    on top of each other that are separate in the feature space.

    Returns the matplotlib Axes.
    """
    model._check_fitted()
    tau = model._resolve_threshold(threshold, n_clusters)
    vertex_labels = model.tree_.cut(tau)
    labels = vertex_labels[model._nearest]
    xy, names, caption = display_coordinates(model, embedding)
    n = model.n_samples_
    rows = np.arange(n)
    if n > max_points:
        rows = np.sort(np.random.default_rng(model.seed_ % (2 ** 32)).choice(n, size=int(max_points), replace=False))
        caption += "; " + text("texts", "display_sample", shown=len(rows), n=n)
    ax = _axes(ax, figsize=(6.4, 5.0))
    sizes = np.bincount(labels, minlength=int(vertex_labels.max()) + 1)
    for k in range(len(sizes)):
        sel = rows[labels[rows] == k]
        ax.scatter(xy[sel, 0], xy[sel, 1], s=4, color=cluster_color(k), alpha=0.6, lw=0, rasterized=True,
                   label=f"{k + 1} (n={sizes[k]})")
    owner = model.tree_.cut_peaks(tau)
    kept = np.flatnonzero(owner == np.arange(model.tree_.n_peaks))
    peak_rows = model.vertex_indices_[model.tree_.peak_vertex[kept]]
    ax.scatter(xy[peak_rows, 0], xy[peak_rows, 1], s=60, marker="X", c="white", edgecolors="black", lw=1.0,
               zorder=3)
    for r, k in zip(peak_rows, vertex_labels[model.tree_.peak_vertex[kept]]):
        ax.annotate(str(k + 1), xy[r], xytext=(5, 5), textcoords="offset points", fontsize=9, weight="bold")
    ax.set_xlabel(f"{names[0]}\n{caption}", fontsize=8)
    ax.set_ylabel(names[1], fontsize=8)
    ax.set_title(f"{len(sizes)} cluster(s) at threshold {tau:.3g}", loc="left", fontsize=10)
    if len(sizes) <= 12:                                 # beside the points, never on top of them
        ax.legend(frameon=False, fontsize=8, markerscale=3, title="cluster", loc="upper left",
                  bbox_to_anchor=(1.01, 1.0), borderaxespad=0.0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    return ax


def plot_pca(model, ax=None):
    """Eigenvalues by rank with the selection rule of the PCA step.

    ``"parallel"``: the 95 % quantiles of the permutation null. ``"mle"``: a
    second panel with the log evidence. The vertical line is the number of
    components kept. Accepts a fitted ATDC model or a ``PCAResult``.

    Returns the matplotlib Axes (the upper one when there are two panels).
    """
    import matplotlib.pyplot as plt

    res = getattr(model, "pca_", model)
    if res is None:
        raise ATDCError("bad_argument", name="pca", problem='the model was fitted with pca = "none"')
    rank = np.arange(1, len(res.eigenvalues) + 1)
    two = res.log_evidence is not None and ax is None
    if two:
        fig, (ax, ax2) = plt.subplots(2, 1, figsize=(6.4, 5.6), sharex=True, constrained_layout=True)
    else:
        ax = _axes(ax)
    ax.plot(rank, res.eigenvalues, "o-", color="#333333", ms=3.5, lw=1.2, label="eigenvalue")
    if res.null_quantiles is not None:
        ax.plot(rank, res.null_quantiles[:len(rank)], "--", color=PALETTE[1], lw=1.2,
                label=f"95 % quantile of {res.n_permutations} column permutations")
    if res.n_components is not None:
        ax.axvline(res.n_components + 0.5, color=PALETTE[0], lw=1.4, label=f"{res.n_components} component(s) kept")
    ax.set_yscale("log")
    ax.set_ylabel("eigenvalue of the covariance matrix")
    ax.set_title(f"Principal components ({res.method})", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if two:
        ax2.plot(rank[:len(res.log_evidence)], res.log_evidence, "o-", color="#333333", ms=3.5, lw=1.2)
        ax2.axvline(res.n_components + 0.5, color=PALETTE[0], lw=1.4)
        ax2.set_ylabel("log evidence (Minka 2000)")
        ax2.set_xlabel("number of components")
        for side in ("top", "right"):
            ax2.spines[side].set_visible(False)
    else:
        ax.set_xlabel("component")
    return ax


def plot_stability(result, ax=None):
    """Stability path: mean adjusted Rand index between replicates against the threshold.

    The numbers above the points are the numbers of clusters of the original
    fit. The horizontal line is the conventional level 0.8. A high stability
    does not show that no cluster was missed.

    Returns the matplotlib Axes.
    """
    t = result.table
    ax = _axes(ax)
    ax.plot(t["threshold"], t["stability"], "o-", color="#333333", ms=3.5, lw=1.2)
    _log_axis(ax)
    ax.axhline(0.8, color=GREY, ls=":", lw=1.0)
    ax.axvline(result.noise_floor, color=GREY, ls=":", lw=1.2, label=f"noise floor {result.noise_floor:.3g}")
    ax.axvline(result.threshold, color=PALETTE[0], lw=1.6, label=f"threshold {result.threshold:.3g}")
    last = None
    for x, y, k in zip(t["threshold"], t["stability"], t["n_clusters"]):
        if k != last:
            ax.annotate(str(k), (x, y), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=8)
            last = k
    ax.set_ylim(min(0.0, float(t["stability"].min())) - 0.02, 1.08)
    ax.set_xlabel("prominence threshold (log-density ratio)")
    ax.set_ylabel(f"stability (mean ARI, {result.n_replicates} replicates)")
    ax.set_title("Stability path", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    return ax
