"""The ATDC estimator (specification, sections 1-12 and 15)."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClusterMixin

from . import _validate as V
from ._density import intrinsic_dimension, log_density, noise_floor
from ._messages import SPEC_VERSION, ATDCError, Diagnostics, PCASelectionError, text
from ._neighbors import knn_graph_edges, knn_other_rows, nearest_vertex
from ._pca import RANK_TOLERANCE, _eigenvalues, center_scale, run_pca
from ._tree import MergeTree
from ._version import __version__

DIM_NOTE, DIM_WARNING = 5.0, 10.0      # empirical guides of specification 12


@dataclass
class ReferenceResult:
    """Outcome of the reference calibration (specification 10.2).

    Attributes
    ----------
    floor : float
        Largest finite prominence found in the reference samples.
    threshold : float
        ``max(noise_floor, floor)``.
    noise_floor : float
    values : ndarray (n_reference,)
        The largest prominence of every reference sample.
    n_reference : int
    seed : int
    elapsed : float
        Seconds spent on the calibration.
    eigenvalues : ndarray
        Variances of the reference: the eigenvalues of the covariance matrix
        of the feature matrix.
    model : str
        The reference model: a single Gaussian with the covariance of the
        feature matrix. A calibration against this one model, not a guarantee
        for unimodal distributions in general.
    """

    floor: float
    threshold: float
    noise_floor: float
    values: np.ndarray
    n_reference: int
    seed: int | None
    elapsed: float
    eigenvalues: np.ndarray = field(repr=False)
    model: str = text("texts", "reference_model")


def _core_tree(F, rows, K, k_graph, dim, algorithm):
    """Density of the vertices ``rows`` against all rows of F, graph and tree (no diagnostics)."""
    r = knn_other_rows(F, rows, K, algorithm)[:, -1]
    zero = r == 0
    if zero.all():
        raise ATDCError("all_radii_zero", K=K)
    if zero.any():
        r[zero] = r[~zero].min()
    return MergeTree(log_density(r, K, len(F), dim), knn_graph_edges(F[rows], k_graph, algorithm))


def _draw_vertices(n, m, rng):
    return np.arange(n) if m >= n else np.sort(rng.choice(n, size=m, replace=False))


class ATDC(ClusterMixin, BaseEstimator):
    """Density cluster tree from a uniform subsample, with its diagnostics.

    The estimator draws ``n_vertices`` rows uniformly, estimates the kNN
    log-density of each against all rows, builds the merge tree of these
    values on the kNN graph of the vertices, and cuts it at a prominence
    threshold (the rule of ToMATo). Every row gets the cluster of its
    nearest vertex. None of these steps is new; see the specification.

    Parameters
    ----------
    n_neighbors : int, default ``min(100, max(10, n // 20))``
        Neighbours K of the density estimate.
    n_vertices : int, default ``min(n, 4000)``
        Number m of vertices. A cluster is found only if clearly more than
        ``n_graph_neighbors`` vertices fall into it.
    n_graph_neighbors : int, default 10
        Neighbours of the vertex graph.
    dim : {"auto", "ambient"} or float, default "auto"
        Dimension in the density formula: the intrinsic-dimension estimate,
        the number of feature columns, or a number. It sets the unit of the
        prominences, not the shape of the tree.
    threshold : {"noise_floor", "reference"} or float, default "noise_floor"
        Prominence threshold of the reported partition. ``"noise_floor"``:
        ``3.5 * sqrt(2 * trigamma(K))``. ``"reference"``: the larger of the
        noise floor and the largest prominence found in ``n_reference``
        samples of one Gaussian with the covariance of the data (a
        calibration against that model, not a guarantee for unimodal
        distributions in general).
    n_clusters : int, optional
        Report the partition with this many clusters instead of using a
        threshold.
    pca : {"none", "parallel", "mle", "manual"}, default "none"
        Principal component step. ``"parallel"``: parallel analysis
        (permutation form); ``"mle"``: evidence of probabilistic PCA (Minka
        2000); ``"manual"``: ``n_components``. Never applied unless asked.
        Neither automatic rule estimates the number of components that is
        best for clustering, and structure in directions of small variance
        is discarded.
    n_components : int, only with ``pca="manual"``
    standardize : bool, default False
        Divide every column by its standard deviation before anything else.
    n_permutations : int, default 20
        Null draws of the parallel analysis.
    n_reference : int, default 10
        Reference samples for ``threshold="reference"``.
    vertices : array of int, optional
        Explicit vertex rows (from 0); overrides ``n_vertices`` and the draw.
    random_state : int, optional
        Seed. ``None`` uses fresh entropy, which is recorded in ``seed_``.
    algorithm : {"auto", "kd_tree", "brute"}, default "auto"
        Exact neighbour search; does not change the result.

    Attributes
    ----------
    labels_ : ndarray (n,)
        Cluster of every row, from 0, numbered by decreasing peak height.
    n_clusters_ : int
    threshold_ : float
        The threshold in use; ``threshold_method_`` says how it was obtained.
    noise_floor_ : float
    reference_ : ReferenceResult or None
    peaks_ : DataFrame
        One row per density peak, by decreasing prominence.
    vertices_ : DataFrame
    tree_ : MergeTree
    intrinsic_dim_ : float
        Estimated intrinsic dimension of the feature matrix; ``dim_`` is the
        value used in the density formula.
    pca_ : PCAResult or None
    features_ : ndarray (n, n_features_)
        The matrix in which distances were measured: the input itself, or
        the principal component scores.
    diagnostics_ : list of dict
        Notes and warnings of this fit, apart from the results.
    seed_ : int
    n_samples_, n_features_in_, n_features_ : int
        Rows, input columns, feature columns (after the PCA step).
    n_neighbors_, n_vertices_, n_graph_neighbors_ : int
    vertex_indices_ : ndarray (m,)
    timings_ : dict
        Seconds per stage.

    Examples
    --------
    >>> from atdc import ATDC, load_example
    >>> X = load_example()
    >>> model = ATDC(random_state=0).fit(X)
    >>> model.n_clusters_
    5
    """

    def __init__(self, n_neighbors=None, n_vertices=None, n_graph_neighbors=10, dim="auto",
                 threshold="noise_floor", n_clusters=None, pca="none", n_components=None, standardize=False,
                 n_permutations=20, n_reference=10, vertices=None, random_state=None, algorithm="auto"):
        self.n_neighbors = n_neighbors
        self.n_vertices = n_vertices
        self.n_graph_neighbors = n_graph_neighbors
        self.dim = dim
        self.threshold = threshold
        self.n_clusters = n_clusters
        self.pca = pca
        self.n_components = n_components
        self.standardize = standardize
        self.n_permutations = n_permutations
        self.n_reference = n_reference
        self.vertices = vertices
        self.random_state = random_state
        self.algorithm = algorithm

    # -------------------------------------------------------------------- fit

    def fit(self, X, y=None):
        """Estimate the tree and the reported partition.

        Parameters
        ----------
        X : array-like (n, d)
            Real values without missing entries, at least 20 rows.
        y : ignored

        Returns
        -------
        self
        """
        t_start = time.perf_counter()
        diag = Diagnostics()
        X = V.check_X(X)
        n, d = X.shape
        K, m, k_graph = V.check_sizes(n, self.n_neighbors, self.n_vertices, self.n_graph_neighbors)
        dim = V.check_dim(self.dim)
        threshold = V.check_threshold(self.threshold)
        k_wanted = V.check_n_clusters(self.n_clusters)
        if k_wanted is not None and threshold != "noise_floor":
            raise ATDCError("threshold_and_n_clusters")
        V.check_pca_arguments(self.pca, self.n_components)
        if not isinstance(self.standardize, (bool, np.bool_)):
            raise ATDCError("bad_standardize", value=self.standardize)
        V.check_count("n_permutations", self.n_permutations)
        V.check_count("n_reference", self.n_reference)
        if self.algorithm not in ("auto", "kd_tree", "brute"):
            raise ATDCError("bad_argument", name="algorithm", problem='must be "auto", "kd_tree" or "brute"')
        seed, children = V.seed_sequence(self.random_state)
        timings = {}

        # preprocessing (section 4): nothing happens unless requested
        t0 = time.perf_counter()
        pca_res, center, scale = None, None, None
        varying = X.max(axis=0) > X.min(axis=0)
        if not self.standardize:
            sd = X[:, varying].std(axis=0, ddof=1)
            if sd.size and sd.max() / sd.min() > 100:
                diag.note("scale_ratio", value=float(sd.max() / sd.min()))
        if self.pca == "none":
            F = X
            if self.standardize:
                center, scale, _ = center_scale(X, True)
                F = (X - center) / scale
        else:
            pca_res = run_pca(X, self.pca, self.n_components, bool(self.standardize), int(self.n_permutations),
                              np.random.default_rng(children[1]), seed)
            if pca_res.status != "ok":
                raise PCASelectionError(pca_res)
            if self.pca == "mle" and pca_res.n_components == d - 1:
                diag.warn("pca_mle_boundary", q=pca_res.n_components, d=d)
            F = np.ascontiguousarray(pca_res.scores)
            pca_res.scores = F
        if self.standardize and not varying.all():
            diag.note("constant_columns", count=int(np.sum(~varying)))
        p = F.shape[1]
        timings["preprocessing"] = time.perf_counter() - t0

        # vertices (section 5)
        if self.vertices is not None:
            rows = V.check_vertices(self.vertices, n, k_graph)
            m = len(rows)
        else:
            rows = _draw_vertices(n, m, np.random.default_rng(children[0]))

        # density (section 6)
        t0 = time.perf_counter()
        dist = knn_other_rows(F, rows, K, self.algorithm)
        radius = dist[:, -1].copy()
        d_hat = intrinsic_dimension(dist)
        zero = radius == 0
        if zero.all():
            raise ATDCError("all_radii_zero", K=K)
        if zero.any():
            radius[zero] = radius[~zero].min()
            diag.warn("duplicates_capped", count=int(zero.sum()), m=m, K=K)
        if dim == "auto":
            D = d_hat
            if not np.isfinite(D) or D < 1:
                diag.warn("dim_fallback", value=float(d_hat), p=p)
                D = float(p)
        else:
            D = float(p) if dim == "ambient" else dim
        density = log_density(radius, K, n, D)
        timings["density"] = time.perf_counter() - t0

        # graph and tree (sections 7 and 8)
        t0 = time.perf_counter()
        tree = MergeTree(density, knn_graph_edges(F[rows], k_graph, self.algorithm))
        timings["tree"] = time.perf_counter() - t0
        if tree.n_roots > 1:
            diag.note("graph_disconnected", count=tree.n_roots)
        if np.isfinite(d_hat) and d_hat > DIM_WARNING:
            diag.warn("intrinsic_dim_high", value=float(d_hat))
        elif np.isfinite(d_hat) and d_hat > DIM_NOTE:
            diag.note("intrinsic_dim_moderate", value=float(d_hat))

        t0 = time.perf_counter()
        nearest = nearest_vertex(F, F[rows], self.algorithm)
        timings["labels"] = time.perf_counter() - t0

        self._F, self._nearest, self._center, self._scale = F, nearest, center, scale
        self._children, self._diag = children, diag
        self.tree_, self.pca_ = tree, pca_res
        self.seed_ = seed
        self.n_samples_, self.n_features_in_, self.n_features_ = n, d, p
        self.n_neighbors_, self.n_vertices_, self.n_graph_neighbors_ = K, m, k_graph
        self.vertex_indices_ = rows
        self.intrinsic_dim_, self.dim_ = float(d_hat), float(D)
        self.noise_floor_ = noise_floor(K)
        self.reference_ = None
        self._radius, self._density = radius, density
        self.timings_ = timings

        # threshold (section 10)
        if k_wanted is not None:
            tau, reason = tree.threshold_for(k_wanted)
            method = "n_clusters"
            if reason is not None:
                diag.warn("n_clusters_unattainable", value=k_wanted, k=tree.n_clusters(tau),
                          reason=text("reasons", reason, peaks=tree.n_peaks))
        elif threshold == "noise_floor":
            tau, method = self.noise_floor_, "noise_floor"
        elif threshold == "reference":
            tau, method = self.reference_floor().threshold, "reference"
        else:
            tau, method = threshold, "manual"
        self._set_partition(tau, method)
        self.diagnostics_ = diag.items
        timings["total"] = time.perf_counter() - t_start
        return self

    def _set_partition(self, tau, method):
        self.threshold_, self.threshold_method_ = float(tau), method
        self._vertex_labels = self.tree_.cut(self.threshold_)
        self.labels_ = self._vertex_labels[self._nearest]
        self.n_clusters_ = int(self._vertex_labels.max()) + 1
        self.peaks_ = self.tree_.peaks_table(self.threshold_, self.vertex_indices_, self._nearest)
        basin = self.tree_._position[self.tree_.basin]
        self.vertices_ = pd.DataFrame({
            "vertex": np.arange(self.n_vertices_), "row": self.vertex_indices_, "radius": self._radius,
            "density": self._density, "basin": basin, "cluster": self._vertex_labels})

    def _check_fitted(self):
        if not hasattr(self, "tree_"):
            raise ATDCError("not_fitted")

    @property
    def features_(self) -> np.ndarray:
        """The feature matrix: the matrix in which distances were measured (the
        input itself, or the principal component scores)."""
        self._check_fitted()
        return self._F

    # -------------------------------------------------------------- reference

    def reference_floor(self, n_reference=None, random_state=None, samples=None) -> ReferenceResult:
        """Largest prominence found in samples of one Gaussian with the covariance of the data.

        Fits ``n_reference`` samples of a single Gaussian (same number of rows,
        same covariance as the feature matrix) with the settings of this fit
        and returns the largest finite prominence among them, together with
        the threshold ``max(noise floor, reference floor)``. The result is
        also stored in ``reference_``.

        This calibrates the threshold against one reference model. It is not
        a test with a stated level and gives no guarantee for unimodal
        distributions that are not Gaussian; it does not improve resolution.

        Parameters
        ----------
        n_reference : int, default: the value given to the constructor
        random_state : int, optional
            Default: the stream derived from the seed of the fit.
        samples : list of arrays, optional
            Explicit reference samples (for tests of agreement between
            implementations); each is fitted as it is.

        Returns
        -------
        ReferenceResult
        """
        self._check_fitted()
        B = V.check_count("n_reference", self.n_reference if n_reference is None else n_reference)
        t0 = time.perf_counter()
        if random_state is None:
            seed, child = self.seed_, self._children[2]
        else:
            seed, children = V.seed_sequence(random_state)
            child = children[2]
        rng = np.random.default_rng(child)
        n, m, K, k_graph = self.n_samples_, self.n_vertices_, self.n_neighbors_, self.n_graph_neighbors_
        if self.pca_ is not None:
            gamma = self.pca_.eigenvalues[:self.pca_.n_components]
        else:
            gamma = _eigenvalues(self._F - self._F.mean(axis=0))
        gamma = gamma[gamma > RANK_TOLERANCE * gamma[0]] if gamma.size and gamma[0] > 0 else gamma[:0]
        values = []
        if samples is not None:
            samples = [V.check_X(s, min_rows=k_graph + 2) for s in samples]
            B = len(samples)
        for b in range(B):
            if samples is not None:
                G = samples[b]
            else:
                G = rng.standard_normal((n, len(gamma))) * np.sqrt(gamma)[None, :]
            rows = _draw_vertices(len(G), m, rng)
            tree = _core_tree(G, rows, min(K, len(G) - 1), k_graph, self.dim_, self.algorithm)
            finite = tree.prominence[np.isfinite(tree.prominence)]
            values.append(float(finite.max()) if finite.size else 0.0)
        floor = float(max(values)) if values else 0.0
        res = ReferenceResult(floor=floor, threshold=max(self.noise_floor_, floor), noise_floor=self.noise_floor_,
                              values=np.asarray(values), n_reference=B, seed=seed,
                              elapsed=time.perf_counter() - t0, eigenvalues=gamma)
        self.reference_ = res
        self.timings_["reference"] = res.elapsed
        if floor > self.noise_floor_ and "reference_above_noise" not in self._diag.codes():
            self._diag.note("reference_above_noise", value=floor, noise=self.noise_floor_)
        return res

    # ------------------------------------------------------------ partitions

    def _resolve_threshold(self, threshold=None, n_clusters=None):
        """Numeric threshold for the arguments of ``get_labels`` and the plots."""
        self._check_fitted()
        if threshold is not None and n_clusters is not None:
            raise ATDCError("threshold_and_n_clusters")
        if n_clusters is not None:
            return self.tree_.threshold_for(V.check_n_clusters(n_clusters))[0]
        if threshold is None:
            return self.threshold_
        threshold = V.check_threshold(threshold)
        if threshold == "noise_floor":
            return self.noise_floor_
        if threshold == "reference":
            if self.reference_ is None:
                raise ATDCError("reference_missing")
            return self.reference_.threshold
        return threshold

    def get_labels(self, threshold=None, n_clusters=None) -> np.ndarray:
        """Cluster of every row at another threshold or for another number of clusters.

        The tree is not re-estimated. With neither argument: the reported
        partition. Clusters are numbered from 0 by decreasing peak height.
        """
        tau = self._resolve_threshold(threshold, n_clusters)
        return self.tree_.cut(tau)[self._nearest]

    def predict(self, X) -> np.ndarray:
        """Cluster of new rows: the cluster of the nearest vertex.

        This is an assignment with the stored preprocessing; the tree is not
        re-estimated.
        """
        self._check_fitted()
        X = V.check_X(X, min_rows=1)
        if X.shape[1] != self.n_features_in_:
            raise ATDCError("bad_new_data", d=self.n_features_in_, value=X.shape[1])
        if self.pca_ is not None:
            X = self.pca_.transform(X)
        elif self._center is not None:
            X = (X - self._center) / self._scale
        return self._vertex_labels[nearest_vertex(X, self._F[self.vertex_indices_], self.algorithm)]

    # ----------------------------------------------------------------- tables

    def prominence_path(self) -> pd.DataFrame:
        """Number of clusters for a threshold equal to each finite prominence."""
        self._check_fitted()
        return self.tree_.path_table()

    def cut_table(self, n_clusters=None) -> pd.DataFrame:
        """How clusters are united when the partition is made coarser.

        One row per cluster of the finest requested cut, with its size and
        its cluster number in every coarser cut (the partitions are nested).

        Parameters
        ----------
        n_clusters : list of int, optional
            Default: from the reported number of clusters down to the number
            of graph components, at most ten values.
        """
        self._check_fitted()
        tree = self.tree_
        if n_clusters is None:
            ks = list(range(self.n_clusters_, max(tree.n_roots, self.n_clusters_ - 9) - 1, -1))
        else:
            ks = sorted({V.check_n_clusters(k) for k in np.atleast_1d(n_clusters).tolist()}, reverse=True)
        cuts = {}
        for k in ks:
            lab = tree.cut(tree.threshold_for(k)[0])
            cuts.setdefault(int(lab.max()) + 1, lab)
        counts = sorted(cuts, reverse=True)
        fine = cuts[counts[0]]
        first = np.array([np.flatnonzero(fine == c)[0] for c in range(counts[0])])
        out = pd.DataFrame({"cluster": np.arange(counts[0]),
                            "size_rows": np.bincount(fine[self._nearest], minlength=counts[0])})
        for k in counts[1:]:
            out[f"n_clusters_{k}"] = cuts[k][first]
        return out

    # --------------------------------------------- delegated to other modules

    def stability_path(self, n_replicates=20, fraction=0.8, thresholds=None, random_state=None):
        """Stability of the partitions under resampling of the rows; see :func:`atdc.stability_path`."""
        from ._stability import stability_path

        return stability_path(self, n_replicates, fraction, thresholds, random_state)

    def compare_labels(self, labels, threshold=None, n_clusters=None):
        """Agreement of a partition of this tree with labels from elsewhere; see :func:`atdc.compare_labels`."""
        from ._stability import compare_labels

        return compare_labels(self.get_labels(threshold, n_clusters), labels)

    def plot_tree(self, ax=None, threshold=None, n_clusters=None, max_peaks=50):
        """Merge tree of the peaks; see :func:`atdc.plot_tree`."""
        from ._plots import plot_tree

        return plot_tree(self, ax, threshold, n_clusters, max_peaks)

    def plot_path(self, ax=None):
        """Number of clusters against the threshold; see :func:`atdc.plot_path`."""
        from ._plots import plot_path

        return plot_path(self, ax)

    def plot_clusters(self, ax=None, embedding=None, threshold=None, n_clusters=None, max_points=20000):
        """Scatter plot of the rows by cluster; see :func:`atdc.plot_clusters`."""
        from ._plots import plot_clusters

        return plot_clusters(self, ax, embedding, threshold, n_clusters, max_points)

    def plot_pca(self, ax=None):
        """Eigenvalues with the selection rule; see :func:`atdc.plot_pca`."""
        from ._plots import plot_pca

        return plot_pca(self, ax)

    def summary(self) -> str:
        """Text summary: data, preprocessing, estimator, threshold, clusters, resolution, notes."""
        from ._report import summary_text

        return summary_text(self)

    def parameters(self) -> dict:
        """Everything needed to repeat the fit (the content of ``parameters.json``)."""
        from ._report import parameters

        return parameters(self)

    def report(self, directory, embedding=None) -> str:
        """Write the report files of specification 17 into ``directory``; returns the path of ``report.md``."""
        from ._report import write_report

        return write_report(self, directory, embedding)


__all__ = ["ATDC", "ReferenceResult", "SPEC_VERSION", "__version__"]
