"""Smoke test of the atdc container image.

Run when the image is built (see ``Dockerfile``), again by the publishing
workflow on the built image, and by anyone on the machine on which the
container runs::

    docker run --rm ghcr.io/dsc-chiba-u/atdc-py python /opt/atdc/smoke_test.py

It runs the analyses of the README on the example data that come with the
package and compares them with the documented results, so that a broken
installation fails loudly. The R image (``ghcr.io/dsc-chiba-u/atdc-r``)
checks the same numbers.
"""
import sys
import tempfile
from pathlib import Path

import numpy as np

import atdc
from atdc import ATDC, load_example

SIZES = [912, 601, 702, 486, 299]          # rows per cluster of the example, clusters in the order of the package


def main():
    """Run the checks; return the process exit status."""
    print(f"atdc {atdc.__version__} (specification {atdc.SPEC_VERSION}) | Python {sys.version.split()[0]} | "
          f"NumPy {np.__version__}")

    # Two columns: neighbours from the k-d tree.
    X = load_example()
    model = ATDC(random_state=0).fit(X)
    print(model.summary())
    assert model.n_clusters_ == 5, model.n_clusters_
    assert np.bincount(model.labels_).tolist() == SIZES, np.bincount(model.labels_)
    assert len(set(model.get_labels(n_clusters=2).tolist())) == 2
    assert len(model.prominence_path()) > 0 and len(model.cut_table()) > 0

    # Twelve columns: neighbours from matrix products, the part that depends on the linear algebra library.
    X12 = load_example("noisy")
    raw = ATDC(random_state=0).fit(X12)
    assert abs(raw.intrinsic_dim_ - 8.407) < 0.001, raw.intrinsic_dim_
    assert raw.n_clusters_ == 6, raw.n_clusters_
    assert [d["code"] for d in raw.diagnostics_] == ["intrinsic_dim_moderate"], raw.diagnostics_
    reduced = ATDC(pca="mle", random_state=0).fit(X12)
    assert reduced.pca_.n_components == 2 and reduced.n_clusters_ == 5, (reduced.pca_.n_components, reduced.n_clusters_)

    # Figures and report are written without a display.
    with tempfile.TemporaryDirectory() as folder:
        model.report(Path(folder) / "report")
        written = {p.name for p in (Path(folder) / "report").iterdir()}
    assert {"report.html", "merge_tree.png", "prominence_path.png", "clusters.png", "labels.csv"} <= written, written

    print("atdc smoke test: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
