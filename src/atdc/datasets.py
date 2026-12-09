"""Example data shipped with both packages (the same files in R and in Python)."""
from __future__ import annotations

from importlib import resources

import numpy as np

from ._messages import ATDCError

_FILES = {"hierarchy": "example_hierarchy.csv", "noisy": "example_noisy.csv"}


def load_example(name: str = "hierarchy", return_labels: bool = False):
    """Load an example data set.

    Parameters
    ----------
    name : {"hierarchy", "noisy"}
        ``"hierarchy"``: 3 000 rows in 2 columns; five Gaussian groups, three
        close to one another and two more far from them, of unequal size.
        ``"noisy"``: the same rows with ten columns of Gaussian noise appended
        and all twelve columns rotated, so that every column mixes structure
        and noise.
    return_labels : bool
        Also return the mixture component (0-4) that generated each row.
        Components are not density clusters by definition; in these data the
        two coincide up to the overlap of neighbouring groups.

    Returns
    -------
    X : ndarray (3000, 2) or (3000, 12)
    labels : ndarray (3000,), only with ``return_labels=True``
    """
    if name not in _FILES:
        raise ATDCError("bad_argument", name="name", problem='must be "hierarchy" or "noisy"')
    data = resources.files("atdc").joinpath("data")
    with data.joinpath(_FILES[name]).open("r", encoding="utf-8") as fh:
        X = np.loadtxt(fh, delimiter=",", skiprows=1)
    if not return_labels:
        return X
    with data.joinpath("example_labels.csv").open("r", encoding="utf-8") as fh:
        labels = np.loadtxt(fh, skiprows=1, dtype=np.int64) - 1
    return X, labels
