"""Writes the two example data sets that both packages ship (identical files).

hierarchy : 3 000 rows, 2 columns. Five Gaussian groups: three close to one
            another (shallow passes between them) and two more, far from the
            first three and close to each other. Unequal sizes.
noisy     : the same rows with 10 columns of Gaussian noise (standard
            deviation 0.7, that of the groups) appended and the 12 columns
            rotated by a fixed orthogonal matrix, so that every observed
            column mixes structure and noise.

The third column of ``example_labels.csv`` is the mixture component that
generated each row (1-5). Components are not density clusters by definition;
here they are well separated and the two coincide up to the overlap.

usage: python tools/make_example_data.py   (run once; the files are in git)
"""
from pathlib import Path

import numpy as np

rng = np.random.default_rng(20261209)
centres = np.array([[0.0, 0.0], [3.4, 0.0], [1.7, 3.0], [7.8, 0.5], [7.8, 4.3]])
sizes = [900, 700, 500, 600, 300]
sd = 0.7
X = np.concatenate([c + sd * rng.standard_normal((s, 2)) for c, s in zip(centres, sizes)])
y = np.repeat(np.arange(1, 6), sizes)
order = rng.permutation(len(X))
X, y = X[order], y[order]
noise = sd * rng.standard_normal((len(X), 10))
Q, _ = np.linalg.qr(rng.standard_normal((12, 12)))
N = np.concatenate([X, noise], axis=1) @ Q.T

here = Path(__file__).resolve().parent.parent / "src" / "atdc" / "data"
np.savetxt(here / "example_hierarchy.csv", X, fmt="%.4f", delimiter=",", header="x1,x2", comments="")
np.savetxt(here / "example_noisy.csv", N, fmt="%.4f", delimiter=",",
           header=",".join(f"x{j + 1}" for j in range(12)), comments="")
np.savetxt(here / "example_labels.csv", y, fmt="%d", header="component", comments="")
print("written", here)
