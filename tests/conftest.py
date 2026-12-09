import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

CONFORMANCE = Path(__file__).parent / "conformance"


def load_cases(name):
    return json.loads((CONFORMANCE / f"{name}.json").read_text())["cases"]


@pytest.fixture(scope="session")
def example():
    from atdc import load_example

    return load_example(return_labels=True)


@pytest.fixture(scope="session")
def fitted(example):
    from atdc import ATDC

    return ATDC(random_state=0).fit(example[0])


def blobs(seed, centres, sizes, sd=1.0):
    rng = np.random.default_rng(seed)
    return np.concatenate([np.asarray(c, dtype=float) + sd * rng.standard_normal((n, len(c)))
                           for c, n in zip(centres, sizes)])
