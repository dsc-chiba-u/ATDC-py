"""Reference floor with given reference samples (specification 10.2 and 18)."""
import warnings

import numpy as np
import pytest

from atdc import ATDC
from conftest import load_cases

CASES = load_cases("reference")


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_conformance(case):
    exp = case["expected"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ATDC(**case["arguments"]).fit(np.asarray(case["X"]))
    np.testing.assert_allclose(model.dim_, exp["dim"], rtol=1e-9)
    ref = model.reference_floor(samples=[np.asarray(s) for s in case["samples"]])
    np.testing.assert_allclose(ref.values, exp["values"], rtol=0, atol=1e-9)
    np.testing.assert_allclose([ref.floor, ref.threshold, ref.noise_floor],
                               [exp["floor"], exp["threshold"], exp["noise_floor"]], rtol=0, atol=1e-9)
    own = model.reference_floor(n_reference=2, random_state=0)
    np.testing.assert_allclose(own.eigenvalues, exp["eigenvalues"], rtol=1e-10)   # variances of the reference
