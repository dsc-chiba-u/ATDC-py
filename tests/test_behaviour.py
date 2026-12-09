"""Default rules, number formats, agreement indices, messages (specification 18, third layer)."""
import json
import re
from importlib import resources
from pathlib import Path

import numpy as np
import pytest

import atdc
from atdc import compare_labels, default_n_neighbors, default_n_vertices, intrinsic_dimension, noise_floor
from atdc._density import log_density
from atdc._messages import _SPEC, fmt, text
from conftest import load_cases

B = load_cases("behaviour")


def test_default_rules():
    for row in B["default_n_neighbors"]:
        assert default_n_neighbors(row["n"]) == row["value"]
    for row in B["default_n_vertices"]:
        assert default_n_vertices(row["n"]) == row["value"]
    for row in B["noise_floor"]:
        assert noise_floor(row["n_neighbors"]) == pytest.approx(row["value"], rel=1e-12)
    assert noise_floor(100) == pytest.approx(0.4962, abs=1e-4)


def test_density_formula():
    for row in B["log_density"]:
        got = log_density(row["radius"], row["n_neighbors"], row["n"], row["dim"])
        assert got == pytest.approx(row["value"], abs=1e-9)
    d = B["intrinsic_dimension"]
    assert intrinsic_dimension(d["distances"]) == pytest.approx(d["value"], rel=1e-9)
    # a uniform sample of a plane has intrinsic dimension two
    rng = np.random.default_rng(0)
    from scipy.spatial import cKDTree

    pts = rng.uniform(size=(20000, 2))
    dist = cKDTree(pts).query(pts[:2000], 51)[0][:, 1:]
    assert intrinsic_dimension(dist) == pytest.approx(2.0, abs=0.1)


def test_number_format():
    for row in B["number_format"]:
        assert fmt(row["value"]) == row["text"]
    assert fmt(np.float64(0.25)) == "0.25" and fmt(np.int64(7)) == "7" and fmt(True) == "true"


def test_agreement_indices():
    for row in B["agreement"]:
        cmp = compare_labels(row["a"], row["b"])
        assert cmp.ari == pytest.approx(row["ari"], abs=1e-12) and cmp.nmi == pytest.approx(row["nmi"], abs=1e-12)
        assert cmp.contingency.to_numpy().sum() == len(row["a"])


def test_every_message_code_used_in_the_source_exists():
    source = "".join(p.read_text() for p in Path(atdc.__file__).parent.glob("*.py"))
    used = {
        "errors": set(re.findall(r'ATDCError\(\s*"(\w+)"', source)),
        "warnings": set(re.findall(r'\.warn\(\s*"(\w+)"', source))
        | set(re.findall(r'text\("warnings", "(\w+)"', source)),
        "notes": set(re.findall(r'\.note\(\s*"(\w+)"', source)),
        "reasons": set(re.findall(r'text\("reasons", "(\w+)"', source)),
        "texts": set(re.findall(r'text\(\s*"texts", "(\w+)"', source)),
    }
    for kind, codes in used.items():
        assert codes and codes <= set(_SPEC[kind]), (kind, codes - set(_SPEC[kind]))
    # no placeholder is left unfilled in a message that is actually produced
    assert "{" not in text("errors", "too_few_rows", n=3)


def test_specification_is_installed():
    spec = resources.files("atdc").joinpath("spec/specification.md").read_text(encoding="utf-8")
    assert spec.startswith("# ATDC common specification") and atdc.SPEC_VERSION == "1.0"
    assert json.loads(resources.files("atdc").joinpath("spec/messages.json").read_text())[
        "specification_version"] == "1.0"
