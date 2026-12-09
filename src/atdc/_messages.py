"""Errors, warnings and notes with the wording of the common specification.

The texts are read from ``spec/messages.json``, the file that the R package
ships as well, so that both languages say the same thing (specification,
section 19).
"""
from __future__ import annotations

import json
import warnings
from importlib import resources

_SPEC = json.loads(resources.files("atdc").joinpath("spec/messages.json").read_text(encoding="utf-8"))
SPEC_VERSION = _SPEC["specification_version"]


def fmt(value):
    """Numbers as in the message table: three significant digits, integers as integers."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return format(value, ".3g")
    try:
        import numpy as np

        if isinstance(value, np.integer):
            return str(int(value))
        if isinstance(value, np.floating):
            return format(float(value), ".3g")
    except Exception:  # pragma: no cover
        pass
    return str(value)


def text(kind: str, code: str, **values) -> str:
    """The message ``code`` of the table ``kind`` with its placeholders filled."""
    out = _SPEC[kind][code]
    for key, value in values.items():
        out = out.replace("{" + key + "}", fmt(value))
    return out


class ATDCError(ValueError):
    """An error of the specification; ``code`` is its identifier."""

    def __init__(self, code: str, **values):
        self.code = code
        super().__init__(text("errors", code, **values))


class PCASelectionError(ATDCError):
    """The automatic choice of the number of components failed (specification 4.6).

    ``result`` holds the diagnostics of the attempt (eigenvalues, null
    quantiles or log evidence, the reason).
    """

    def __init__(self, result):
        self.result = result
        super().__init__("pca_selection_failed", method=result.method, reason=result.reason)


class ATDCWarning(UserWarning):
    """A warning of the specification (section 19)."""


class Diagnostics:
    """Notes and warnings of one fit, kept apart from the results."""

    def __init__(self):
        self.items: list[dict] = []

    def warn(self, code: str, stacklevel: int = 3, **values) -> None:
        message = text("warnings", code, **values)
        self.items.append({"level": "warning", "code": code, "message": message})
        warnings.warn(message, ATDCWarning, stacklevel=stacklevel)

    def note(self, code: str, **values) -> None:
        self.items.append({"level": "note", "code": code, "message": text("notes", code, **values)})

    def extend(self, other: Diagnostics) -> None:
        self.items.extend(other.items)

    def codes(self) -> list[str]:
        return [item["code"] for item in self.items]
