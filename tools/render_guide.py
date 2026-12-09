"""Renders the user guide of the Python package from the shared sources.

``guide/*.md`` is written once for both languages (the same files are in
ATDC-r): prose, a ``python`` and an ``r`` code block for every step, and
markers. This script keeps the Python side, **runs the code** and inserts
what it prints and draws, so that the published pages show real output:

  ```python            executed (all blocks of a page share one namespace)
  ```python no-run     shown, not executed
  ```r ...             dropped
  <!-- output -->      replaced by what the preceding python block printed
  <!-- figure: NAME --> the figure drawn by the preceding python block is saved as
                        docs/figures/NAME.png and shown
  <!-- python --> ... <!-- /python -->   kept;   <!-- r --> ... <!-- /r -->   dropped

usage: python tools/render_guide.py            writes docs/*.md and docs/figures/*.png
       python tools/render_guide.py --check    runs everything, writes nothing
"""
from __future__ import annotations

import argparse
import contextlib
import io
import os
import re
import sys
import tempfile
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
HEADER = "<!-- Generated from guide/{name} by tools/render_guide.py. Edit the source, not this file. -->\n\n"


def render(source: Path, figures: Path | None) -> str:
    lines = source.read_text(encoding="utf-8").split("\n")
    out, namespace = [], {"__name__": "__guide__"}
    printed, i, skipping = "", 0, None
    while i < len(lines):
        line = lines[i]
        marker = re.fullmatch(r"<!-- (/?)(python|r) -->", line.strip())
        if marker:
            closing, lang = marker.groups()
            skipping = None if closing else (lang if lang == "r" else None)
            i += 1
            continue
        if skipping:
            i += 1
            continue
        fence = re.fullmatch(r"```(python|r)( no-run)?", line.strip())
        if fence:
            lang, no_run = fence.groups()
            end = next(j for j in range(i + 1, len(lines)) if lines[j].strip() == "```")
            code = "\n".join(lines[i + 1:end])
            if lang == "python":
                out += ["```python", code, "```"]
                if not no_run:
                    buffer = io.StringIO()
                    with contextlib.redirect_stdout(buffer), warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        exec(compile(code, f"{source.name}:{i + 1}", "exec"), namespace)   # noqa: S102
                    printed = buffer.getvalue().rstrip("\n")
            i = end + 1
            continue
        if line.strip() == "<!-- output -->":
            out += ["", "```text", printed, "```"]
            i += 1
            continue
        figure = re.fullmatch(r"<!-- figure: ([\w-]+) -->", line.strip())
        if figure:
            name = figure.group(1)
            if not plt.get_fignums():
                raise RuntimeError(f"{source.name}: no figure for {name}")
            if figures is not None:
                figures.mkdir(parents=True, exist_ok=True)
                plt.gcf().savefig(figures / f"{name}.png", dpi=110)
            plt.close("all")
            out += ["", f"![{name}](figures/{name}.png)"]
            i += 1
            continue
        out.append(line)
        i += 1
    plt.close("all")
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip() + "\n"
    return HEADER.format(name=source.name) + text


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="run all code, write nothing")
    args = ap.parse_args()
    docs = ROOT / "docs"
    here = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)                               # anything a page writes goes to a temporary directory
        try:
            for source in sorted((ROOT / "guide").glob("*.md")):
                text = render(source, None if args.check else docs / "figures")
                if not args.check:
                    docs.mkdir(exist_ok=True)
                    (docs / source.name).write_text(text, encoding="utf-8")
                print(("ran" if args.check else "wrote"), source.name, file=sys.stderr)
        finally:
            os.chdir(here)
