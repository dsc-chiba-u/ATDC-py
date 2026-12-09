"""The examples in README.md and in the guide run as written."""
import re
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pytest

ROOT = Path(__file__).resolve().parent.parent


def test_readme_examples_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)                                    # model.report() writes here
    blocks = re.findall(r"```python\n(.*?)```", (ROOT / "README.md").read_text(encoding="utf-8"), flags=re.S)
    assert len(blocks) >= 4
    namespace = {}
    for code in blocks:
        exec(compile(code, "README.md", "exec"), namespace)        # noqa: S102
    plt.close("all")
    assert namespace["model"].n_clusters_ == 5 and namespace["reduced"].n_clusters_ == 5
    assert (tmp_path / "atdc_report" / "report.html").exists()


@pytest.mark.parametrize("tool", ["render_guide.py", "make_api.py"])
def test_documentation_is_up_to_date_and_runs(tool):
    if not (ROOT / "guide").exists():
        pytest.skip("source tree only")
    done = subprocess.run([sys.executable, str(ROOT / "tools" / tool), "--check"], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
