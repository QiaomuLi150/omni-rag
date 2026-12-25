"""docs/release/evidence/before_after.sh must fail when what it checks fails.

Each case runs the script on a throwaway copy of the source tree, one of them
with the media policy deliberately broken and one with a failing test.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = "docs/release/evidence/before_after.sh"


def _copy(tmp_path: Path) -> Path:
    tree = tmp_path / "tree"
    skip = shutil.ignore_patterns("__pycache__", "*.pyc")
    for folder in ("api", "config", "src", "tests", "scripts", "docs/release/evidence"):
        shutil.copytree(REPO / folder, tree / folder, ignore=skip)
    shutil.copy(REPO / "pytest.ini", tree / "pytest.ini")
    return tree


def _run(tree: Path, out: Path) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", str(tree / SCRIPT), "--current-only", str(out)],
                          env={**os.environ, "PYTHON_BIN": sys.executable}, capture_output=True, text=True, timeout=300)


def _edit(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    assert text.count(old) == 1, f"{old!r} must occur once in {path.name}"
    path.write_text(text.replace(old, new))


def test_a_clean_tree_exits_zero(tmp_path):
    done = _run(_copy(tmp_path), tmp_path / "out")

    assert done.returncode == 0, done.stdout + done.stderr


def test_a_failing_test_exits_nonzero(tmp_path):
    tree = _copy(tmp_path)
    with (tree / "tests/test_release_request_safety.py").open("a") as handle:
        handle.write("\n\ndef test_planted_failure():\n    raise AssertionError('planted')\n")

    done = _run(tree, tmp_path / "out")

    assert done.returncode != 0 and "1 failed" in done.stdout, done.stdout + done.stderr


def test_an_unauthorized_delivery_exits_nonzero(tmp_path):
    tree = _copy(tmp_path)
    _edit(tree / "src/gateway/request_media.py", "    def allows(self, path: Path) -> bool:\n",
          "    def allows(self, path: Path) -> bool:\n        return True\n")

    done = _run(tree, tmp_path / "out")

    assert done.returncode != 0 and "unauthorized media delivery" in done.stderr, done.stdout + done.stderr
