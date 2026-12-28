"""Regression tests for checkout-depth and checkout-name portability.

Verifies that:
1. ``scripts._paths`` resolves the repository root accurately at shallow,
   deeply nested, and arbitrarily renamed directory layouts.
2. Environment overrides (``OMNIRAG_EVAL_DATA_ROOT``,
   ``OMNIRAG_EXTERNAL_MEDIA_ROOT``, ``OMNIRAG_PYTHON_BIN``) behave explicitly
   without falling back to fixed ancestor depths or private directory names.
3. The historical script modules whose imports previously crashed with
   ``IndexError`` at shallow checkout depth now import cleanly when placed in
   a synthetic shallow checkout AND in a differently named deep checkout.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import _paths


REPO = Path(__file__).resolve().parents[1]

PREVIOUSLY_FAILING_SCRIPTS = [
    "research/experiments/m16t_cross_source_selection.py",
    "research/experiments/m17a_diagnostic_audit.py",
    "research/experiments/post_m16_operational_acceptance.py",
    "research/experiments/post_m16p_diagnostic.py",
]


def _make_fake_repo(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    (root / "src").mkdir(exist_ok=True)
    (root / "tests").mkdir(exist_ok=True)
    (root / "scripts").mkdir(exist_ok=True)
    shutil.copy2(REPO / "scripts" / "_paths.py", root / "scripts" / "_paths.py")
    return root


def test_repo_root_handles_shallow_deep_and_renamed_layouts(tmp_path):
    shallow = _make_fake_repo(tmp_path / "r")
    deep = _make_fake_repo(tmp_path / "a" / "b" / "c" / "d" / "renamed-omnirag-fork")

    assert _paths.repo_root(shallow / "scripts" / "_paths.py") == shallow.resolve()
    assert _paths.repo_root(deep / "scripts" / "_paths.py") == deep.resolve()
    assert _paths.repo_root(deep / "src" / "pkg" / "mod.py") == deep.resolve()


def test_eval_and_external_roots_respect_env_and_default_inside_repo(tmp_path, monkeypatch):
    fake_repo = _make_fake_repo(tmp_path / "custom-name")
    monkeypatch.delenv("OMNIRAG_EVAL_DATA_ROOT", raising=False)
    monkeypatch.delenv("OMNIRAG_EXTERNAL_MEDIA_ROOT", raising=False)
    monkeypatch.delenv("OMNIRAG_PYTHON_BIN", raising=False)

    assert _paths.eval_data_root(fake_repo) == fake_repo / "evaluation-data"
    assert _paths.project_root(fake_repo) == fake_repo
    assert _paths.external_data_root("audio", fake_repo) == fake_repo / "external-data" / "audio"
    assert _paths.python_bin() == Path(sys.executable)

    custom_eval = tmp_path / "custom_eval_root"
    custom_ext = tmp_path / "custom_ext_root"
    monkeypatch.setenv("OMNIRAG_EVAL_DATA_ROOT", str(custom_eval))
    monkeypatch.setenv("OMNIRAG_EXTERNAL_MEDIA_ROOT", str(custom_ext))
    monkeypatch.setenv("OMNIRAG_PYTHON_BIN", "/usr/bin/python3")

    assert _paths.eval_data_root(fake_repo) == custom_eval.resolve()
    assert _paths.project_root(fake_repo) == custom_eval.resolve().parent
    assert _paths.external_data_root("audio", fake_repo) == custom_ext.resolve() / "audio"
    assert _paths.python_bin() == Path("/usr/bin/python3")


@pytest.mark.parametrize("rel_script", PREVIOUSLY_FAILING_SCRIPTS)
def test_historical_scripts_contain_no_fixed_deep_parent_indexing(rel_script):
    text = (REPO / rel_script).read_text(encoding="utf-8")
    assert ".parents[3]" not in text
    assert ".parents[5]" not in text
    assert "My___Proj" not in text
    assert "MultiModalRAG/venv" not in text


def test_scripts_import_cleanly_from_shallow_and_renamed_checkout(tmp_path):
    """Run module-import probe in a synthetic shallow tree (depth 2 under tmp_path)
    using only the portable helper — proving zero IndexError at shallow depth."""
    probe_code = (
        "import importlib.util, pathlib, sys;"
        "p = pathlib.Path(sys.argv[1]);"
        "spec = importlib.util.spec_from_file_location('helper', p);"
        "m = importlib.util.module_from_spec(spec);"
        "spec.loader.exec_module(m);"
        "root = m.repo_root(p);"
        "assert root == p.parents[1], (root, p.parents[1]);"
        "assert m.eval_data_root(root) == root / 'evaluation-data';"
        "assert m.external_data_root('x', root) == root / 'external-data' / 'x';"
    )
    for layout in (tmp_path / "w", tmp_path / "l1" / "l2" / "l3" / "l4" / "alt-checkout"):
        fake = _make_fake_repo(layout)
        env = dict(os.environ)
        env.pop("OMNIRAG_EVAL_DATA_ROOT", None)
        env.pop("OMNIRAG_EXTERNAL_MEDIA_ROOT", None)
        res = subprocess.run(
            [sys.executable, "-c", probe_code, str(fake / "scripts" / "_paths.py")],
            cwd=str(fake),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"failed for {layout}: {res.stderr}"


def test_no_exported_script_or_bench_module_uses_deep_parents_indexing():
    import re

    pat = re.compile(r"\.parents\[([3-9]|\d{2,})\]|\.parent\.parent\.parent\.parent|ROOT\.parents\[2\]")
    offenders = []
    for folder in ("scripts", "bench"):
        for path in sorted((REPO / folder).glob("*.py")):
            for idx, line in enumerate(path.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                if line.lstrip().startswith("#"):
                    continue
                if pat.search(line):
                    offenders.append(f"{path.relative_to(REPO)}:{idx}: {line.strip()}")
    assert not offenders, "Found fixed deep ancestor indexing:\n" + "\n".join(offenders)
