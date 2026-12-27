"""An older source must not overwrite what is published."""

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

EVIDENCE = Path(__file__).resolve().parent.parent / "docs" / "release" / "evidence"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, EVIDENCE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _git(repo, *args):
    done = subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@localhost",
                           "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null", *args],
                          capture_output=True, text=True, check=True)
    return done.stdout.strip()


def _commit(repo, files, message):
    for name, text in files.items():
        target = repo / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if text is None:
            target.unlink()
        else:
            target.write_text(text)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", message)
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture
def history(tmp_path):
    """A published history of two commits: the second corrects a.py and adds b.py."""
    repo = tmp_path / "public"
    repo.mkdir()
    _git(repo, "init", "-q")
    old = _commit(repo, {"a.py": "first\n"}, "first")
    head = _commit(repo, {"a.py": "corrected\n", "b.py": "added\n"}, "second")
    return repo, old, head


def test_a_commit_that_only_moves_forward_passes(history):
    repo, _, head = history
    check = _load("check_publication")
    new = _commit(repo, {"a.py": "better\n", "c.py": "new\n"}, "third")
    assert check.problems(str(repo), head, new) == []


def test_an_older_tree_copied_over_the_newer_one_is_refused(history):
    repo, _, head = history
    check = _load("check_publication")
    new = _commit(repo, {"a.py": "first\n", "b.py": None}, "copied from an older source")
    assert check.problems(str(repo), head, new) == ["put back to an earlier version: a.py", "deleted: b.py"]
    assert check.problems(str(repo), head, new, {"a.py", "b.py"}) == []


def test_a_commit_that_does_not_contain_the_published_head_is_refused(history):
    repo, old, head = history
    check = _load("check_publication")
    _git(repo, "checkout", "-q", old)
    new = _commit(repo, {"a.py": "other\n"}, "from the old base")
    assert check.problems(str(repo), head, new) == [f"{new} does not contain the published commit {head}"]


def test_the_export_refuses_a_source_without_the_published_head(tmp_path):
    """Run the export from a copy of itself inside a repository that does not hold the published commit."""
    repo = tmp_path / "older"
    (repo / "docs/release/evidence").mkdir(parents=True)
    shutil.copy(EVIDENCE / "export_public.py", repo / "docs/release/evidence/export_public.py")
    (repo / "README.md").write_text("older\n")
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "older source")
    table = tmp_path / "redactions.tsv"
    table.write_text("secret-name\tuser\n")
    done = subprocess.run([sys.executable, str(repo / "docs/release/evidence/export_public.py"), "HEAD",
                           str(tmp_path / "out"), str(table), "0" * 40], capture_output=True, text=True)
    assert done.returncode != 0 and "older than, or unrelated to" in done.stderr
    assert not (tmp_path / "out").exists()
