"""Portable repository-root and optional external-data path helpers.

Replaces fixed-depth ``Path(__file__).resolve().parents[N]`` and sibling
directory assumptions with marker-based repository-root discovery and explicit
environment-variable overrides:

- ``OMNIRAG_EVAL_DATA_ROOT``: location of an external ``evaluation-data`` tree
  (defaults to ``<repo>/evaluation-data`` when unset).
- ``OMNIRAG_EXTERNAL_MEDIA_ROOT``: location of optional external benchmark
  media assets (defaults to ``<repo>/external-data`` when unset).
- ``OMNIRAG_PYTHON_BIN``: Python interpreter override for historical harness
  scripts (defaults to ``sys.executable``).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def repo_root(file_path: str | Path) -> Path:
    """Return the repository root containing ``file_path``.

    Works at any checkout depth and under any checkout directory name.
    """
    resolved = Path(file_path).resolve()
    search_dirs = (resolved,) if resolved.is_dir() else (resolved.parent, *resolved.parents)
    for candidate in search_dirs:
        if (
            (candidate / "pytest.ini").is_file()
            or (candidate / "pyproject.toml").is_file()
            or ((candidate / "src").is_dir() and (candidate / "tests").is_dir())
        ):
            return candidate
    if len(resolved.parents) >= 2:
        return resolved.parents[1]
    return resolved.parent


def eval_data_root(repo: Path | None = None) -> Path:
    """Return the configured ``evaluation-data`` directory without deep ancestor climbs."""
    override = os.environ.get("OMNIRAG_EVAL_DATA_ROOT", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    base = repo if repo is not None else repo_root(__file__)
    return base / "evaluation-data"


def project_root(repo: Path | None = None) -> Path:
    """Return the parent directory holding ``evaluation-data`` when configured, else repo root."""
    override = os.environ.get("OMNIRAG_EVAL_DATA_ROOT", "").strip()
    if override:
        return Path(override).expanduser().resolve().parent
    return repo if repo is not None else repo_root(__file__)


def external_data_root(name: str = "", repo: Path | None = None) -> Path:
    """Return an optional external benchmark/media root without assuming sibling folder names."""
    override = os.environ.get("OMNIRAG_EXTERNAL_MEDIA_ROOT", "").strip()
    base = Path(override).expanduser().resolve() if override else (repo or repo_root(__file__)) / "external-data"
    return base / name if name else base


def python_bin() -> Path:
    """Return the configured Python interpreter or the current interpreter."""
    override = os.environ.get("OMNIRAG_PYTHON_BIN", "").strip()
    return Path(override).expanduser() if override else Path(sys.executable)
