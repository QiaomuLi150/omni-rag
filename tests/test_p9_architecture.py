"""
Tests for Milestone P9: Static Architecture & Zero-Trust Thin Client Checks.

Verifies that:
1. ui/ never imports prohibited libraries (torch, transformers, vllm, qdrant_client, src.agent, etc.).
2. ui/ never references direct service ports (:6333, :8001, :8002, :8003).
3. ui/ interacts exclusively through HTTP with the FastAPI gateway.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

UI_ROOT = Path(__file__).resolve().parent.parent / "ui"

PROHIBITED_MODULES = [
    "torch",
    "transformers",
    "vllm",
    "qdrant_client",
    "src.agent",
    "src.search",
    "src.rerankers",
    "src.gateway",
    "SearchAgent",
    "SearchAgentService",
    "ModelGateway",
]

PROHIBITED_PORTS = [
    ":6333",  # Qdrant
    ":8001",  # Embedding service
    ":8002",  # Reranker service
    ":8003",  # Generation service
]


def get_all_ui_files() -> list[Path]:
    assert UI_ROOT.exists() and UI_ROOT.is_dir(), f"UI root directory {UI_ROOT} does not exist"
    return list(UI_ROOT.rglob("*.py"))


def test_ui_directory_exists():
    assert UI_ROOT.exists()
    assert (UI_ROOT / "app.py").exists()
    assert (UI_ROOT / "api_client.py").exists()
    assert (UI_ROOT / "models.py").exists()
    assert (UI_ROOT / "config.py").exists()
    assert (UI_ROOT / "rendering.py").exists()
    assert (UI_ROOT / "session.py").exists()
    assert (UI_ROOT / "components").is_dir()


def test_no_prohibited_imports():
    """Scan all Python files in ui/ using AST to ensure no prohibited modules are imported."""
    ui_files = get_all_ui_files()
    assert len(ui_files) >= 5, f"Expected at least 5 UI files, found {len(ui_files)}"

    violations = []
    for filepath in ui_files:
        content = filepath.read_text(encoding="utf-8")
        tree = ast.parse(content, filename=str(filepath))

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for prohibited in PROHIBITED_MODULES:
                        if alias.name == prohibited or alias.name.startswith(f"{prohibited}."):
                            violations.append((filepath.name, node.lineno, f"import {alias.name}"))
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                for prohibited in PROHIBITED_MODULES:
                    if mod == prohibited or mod.startswith(f"{prohibited}."):
                        violations.append((filepath.name, node.lineno, f"from {mod} import ..."))
                for alias in node.names:
                    for prohibited in PROHIBITED_MODULES:
                        if alias.name == prohibited:
                            violations.append((filepath.name, node.lineno, f"from {mod} import {alias.name}"))

    assert not violations, f"Architecture violation: Prohibited imports found in UI:\n{violations}"


def test_no_prohibited_port_references():
    """Scan text of all UI files to ensure direct service ports are never mentioned."""
    ui_files = get_all_ui_files()
    violations = []

    for filepath in ui_files:
        lines = filepath.read_text(encoding="utf-8").splitlines()
        for idx, line in enumerate(lines, start=1):
            # Allow comments if explicitly stating architectural restrictions, but forbid in executable code / URLs
            for port in PROHIBITED_PORTS:
                if port in line:
                    stripped = line.strip()
                    # If it's a docstring or comment explicitly explaining the prohibition, allow only if documented
                    if stripped.startswith("#") or stripped.startswith('"""') or stripped.startswith("*"):
                        continue
                    violations.append((filepath.name, idx, line.strip()))

    assert not violations, f"Architecture violation: Prohibited service ports found in UI code:\n{violations}"


def test_only_allowed_external_dependencies():
    """Ensure UI only imports standard library, streamlit, pydantic, httpx, and ui internal packages."""
    ui_files = get_all_ui_files()
    allowed_top_levels = set(sys.stdlib_module_names) | {
        "streamlit",
        "pydantic",
        "httpx",
        "requests",
        "ui",
    }

    unexpected_imports = []
    for filepath in ui_files:
        tree = ast.parse(filepath.read_text(encoding="utf-8"), filename=str(filepath))
        for node in ast.walk(tree):
            top_level = None
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_level = alias.name.split(".")[0]
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    top_level = node.module.split(".")[0]
            if top_level and top_level not in allowed_top_levels:
                unexpected_imports.append((filepath.name, top_level))

    assert not unexpected_imports, f"Unexpected external imports found: {unexpected_imports}"
