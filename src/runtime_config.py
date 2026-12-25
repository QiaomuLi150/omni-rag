"""Deployment settings file.

Settings are read from environment variables.  ``config/runtime.env`` holds
the values for this deployment as ``NAME=value`` lines so they are written
down and versioned instead of living in someone's shell.  A variable that is
already set in the environment always wins, so a one-off override needs no
file edit.

Call :func:`load_runtime_env` once at the start of a process, before any
module reads its settings.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Dict, Optional

logger = logging.getLogger("runtime_config")

DEFAULT_PATH = Path(__file__).resolve().parents[1] / "config" / "runtime.env"


def parse_env_text(text: str) -> Dict[str, str]:
    """Parse ``NAME=value`` lines; ``#`` starts a comment line; quotes are optional."""
    values: Dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        name, sep, value = line.partition("=")
        name = name.strip()
        if not sep or not name or not name.replace("_", "").isalnum() or name[0].isdigit():
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[name] = value
    return values


def load_runtime_env(path: Optional[Path] = None, override: bool = False) -> Dict[str, str]:
    """Apply the settings file to ``os.environ``; return the values it applied."""
    target = Path(os.environ.get("MMR_RUNTIME_ENV", "")) if os.environ.get("MMR_RUNTIME_ENV") and path is None else (path or DEFAULT_PATH)
    try:
        text = target.read_text(encoding="utf-8")
    except OSError:
        return {}
    applied: Dict[str, str] = {}
    for name, value in parse_env_text(text).items():
        if override or name not in os.environ:
            os.environ[name] = value
            applied[name] = value
    if applied:
        logger.info("Loaded %d setting(s) from %s", len(applied), target)
    return applied
