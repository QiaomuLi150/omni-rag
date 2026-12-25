"""Runtime paths that may be relocated outside an immutable application tree."""

from __future__ import annotations

import os
from pathlib import Path


def indices_dir(default: Path | str) -> Path:
    """Return the opt-in external index scratch path, preserving old defaults.

    ``MMR_INDICES_DIR`` is used by isolated and read-only deployments to keep
    runtime index state outside the application source. When unset, callers
    retain their existing default path semantics.
    """
    configured = os.environ.get("MMR_INDICES_DIR", "").strip()
    if configured:
        return Path(configured).expanduser().resolve()
    return Path(default)
