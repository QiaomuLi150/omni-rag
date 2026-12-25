"""Fail-closed media-root coverage for the experimental omni path (M2-C).

The gateway reads a server-side attachment only from inside ``MMR_MEDIA_ROOTS`` (``RequestMedia._from_path`` raises ``MEDIA_NOT_ALLOWED`` otherwise), BUT it drops a media file named in a *corpus
item* that lies outside those roots with only a log warning (``ProductionController._media_in_roots``): the case then runs without its media.  M2-B run 1 evaluated MSR-VTT that way (the reranker saw
no frames) and nothing in the response said so.  This module makes both cases explicit:

* ``check_request_media`` -- before a request is dispatched: every server-path attachment must exist, be a non-empty readable file and lie inside the APPROVED roots, else a typed
  ``MediaCoverageError`` (the request is refused; no media-free substitute is ever evaluated).  Uploads (data URIs / base64) carry their bytes and are not paths.
* ``uncovered`` / ``roots_are_minimal`` -- used by the benchmark harness before any case runs: the required assets (attachments and corpus media) against the roots, and "no root wider than the
  folders that hold the required assets" (least privilege; nothing unrelated is opened).

Pure functions: no model, no network.  Server paths are kept out of ``details`` (file names only), as the existing routes scrub them.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from src.gateway.request_media import parse_media_roots

ROOTS_UNSET = "MEDIA_ROOTS_NOT_APPROVED"
NOT_COVERED = "MEDIA_NOT_COVERED"
NOT_FOUND = "MEDIA_ASSET_NOT_FOUND"
UNREADABLE = "MEDIA_ASSET_UNREADABLE"
EMPTY = "MEDIA_ASSET_EMPTY"
KINDS = ("image", "audio", "video")


class MediaCoverageError(Exception):
    """A required media asset cannot be served; ``code`` is one of the constants above.  ``status`` is the HTTP status the omni route gives it (422: the request names something the server may not read)."""

    status = 422

    def __init__(self, code: str, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.code, self.message, self.details = code, message, details or {}


def approved_roots(raw: Optional[str] = None) -> List[Path]:
    """The roots the owner approved: ``MMR_MEDIA_ROOTS`` ONLY (os.pathsep separated).  As in the gateway there is NO default: unset or empty means no server path is approved."""
    return parse_media_roots(os.environ.get("MMR_MEDIA_ROOTS", "") if raw is None else raw)


def within(path: Path, roots: Sequence[Path]) -> bool:
    rp = Path(path).resolve()                                    # symlinks and '..' are resolved before the comparison
    return any(rp == r or r in rp.parents for r in roots)


def is_server_path(value: Optional[str]) -> bool:
    """A string attachment that is neither a data URI nor base64 nor a URL (the same decision ``RequestMedia.add`` makes, by length and alphabet for base64)."""
    if value is None or not str(value).strip():
        return False
    v = str(value).strip()
    if v.lower().startswith(("http://", "https://", "data:")):
        return False
    return not (len(v) > 1024 and not os.path.exists(v[:4096]))


def check_asset(kind: str, value: str, roots: Sequence[Path]) -> Dict[str, Any]:
    """One server-path asset against the roots.  Returns a report; raises ``MediaCoverageError`` when it cannot be served."""
    name = Path(str(value)).name
    if not roots:
        raise MediaCoverageError(ROOTS_UNSET, f"the {kind} attachment names a server file but no media root is approved (MMR_MEDIA_ROOTS is unset or empty)", {"kind": kind, "name": name})
    try:
        p = Path(str(value)).expanduser().resolve()
    except (OSError, RuntimeError, ValueError) as exc:
        raise MediaCoverageError(NOT_FOUND, f"the {kind} attachment path cannot be resolved", {"kind": kind, "name": name}) from exc
    if not within(p, roots):  # before existence, so that nothing is learned about files outside the roots
        raise MediaCoverageError(NOT_COVERED, f"the {kind} attachment is outside the approved media roots", {"kind": kind, "name": name, "approved_roots": len(roots)})
    if not p.is_file():
        raise MediaCoverageError(NOT_FOUND, f"the {kind} attachment does not exist as a file", {"kind": kind, "name": name})
    try:
        size = p.stat().st_size
        with p.open("rb") as f:
            f.read(16)
    except OSError as exc:
        raise MediaCoverageError(UNREADABLE, f"the {kind} attachment cannot be read: {type(exc).__name__}", {"kind": kind, "name": name}) from exc
    if size == 0:
        raise MediaCoverageError(EMPTY, f"the {kind} attachment is empty", {"kind": kind, "name": name})
    return {"kind": kind, "name": name, "bytes": size, "covered": True}


def check_request_media(attachments: Dict[str, Optional[str]], roots: Optional[Sequence[Path]] = None) -> List[Dict[str, Any]]:
    """Every server-path attachment of a request (``{"image": ..., "audio": ..., "video": ...}``) against the approved roots.  Raises on the first asset that cannot be served."""
    roots = approved_roots() if roots is None else list(roots)
    report = []
    for kind in KINDS:
        v = attachments.get(kind)
        if v is None or not str(v).strip():
            continue
        report.append(check_asset(kind, v, roots) if is_server_path(v) else {"kind": kind, "name": None, "origin": "upload", "covered": True})
    return report


def uncovered(paths: Iterable[str], roots: Sequence[Path]) -> List[str]:
    """Paths (attachments or corpus media) that are missing or outside the roots; the harness refuses to start a case that has any."""
    out = []
    for s in paths:
        try:
            p = Path(s).resolve()
        except (OSError, RuntimeError, ValueError):
            out.append(str(s))
            continue
        if not p.is_file() or not within(p, roots):
            out.append(str(s))
    return out


def roots_are_minimal(roots: Sequence[Path], assets: Iterable[str]) -> Dict[str, Any]:
    """Least privilege: each approved root is exactly the folder of at least one required asset (no ancestor, no home directory, no filesystem root), and every asset is covered."""
    parents = {Path(a).resolve().parent for a in assets}
    extra = [str(r) for r in roots if r not in parents]
    return {"ok": not extra and not uncovered(assets, roots), "roots": [str(r) for r in roots], "roots_not_the_folder_of_a_required_asset": extra, "uncovered": uncovered(assets, roots)}


def require_roots_from_env() -> None:
    """Startup rule for the experiment (``MMR_OMNI_REQUIRE_MEDIA_ROOTS=1``): refuse to start unless ``MMR_MEDIA_ROOTS`` is set explicitly and non-empty."""
    roots = approved_roots()  # an over-broad or relative entry stops the start-up
    if os.environ.get("MMR_OMNI_REQUIRE_MEDIA_ROOTS", "0") == "1" and not roots:
        raise RuntimeError("MMR_OMNI_REQUIRE_MEDIA_ROOTS=1 but MMR_MEDIA_ROOTS is unset or empty: no media root is approved")
