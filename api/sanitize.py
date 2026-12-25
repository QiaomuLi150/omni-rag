"""Lightweight response sanitisation shared by API routes.

This module intentionally has no search, model, Qdrant, or optional ML
dependency imports.  It is used on the ASGI startup/request path and must
remain safe to import before the lazy search-agent stack.
"""

from __future__ import annotations

import os
import re
from typing import Any


PATH_SCRUB_REGEX = re.compile(r"/mnt/[^\s\'\"\)\]]+|/home/[^\s\'\"\)\]]+")
# Uploaded attachments are written to a temporary folder with this prefix
# (src/gateway/request_media.py), wherever TMPDIR points: /tmp by default.
ATTACHMENT_TEMP_REGEX = re.compile(r"/[^\s\'\"\)\]]*mmr_request_[^\s\'\"\)\]]*")
# Fields that locate a media file.  An absolute value there is a server path wherever it points.
MEDIA_PATH_FIELDS = frozenset({"image_path", "audio_path", "video_path", "media_path", "asset_path", "frame_paths",
                               "frame_references"})


def sanitize_paths(text: str) -> str:
    """Remove absolute server filesystem paths from text."""
    if not isinstance(text, str):
        return text
    text = PATH_SCRUB_REGEX.sub("[server_path]", text)
    text = ATTACHMENT_TEMP_REGEX.sub("[server_path]", text)
    # Media folders may live anywhere (/data, /srv), not only under /mnt or /home.
    for root in os.environ.get("MMR_MEDIA_ROOTS", "").split(os.pathsep):
        root = root.strip().rstrip("/")
        if len(root) > 1 and root in text:
            text = re.sub(re.escape(root) + r"(?=/|\b)[^\s'\"\)\]]*", "[server_path]", text)
    return text


def sanitize_data_structure(data: Any, field: str = "") -> Any:
    """Recursively scrub filesystem paths from dictionaries and lists.

    ``field`` is the key the value was found under.
    """
    if isinstance(data, dict):
        return {k: sanitize_data_structure(v, str(k)) for k, v in data.items()}
    if isinstance(data, list):
        return [sanitize_data_structure(item, field) for item in data]
    if isinstance(data, str):
        if field in MEDIA_PATH_FIELDS and data.startswith("/"):
            return "[server_path]"
        return sanitize_paths(data)
    return data
