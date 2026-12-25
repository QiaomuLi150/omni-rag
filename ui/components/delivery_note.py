"""One line on what of an evidence item the reader was not sent, from the reply's own record."""

from __future__ import annotations

from typing import Any, Mapping

_NOT_SENT = {"IMAGE_NOT_SENT": "page image", "AUDIO_NOT_SENT": "recording", "VIDEO_NOT_SENT": "video"}


def delivery_note(metadata: Mapping[str, Any] | None) -> str | None:
    """None unless the reply records that the item reached the reader only in part."""
    record = (metadata or {}).get("reader_delivery") or {}
    if record.get("status") != "PARTIAL":
        return None
    parts = []
    not_sent = [_NOT_SENT.get(code, code) for code in record.get("not_sent") or []]
    if not_sent:
        parts.append(f"text only: {' and '.join(not_sent)} not sent ({record.get('cause') or 'NO_CAUSE_GIVEN'})")
    if record.get("text_truncated"):
        kept, total = record.get("delivered_text_chars"), record.get("source_text_chars")
        parts.append(f"text shortened: {kept} of {total} characters sent" if kept is not None and total is not None
                     else "text shortened")
    return "; ".join(parts) or None
