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


_FORMS = {"TEXT": "text", "NATIVE_IMAGE": "image", "NATIVE_AUDIO": "audio", "NATIVE_VIDEO": "video frames",
          "SPEECH_TEXT": "recognised speech, as text"}
_MEDIA = {"AUDIO_SEGMENT": "one window of a recording", "ATTACHED_AUDIO": "the attached recording",
          "VIDEO_EXCERPT": "frames from the retrieved time spans of one video, without sound",
          "WHOLE_VIDEO": "one whole video", "ATTACHED_VIDEO": "the attached video"}


def location(item: Mapping[str, Any]) -> str:
    """Page and time range of an evidence item or citation, as far as the reply gives them."""
    parts = []
    page = item.get("page_number", item.get("page"))
    if page is not None:
        parts.append(f"page {page}")
    start, end = item.get("start_timestamp"), item.get("end_timestamp")
    if start is not None and end is not None:
        parts.append(f"{float(start):.1f}–{float(end):.1f} s")
    return ", ".join(parts)


def sent_as(metadata: Mapping[str, Any] | None) -> str | None:
    """The form in which an item was put into the reader's request, when the reply records it."""
    forms = str((metadata or {}).get("delivered_as") or "")
    return " and ".join(_FORMS.get(form, form) for form in forms.split("+")) if forms else None


def media_sent(response: Mapping[str, Any]) -> str | None:
    """What recording or video went to the model, from the reply's telemetry; None when none did."""
    telemetry = response.get("telemetry") or {}
    form = telemetry.get("media_representation")
    return f"{_MEDIA.get(form, form)} (`{form}`)" if form else None
