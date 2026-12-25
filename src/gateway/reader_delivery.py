"""Which of the selected evidence the Qwen-route reader can actually be given.

A piece of evidence reaches the reader as text, as an attached image, or not at
all.  One that cannot reach it is taken out of the prompt and of the citation
list and recorded with a reason; it is never offered as an empty block.  One that
reaches it only in part (its text, but not its page image, recording or video)
stays, and what was not sent is recorded; so is text cut to fit the context
budget.  A record says what was sent, not that it supports any answer.

Pure selection: no model is called and no file is opened here.  Paths are
expected to have passed the media policy already.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff"}  # as the controller's

ATTACHED_IMAGE_NOTE = "[This page has no stored text. It is the attached image.]"


@dataclass
class ReaderDelivery:
    evidence: List[Any]                                     # what the reader is given, in rank order
    media: List[str]                                        # images to attach
    media_ids: List[str]                                    # whose they are, in the same order
    withheld: List[Dict[str, Any]] = field(default_factory=list)
    handed_over: List[str] = field(default_factory=list)    # attached on a route that otherwise sends text
    partial: List[Dict[str, Any]] = field(default_factory=list)  # delivered, but not everything it has


def has_text(item: Any) -> bool:
    return bool(str(item.text or "").strip() or (item.metadata or {}).get("attachment_placeholder"))


def _image_only(item: Any) -> bool:
    if has_text(item) or not item.image_path:
        return False
    path = Path(str(item.image_path))
    return path.suffix.lower() in _IMAGE_SUFFIXES and path.is_file()


def needs_handoff(evidence: Sequence[Any]) -> bool:
    """True when some evidence can only be read as an image."""
    return any(_image_only(item) for item in evidence)


def _reason(item: Any, sends_images: bool, handoff_blocked: Optional[str]) -> str:
    if not item.image_path:
        state = ((item.metadata or {}).get("media_integrity") or {}).get("image") or {}
        refused = state.get("reason_code")
        if refused in ("MEDIA_OUTSIDE_ALLOWED_ROOTS", "MEDIA_FILE_MISSING"):
            return refused
        return "NO_READABLE_CONTENT"
    path = Path(str(item.image_path))
    if not path.is_file():
        return "MEDIA_FILE_MISSING"
    if not sends_images:
        if path.suffix.lower() not in _IMAGE_SUFFIXES:
            return "UNSUPPORTED_REPRESENTATION"
        if handoff_blocked:
            return handoff_blocked
    return "IMAGE_BUDGET_EXHAUSTED"


def _identity(item: Any) -> Dict[str, Any]:
    return {"candidate_id": str(item.candidate_id), "source_id": str(item.source_id or item.source_name or ""),
            "page": item.page_number}


def _unsent_media(item: Any, sends_images: bool, media: Sequence[str]) -> List[Dict[str, Any]]:
    """Native media of a delivered item that the Qwen-route reader does not get."""
    rows: List[Dict[str, Any]] = []
    metadata = item.metadata or {}
    if item.image_path:
        path = Path(str(item.image_path))
        if str(item.image_path) not in media:
            if not path.is_file():
                cause = "MEDIA_FILE_MISSING"
            elif sends_images:
                cause = "IMAGE_BUDGET_EXHAUSTED"
            elif path.suffix.lower() not in _IMAGE_SUFFIXES:
                cause = "UNSUPPORTED_REPRESENTATION"
            else:
                cause = "TEXT_ONLY_ROUTE"
            rows.append({**_identity(item), "reason": "IMAGE_NOT_SENT", "cause": cause})
    else:
        refused = ((metadata.get("media_integrity") or {}).get("image") or {}).get("reason_code")
        if refused in ("MEDIA_OUTSIDE_ALLOWED_ROOTS", "MEDIA_FILE_MISSING"):
            rows.append({**_identity(item), "reason": "IMAGE_NOT_SENT", "cause": refused})
    # These routes send no recording or video: a transcript or description stands for it.
    for key, reason in (("audio_path", "AUDIO_NOT_SENT"), ("video_path", "VIDEO_NOT_SENT")):
        if metadata.get(key):
            rows.append({**_identity(item), "reason": reason, "cause": "TEXT_ONLY_ROUTE"})
    return rows


def shortened_rows(evidence: Sequence[Any], blocks: Sequence[Dict[str, Any]], media_ids: Sequence[str]):
    """(shortened, omitted) rows from the packer's account of the text it put in the prompt.

    Counts are characters of the item's own text: what it had before packaging
    and how much of that is in the prompt, without markers or wrappers.  An item
    of which nothing is left, and whose image is not attached, was not delivered.
    """
    by_id = {str(item.candidate_id): item for item in evidence}
    shortened: List[Dict[str, Any]] = []
    omitted: List[Dict[str, Any]] = []
    for block in blocks:
        item = by_id.get(str(block.get("candidate_id")))
        if item is None or not block.get("truncated"):
            continue
        kept = block.get("delivered_source_chars")
        if kept == 0 and str(item.candidate_id) not in {str(i) for i in media_ids}:
            omitted.append({**_identity(item), "reason": "CONTEXT_BUDGET_OMITTED"})
            continue
        row = {**_identity(item), "reason": "CONTEXT_BUDGET"}
        if kept is not None:
            row.update(source_text_chars=block.get("source_text_chars"), delivered_text_chars=kept)
        shortened.append(row)
    return shortened, omitted


def plan_reader_delivery(
    evidence: Sequence[Any], *, sends_images: bool, image_cap: int, input_image: Optional[str] = None,
    handoff_blocked: Optional[str] = None,
) -> ReaderDelivery:
    """Choose the images to attach and the evidence that remains readable.

    ``sends_images``: the route attaches images anyway (the visual route); the
    selection of images is the one it has always made.  Otherwise images are
    attached only for evidence that has no text, unless ``handoff_blocked``
    names why that is not possible.  ``image_cap`` bounds both.
    """
    media: List[str] = []
    media_ids: List[str] = []
    handed_over: List[str] = []

    if sends_images:
        if input_image and Path(input_image).exists():
            media.append(input_image)
            media_ids.append("USER_INPUT_IMAGE")
        for item in evidence:
            if len(media) >= image_cap:
                break
            if item.image_path and Path(str(item.image_path)).exists() and str(item.image_path) not in media:
                media.append(str(item.image_path))
                media_ids.append(item.candidate_id)
    elif not handoff_blocked:
        for item in evidence:
            if len(media) >= image_cap:
                break
            if _image_only(item) and str(item.image_path) not in media:
                media.append(str(item.image_path))
                media_ids.append(item.candidate_id)
                handed_over.append(str(item.candidate_id))

    delivery = ReaderDelivery(evidence=[], media=media, media_ids=media_ids, handed_over=handed_over)
    for item in evidence:
        if has_text(item) or (item.image_path and str(item.image_path) in media):
            delivery.evidence.append(item)
            delivery.partial.extend(_unsent_media(item, sends_images, media))
        else:
            delivery.withheld.append({
                "candidate_id": str(item.candidate_id),
                "source_id": str(item.source_id or item.source_name or ""),
                "page": item.page_number,
                "reason": _reason(item, sends_images, handoff_blocked),
            })
    return delivery
