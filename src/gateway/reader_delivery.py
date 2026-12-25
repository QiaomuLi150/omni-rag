"""Which of the selected evidence the Qwen-route reader can actually be given.

A piece of evidence reaches the reader as text, as an attached image, or not at
all.  One that cannot reach it is taken out of the prompt and of the citation
list and recorded with a reason; it is never offered as an empty block.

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
        else:
            delivery.withheld.append({
                "candidate_id": str(item.candidate_id),
                "source_id": str(item.source_id or item.source_name or ""),
                "page": item.page_number,
                "reason": _reason(item, sends_images, handoff_blocked),
            })
    return delivery
