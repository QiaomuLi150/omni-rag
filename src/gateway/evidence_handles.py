"""Request-local evidence handles for the opt-in M18-B reader experiment.

This module resolves identity and delivery only. It does not decide whether
evidence supports a claim or answer.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence


class EvidenceHandleError(ValueError):
    """A handle cannot be safely tied to this request's dispatched evidence."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class EvidenceHandleRegistry:
    entries: tuple[Mapping[str, Any], ...]

    @property
    def allowed_handles(self) -> list[str]:
        return [str(row["handle"]) for row in self.entries if row.get("authorized") and row.get("delivered")]

    def by_handle(self) -> dict[str, Mapping[str, Any]]:
        return {str(row["handle"]): row for row in self.entries}


_BLOCK_RE = re.compile(r"<EVIDENCE>\s*(.*?)\s*</EVIDENCE>", re.DOTALL)
_CANDIDATE_RE = re.compile(r"(?m)^candidate_id:\s*(\S+)\s*$")
_ORDINAL_WORDS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5}
_IMAGE_ORDINAL_PATTERNS = (
    re.compile(r"\b(?:image|photo|picture)\s*(?:number\s*|no\.?\s*|#\s*)?(\d+)\b", re.IGNORECASE),
    re.compile(r"\b(\d+)(?:st|nd|rd|th)\s+(?:image|photo|picture)\b", re.IGNORECASE),
    re.compile(r"\b(first|second|third|fourth|fifth)\s+(?:image|photo|picture)\b", re.IGNORECASE),
)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _media_file_identity(value: Any) -> tuple[str, int]:
    if not isinstance(value, (str, Path)):
        raise EvidenceHandleError("UNMAPPED_NATIVE_MEDIA", "native media item is not a mapped file path")
    path = Path(value)
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise EvidenceHandleError("NATIVE_MEDIA_UNREADABLE", "native media payload is unavailable") from exc
    return _sha256(raw), len(raw)


def build_evidence_handle_registry(
    evidence: Sequence[Any],
    serialized_evidence: str,
    media_items: Sequence[Any],
) -> EvidenceHandleRegistry:
    """Bind handles to exact serialized blocks and dispatched native media.

    The supplied evidence is the already-selected controller input. Every
    native media path must map to exactly one image evidence item. The function
    records undelivered selected items but excludes them from allowed handles.
    """
    blocks = list(_BLOCK_RE.finditer(serialized_evidence or ""))
    if len(blocks) != len(evidence):
        raise EvidenceHandleError("EVIDENCE_BLOCK_PARITY", "serialized evidence blocks do not match selected evidence")

    block_by_id: dict[str, str] = {}
    block_order: list[str] = []
    for match in blocks:
        body = match.group(1)
        found = _CANDIDATE_RE.search(body)
        if not found:
            raise EvidenceHandleError("EVIDENCE_ID_MISSING", "serialized evidence block has no canonical candidate ID")
        candidate_id = found.group(1)
        if candidate_id in block_by_id:
            raise EvidenceHandleError("DUPLICATE_EVIDENCE_ID", "serialized evidence contains a duplicate candidate ID")
        block_by_id[candidate_id] = match.group(0)
        block_order.append(candidate_id)

    expected_order = [str(item.candidate_id) for item in evidence]
    if block_order != expected_order:
        raise EvidenceHandleError("EVIDENCE_ORDER_MISMATCH", "serialized evidence order differs from selected evidence order")

    media_positions: dict[str, int] = {}
    for ordinal, media in enumerate(media_items, start=1):
        media_path = str(media)
        if media_path in media_positions:
            raise EvidenceHandleError("DUPLICATE_NATIVE_MEDIA", "native media path appears more than once")
        media_positions[media_path] = ordinal

    image_paths: dict[str, str] = {}
    for item in evidence:
        image_path = getattr(item, "image_path", None)
        if image_path:
            key = str(image_path)
            if key in image_paths:
                raise EvidenceHandleError("AMBIGUOUS_IMAGE_IDENTITY", "multiple evidence items use the same native image path")
            image_paths[key] = str(item.candidate_id)
    if set(media_positions) - set(image_paths):
        raise EvidenceHandleError("UNMAPPED_NATIVE_MEDIA", "a native media payload has no selected source identity")

    entries = []
    for index, item in enumerate(evidence, start=1):
        candidate_id = str(item.candidate_id)
        source_id = str(getattr(item, "source_id", "") or "")
        if not source_id:
            raise EvidenceHandleError("SOURCE_ID_MISSING", "selected evidence has no canonical source ID")
        metadata = getattr(item, "metadata", None) or {}
        if metadata.get("authorized") is False or str(metadata.get("acl_status", "")).strip().upper() in {
            "DENIED", "UNAUTHORIZED", "REVOKED", "BLOCKED",
        }:
            raise EvidenceHandleError("SOURCE_NOT_AUTHORIZED", "selected evidence is not authorized for this request")

        handle = f"H{index}"
        block = block_by_id[candidate_id]
        image_path = getattr(item, "image_path", None)
        native_ordinal = media_positions.get(str(image_path)) if image_path else None
        delivered = bool(block)
        native_sha256 = None
        native_bytes = None
        if image_path:
            delivered = delivered and native_ordinal is not None
            if delivered:
                native_sha256, native_bytes = _media_file_identity(image_path)

        entries.append({
            "handle": handle,
            "candidate_id": candidate_id,
            "canonical_source_id": candidate_id,
            "source_id": source_id,
            "modality": str(getattr(item, "modality", "UNKNOWN") or "UNKNOWN").upper(),
            "serialized_block_sha256": _sha256(block.encode("utf-8")),
            "native_image_ordinal": native_ordinal,
            "native_payload_sha256": native_sha256,
            "native_payload_bytes": native_bytes,
            "authorization_status": str(metadata.get("acl_status") or "INHERITED_FROM_SELECTED_AUTHORIZED_EVIDENCE"),
            "authorized": True,
            "delivered": delivered,
        })
    return EvidenceHandleRegistry(entries=tuple(entries))


def render_evidence_with_handles(serialized_evidence: str, registry: EvidenceHandleRegistry) -> str:
    """Replace evidence/citation labels and expose actual native image order."""

    def replace(match: re.Match[str]) -> str:
        body = match.group(1)
        found = _CANDIDATE_RE.search(body)
        if not found:
            raise EvidenceHandleError("EVIDENCE_ID_MISSING", "serialized evidence block has no canonical candidate ID")
        candidate_id = found.group(1)
        row = next((value for value in registry.entries if value.get("candidate_id") == candidate_id), None)
        if row is None:
            raise EvidenceHandleError("EVIDENCE_ID_MISSING", "evidence block is absent from the request-local registry")
        handle = str(row["handle"])
        body = re.sub(r"(?m)^citation_id:.*$", f"citation_handle: {handle}", body, count=1)
        body = _CANDIDATE_RE.sub(f"evidence_handle: {handle}", body, count=1)
        body = re.sub(r"(?m)^document:.*$", f"source_handle: {handle}", body, count=1)
        ordinal = row.get("native_image_ordinal")
        if ordinal is not None:
            body = body.replace(f"evidence_handle: {handle}", f"evidence_handle: {handle}\nnative_image_ordinal: {ordinal}", 1)
        return "<EVIDENCE>\n" + body + "\n</EVIDENCE>"

    rendered, count = _BLOCK_RE.subn(replace, serialized_evidence or "")
    if count != len(registry.entries):
        raise EvidenceHandleError("EVIDENCE_BLOCK_PARITY", "handle rendering changed the evidence block count")
    return rendered


def resolve_evidence_handles(
    handles: Sequence[str],
    answer: str,
    registry: EvidenceHandleRegistry,
) -> list[Mapping[str, Any]]:
    """Resolve handles to authorized delivered records; never test entailment."""
    rows = registry.by_handle()
    if len(set(handles)) != len(handles):
        raise EvidenceHandleError("DUPLICATE_HANDLE", "reader emitted a duplicate evidence handle")
    resolved = []
    for handle in handles:
        row = rows.get(str(handle))
        if row is None:
            raise EvidenceHandleError("UNKNOWN_HANDLE", "reader emitted an unknown evidence handle")
        if not row.get("authorized"):
            raise EvidenceHandleError("SOURCE_NOT_AUTHORIZED", "reader emitted a handle for unauthorized evidence")
        if not row.get("delivered"):
            raise EvidenceHandleError("SOURCE_NOT_DELIVERED", "reader emitted a handle for undelivered evidence")
        resolved.append(row)

    ordinals: set[int] = set()
    for pattern_index, pattern in enumerate(_IMAGE_ORDINAL_PATTERNS):
        for match in pattern.finditer(str(answer or "")):
            raw = match.group(1).lower()
            value = _ORDINAL_WORDS.get(raw) if pattern_index == 2 else None
            try:
                ordinal = value if value is not None else int(raw)
            except (TypeError, ValueError):
                continue
            if ordinal > 0:
                ordinals.add(ordinal)
    cited_ordinals = {
        int(row["native_image_ordinal"])
        for row in resolved
        if row.get("native_image_ordinal") is not None
    }
    if ordinals and not ordinals.issubset(cited_ordinals):
        raise EvidenceHandleError("IMAGE_ORDINAL_MISMATCH", "answer image ordinal does not match its cited evidence handle")
    return resolved
