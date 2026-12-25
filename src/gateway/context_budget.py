"""Deterministic, conservative evidence packing for the Qwen generator.

This module deliberately does not inspect benchmark gold.  It operates only
on retrieval order, candidate metadata, source text, and available media.  It
returns diagnostics alongside the packed request so callers can distinguish
selected, serialized, and actually delivered evidence.
"""

from __future__ import annotations

import io
import math
import mimetypes
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional


PACKED_SUCCESSFULLY = "PACKED_SUCCESSFULLY"
DEGRADED_TO_TEXT = "DEGRADED_TO_TEXT"
EVIDENCE_TRUNCATED = "EVIDENCE_TRUNCATED"
INSUFFICIENT_BUDGET = "INSUFFICIENT_BUDGET"
UNSUPPORTED_VISUAL_INPUT = "UNSUPPORTED_VISUAL_INPUT"


@dataclass(frozen=True)
class ContextBudgetConfig:
    model_context_limit: int = 16384
    generation_token_reservation: int = 128
    # Includes the query/instruction wrapper plus a calibration safety margin.
    # The provider's tokenizer is not available in-process, so a tight estimate
    # can still cross the hard vLLM boundary after serialization.
    # 896 tokens cover the serialized instruction wrapper; the additional
    # margin keeps the unexposed provider tokenizer away from the hard edge.
    prompt_overhead_tokens: int = 1920
    # Evidence contains identifiers, punctuation, tables, and markup; the
    # provider's tokenizer is denser than a plain-English 3.5-char heuristic
    # on these serialized blocks.  This lower planning ratio leaves margin.
    text_chars_per_token: float = 2.8
    image_token_overhead: int = 96
    max_images: int = 1
    max_image_side: int = 768
    max_image_pixels: int = 768 * 768
    jpeg_quality: int = 82
    # This is a conservative planning reserve.  Actual endpoint usage is
    # recorded after the call and calibration artifacts can tighten it later.
    # Vision token expansion is processor- and resolution-dependent.  Keep a
    # deliberately wide reserve so accepted requests do not rely on a near-edge
    # estimate.  Actual provider usage remains recorded for calibration.
    image_token_reserve: int = 3200


@dataclass
class PackedEvidenceBlock:
    candidate_id: str
    citation_token: str
    source_id: str
    page: Optional[int]
    modality: str
    source_text_length: int
    serialized_text_length: int
    estimated_tokens: int
    text: str
    table_structure_available: bool
    table_structure_delivered: bool
    truncated: bool = False
    truncation_reason: Optional[str] = None


@dataclass
class PackedImage:
    candidate_id: str
    source_path: str
    payload: bytes
    mime_type: str
    width: int
    height: int
    original_width: int
    original_height: int
    estimated_tokens: int
    resized: bool


@dataclass
class ContextBudgetResult:
    status: str
    mode: str
    model_context_limit: int
    generation_token_reservation: int
    estimated_prompt_overhead_tokens: int
    estimated_text_tokens: int
    estimated_image_tokens: int
    estimated_input_tokens: int
    estimated_total_tokens: int
    serialized_text: str
    blocks: list[PackedEvidenceBlock] = field(default_factory=list)
    images: list[PackedImage] = field(default_factory=list)
    omitted_candidate_ids: list[str] = field(default_factory=list)
    diagnostics: list[dict[str, Any]] = field(default_factory=list)

    @property
    def media_payloads(self) -> list[bytes]:
        return [item.payload for item in self.images]

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "mode": self.mode,
            "model_context_limit": self.model_context_limit,
            "generation_token_reservation": self.generation_token_reservation,
            "estimated_prompt_overhead_tokens": self.estimated_prompt_overhead_tokens,
            "estimated_text_tokens": self.estimated_text_tokens,
            "estimated_image_tokens": self.estimated_image_tokens,
            "estimated_input_tokens": self.estimated_input_tokens,
            "estimated_total_tokens": self.estimated_total_tokens,
            "blocks": [
                {
                    "candidate_id": item.candidate_id,
                    "citation_token": item.citation_token,
                    "source_id": item.source_id,
                    "page": item.page,
                    "modality": item.modality,
                    "source_text_length": item.source_text_length,
                    "serialized_text_length": item.serialized_text_length,
                    "estimated_tokens": item.estimated_tokens,
                    "table_structure_available": item.table_structure_available,
                    "table_structure_delivered": item.table_structure_delivered,
                    "truncated": item.truncated,
                    "truncation_reason": item.truncation_reason,
                }
                for item in self.blocks
            ],
            "images": [
                {
                    "candidate_id": item.candidate_id,
                    "source_path": item.source_path,
                    "mime_type": item.mime_type,
                    "width": item.width,
                    "height": item.height,
                    "original_width": item.original_width,
                    "original_height": item.original_height,
                    "estimated_tokens": item.estimated_tokens,
                    "resized": item.resized,
                    "payload_bytes": len(item.payload),
                }
                for item in self.images
            ],
            "omitted_candidate_ids": list(self.omitted_candidate_ids),
            "diagnostics": list(self.diagnostics),
        }


def estimate_text_tokens(text: str, chars_per_token: float = 3.5) -> int:
    return max(0, int(math.ceil(len(text or "") / max(1.0, chars_per_token))))


def estimate_image_tokens(width: int, height: int, config: ContextBudgetConfig) -> int:
    # Qwen vision tokenization is processor-dependent.  This patch uses a
    # conservative patch-area estimate and records actual endpoint usage when
    # the provider returns it; it is not presented as exact tokenizer output.
    patch_area = max(1, int(math.ceil((width * height) / (28 * 28))))
    return patch_area + config.image_token_overhead


def _field(candidate: Any, name: str, default: Any = None) -> Any:
    if isinstance(candidate, dict):
        return candidate.get(name, default)
    return getattr(candidate, name, default)


def _metadata(candidate: Any) -> dict[str, Any]:
    value = _field(candidate, "metadata", {})
    return dict(value or {}) if isinstance(value, dict) else {}


def _candidate_id(candidate: Any) -> str:
    return str(_field(candidate, "candidate_id") or _field(candidate, "evidence_id") or "")


def _citation_token(candidate: Any) -> str:
    value = _field(candidate, "citation_token")
    return str(value or f"[{_candidate_id(candidate)}]")


def _source_path(candidate: Any) -> Optional[Path]:
    value = _field(candidate, "image_path") or _metadata(candidate).get("image_path") or _metadata(candidate).get("asset_path")
    if not value or str(value).startswith("["):
        return None
    path = Path(str(value))
    return path if path.exists() and path.is_file() else None


def _table_lines(text: str) -> tuple[str, bool]:
    lines = [line.rstrip() for line in (text or "").splitlines() if line.strip()]
    table_lines = [line for line in lines if "|" in line]
    return "\n".join(lines), len(table_lines) >= 2


def _bounded_text(text: str, budget_chars: int, table_mode: bool) -> tuple[str, bool, bool, Optional[str]]:
    original = text or ""
    if len(original) <= budget_chars:
        return original, False, table_mode and "|" in original, None
    if budget_chars <= 0:
        return "", True, False, "NO_TEXT_BUDGET"

    # Preserve complete lines and table header/row boundaries.  If the source
    # is prose, preserve complete sentences/paragraphs rather than slicing a
    # number or citation token in half.
    lines = [line.rstrip() for line in original.splitlines() if line.strip()]
    selected: list[str] = []
    for line in lines:
        proposed = "\n".join(selected + [line])
        if len(proposed) <= budget_chars:
            selected.append(line)
        else:
            break
    if not selected:
        chunk = original[:budget_chars]
        cut = max(chunk.rfind(" "), chunk.rfind("\n"), chunk.rfind("."))
        selected_text = chunk[:cut if cut > budget_chars // 2 else budget_chars].rstrip()
    else:
        selected_text = "\n".join(selected)
    marker = " …[evidence_truncated_by_context_budget]"
    if len(selected_text) + len(marker) <= budget_chars:
        selected_text += marker
    return selected_text, True, table_mode and "|" in selected_text, "TEXT_TOKEN_BUDGET"


class TokenAwareEvidencePackager:
    """Pack ranked evidence under a conservative multimodal token budget."""

    def __init__(self, config: Optional[ContextBudgetConfig] = None):
        self.config = config or ContextBudgetConfig()

    def _prepare_image(self, path: Path) -> PackedImage:
        try:
            from PIL import Image
        except Exception as exc:
            raise RuntimeError(f"PIL_UNAVAILABLE: {exc}") from exc
        with Image.open(path) as image:
            original_width, original_height = image.size
            image = image.convert("RGB")
            scale = min(
                1.0,
                self.config.max_image_side / max(original_width, original_height),
                math.sqrt(self.config.max_image_pixels / max(1, original_width * original_height)),
            )
            if scale < 1.0:
                image = image.resize((max(1, int(original_width * scale)), max(1, int(original_height * scale))), Image.Resampling.LANCZOS)
            output = io.BytesIO()
            image.save(output, format="JPEG", quality=self.config.jpeg_quality, optimize=True)
            width, height = image.size
            payload = output.getvalue()
        return PackedImage(
            candidate_id="",
            source_path=str(path),
            payload=payload,
            mime_type="image/jpeg",
            width=width,
            height=height,
            original_width=original_width,
            original_height=original_height,
            estimated_tokens=estimate_image_tokens(width, height, self.config),
            resized=(width != original_width or height != original_height),
        )

    def pack(
        self,
        evidence: Iterable[Any],
        *,
        mode: str = "text_only",
        query: str = "",
        include_images: bool = False,
        image_only: bool = False,
    ) -> ContextBudgetResult:
        candidates = list(evidence)
        wants_images = bool(include_images and mode in {"bounded_visual", "text_plus_visual"})
        image: Optional[PackedImage] = None
        diagnostics: list[dict[str, Any]] = []
        if wants_images:
            for candidate in candidates:
                path = _source_path(candidate)
                cid = _candidate_id(candidate)
                if path is None:
                    diagnostics.append({"candidate_id": cid, "event": "IMAGE_NOT_AVAILABLE"})
                    continue
                try:
                    image = self._prepare_image(path)
                    image.candidate_id = cid
                    diagnostics.append({"candidate_id": cid, "event": "IMAGE_PAYLOAD_CONSTRUCTED", "source_path": str(path), "width": image.width, "height": image.height})
                    break
                except Exception as exc:
                    diagnostics.append({"candidate_id": cid, "event": "UNSUPPORTED_VISUAL_INPUT", "reason": str(exc)})

        image_tokens = image.estimated_tokens if image else 0
        reserve = self.config.image_token_reserve if image else 0
        available = self.config.model_context_limit - self.config.generation_token_reservation - self.config.prompt_overhead_tokens - reserve
        if available <= 0:
            return ContextBudgetResult(
                status=INSUFFICIENT_BUDGET,
                mode=mode,
                model_context_limit=self.config.model_context_limit,
                generation_token_reservation=self.config.generation_token_reservation,
                estimated_prompt_overhead_tokens=self.config.prompt_overhead_tokens,
                estimated_text_tokens=0,
                estimated_image_tokens=image_tokens,
                estimated_input_tokens=0,
                estimated_total_tokens=self.config.model_context_limit + 1,
                serialized_text="",
                images=[image] if image else [],
                diagnostics=diagnostics + [{"event": "INSUFFICIENT_BUDGET"}],
            )

        blocks: list[PackedEvidenceBlock] = []
        omitted: list[str] = []
        remaining = available
        for index, candidate in enumerate(candidates):
            cid = _candidate_id(candidate)
            if not cid:
                diagnostics.append({"event": "INVALID_CANDIDATE_ID", "selection_index": index})
                continue
            source_id = str(_field(candidate, "source_id") or _field(candidate, "source_name") or cid)
            page = _field(candidate, "page_number")
            modality = str(_field(candidate, "modality") or _metadata(candidate).get("modality") or "UNKNOWN")
            source_text = str(_field(candidate, "text") or "")
            table_available = "|" in source_text and len([line for line in source_text.splitlines() if "|" in line]) >= 2
            token_budget = max(0, remaining)
            if image_only:
                text_budget_chars = 0
            else:
                # Leave enough room for identity/provenance fields around the
                # content.  Candidate order is the existing reranker order.
                text_budget_chars = max(0, int(token_budget * self.config.text_chars_per_token) - 180)
            text, truncated, table_delivered, reason = _bounded_text(source_text, text_budget_chars, table_available)
            identity = "\n".join([
                "<EVIDENCE>",
                f"citation_id: {_citation_token(candidate)}",
                f"candidate_id: {cid}",
                f"document: {source_id}",
                f"page: {page if page is not None else 'n/a'}",
                f"modality: {modality}",
                "",
                "content:",
                text,
                "</EVIDENCE>",
            ])
            block_tokens = estimate_text_tokens(identity, self.config.text_chars_per_token)
            if block_tokens > remaining and blocks:
                omitted.append(cid)
                diagnostics.append({"candidate_id": cid, "event": "EVIDENCE_OMITTED", "reason": "NO_REMAINING_TEXT_BUDGET"})
                continue
            if block_tokens > remaining:
                # Keep the identity and a small coherent excerpt for the first
                # ranked candidate, while making the degradation explicit.
                text_budget_chars = max(64, int(max(remaining - 80, 64) * self.config.text_chars_per_token))
                text, truncated, table_delivered, reason = _bounded_text(source_text, text_budget_chars, table_available)
                identity = "\n".join(["<EVIDENCE>", f"citation_id: {_citation_token(candidate)}", f"candidate_id: {cid}", f"document: {source_id}", f"page: {page if page is not None else 'n/a'}", f"modality: {modality}", "", "content:", text, "</EVIDENCE>"])
                block_tokens = estimate_text_tokens(identity, self.config.text_chars_per_token)
            if block_tokens > remaining:
                omitted.append(cid)
                diagnostics.append({"candidate_id": cid, "event": "EVIDENCE_OMITTED", "reason": "IDENTITY_OVER_BUDGET"})
                continue
            blocks.append(PackedEvidenceBlock(
                candidate_id=cid,
                citation_token=_citation_token(candidate),
                source_id=source_id,
                page=page,
                modality=modality,
                source_text_length=len(source_text),
                serialized_text_length=len(identity),
                estimated_tokens=block_tokens,
                text=identity,
                table_structure_available=table_available,
                table_structure_delivered=table_delivered,
                truncated=truncated,
                truncation_reason=reason,
            ))
            remaining -= block_tokens

        serialized = "\n\n".join(block.text for block in blocks)
        estimated_text = sum(block.estimated_tokens for block in blocks)
        estimated_input = self.config.prompt_overhead_tokens + estimated_text + image_tokens
        estimated_total = estimated_input + self.config.generation_token_reservation
        if not blocks and not image:
            status = INSUFFICIENT_BUDGET
        elif image and estimated_total > self.config.model_context_limit:
            status = INSUFFICIENT_BUDGET
        elif image and any(item.get("event") == "UNSUPPORTED_VISUAL_INPUT" for item in diagnostics):
            status = DEGRADED_TO_TEXT if blocks else UNSUPPORTED_VISUAL_INPUT
        elif omitted or any(block.truncated for block in blocks):
            status = EVIDENCE_TRUNCATED
        else:
            status = PACKED_SUCCESSFULLY
        diagnostics.append({
            "event": "PACKING_SUMMARY",
            "query_length": len(query),
            "blocks_serialized": len(blocks),
            "blocks_omitted": len(omitted),
            "images_constructed": len([image]) if image else 0,
            "estimated_input_tokens": estimated_input,
            "estimated_total_tokens": estimated_total,
            "remaining_reserved_tokens": self.config.model_context_limit - estimated_total,
        })
        return ContextBudgetResult(
            status=status,
            mode=mode,
            model_context_limit=self.config.model_context_limit,
            generation_token_reservation=self.config.generation_token_reservation,
            estimated_prompt_overhead_tokens=self.config.prompt_overhead_tokens,
            estimated_text_tokens=estimated_text,
            estimated_image_tokens=image_tokens,
            estimated_input_tokens=estimated_input,
            estimated_total_tokens=estimated_total,
            serialized_text=serialized,
            blocks=blocks,
            images=[image] if image else [],
            omitted_candidate_ids=omitted,
            diagnostics=diagnostics,
        )
