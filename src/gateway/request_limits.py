"""Ceilings on what a caller may ask for, shared by every public request surface.

A value outside these limits is rejected before any retrieval or model work.
Nothing is clipped silently.  They bound one request; how many requests run at
once is bounded separately by admission control.
"""

from __future__ import annotations

import json
from typing import Annotated, Any, List, Literal, Optional

from pydantic import Field

# The deepest first-stage retrieval the pipeline performs on its own (adaptive K).
MAX_RETRIEVAL_K = 50
# The reader takes at most 10 page images and the built-in budgets stop at 10;
# twice that leaves room for text-only evidence.
MAX_EVIDENCE_SEGMENTS = 20
MAX_DOCUMENT_IDS = 1000
MAX_IDENTIFIER_CHARS = 512
MAX_MAPPING_KEYS = 64
MAX_MAPPING_BYTES = 256 * 1024
MAX_MAPPING_DEPTH = 10

RetrievalK = Optional[Annotated[int, Field(ge=1, le=MAX_RETRIEVAL_K)]]
EvidenceSegments = Optional[Annotated[int, Field(ge=1, le=MAX_EVIDENCE_SEGMENTS)]]
RerankerBypassMode = Literal["off", "shadow", "active"]
ContextBudgetMode = Optional[Literal["E0_CURRENT", "text_only", "structured", "bounded_visual", "text_plus_visual"]]
Identifier = Annotated[str, Field(max_length=MAX_IDENTIFIER_CHARS)]
DocumentIds = Optional[Annotated[List[Identifier], Field(max_length=MAX_DOCUMENT_IDS)]]


def _depth(value: Any, limit: int) -> int:
    """Nesting depth of ``value``, counting no further than ``limit + 1``."""
    deepest, stack = 0, [(value, 1)]
    while stack:
        item, level = stack.pop()
        if not isinstance(item, (dict, list, tuple)):
            continue
        deepest = max(deepest, level)
        if deepest > limit:
            break
        children = item.values() if isinstance(item, dict) else item
        stack.extend((child, level + 1) for child in children)
    return deepest


def bounded_mapping(value: Any) -> Any:
    """A free-form object (filters, supplied evidence) of limited size, breadth and nesting."""
    if value is None:
        return value
    if len(value) > MAX_MAPPING_KEYS:
        raise ValueError(f"at most {MAX_MAPPING_KEYS} keys are accepted")
    if _depth(value, MAX_MAPPING_DEPTH) > MAX_MAPPING_DEPTH:
        raise ValueError(f"nesting deeper than {MAX_MAPPING_DEPTH} levels is not accepted")
    if len(json.dumps(value, ensure_ascii=False, default=str).encode("utf-8")) > MAX_MAPPING_BYTES:
        raise ValueError(f"larger than the {MAX_MAPPING_BYTES // 1024} KiB limit")
    return value
