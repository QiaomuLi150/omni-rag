"""
Rendering and text formatting helpers for the Streamlit UI.
Includes defense-in-depth path scrubbing, citation invariant verification,
and latency presentation utilities.
"""

import re
from typing import Dict, List, Optional, Set, Tuple
from ui.models import CitationItem, EvidenceItem

# Defense-in-depth regex for host server filesystem paths
PATH_SCRUB_PATTERN = re.compile(r"(/mnt/[^\s\'\"\)\]]+|/home/[^\s\'\"\)\]]+|file://[^\s\'\"\)\]]+)")


def sanitize_display_text(text: Optional[str]) -> str:
    """
    Scrubs absolute host filesystem paths and file:// URIs from display strings.
    Protects against leaking server paths in snippets, metadata, or answers.
    """
    if not text:
        return ""
    return PATH_SCRUB_PATTERN.sub("[server_path]", text)


def format_latency(ms: Optional[float]) -> str:
    """Formats latency in milliseconds into a concise, readable string."""
    if ms is None or ms < 0:
        return "0.0s"
    if ms >= 1000.0:
        return f"{ms / 1000.0:.2f}s"
    return f"{ms:.0f}ms"


def format_score(score: Optional[float]) -> str:
    """Formats relevance or confidence score."""
    if score is None:
        return "N/A"
    return f"{score:.2f}"


def verify_citation_invariants(
    citations: List[CitationItem],
    evidence: List[EvidenceItem],
) -> Tuple[bool, List[str]]:
    """
    Verifies that every returned citation maps to returned evidence items.
    Target: 0 invalid citation escapes.
    """
    if not citations:
        return True, []

    valid_evidence_ids: Set[str] = set()
    for e in evidence:
        if e.evidence_id:
            valid_evidence_ids.add(str(e.evidence_id))
        if e.candidate_id:
            valid_evidence_ids.add(str(e.candidate_id))
        if e.source_name:
            valid_evidence_ids.add(str(e.source_name))
        if e.source_id:
            valid_evidence_ids.add(str(e.source_id))

    warnings: List[str] = []
    is_valid = True

    for idx, c in enumerate(citations):
        c_id = c.evidence_id or c.citation_id or c.source_name
        if not c_id or str(c_id) not in valid_evidence_ids:
            warnings.append(
                f"Citation #{idx + 1} ('{c.citation_id}') references missing evidence ID '{c_id}'."
            )
            is_valid = False

    return is_valid, warnings


def group_evidence_by_modality(evidence: List[EvidenceItem]) -> Dict[str, List[EvidenceItem]]:
    """Groups evidence items by modality category for structured rendering."""
    grouped: Dict[str, List[EvidenceItem]] = {
        "TEXT": [],
        "DOCUMENT": [],
        "IMAGE": [],
        "VIDEO": [],
        "OTHER": [],
    }

    for item in evidence:
        mod = (item.modality or "TEXT").upper()
        if "TEXT" in mod or "NF" in mod:
            grouped["TEXT"].append(item)
        elif "PDF" in mod or "DOC" in mod:
            grouped["DOCUMENT"].append(item)
        elif "IMAGE" in mod or "COCO" in mod:
            grouped["IMAGE"].append(item)
        elif "VIDEO" in mod or "MSR" in mod:
            grouped["VIDEO"].append(item)
        else:
            grouped["OTHER"].append(item)

    return {k: v for k, v in grouped.items() if v}


def get_outcome_presentation(outcome: str) -> Dict[str, str]:
    """Returns visual presentation attributes for each outcome type."""
    normalized = outcome.upper()
    if normalized == "ANSWERED_SUPPORTED":
        return {
            "badge": "SUPPORTED ANSWER",
            "color": "#16a34a",
            "bg_color": "#f0fdf4",
            "border_color": "#86efac",
            "icon": "✅",
            "description": "Answer verified with grounded corpus evidence",
        }
    elif normalized == "ABSTAINED_NO_EVIDENCE":
        return {
            "badge": "SAFE ABSTENTION (NO EVIDENCE)",
            "color": "#d97706",
            "bg_color": "#fffbeb",
            "border_color": "#fde68a",
            "icon": "⚠️",
            "description": "Corpus does not contain evidence to ground an answer",
        }
    elif normalized == "ABSTAINED_PARTIAL_EVIDENCE":
        return {
            "badge": "SAFE ABSTENTION (PARTIAL EVIDENCE)",
            "color": "#d97706",
            "bg_color": "#fffbeb",
            "border_color": "#fde68a",
            "icon": "⚠️",
            "description": "Partial evidence found, but insufficient to guarantee full answer support",
        }
    else:
        return {
            "badge": "EXECUTION FAILED",
            "color": "#dc2626",
            "bg_color": "#fef2f2",
            "border_color": "#fca5a5",
            "icon": "❌",
            "description": "Execution halted due to dependency timeout or server error",
        }
