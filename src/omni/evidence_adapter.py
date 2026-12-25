"""Opt-in, omni-process-only evidence-delivery adapter (M3).  It wraps ``controller._generate_answer`` on the instance (no frozen file is edited; the :8000 gateway is another process) and changes WHAT the reader is
shown for a page-evidence request, never the prompt template, the model, the reranker or the relevance floor.

Findings behind it (M3 diagnostics, ``docs/sdd/omni/M3_REPORT.md``): the controller cuts every evidence block to its first ``max(1200, 12000 // n)`` characters (2,400 for five pages) and shows ONE page image, the
pass-2 leader.  ``vidore_124``: the answer-bearing sentence sat at character 5,422 of a 6,053-character page, so it reached the reader in neither text nor image.  ``vidore_117``: pass 2 (page images) had overturned
the page-text pass, so the single image was the wrong page and the reader followed it.  Two gold-blind rules fix both on the cases tried:

``window``       each block that would be cut is replaced by the same-size window of the page that contains the most words of the QUESTION (ties: earliest) instead of its first characters;
``pass1_image``  the one page image is that of the page the TEXT reranker (pass 1) ranked first, when two passes ran.

Enabled by ``MMR_OMNI_EVIDENCE_ADAPTER`` (comma list of ``window``, ``headwindow`` and ``pass1_image``; empty = off). ``headwindow`` keeps the first 600 characters of a page and adds the best question window of the rest.  Every change is recorded on the request as an ``evidence_adapter`` event.  Both rules use only the question,
the evidence text and the recorded rerank passes.
"""

from __future__ import annotations

import dataclasses
import os
import re
from typing import Any, Dict, List, Optional, Tuple

PER_BLOCK_FLOOR = 1200
HEAD_CHARS = 600
BUDGET = 12000
_STOPQ = frozenset("what which when where who whom whose how much many does did the and for with from that this was were are has have had its their amount".split())
ENV = "MMR_OMNI_EVIDENCE_ADAPTER"


def per_block_budget(n_blocks: int) -> int:
    """The controller's own per-block character budget (``pack_evidence(12000)``)."""
    return max(PER_BLOCK_FLOOR, BUDGET // max(1, n_blocks))


def query_terms(query: str) -> List[str]:
    return sorted({w for w in re.findall(r"[a-z0-9][a-z0-9\-']+", (query or "").lower()) if w not in _STOPQ and len(w) > 3} | set(re.findall(r"\b(?:19|20)\d\d\b", query or "")))


WINDOW_MARK = "…[evidence_text_window] "


def _best_window(text: str, terms: List[str], width: int, lo: int = 0) -> int:
    """Start (>= lo) of the ``width``-character window with the most distinct question words (then the most occurrences; ties: the earliest)."""
    low = text.lower()
    best, best_start = (-1, -1), lo
    for start in range(lo, max(lo + 1, len(text) - width + 100), 100):
        chunk = low[start:start + width]
        score = (sum(1 for t in terms if t in chunk), sum(chunk.count(t) for t in terms))
        if score > best:
            best, best_start = score, start
    return min(best_start, max(lo, len(text) - width))


def query_window(text: str, query: str, width: int, head: int = 0) -> Tuple[str, int]:
    """GOLD-BLIND.  Returns ``(delivered_text, window_start)`` of at most ``width`` characters.  A text that fits is returned whole.  ``head=0``: the ``width``-character window with the most distinct words of the
    QUESTION.  ``head=N``: the first N characters of the page (its heading and first lines) followed by the best window of the remainder (``WINDOW_MARK`` between them).  The marker is inside the budget, so the
    controller's own packer does not cut the result again."""
    text = (text or "").strip()
    if len(text) <= width:
        return text, 0
    terms = query_terms(query)
    if head:
        keep = max(0, width - head - len(WINDOW_MARK) - 1)
        start = _best_window(text, terms, keep, lo=head)
        if start <= head:
            return text[:width], 0
        return text[:head].rstrip() + " " + WINDOW_MARK + text[start:start + keep], start
    content = width - len(WINDOW_MARK)
    start = _best_window(text, terms, content)
    cut = text[start:start + content]
    if start > 0:
        cut = WINDOW_MARK + (cut[cut.find(" ") + 1:] if " " in cut[:60] else cut)
    return cut, start


def adapt(query: str, route: Any, evidence: List[Any], rerank_passes: List[Dict[str, Any]], modes: set, has_input_image: bool) -> Tuple[List[Any], Optional[Dict[str, Any]]]:
    """Returns ``(evidence_for_the_reader, event_or_None)``.  The input list and its items are not modified."""
    if not evidence or str(getattr(route, "value", route)) not in ("QWEN_TEXT", "QWEN_IMAGE"):
        return evidence, None
    out = list(evidence)
    event: Dict[str, Any] = {"modes": sorted(modes), "windowed": [], "image": None}
    per = per_block_budget(len(evidence))
    if modes & {"window", "headwindow"}:
        for i, ev in enumerate(out):
            text = (getattr(ev, "text", "") or "").strip()
            if len(text) > per:
                win, start = query_window(text, query, per, head=HEAD_CHARS if "headwindow" in modes else 0)
                out[i] = dataclasses.replace(ev, text=win)
                hw = "headwindow" in modes
                event["windowed"].append({"id": ev.candidate_id, "source_chars": len(text), "window_start": start, "window_chars": len(win), "head_chars": HEAD_CHARS if (hw and start > 0) else 0,
                                          "why": "page text exceeds the per-block budget; " + (f"the first {HEAD_CHARS} characters are kept and the rest of the budget is a window chosen by the question's words" if hw else "a window chosen by the question's words replaces the first characters")})
    if "pass1_image" in modes and not has_input_image and len(rerank_passes) >= 2 and str(getattr(route, "value", route)) == "QWEN_IMAGE":
        order = rerank_passes[0].get("output_order") or []
        top1 = str(order[0]["id"]) if order else None
        with_img = [e for e in out if getattr(e, "image_path", None)]
        default = with_img[0].candidate_id if with_img else None
        if top1 and any(e.candidate_id == top1 and getattr(e, "image_path", None) for e in out):
            if top1 != default:
                out = [e if e.candidate_id == top1 or not getattr(e, "image_path", None) else dataclasses.replace(e, image_path=None) for e in out]
            event["image"] = {"default_page": default, "chosen_page": top1, "changed": top1 != default, "why": "the page image sent to the reader is the page the text reranker (pass 1) ranked first, not the pass-2 leader"}
    if not event["windowed"] and not (event["image"] and event["image"]["changed"]):
        return evidence, None
    return out, event


def modes_from_env() -> set:
    return {m.strip() for m in os.environ.get(ENV, "").split(",") if m.strip() in ("window", "headwindow", "pass1_image")}


def install(controller: Any, hub: Any, modes: Optional[set] = None) -> bool:
    """Wrap ``controller._generate_answer`` once.  Returns True when installed."""
    modes = modes_from_env() if modes is None else modes
    if not modes or getattr(controller._generate_answer, "_omni_adapter", False):
        return False
    orig = controller._generate_answer

    def wrapped(query: str, route: Any, evidence: List[Any], deadline_sec: float, *a: Any, **kw: Any) -> Any:
        rec = hub.current() if hub is not None else None
        passes = rec.rerank_passes() if rec is not None else []
        ev2, event = adapt(query, route, evidence, passes, modes, bool(kw.get("input_image")))
        if event is not None and rec is not None:
            rec.note_event("evidence_adapter", event)
        return orig(query, route, ev2, deadline_sec, *a, **kw)

    wrapped._omni_adapter = True                           # type: ignore[attr-defined]
    controller._generate_answer = wrapped
    return True
