"""Deterministic, prospective grading for task-aware audio QA.

This module is deliberately separate from the frozen M14-I result export.  It
grades a new answer only when the answer contains an explicit answer span and
uses exact frozen aliases; it never calls a model, treats a citation as proof,
or expands a label with semantic synonyms.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Iterable, Optional, Sequence

SCHEMA = "omni.audio_qa_grader/v1"
GRADER_VERSION = "m14-j-category-grader-1"
VERDICTS = ("CORRECT_EXPLICIT", "INCORRECT_EXPLICIT", "ABSTAINED", "UNGRADABLE")

_ABSTAIN = re.compile(
    r"\b(?:uncertain|cannot\s+(?:be\s+)?(?:determine|tell|hear)|can't\s+(?:determine|tell|hear)|"
    r"not\s+audible|no\s+(?:answer|evidence|support)|insufficient|does\s+not\s+specify|"
    r"cannot\s+be\s+established)\b",
    re.I,
)
_NEGATION = re.compile(r"\b(?:not|no|never|neither|nor|without|isn't|aren't|doesn't|don't|didn't)\b", re.I)
_YES_NO = re.compile(r"\b(yes|no)\b", re.I)
_HEARD = re.compile(r"^\s*-\s*heard:\s*(?P<body>.+?)\s*$", re.I)
_EXPLICIT = re.compile(r"^\s*(?:-\s*heard:\s*)?(?:answer\s*:\s*)?(?P<body>.+?)\s*$", re.I)


def normalize_answer(value: Any) -> str:
    """Normalize answer text without removing negation or changing words."""
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    text = re.sub(r"\s+", " ", text).strip()
    return re.sub(r"^[\W_]+|[\W_]+$", "", text, flags=re.UNICODE)


def _result(verdict: str, *, reason: str, answer: Optional[str] = None, matches: Sequence[str] = ()) -> dict[str, Any]:
    assert verdict in VERDICTS
    return {
        "schema": SCHEMA,
        "grader_version": GRADER_VERSION,
        "verdict": verdict,
        "reason": reason,
        "answer": answer,
        "alias_matches": list(matches),
        "semantic_verification": "not_performed",
    }


def explicit_answer_spans(text: str, *, native: bool = False) -> list[str]:
    """Return answer spans, excluding unconditioned ``Heard`` descriptions.

    Native observations use the M14-J ``answer:`` contract.  Reader answers
    may be ordinary prose, but an ``Answer:`` label is preferred when present.
    """
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    spans: list[str] = []
    for line in lines:
        heard = _HEARD.match(line)
        if heard:
            body = heard.group("body").strip()
            if native and not re.match(r"answer\s*:", body, re.I):
                continue
            body = re.sub(r"^answer\s*:\s*", "", body, flags=re.I).strip()
            spans.append(body)
            continue
        labeled = re.match(r"^\s*answer\s*:\s*(.+?)\s*$", line, re.I)
        if labeled:
            spans.append(labeled.group(1).strip())
    if spans:
        return spans
    if native:
        return []
    return [(text or "").strip()] if (text or "").strip() else []


def _is_abstention(spans: Iterable[str]) -> bool:
    return any(_ABSTAIN.search(span or "") for span in spans)


def grade_binary(text: str, gold_aliases: Sequence[str], *, native: bool = False) -> dict[str, Any]:
    """Grade an explicit yes/no answer, preserving ambiguity and negation."""
    spans = explicit_answer_spans(text, native=native)
    if not spans:
        return _result("UNGRADABLE", reason="no explicit answer span")
    if _is_abstention(spans):
        return _result("ABSTAINED", reason="the answer explicitly expresses uncertainty or lack of support")
    values = {m.group(1).casefold() for span in spans for m in _YES_NO.finditer(span)}
    gold = {normalize_answer(x) for x in gold_aliases if normalize_answer(x) in {"yes", "no"}}
    if len(values) != 1 or not gold:
        return _result("UNGRADABLE", reason="no single yes/no answer or invalid binary gold", answer=" ".join(spans))
    answer = next(iter(values))
    def polarity_negated(span: str, answer_value: str) -> bool:
        remainder = re.sub(r"\b" + re.escape(answer_value) + r"\b", " ", span, flags=re.I)
        return bool(_NEGATION.search(remainder))

    if any(polarity_negated(span, answer) for span in spans):
        return _result("UNGRADABLE", reason="the answer span contains negation; polarity is not safely decidable", answer=answer)
    return _result("CORRECT_EXPLICIT" if answer in gold else "INCORRECT_EXPLICIT", reason="one explicit yes/no answer matched against frozen aliases", answer=answer, matches=[answer])


def grade_open(text: str, gold_aliases: Sequence[str], *, native: bool = False) -> dict[str, Any]:
    """Grade an action or sound identity by exact whole-word/phrase aliases."""
    spans = explicit_answer_spans(text, native=native)
    if not spans:
        return _result("UNGRADABLE", reason="no explicit answer span")
    if _is_abstention(spans):
        return _result("ABSTAINED", reason="the answer explicitly expresses uncertainty or lack of support")
    aliases = [normalize_answer(x) for x in gold_aliases if normalize_answer(x)]
    found: list[str] = []
    for alias in aliases:
        pattern = r"(?<!\w)" + re.escape(alias) + r"(?!\w)"
        if any(re.search(pattern, normalize_answer(span)) for span in spans):
            found.append(alias)
    if len(set(found)) > 1:
        return _result("UNGRADABLE", reason="several different frozen aliases occur in the answer span", answer=" ".join(spans), matches=sorted(set(found)))
    if not found:
        return _result("UNGRADABLE", reason="no exact frozen alias occurred; semantic synonyms are not credited", answer=" ".join(spans))
    if any(_NEGATION.search(span) for span in spans):
        return _result("UNGRADABLE", reason="the alias occurs in a negated answer span", answer=found[0], matches=found)
    return _result("CORRECT_EXPLICIT", reason="one exact frozen alias occurred in the answer span", answer=found[0], matches=found)


def grade_audio_answer(task_type: str, text: str, gold_aliases: Sequence[str], *, native: bool = False) -> dict[str, Any]:
    """Dispatch the versioned category-aware grader.

    Temporal questions with yes/no golds use binary grading; temporal/open,
    action, and sound-identification labels use exact open-answer grading.
    """
    if task_type not in {"binary_event", "temporal", "action", "sound_identification"}:
        return _result("UNGRADABLE", reason=f"unsupported prospective task type: {task_type}")
    binary_gold = {normalize_answer(x) for x in gold_aliases}
    if task_type in {"binary_event", "temporal"} and binary_gold <= {"yes", "no"} and binary_gold:
        return grade_binary(text, gold_aliases, native=native)
    return grade_open(text, gold_aliases, native=native)
