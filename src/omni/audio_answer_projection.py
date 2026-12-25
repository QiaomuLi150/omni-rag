"""Gold-blind deterministic answer projection for M30-style audio QA diagnostics.

This module is diagnostic-only.  It does not alter the gateway, release policy,
benchmark scorer, or model-facing request.  Extraction sees only the question
and response text; evaluator labels are deliberately not accepted by its API.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Literal, Optional


RULESET = "m31-audio-answer-projection-v1"

ProjectionStatus = Literal["canonical", "abstained", "ambiguous", "unsupported"]


@dataclass(frozen=True)
class AnswerProjection:
    ruleset: str
    task: str
    status: ProjectionStatus
    canonical_answer: Optional[str]
    method: str
    reason: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


_COUNT_QUESTION = re.compile(
    r"\b(?:how\s+many|how\s+much|how\s+often|number\s+of|what\s+number)\b",
    re.I,
)
_YES_NO_QUESTION = re.compile(
    r"^\s*(?:is|are|am|was|were|do|does|did|can|could|has|have|had|will|would|should|must)\b",
    re.I,
)
_TEMPORAL_QUESTION = re.compile(
    r"^\s*(?:when\b|which\b.*\b(?:first|before|after|earlier|later)\b|"
    r"what\s+(?:happens|happened|comes|occurs)\s+(?:first|before|after)\b|"
    r"what\s+is\s+the\s+order\b)",
    re.I,
)

_ABSTENTION = re.compile(
    r"\b(?:i\s+(?:do\s+not|don't|cannot|can't)\s+(?:know|tell|determine|identify|make\s+out)|"
    r"(?:cannot|can't|unable\s+to)\s+(?:determine|tell|identify|make\s+out)|"
    r"not\s+enough\s+(?:information|evidence)|no\s+way\s+to\s+(?:know|tell|determine)|"
    r"i\s+am\s+not\s+sure|i'm\s+not\s+sure)\b",
    re.I,
)
_HEDGE = re.compile(
    r"\b(?:maybe|perhaps|possibly|probably|approximately|about|around|roughly|"
    r"at\s+least|at\s+most|more\s+than|less\s+than|or\s+more|or\s+less|"
    r"several|multiple|numerous|a\s+few|a\s+couple|some|uncertain|unclear|"
    r"i\s+think|i\s+guess|might\s+be|could\s+be)\b",
    re.I,
)
_ALTERNATIVE = re.compile(r"\b(?:or|versus|vs\.?)\b", re.I)
_CITATION = re.compile(r"(?:\s*\[user_audio\])+$", re.I)

_NUMBER_WORDS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
    "once": 1,
    "twice": 2,
}
_NUMBER_TOKEN = re.compile(
    r"\b(?:\d+|zero|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|"
    r"nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|once|twice)\b",
    re.I,
)
_COUNT_UNITS = re.compile(
    r"\b(?:times?|types?|kinds?|varieties|people|persons?|birds?|animals?|"
    r"steps?|words?|sounds?|events?|bells?|rings?|squeaks?|voices?|speakers?|"
    r"claps?|bangs?|hits?|waves?|pours?|occurrences?|instances?)\b",
    re.I,
)
_VAGUE_COUNT = re.compile(r"\b(?:several|multiple|many|numerous|a\s+few|a\s+couple|some)\b", re.I)
_NEGATIVE_CLAUSE = re.compile(
    r"\b(?:not|never|isn't|aren't|wasn't|weren't|doesn't|don't|didn't|"
    r"can't|cannot|no\s+(?:sound|water|voice|bird|animal|person|speech))\b",
    re.I,
)
_POSITIVE_AUDIO_CLAUSE = re.compile(
    r"\b(?:is|are|was|were)\s+(?:audible|heard|present|speaking|talking|raining)|"
    r"\bcan\s+be\s+heard\b|\b(?:there\s+is|there\s+are)\s+(?:a\s+)?(?:sound|water|voice|bird|animal|person)\b",
    re.I,
)


def infer_task(question: str) -> str:
    """Infer only from interrogative form; never read benchmark metadata."""
    if _COUNT_QUESTION.search(question or ""):
        return "count"
    if _YES_NO_QUESTION.search(question or ""):
        return "yes_no"
    if _TEMPORAL_QUESTION.search(question or ""):
        return "temporal"
    return "entity_event"


def _body(response: str) -> str:
    value = (response or "").strip()
    value = _CITATION.sub("", value).strip()
    return re.sub(r"\s+", " ", value)


def _abstention(text: str) -> bool:
    return bool(_ABSTENTION.search(text))


def _ambiguous(text: str) -> bool:
    return bool(_HEDGE.search(text) or _ALTERNATIVE.search(text))


def _projection(task: str, status: ProjectionStatus, answer: Optional[str], method: str, reason: str) -> AnswerProjection:
    return AnswerProjection(RULESET, task, status, answer, method, reason)


def _numeric_values(text: str) -> list[tuple[int, int, int, str]]:
    tokens = list(_NUMBER_TOKEN.finditer(text.lower()))
    values: list[tuple[int, int, int, str]] = []
    i = 0
    while i < len(tokens):
        token = tokens[i].group(0)
        end = tokens[i].end()
        if token.isdigit():
            value = int(token)
        elif token in {"once", "twice"}:
            value = _NUMBER_WORDS[token]
        elif token in {"twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"} and i + 1 < len(tokens):
            next_token = tokens[i + 1].group(0)
            if next_token in _NUMBER_WORDS and 1 <= _NUMBER_WORDS[next_token] <= 9:
                value = _NUMBER_WORDS[token] + _NUMBER_WORDS[next_token]
                end = tokens[i + 1].end()
                i += 1
            else:
                value = _NUMBER_WORDS[token]
        else:
            value = _NUMBER_WORDS[token]
        values.append((value, tokens[i].start(), end, token))
        i += 1
    return values


def _count_candidate_is_anchored(text: str, start: int, end: int, token: str) -> bool:
    before = text[max(0, start - 100):start]
    after = text[end:end + 90]
    cue = re.search(
        r"\b(?:answer\s*(?::|is)|there\s+(?:is|are|was|were)|"
        r"i\s+(?:hear|count)|we\s+(?:hear|count))\s*$",
        before,
        re.I,
    )
    unit = re.match(
        r"(?:\s+['\"][\w-]+['\"])?(?:\s+[\w'-]+){0,3}\s+" + _COUNT_UNITS.pattern[2:],
        after,
        re.I,
    )
    bare = re.fullmatch(r"\s*(?:(?:answer\s*(?::|is)\s*)?)" + re.escape(token) + r"\s*[.!]?\s*", text, re.I)
    return bool(cue or unit or bare or token in {"once", "twice"})


def _count_answer(text: str) -> AnswerProjection:
    if _ambiguous(text) or _VAGUE_COUNT.search(text):
        return _projection("count", "ambiguous", None, "count-lexical", "hedged_or_alternative_count")

    if re.search(r"\bthere\s+(?:is|are|was|were)\s+no\b|^\s*none\s*[.!]?$", text, re.I):
        return _projection("count", "canonical", "0", "explicit-zero", "explicit_absence_count")

    values = _numeric_values(text)
    if not values:
        return _projection("count", "unsupported", None, "count-lexical", "no_explicit_numeric_count")

    anchored = [(value, start, end, token) for value, start, end, token in values
                if _count_candidate_is_anchored(text, start, end, token)]
    if not anchored:
        return _projection("count", "unsupported", None, "count-lexical", "number_not_bound_to_count_statement")
    anchored_values = {item[0] for item in anchored}
    if len(anchored_values) > 1:
        return _projection("count", "ambiguous", None, "count-lexical", "multiple_numeric_candidates")

    # A correction/contrast that introduces another number is not resolved by
    # picking whichever number happened to occur next to a count noun.
    chosen = anchored[0]
    for value, start, _end, _token in values:
        if (start != chosen[1] and value != chosen[0]
                and re.search(r"\b(?:not|but|rather|actually|mean)\s*$", text[max(0, start - 25):start], re.I)):
            return _projection("count", "ambiguous", None, "count-lexical", "corrected_or_contrasted_count")
    return _projection("count", "canonical", str(chosen[0]), "explicit-count", "single_unhedged_count")


def _yes_no_answer(text: str) -> AnswerProjection:
    match = re.match(r"^\s*(?:(?:answer\s*(?::|is)\s*)?)(yes|no)\b", text, re.I)
    if not match:
        return _projection("yes_no", "unsupported", None, "explicit-polarity", "no_leading_answer_polarity")
    answer = match.group(1).lower()
    rest = text[match.end():]
    if _ambiguous(text):
        return _projection("yes_no", "ambiguous", None, "explicit-polarity", "hedged_or_alternative_answer")
    if answer == "yes" and _NEGATIVE_CLAUSE.search(rest):
        return _projection("yes_no", "ambiguous", None, "explicit-polarity", "polarity_conflict")
    if answer == "no" and _POSITIVE_AUDIO_CLAUSE.search(rest):
        return _projection("yes_no", "ambiguous", None, "explicit-polarity", "polarity_conflict")
    return _projection("yes_no", "canonical", answer, "explicit-polarity", "leading_yes_no")


def _canonical_text(value: str) -> str:
    value = value.lower().strip()
    value = re.sub(r"^(?:a|an|the)\s+", "", value)
    value = re.sub(r"[.!?;:,]+$", "", value)
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def _temporal_answer(text: str) -> AnswerProjection:
    if _ambiguous(text):
        return _projection("temporal", "ambiguous", None, "temporal-pattern", "hedged_or_alternative_relation")
    point = re.search(r"\b(?:at\s+the\s+)?(beginning|start|middle|end)\b|\b(first|second)\s+half\b", text, re.I)
    if point:
        value = point.group(1) or (point.group(2) + " half")
        if re.search(r"\b(?:beginning|start|middle|end)\b", text, re.I) and re.search(r"\b(?:first|second)\s+half\b", text, re.I):
            return _projection("temporal", "ambiguous", None, "temporal-pattern", "multiple_time_points")
        return _projection("temporal", "canonical", _canonical_text(value), "temporal-point", "explicit_time_point")

    order = re.search(
        r"\bfirst\s+(.+?)\s*(?:,\s*|\s+)(?:and\s+)?then\s+(.+?)(?:[.!?]|$)", text, re.I
    )
    if order:
        return _projection("temporal", "canonical", f"{_canonical_text(order.group(1))} before {_canonical_text(order.group(2))}", "first-then", "explicit_order")
    relation = re.search(r"\b([a-z][\w -]{0,45}?)\s+(?:happens|happened|occurs|occurred|starts|started|comes|came)\s+(before|after)\s+([a-z][\w -]{0,45}?)(?:[.!?]|$)", text, re.I)
    if relation:
        left, rel, right = relation.groups()
        if rel.lower() == "after":
            left, right = right, left
        return _projection("temporal", "canonical", f"{_canonical_text(left)} before {_canonical_text(right)}", "explicit-relation", "explicit_order")
    return _projection("temporal", "unsupported", None, "temporal-pattern", "no_direct_temporal_expression")


def _entity_event_answer(question: str, text: str) -> AnswerProjection:
    if _ambiguous(text):
        return _projection("entity_event", "ambiguous", None, "direct-phrase", "hedged_or_alternative_entity")

    patterns = (
        r"\bcalled\s+(?:(?:the|a|an)\s+)?([^.;,!]+)",
        r"\bsounds?\s+like\s+(?:(?:the|a|an)\s+)?([^.;,!]+)",
        r"\bmade\s+by\s+(?:(?:the|a|an)\s+)?([^.;,!]+)",
        r"\bcoming\s+from\s+(?:(?:the|a|an)\s+)?([^.;,!]+)",
        r"\b(?:is|are|was|were)\s+(?:being\s+)?(?:the|a|an)\s+([^.;,!]+)",
        r"\b(?:is|are|was|were)\s+(?:being\s+)?([a-z][a-z -]{0,55}?)(?:\s+(?:in|at|on|through|throughout|by|from|when|because)\b|[.!?]|$)",
        r"\bmake(?:s)?\s+(?:the|a|an)\s+([^.;,!]+)",
    )
    # When the interrogative explicitly asks for a tool/object/animal identity,
    # the noun phrase at the start of a direct declarative answer is the answer.
    asks_identity = re.search(r"\bwhat\s+(?:(?:kind|type)\s+of\s+)?(?:tool|object|animal|creature|bird|material)\b", question, re.I)
    if asks_identity:
        subject = re.match(r"^\s*(?:a|an|the)\s+([a-z][\w-]*)\s+(?:is|are|was|were)\b", text, re.I)
        if subject:
            return _projection("entity_event", "canonical", _canonical_text(subject.group(1)), "question-identity-subject", "direct_identity_answer")
        plural_subject = re.match(r"^\s*([a-z][\w-]+s)\s+are\b", text, re.I)
        if plural_subject:
            return _projection("entity_event", "canonical", _canonical_text(plural_subject.group(1)), "question-identity-subject", "direct_identity_answer")

    by_clause = re.search(r"\bby\s+([^.;,!]+)", text, re.I)
    if re.search(r"^\s*how\b", question, re.I) and by_clause:
        return _projection("entity_event", "canonical", _canonical_text(by_clause.group(1)), "direct-method", "explicit_by_phrase")

    for pattern in patterns:
        matches = list(re.finditer(pattern, text, re.I))
        if matches:
            value = _canonical_text(matches[-1].group(1))
            if value and value not in {"not", "no", "yes"}:
                return _projection("entity_event", "canonical", value, "direct-phrase", "single_direct_answer_phrase")

    # A question that asks what a named subject does can be projected from the
    # matching subject plus its direct predicate; no label vocabulary is used.
    subject = re.search(r"\bwhat\s+does\s+(?:the\s+)?([a-z][\w-]*)\s+do\b", question, re.I)
    if subject:
        predicate = re.search(r"^(?:the\s+)?" + re.escape(subject.group(1)) + r"\s+([^.;,!]+)", text, re.I)
        if predicate:
            return _projection("entity_event", "canonical", _canonical_text(predicate.group(1)), "question-subject-predicate", "direct_subject_predicate")

    if re.search(r"\b(?:i\s+)?(?:don't|do\s+not|cannot|can't)\s+(?:know|tell|determine|identify)\b", text, re.I):
        return _projection("entity_event", "abstained", None, "abstention", "explicit_inability")
    return _projection("entity_event", "unsupported", None, "direct-phrase", "no_objective_direct_answer_span")


def project_answer(question: str, response: str) -> AnswerProjection:
    """Project an answer using only question form and response text.

    No label, alias list, source metadata, or benchmark outcome can be supplied.
    Ambiguous and unsupported responses intentionally remain unprojected.
    """
    text = _body(response)
    task = infer_task(question or "")
    if not text:
        return _projection(task, "unsupported", None, "none", "empty_response")
    if _abstention(text):
        return _projection(task, "abstained", None, "abstention", "explicit_inability_or_insufficient_evidence")
    if task == "count":
        return _count_answer(text)
    if task == "yes_no":
        return _yes_no_answer(text)
    if task == "temporal":
        return _temporal_answer(text)
    return _entity_event_answer(question or "", text)

