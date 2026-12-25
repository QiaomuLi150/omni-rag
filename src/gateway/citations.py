"""Reading the citations a reasoner wrote into its answer.

The reasoner is told to cite evidence as ``[candidate_id]``.  In practice it
also writes several identifiers in one bracket (``[a, b]``), uses full-width
brackets, or changes letter case.  All of these point at real evidence, so
they are accepted and rewritten to the canonical ``[a] [b]`` form.  A bracket
that names something that is not evidence is a citation the answer has no
right to, and is removed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List

_GROUP_RE = re.compile(r"[\[【]([^\[\]【】]{1,600})[\]】]")
_SPLIT_RE = re.compile(r"\s*(?:[,;，；、]|\band\b|\s)\s*", re.IGNORECASE)
_ID_RE = re.compile(r"^[A-Za-z0-9_.:\-/]+$")
_ID_MARK_RE = re.compile(r"[0-9_\-:./]")


def _looks_like_id(token: str) -> bool:
    """Identifiers carry a digit or a separator; a plain word is prose."""
    return bool(_ID_RE.match(token)) and bool(_ID_MARK_RE.search(token))


# The reasoner states, as the first thing it says, that it cannot answer.
_DECLINES_RE = re.compile(
    r"^[\s\"'*_>\-]*(?:"
    r"insufficient (?:evidence|information)"
    r"|there (?:is|was) (?:insufficient|not enough|no) (?:relevant )?(?:evidence|information)"
    r"|not enough (?:evidence|information)"
    r"|no (?:relevant )?(?:evidence|information) (?:is|was) (?:available|provided|found|given)"
    r"|the (?:provided |supplied |given |available |retrieved )?(?:evidence|information|context)(?:\s+blocks?)? "
    r"(?:is|was) (?:insufficient|not sufficient|inadequate|not enough)"
    r"|the (?:provided |supplied |given |available |retrieved )?(?:evidence|information|context)(?:\s+blocks?)? "
    r"(?:does not|doesn't|do not|did not) (?:contain|provide|include|mention|specify|show|state|say|indicate|address)"
    r"|(?:i |we )?(?:cannot|can't|can not|could not|couldn't|am unable to|are unable to|unable to) "
    r"(?:determine|answer|find|verify|confirm|tell|provide)"
    r"|it is (?:not possible|impossible) to (?:determine|answer|tell|verify|confirm)"
    # About an attachment: "The image does not contain any information about …",
    # "No information about … is present in the audio".  A statement about what
    # is in it ("The image does not show a signature") is an answer, not this.
    r"|the (?:provided |supplied |given |attached )?(?:image|picture|photo|page|chart|document|recording|audio|clip|video|attachment) "
    r"(?:does not|doesn't|did not) (?:contain|provide|include|give|have|offer|mention) (?:any |enough |sufficient )?"
    r"(?:information|details|indication|data|mention)\b"
    r"|the (?:image|picture|photo|page|chart|document|recording|audio|clip|video|attachment) (?:does not|doesn't|cannot|can't) answer (?:this|the|that) question"
    r"|no (?:information|mention|indication|evidence|details) (?:about|of|on|regarding|concerning) .{1,160}? "
    r"(?:is|was|are|were) (?:present|provided|available|found|given|mentioned|included|contained|shown|heard)"
    r")",
    re.IGNORECASE,
)


@dataclass
class ParsedCitations:
    valid_ids: List[str] = field(default_factory=list)    # canonical ids, in order of first use
    invalid_tokens: List[str] = field(default_factory=list)
    cleaned_answer: str = ""
    attempted: bool = False                               # the answer contained at least one citation bracket


def parse_citations(answer: str, known_ids: Iterable[str]) -> ParsedCitations:
    """Find citation brackets in ``answer`` and check them against ``known_ids``."""
    canonical: Dict[str, str] = {str(cid).lower(): str(cid) for cid in known_ids if str(cid).strip()}
    result = ParsedCitations()

    def replace(match: "re.Match[str]") -> str:
        tokens = [token for token in _SPLIT_RE.split(match.group(1).strip()) if token]
        if not tokens:
            return match.group(0)
        known = [canonical[token.lower()] for token in tokens if token.lower() in canonical]
        # Ordinary bracketed prose such as "[see the table above]" is left alone:
        # a bracket is a citation only if it names evidence or consists of
        # identifier-like tokens and nothing else.
        if not known and not all(_looks_like_id(token) for token in tokens):
            return match.group(0)
        result.attempted = True
        for token in tokens:
            if token.lower() not in canonical and _looks_like_id(token) and token not in result.invalid_tokens:
                result.invalid_tokens.append(token)
        kept: List[str] = []
        for cid in known:
            if cid not in kept:
                kept.append(cid)
            if cid not in result.valid_ids:
                result.valid_ids.append(cid)
        return " ".join(f"[{cid}]" for cid in kept)

    cleaned = _GROUP_RE.sub(replace, answer or "")
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([.,;:!?])", r"\1", cleaned).strip()
    result.cleaned_answer = cleaned
    return result


def bracket_terminal_known_citation(answer: str, known_ids: Iterable[str]) -> str:
    """Bracket one exact, known evidence ID when it is the terminal token.

    This is a narrow formatting repair for answer contracts that ask the
    reader to end with a citation token.  It does not discover citations in
    prose, infer support, or authorize an ID: the caller must still pass the
    result through :func:`parse_citations` and the normal verifier.
    """
    text = answer or ""
    canonical = {str(cid).lower(): str(cid) for cid in known_ids if str(cid).strip()}
    if not text or not canonical:
        return text

    for folded, cid in sorted(canonical.items(), key=lambda item: len(item[1]), reverse=True):
        # An already bracketed citation is already in canonical form.
        if re.search(rf"\[{re.escape(cid)}\][.,;:!?]?\s*$", text, re.IGNORECASE):
            return text
        match = re.search(
            rf"(?<![A-Za-z0-9_./:\-])(?P<id>{re.escape(folded)})(?P<punct>[.,;:!?]?)\s*$",
            text,
            re.IGNORECASE,
        )
        if match is None or (match.start("id") > 0 and text[match.start("id") - 1] == "["):
            continue
        prefix = text[:match.start("id")]
        if re.search(r"\b(?:source|evidence)\s+(?:id|identifier|token)\b", prefix, re.IGNORECASE):
            continue
        if re.search(
            r"\b(?:do\s+not|don't|cannot|can't|never|without|no)\s+(?:cite|citation|reference|include)\b",
            prefix,
            re.IGNORECASE,
        ):
            continue
        return (
            text[:match.start("id")]
            + f"[{cid}]"
            + match.group("punct")
            + text[match.end("punct"):]
        )
    return text


def strip_citations(answer: str) -> str:
    """The answer text without any identifier-only brackets."""

    def replace(match: "re.Match[str]") -> str:
        tokens = [token for token in _SPLIT_RE.split(match.group(1).strip()) if token]
        return "" if tokens and all(_looks_like_id(token) for token in tokens) else match.group(0)

    text = _GROUP_RE.sub(replace, answer or "")
    text = re.sub(r"[ \t]{2,}", " ", text)
    return re.sub(r"\s+([.,;:!?])", r"\1", text).strip()


def declines_to_answer(answer: str) -> bool:
    """True when the answer opens by saying the evidence does not answer the question."""
    return bool(_DECLINES_RE.match(strip_citations(answer)))
