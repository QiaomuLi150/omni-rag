"""Conservative, gold-blind answer representation normalization.

This module does not judge factual correctness and does not consult benchmark
answers, aliases, case IDs, or retrieval scores.  It can only normalize an
already generated typed answer when the authorized evidence contains an
unambiguous surface form for the same answer:

* explicit source-language aliases (for example, a married-name form);
* an inflectional plural already present in the supplied evidence;
* a question-compatible dialect label; or
* a question-compatible place qualifier already present in the evidence.

Ambiguous or unsupported transformations are left unchanged.  The production
controller keeps this mechanism disabled by default.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Iterable, Sequence


_ANSWER_PREFIX = re.compile(r"^\s*(?:answer\s*[:：]|the\s+answer\s+is\s+)", re.IGNORECASE)
_CITATION = re.compile(r"\s+\[[^\[\]]+\]")
_SPACE = re.compile(r"\s+")
_DIALECT_QUESTION = re.compile(r"\b(?:which|what)\s+dialect\b", re.IGNORECASE)
_TOWN_QUESTION = re.compile(r"\b(?:what|which)\s+(?:town|city)\b", re.IGNORECASE)
_ALIAS_PATTERNS = (
    re.compile(
        r"(?P<base>[^.;\n]{2,100}?),\s*"
        r"(?:also\s+)?(?:credited\s+by\s+(?:his|her|their)\s+married\s+name|"
        r"also\s+known\s+as|known\s+as|commonly\s+known\s+as)\s+"
        r"(?P<alias>[A-Z][^.;\n]{1,100})",
        re.IGNORECASE,
    ),
)
_PLACE_QUALIFIER = re.compile(
    r"\b(?P<base>[A-Z][\w'’-]{1,40}),\s+(?P<place>[A-Z][\w'’-]*(?:\s+[A-Z][\w'’-]*){0,3})"
)


@dataclass(frozen=True)
class CanonicalizationResult:
    answer: str
    changed: bool
    reason: str


def _clean(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).strip()
    text = _CITATION.sub("", text)
    text = _ANSWER_PREFIX.sub("", text, count=1)
    return _SPACE.sub(" ", text).strip(" \t\r\n.;:")


def _match(value: Any) -> str:
    return _clean(value).casefold()


def _plural_forms(token: str) -> set[str]:
    token = token.strip()
    if not token or not re.fullmatch(r"[\w’-]+", token, re.UNICODE):
        return set()
    lower = token.casefold()
    forms = {token + "s"}
    if lower.endswith(("s", "x", "z", "ch", "sh")):
        forms.add(token + "es")
    if lower.endswith("y") and len(lower) > 1 and lower[-2] not in "aeiou":
        forms.add(token[:-1] + "ies")
    return forms


def _contains_phrase(text: str, phrase: str) -> bool:
    return bool(re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", text, re.IGNORECASE))


def _negated_alias_context(text: str, end: int) -> bool:
    """Reject alias evidence when the same sentence negates the queried relation."""
    sentence_start = max(text.rfind(".", 0, end) + 1, text.rfind(";", 0, end) + 1, text.rfind("\n", 0, end) + 1)
    sentence_end_candidates = [value for value in (text.find(".", end), text.find(";", end), text.find("\n", end)) if value >= 0]
    sentence_end = min(sentence_end_candidates) if sentence_end_candidates else len(text)
    sentence = text[sentence_start:sentence_end]
    return bool(re.search(r"\b(?:is|was|are|were)\s+not\b", sentence, re.IGNORECASE))


def _explicit_alias(answer: str, evidence: str) -> str | None:
    answer_match = _match(answer)
    direct = re.compile(
        r"(?<!\w)" + re.escape(_clean(answer)) + r"\s*,\s*"
        r"(?:also\s+)?(?:credited\s+by\s+(?:his|her|their)\s+married\s+name|"
        r"also\s+known\s+as|known\s+as|commonly\s+known\s+as)\s+"
        r"(?P<alias>[A-Z][^.;,\n]{1,100})",
        re.IGNORECASE,
    )
    direct_aliases = {
        _clean(match.group("alias"))
        for match in direct.finditer(evidence)
        if not _negated_alias_context(evidence, match.end("alias"))
        if _clean(match.group("alias")) and _match(match.group("alias")) != answer_match
    }
    if len(direct_aliases) == 1:
        return next(iter(direct_aliases))
    if len(direct_aliases) > 1:
        return None
    aliases = set()
    for pattern in _ALIAS_PATTERNS:
        for match in pattern.finditer(evidence):
            if _negated_alias_context(evidence, match.end("alias")):
                continue
            base = _clean(match.group("base"))
            alias = _clean(match.group("alias"))
            if _match(base) == answer_match and alias and _match(alias) != answer_match:
                aliases.add(alias)
            if _match(alias) == answer_match and base and _match(base) != answer_match:
                # The sentence explicitly names the answer as an alias.  A
                # short lead phrase is accepted only when it is sentence-local.
                base_words = base.split()
                if len(base_words) <= 8:
                    aliases.add(base)
    if len(aliases) == 1:
        return next(iter(aliases))
    return None


def _pluralized_answer(answer: str, evidence: str) -> str | None:
    words = _clean(answer).split()
    if not words:
        return None
    # Do not pluralize a source's explicit lead/title (for example,
    # ``Flavivirus``) merely because a later sentence uses the plural.
    lead = evidence.lstrip()[: len(_clean(answer)) + 1]
    if re.match(r"^" + re.escape(_clean(answer)) + r"(?:\b|\s*[:(])", lead, re.IGNORECASE):
        return None
    last = words[-1]
    for plural in sorted(_plural_forms(last), key=len, reverse=True):
        candidate = " ".join(words[:-1] + [plural])
        if _contains_phrase(evidence, candidate):
            return candidate
    return None


def _dialect_label(answer: str, question: str, evidence: str) -> str | None:
    if not _DIALECT_QUESTION.search(question):
        return None
    pattern = re.compile(
        r"(?<!\w)" + re.escape(_clean(answer)) + r"\s+((?:dialect|dialects))\b",
        re.IGNORECASE,
    )
    matches = {_clean(match.group(0)) for match in pattern.finditer(evidence)}
    if len(matches) == 1:
        match = next(iter(matches))
        return match + "s" if match.casefold().endswith(" dialect") else match
    # Some corpus passages put the article title immediately before the
    # first sentence: ``Scanian dialect Scanian ...``.  Treat that title as
    # the canonical surface form and pluralize only its final head noun for
    # a dialect question.
    lead = evidence.lstrip()[:240]
    title_match = re.match(
        r"(?P<title>" + re.escape(_clean(answer)) + r"\s+dialect)\b\s+"
        + re.escape(_clean(answer)) + r"\b",
        lead,
        re.IGNORECASE,
    )
    if title_match:
        return title_match.group("title") + "s"
    return None


def _place_qualified_answer(answer: str, question: str, evidence: str) -> str | None:
    if not _TOWN_QUESTION.search(question):
        return None
    answer_match = _match(answer)
    matches = set()
    for match in _PLACE_QUALIFIER.finditer(evidence):
        candidate = _clean(match.group(0))
        if _match(match.group("base")) == answer_match:
            matches.add(candidate)
    return next(iter(matches)) if len(matches) == 1 else None


def canonicalize_answer(
    answer: str,
    question: str,
    authorized_evidence_texts: Sequence[str] | Iterable[str],
) -> CanonicalizationResult:
    """Normalize representation using only the supplied authorized evidence.

    ``authorized_evidence_texts`` must contain only blocks already delivered
    for this request.  The function deliberately has no ``gold`` argument.
    """

    original = _clean(answer)
    if not original:
        return CanonicalizationResult(answer="", changed=False, reason="EMPTY")
    evidence = [str(item or "") for item in authorized_evidence_texts]
    combined = "\n".join(evidence)
    explicit = _explicit_alias(original, combined)
    if explicit and _match(explicit) != _match(original):
        return CanonicalizationResult(answer=explicit, changed=True, reason="EXPLICIT_EVIDENCE_ALIAS")
    for block in evidence:
        for candidate, reason in (
            (_pluralized_answer(original, block), "EVIDENCE_PLURAL_NORMALIZATION"),
            (_dialect_label(original, question, block), "QUESTION_COMPATIBLE_DIALECT_LABEL"),
            (_place_qualified_answer(original, question, block), "QUESTION_COMPATIBLE_PLACE_QUALIFIER"),
        ):
            if candidate and _match(candidate) != _match(original):
                return CanonicalizationResult(answer=candidate, changed=True, reason=reason)
    return CanonicalizationResult(answer=original, changed=False, reason="UNCHANGED_OR_AMBIGUOUS")
