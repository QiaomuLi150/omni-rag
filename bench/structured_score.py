"""Structured numerical correctness: entity, metric, period, value and unit, not the number alone.

For each figure of the dataset's reference answer (a *claim*) the answer must state the same quantity (value), in a compatible
unit (percent, basis points or an amount; a stated scale such as million or billion must give the same quantity), for the same
period (the reference sentence's years, else the question's), about the same metric (the content words shared by the question
and the reference sentence must mostly appear in the answer's sentence), and name the same entity (an institution named in
the question must appear in the answer).  The answer's figure is looked for among all its figures and the best-matching one is
taken, so a right number under the wrong period or metric is told apart from a wrong number.

Deterministic, no model, no network.  It uses the reference answer, so it is an evaluation tool (never an input to a prompt or a
renderer), and it is **provisional**: it is a heuristic over text in the question's language (German, Italian or English
answers against references in the same language), not a human judgement.  Its agreement with the reviewer's verdicts is to be
measured once those exist (``bench.review_labels``).
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from bench import fin_glossary
from bench.answer_score import _SCALES
from src.gateway.claim_check import _NUMBER, _readings

_YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
_SENT = re.compile(r"(?:(?<=[!?;])|(?<=[^\d]\.))\s+(?=[A-ZÄÖÜÀ-Ý0-9$(€])|\n+")      # not after a digit and a point: "21. Februar" is a date
_PERCENT = re.compile(r"%|\b(?:percent|per cent|percentage|prozent|prozentual\w*|percento|per cento|percentuale|pct)\b", re.I)
_BPS = re.compile(r"\b(?:basis points?|bps|bp|basispunkte\w*|punti base|pb)\b", re.I)
_SCALE_WORDS = [(1e9, r"\b(?:billions?|bn|milliarden?|mrd|miliardi|miliardo|mld)\b"), (1e6, r"\b(?:millions?|mm|mln|mio|millionen|milioni|milione)\b"),
                (1e3, r"\b(?:thousands?|tausend|migliaia|mila|k)\b")]
_STOP = set("""the of and for with that this from were was are is has have had which what how much many did does into than their its between among per
der die das und ist von den dem des wie welche welcher hat mit auf fur zwischen als sind wurde nach einer eine
il la le di del della che per nel quali quale sono gli dei delle tra come presso una uno""".split())
_ENTITY_WORDS = set(fin_glossary.ENTITIES) - {"us", "usa", "inc", "corp", "co", "ag", "plc", "llc", "firm", "konzern", "gruppe", "bank", "banca", "banco", "u.s.", "jp"}
MIN_METRIC_OVERLAP = 0.5


def _stems(text: str) -> Set[str]:
    """Language-agnostic content stems: lower case, accents folded, first five letters of words of four letters or more; each word also
    contributes the stems of its English translation in the glossary, so a German or Italian reference and an English answer can agree."""
    out = set()
    for w in re.findall(r"[^\W\d_]+", text):
        f = fin_glossary.fold(w)
        if len(f) < 4 or f in _STOP or f in fin_glossary.FILLER or f in _ENTITY_WORDS:
            continue
        out.add(f[:5])
        english = fin_glossary.translate_word(w)
        for e in (english or "").split():
            if len(e) >= 4 and e not in _STOP:
                out.add(fin_glossary.fold(e)[:5])
    return out


def _years(text: str) -> Set[str]:
    return set(_YEAR.findall(text))


def _entities(text: str) -> Set[str]:
    """Institutions named in a text (a name inside a longer word counts: "Citigroups")."""
    folded = fin_glossary.fold(text)
    return {e for e in _ENTITY_WORDS if re.search(rf"\b{re.escape(e)}", folded)}


_MONTHS = (r"jan(?:uary|uar|uaro)?|feb(?:ruary|ruar|braio)?|mar(?:ch|z|zo)?|apr(?:il|ile)?|may|mai|mag(?:gio)?|jun(?:e|i)?|giu(?:gno)?|jul(?:y|i)?|lug(?:lio)?|"
           r"aug(?:ust)?|ago(?:sto)?|sep(?:t(?:ember|embre)?)?|set(?:tembre)?|oct(?:ober)?|okt(?:ober)?|ott(?:obre)?|nov(?:ember|embre)?|dec(?:ember|embre)?|dez(?:ember)?|dic(?:embre)?")
_DAY_BEFORE = re.compile(rf"\b(\d{{1,2}})\.?(?=\s*(?:{_MONTHS})\b)", re.I)
_DAY_AFTER = re.compile(rf"\b(?:{_MONTHS})\s+(\d{{1,2}})\b", re.I)


def _blank_dates(sentence: str) -> str:
    """The sentence with the day of a date ("21. Februar", "31 dicembre", "December 31") blanked, same length, so spans stay valid."""
    out = sentence
    for pattern in (_DAY_BEFORE, _DAY_AFTER):
        out = pattern.sub(lambda m: m.group(0).replace(m.group(1), " " * len(m.group(1)), 1), out)
    return out


def _unit(sentence: str, start: int, end: int) -> Tuple[str, Optional[float]]:
    """(family, scale) of a figure from the words around it: family percent | bps | amount; scale 1e3/1e6/1e9, or None when none is stated."""
    around = sentence[max(0, start - 25): end + 40]
    near = sentence[end: end + 24]                 # a unit follows its figure: "2,4 miliardi", "15.7%", "200 bps"
    if _PERCENT.search(sentence[start:end + 3]) or _PERCENT.search(near.split(".")[0][:14]):
        return "percent", None
    if _BPS.search(near[:16]):
        return "bps", None
    for scale, pattern in _SCALE_WORDS:
        if re.search(pattern, near[:18], re.I):
            return "amount", scale
    return "amount", None


def _assign_years(sentence: str, spans: List[Tuple[int, int]]) -> List[Optional[str]]:
    """The year each figure of a sentence belongs to.  One year: that year.  As many years as figures: paired in order of appearance
    ("$12,682 in 2024 and $9,228 in 2023", or "in 2024 and 2023 it was 12,682 and 9,228").  Otherwise the nearest year to each figure."""
    years = [(m.start(), m.group(0)) for m in _YEAR.finditer(sentence)]
    if not years:
        return [None] * len(spans)
    if len({y for _, y in years}) == 1:
        return [years[0][1]] * len(spans)
    if len(years) == len(spans):
        return [y for _, y in sorted(years)]
    out = []
    for start, end in spans:
        after = [ys for ys in years if 0 <= ys[0] - end <= 70]          # "... von 1.148.608 Millionen (am 31. Dezember 2023)": a year after the figure belongs to it
        out.append(min(after, key=lambda ys: ys[0])[1] if after else min(years, key=lambda ys: abs(ys[0] - start))[1])
    return out


def figures_of(text: str) -> List[Dict[str, Any]]:
    """Every figure of a text with its sentence, unit and the year it belongs to (years themselves are not figures)."""
    out = []
    for sent in [s for s in _SENT.split(text or "") if s.strip()]:
        found = []
        for m in _NUMBER.finditer(_blank_dates(sent)):
            token = m.group(0).strip()
            if re.fullmatch(r"(?:19|20)\d{2}", token.lstrip("-−")):
                continue
            readings = _readings(token)
            if readings:
                found.append((m, token, readings))
        years = _assign_years(sent, [(m.start(), m.end()) for m, _, _ in found])
        for (m, token, readings), year in zip(found, years):
            family, scale = _unit(sent, m.start(), m.end())
            out.append({"token": token, "readings": readings, "family": family, "scale": scale, "sentence": sent, "years": _years(sent), "year": year})
    return out


def _compare(ref: Dict[str, Any], ans: Dict[str, Any]) -> Tuple[bool, bool]:
    """(the same number, a compatible unit).  The number may be written in another power-of-1000 scale and rounded as the answer rounds;
    the unit must then give the same quantity: a stated scale must agree, an unstated one is a wildcard."""
    value = unit = False
    for a, da in ans["readings"]:
        for r, dr in ref["readings"]:
            matched = [s for s in _SCALES if abs(abs(a * s) - abs(r)) <= max(0.5 * 10 ** -dr, 0.5 * 10 ** -da * s) + 1e-9]
            if not matched:
                continue
            value = True
            if ref["family"] != ans["family"]:
                continue
            if ref["family"] != "amount":
                unit = True
                continue
            rs, as_ = ref["scale"], ans["scale"]
            rr, aa = abs(r) * (rs or 1.0), abs(a) * (as_ or 1.0)
            tol = max(0.5 * 10 ** -da * (as_ or 1.0), 0.5 * 10 ** -dr * (rs or 1.0)) * 1.0001 + 1e-9
            if rs and as_:
                ok = abs(aa - rr) <= tol
            elif ref["scale"] is None and as_:
                ok = 1.0 in matched or any(abs(aa - abs(r) * k) <= tol for k in (1e3, 1e6, 1e9))
            else:
                ok = 1.0 in matched                      # no scale stated by the answer: it relies on the table's, the number must be the same
            unit = unit or ok
    return value, unit


def score(question: str, reference: str, answer: str) -> Dict[str, Any]:
    """Per reference figure: value, unit, period, metric and entity, and the failure type; per question: all of them."""
    refs = figures_of(reference)
    if not refs:
        return {"scored": False}
    answer_figs = figures_of(answer)
    q_stems, q_years, q_entities = _stems(question), _years(question), _entities(question)
    a_entities = _entities(answer)
    claims = []
    q_year_list = sorted(q_years)
    for ref in refs[:6]:
        ref_year = ref["year"] or (q_year_list[0] if len(q_year_list) == 1 else None)
        core = (q_stems & _stems(ref["sentence"])) or _stems(ref["sentence"])
        best: Optional[Dict[str, Any]] = None
        for ans in answer_figs:
            value, unit = _compare(ref, ans)
            if not value:
                continue
            # a year the answer states for this figure must be the reference's; no year stated is not a contradiction
            if ref_year and ans["year"]:
                period = ans["year"] == ref_year
            elif ref["year"] is None and len(q_years) > 1 and ans["year"]:
                period = ans["year"] in q_years
            else:
                period = True
            metric = (len(core & _stems(ans["sentence"])) / len(core) >= MIN_METRIC_OVERLAP) if core else True
            entity = not (q_entities and a_entities and not (q_entities & a_entities))      # only naming another institution is a failure
            comp = {"value": True, "unit": unit, "period": period, "metric": metric, "entity": entity}
            if best is None or sum(comp.values()) > sum(best.values()):
                best = comp
        if best is None:
            best = {"value": False, "unit": False, "period": False, "metric": False, "entity": not (q_entities and a_entities and not (q_entities & a_entities))}
        order = ["value", "unit", "period", "metric", "entity"]
        failure = next((c for c in order if not best[c]), None)
        claims.append({"reference_figure": ref["token"], **best, "correct": failure is None, "failure": failure})
    return {
        "scored": True, "claims": claims, "n_claims": len(claims), "correct_claims": sum(c["correct"] for c in claims),
        "structured_correct": all(c["correct"] for c in claims), "claim_share": round(sum(c["correct"] for c in claims) / len(claims), 3),
        "components_all_ok": {c: all(x[c] for x in claims) for c in ("value", "unit", "period", "metric", "entity")},
        "failures": [c["failure"] for c in claims if c["failure"]],
        "provisional": "heuristic over text; not a human judgement",
    }
