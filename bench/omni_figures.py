"""Figure-aware answer checks for questions whose reference answer is a sentence with numbers (ViDoRe v3), and one scoring record that keeps raw answer, extracted answer and every decision apart.

EVALUATOR SIDE ONLY.  Nothing here is imported by the serving code (``api/``, ``src/``): a test enforces that.  The reference answer is read from the benchmark source at scoring time and never reaches a request.

Why this exists (the M2-D audit): the earlier ``vidore_answer_check`` counted EVERY number of the reference (years, days) so a wrong figure scored 0.8 (``vidore_124``), did not normalise units so a correct
"$18,841 million" scored 0.5 against "$18.8 billion" (``vidore_143``), and matched the number alone so the same "6%" for a different metric scored 1.0 (``vidore_117``).  This module:

* extracts KEY FIGURES (currency, percent, unit-scaled or large numbers) and leaves years, days and small counts as *periods*;
* normalises units (thousand / million / billion / trillion, bn / mn, %, bps) to base values and compares within the reference's own precision;
* looks for the reference's METRIC CUES (the words of the sentence around the figure that the question does not already contain, e.g. "net revenue") in the answer, and reports the answer's own
  extra label words ("average loans") and the periods around the figure;
* never claims semantic correctness from a number: the verdicts are ``figure_and_cues_match``, ``figure_matches_metric_unconfirmed``, ``primary_figure_missing`` or ``not_checkable``, and
  ``semantic_correctness`` is always ``"not_determined"``.  Cue words are lexical: a synonym ("incurred" for "spent") is reported as unconfirmed, not as wrong.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

SCALE = {"thousand": 1e3, "k": 1e3, "million": 1e6, "mn": 1e6, "mm": 1e6, "billion": 1e9, "bn": 1e9, "trillion": 1e12, "tn": 1e12}
MONTHS = "january february march april may june july august september october november december jan feb mar apr jun jul aug sep sept oct nov dec".split()
_FIG = re.compile(r"(?P<cur>[$€£])?\s?(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s?(?P<unit>%|percent|per cent|bps|basis points?|thousand|million|billion|trillion|bn|mn|mm|k)?(?![\w])", re.I)
STOP = frozenset("""a an the is are was were be been being of in on at to for by with and or as that this these those it its from which who whom whose what when where how do does did not no yes there their than then
also into per about over under between among has have had can could would should may might will shall approximately roughly around about nearly almost total overall which while during amount""".split())


STOP_KEYS = frozenset(w[:4] for w in STOP)


@dataclass
class Figure:
    raw: str
    value: float                 # base units (percent stays in percent points)
    kind: str                    # percent | bps | currency | scaled | number
    tol: float                   # half of the reference's last stated digit, in base units
    start: int
    end: int
    year_like: bool = False
    day_like: bool = False

    @property
    def key(self) -> bool:
        return not (self.year_like or self.day_like) and (self.kind != "number" or abs(self.value) >= 1000 or "." in self.raw)


def _stem(w: str) -> str:
    """A crude word key: lower case, possessive dropped, first four letters ('Chase's' / 'chases', 'amount' / 'amounted', 'revenue' / 'revenues' meet; 'net' stays 'net')."""
    w = re.sub(r"['\u2019]s\b", "", str(w).lower())
    w = re.sub(r"[^a-z0-9]", "", w)
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        w = w[:-1]
    return w[:4]


def figures(text: str) -> List[Figure]:
    out: List[Figure] = []
    t = str(text or "")
    for m in _FIG.finditer(t):
        num = m.group("num")
        unit = (m.group("unit") or "").lower().replace(" ", "")
        cur = m.group("cur")
        try:
            v = float(num.replace(",", ""))
        except ValueError:
            continue
        dec = len(num.split(".")[1]) if "." in num else 0
        if unit in ("%", "percent", "percent"):
            kind, base = "percent", v
        elif unit in ("bps", "basispoint", "basispoints"):
            kind, base = "bps", v
        elif unit in SCALE:
            kind, base = "scaled", v * SCALE[unit]
        else:
            kind, base = ("currency" if cur else "number"), v
        if cur and kind == "number":
            kind = "currency"
        tol = 0.5 * 10 ** (-dec) * (SCALE[unit] if unit in SCALE else 1.0)
        pre = t[max(0, m.start() - 12):m.start()].lower()
        post = t[m.end():m.end() + 8]
        year_like = kind == "number" and "," not in num and "." not in num and 1900 <= v <= 2100 and not cur
        day_like = kind == "number" and "." not in num and 1 <= v <= 31 and (any(mo in pre for mo in MONTHS) or bool(re.match(r"\s*,\s*(19|20)\d\d", post)))
        out.append(Figure(raw=m.group(0).strip(), value=base, kind=kind, tol=max(tol, 1e-9), start=m.start(), end=m.end(), year_like=year_like, day_like=day_like))
    return out


def key_figures(text: str) -> List[Figure]:
    return [f for f in figures(text) if f.key]


def figures_match(ref: Figure, ans: Figure) -> bool:
    """Same normalised value within the reference's own precision; a percentage matches only a percentage, bps only bps, an amount only an amount."""
    amount = {"currency", "scaled", "number"}
    if ref.kind in ("percent", "bps") or ans.kind in ("percent", "bps"):
        if ref.kind != ans.kind:
            return False
    elif not ({ref.kind, ans.kind} <= amount):
        return False
    return abs(ref.value - ans.value) <= max(ref.tol, ans.tol)                 # rounding at the precision of EITHER side ('$15.2 billion' answers '$15.182 billion')


def _content(words: str, exclude: set) -> List[str]:
    return [s for s in (_stem(w) for w in re.findall(r"[A-Za-z][A-Za-z\-']+", words)) if s and s not in STOP_KEYS and s not in UNIT_WORDS and s not in exclude and len(s) > 2]


def _window(text: str, fig: Figure, n_words: int = 9) -> str:
    left = text[:fig.start].split()[-n_words:]
    right = text[fig.end:].split()[:n_words]
    return " ".join(left + right)


UNIT_WORDS = frozenset({"mill", "bill", "thou", "tril", "doll", "perc", "pero", "bps", "basi", "poin", "usd"})


def question_terms(question: str) -> set:
    """Stem keys of the question's words PLUS adjacent pairs joined ('JP Morgan' -> the key of 'JPMorgan'), so an entity the reference spells differently is not mistaken for a metric cue."""
    ws = re.findall(r"[A-Za-z][A-Za-z\-']+", str(question or ""))
    return {_stem(w) for w in ws} | {_stem(a + b) for a, b in zip(ws, ws[1:])}


def years(text: str) -> List[int]:
    return sorted({int(y) for y in re.findall(r"\b(19\d\d|20\d\d)\b", str(text or ""))})


def check_figures(question: str, reference: str, answer: str) -> Dict[str, Any]:
    """The figure-aware decision record for one answer against one reference sentence.  The PRIMARY figure is the first key figure of the reference (reference answers state the asked quantity first)."""
    qfigs = key_figures(question)
    ref_figs = [f for f in key_figures(reference) if not any(figures_match(f, q) for q in qfigs)]            # a figure the QUESTION already states is not the asked quantity
    ans_figs = key_figures(answer)
    qterms = question_terms(question)
    rec: Dict[str, Any] = {"reference_key_figures": [f.raw for f in ref_figs], "answer_key_figures": [f.raw for f in ans_figs], "reference_periods": years(reference), "answer_periods": years(answer),
                           "semantic_correctness": "not_determined", "method": "normalised key-figure match plus lexical metric cues; not a semantic judgement"}
    def yn(t: str) -> Optional[str]:
        m = re.match(r"\W*(yes|no)\b", t.strip().lower())                       # polarity only when the sentence OPENS with yes / no
        return m.group(1) if m else None
    ry, ay = yn(reference), yn(answer)
    if ry:
        rec["yes_no"] = {"reference": ry, "answer": ay, "agrees": ry == ay}
    if ry and ay and ry != ay:
        rec.update(verdict="yes_no_disagrees", reason=f"the reference answers '{ry}' and the answer '{ay}'", primary_figure=ref_figs[0].raw if ref_figs else None)
        return rec
    if not ref_figs:
        rec.update(verdict="not_checkable" if not ry else "yes_no_agrees", reason="the reference answer has no key figure (currency, percent, scaled or large number)" if not ry else "yes/no polarity agrees; the reference has no figure beyond the question's own")
        return rec
    primary = ref_figs[0]
    matches = [a for a in ans_figs if figures_match(primary, a)]
    rec["primary_figure"] = primary.raw
    rec["other_reference_figures_found"] = [r.raw for r in ref_figs[1:] if any(figures_match(r, a) for a in ans_figs)]
    cues = sorted(set(_content(_window(reference, primary), qterms)))
    rec["metric_cues"] = cues
    if not matches:
        rec.update(verdict="primary_figure_missing", reason=f"the answer has no figure equal to {primary.raw} after unit normalisation", answer_figure_candidates=[a.raw for a in ans_figs])
        return rec
    a = matches[0]
    awin = _window(answer, a)
    present = [c for c in cues if c in set(_content(answer, set()))]
    answer_only = sorted(set(_content(awin, qterms | set(_content(reference, set())))))
    rec.update(matched_answer_figure=a.raw, cues_present=present, cues_missing=[c for c in cues if c not in present], answer_only_label_words=answer_only,
               periods_near_figure_in_answer=years(awin), entity_terms_in_answer=[w for w in re.findall(r"[A-Z][A-Za-z]{2,}", question or "") if w.lower() in answer.lower()])
    if not cues or len(present) * 2 >= len(cues):
        rec.update(verdict="figure_and_cues_match", reason="the primary figure matches" + (" and at least half of the reference's metric cue words are in the answer" if cues else " (the reference sentence adds no cue words beyond the question)"))
    else:
        rec.update(verdict="figure_matches_metric_unconfirmed", reason=f"the primary figure matches but the reference's metric cue words {rec['cues_missing']} are missing and the answer labels it with {answer_only or 'other words'}: the same number may belong to a different metric (or be a synonym)")
    return rec


def score_record(case: Dict[str, Any], question: str, raw_answer: str, reference: Optional[str] = None) -> Dict[str, Any]:
    """ONE record per answer: the raw answer, the extracted answer (with the rule that produced it) and every scoring decision, each kept separately.  ``reference`` is only needed for the figure check
    (ViDoRe); every other dataset is scored from the case's own label.  Nothing is overwritten: the raw answer is returned unchanged."""
    from bench import omni_smoke as sm
    from src.omni.answer_norm import normalize_answer

    ds = case["dataset_name"]
    decisions: List[Dict[str, Any]] = []
    task = sm.NORMALIZED_TASK.get(ds)
    extracted = {"text": sm.strip_citation_tags(raw_answer), "rule": "citation_tags_stripped" if raw_answer != sm.strip_citation_tags(raw_answer) else "none", "changed": raw_answer != sm.strip_citation_tags(raw_answer)}
    if task:
        n = normalize_answer(task, question, sm.strip_citation_tags(raw_answer))
        extracted = {"text": n["text"], "rule": n["rule"], "changed": n["changed"]}
    if ds == "ViDoRe":
        if reference:
            d = check_figures(question, reference, sm.strip_citation_tags(raw_answer))
            decisions.append({"scorer": "figure_check", "input": "raw", **d})
        else:
            decisions.append({"scorer": "figure_check", "input": "raw", "verdict": "not_checkable", "reason": "no reference answer supplied"})
    elif ds in ("DocVQA", "ChartQA", "FinQA", "TAT-QA", "Clotho", "Common Voice"):
        both = sm.score_answer_both(case, question, raw_answer)
        for k, v in both["raw"].items():
            decisions.append({"scorer": k, "input": "raw", "value": v})
        if both["normalized"] is not None:
            for k, v in both["normalized"].items():
                decisions.append({"scorer": k, "input": "extracted", "value": v})
    return {"dataset": ds, "case_id": case["case_id"], "raw_answer": raw_answer, "extracted": extracted, "decisions": decisions,
            "label_policy": "retrieval-only datasets (BEIR, COCO, MSR-VTT retrieval) are never scored for answers; ViDoRe figures are checked against the source's reference answer and never against relevance judgments"}
