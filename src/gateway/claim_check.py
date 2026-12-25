"""Are the figures in an answer found in the evidence it cites?

A deterministic check of one kind of claim: a number.  Each figure the answer
states is looked for in the text of the evidence items it cites, allowing for
units (a report "in millions" answered in billions), rounding to the answer's
precision and the decimal conventions of other languages (18.841 Millionen,
2,5 %), and among the results the server computed for ``<calc>``.  Years and
small counts are not checked.

This only reports; it does not change the answer.  A figure that is not found
is not proven wrong (it may be read from a chart, or derived in the reply's
words), and a found figure is not proven right (the right number from the
wrong row).  How well the report predicts wrong answers is measured before it
is used for anything.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Sequence, Set, Tuple

_CITATION = re.compile(r"\[[^\]]*\]")
# a figure: digits with optional grouping and decimals, e.g. 18,841  18.841  1,234.5  2,5  0.75
_NUMBER = re.compile(r"(?<![\w.,])[-−]?\d{1,3}(?:[.,  ]\d{3})+(?:[.,]\d+)?(?![\d])|(?<![\w.,])[-−]?\d+(?:[.,]\d+)?(?![\d])")
_SCALES = (1e-9, 1e-6, 1e-3, 1.0, 1e3, 1e6, 1e9)


def _readings(token: str) -> List[Tuple[float, int]]:
    """Possible (value, decimals) readings of a written figure."""
    t = token.replace("−", "-").replace(" ", "").replace(" ", "")
    sign = -1.0 if t.startswith("-") else 1.0
    t = t.lstrip("-")
    out: List[Tuple[float, int]] = []
    seps = [c for c in t if c in ".,"]
    if not seps:
        return [(sign * float(t), 0)]
    last = t.rfind(".") if t.rfind(".") > t.rfind(",") else t.rfind(",")
    decimals = len(t) - last - 1
    # last separator as decimal point, the others as grouping
    try:
        out.append((sign * float(t[:last].replace(".", "").replace(",", "") + "." + t[last + 1:]), decimals))
    except ValueError:
        pass
    # every separator as grouping (18.841 = 18841, 1,234 = 1234)
    if decimals == 3:
        try:
            out.append((sign * float(t.replace(".", "").replace(",", "")), 0))
        except ValueError:
            pass
    return out


def figures(text: str) -> List[str]:
    """Figures written in ``text`` that are worth checking (not years, not small counts, not citation IDs)."""
    out = []
    for m in _NUMBER.finditer(_CITATION.sub(" ", text)):
        token = m.group(0).strip()
        readings = _readings(token)
        if not readings:
            continue
        value, decimals = readings[0]
        if decimals == 0 and len(readings) == 1 and (1900 <= abs(value) <= 2100 or abs(value) < 10):
            continue
        out.append(token)
    return out


def _evidence_values(texts: Iterable[str]) -> Set[float]:
    values: Set[float] = set()
    for text in texts:
        for m in _NUMBER.finditer(text or ""):
            for value, _ in _readings(m.group(0).strip()):
                values.add(abs(value))
    return values


def _supported(token: str, values: Set[float], computed: Sequence[float]) -> bool:
    for value, decimals in _readings(token):
        a = abs(value)
        tolerance = 0.5 * 10 ** (-decimals) + 1e-9
        for c in computed:
            if abs(abs(c) - a) <= tolerance:
                return True
        for e in values:
            for scale in _SCALES:
                if abs(e * scale - a) <= tolerance:
                    return True
    return False


def _derived(token: str, bases: Sequence[float]) -> bool:
    """Is the figure a sum, difference, ratio or percentage change of two supported figures?"""
    for value, decimals in _readings(token):
        a = abs(value)
        tolerance = max(0.5 * 10 ** (-decimals), a * 0.002) + 1e-9
        for i, x in enumerate(bases):
            for y in bases[i + 1:]:
                results = [x + y, abs(x - y)]
                if y:
                    results += [x / y, x / y * 100, abs(x - y) / y * 100]
                if x:
                    results += [y / x, y / x * 100, abs(x - y) / x * 100]
                for r in results:
                    for scale in _SCALES:
                        if abs(r * scale - a) <= tolerance:
                            return True
    return False


def check_numbers(answer: str, cited_texts: Sequence[str], computed: Sequence[float] = (), question: str = "") -> Dict[str, Any]:
    """{status, checked, unsupported, derived}: status NO_FIGURES, SUPPORTED or UNSUPPORTED_FIGURES.

    A figure is supported when the cited evidence holds it (scaled, rounded),
    the server computed it, the question states it, or it is the sum,
    difference, ratio or percentage change of two supported figures of the
    answer ("derived").
    """
    tokens = figures(answer)
    if not tokens:
        return {"status": "NO_FIGURES", "checked": 0, "unsupported": [], "derived": []}
    values = _evidence_values(cited_texts) | _evidence_values([question])
    found = [t for t in tokens if _supported(t, values, computed)]
    bases = sorted({abs(v) for t in found for v, _ in _readings(t)})
    unsupported, derived = [], []
    for t in tokens:
        if t in found:
            continue
        (derived if _derived(t, bases) else unsupported).append(t)
    return {
        "status": "UNSUPPORTED_FIGURES" if unsupported else "SUPPORTED",
        "checked": len(tokens),
        "unsupported": unsupported,
        "derived": derived,
    }
