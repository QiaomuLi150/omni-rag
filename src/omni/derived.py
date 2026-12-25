"""Deterministic verification of a COMPUTED figure in an answer (M7).

A grounded answer may state a figure that is not a string of the cited text because the reader computed it (a share, a difference, a total).  The M6 guard withheld such figures wholesale.  This module keeps one only
when ALL of the following can be checked without a model:
  * the OPERANDS are numbers the answer itself states (in this sentence or the sentences just before it), and every operand also occurs, as a number, in the cited text with a compatible scale word;
  * the OPERATION is one of a fixed list (share a/b as a percentage, ratio, difference, sum, relative change) and applying it to a pair of the stated operands reproduces the stated figure;
  * the UNIT of the figure fits the operation (a percentage for a share or a relative change; a plain or currency number for a difference or a sum);
  * the ROUNDING is the one the answer shows: the computed value, rounded half-up to the number of decimals the stated figure displays, equals it (a figure displayed to d decimals is accepted only for that precision).
It does NOT check that the operands are the right quantities for the question - that is meaning, and is reported as not verified.  A figure that merely resembles a number somewhere on the page is not accepted: it must be
derivable from operands the answer shows.  Pure functions; no model.
"""

from __future__ import annotations

import itertools
import re
from decimal import ROUND_HALF_UP, Decimal
from typing import Any, Dict, List, Optional, Sequence

NUM = re.compile(r"(?<![\w.])(\$|€|£)?\s?(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?\s?(%|percent|per cent)?(?:\s?(thousand|million|billion|trillion|bn|m|k)\b)?", re.I)
SCALE = {"thousand": 1e3, "k": 1e3, "million": 1e6, "m": 1e6, "billion": 1e9, "bn": 1e9, "trillion": 1e12}
OPS = ("share_percent", "ratio", "difference", "sum", "relative_change_percent")
MAX_DISPLAY_DECIMALS = 2
EXPLICIT_EXPR = re.compile(
    r"(?P<a>\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*"
    r"(?P<op>/|÷|×|\*|\+|−|-)\s*"
    r"(?P<b>\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)"
    r"(?P<percent>\s*\)?\s*(?:×|\*|x)\s*100)?",
    re.I,
)


def numbers(text: str) -> List[Dict[str, Any]]:
    out = []
    for m in NUM.finditer(text or ""):
        cur, whole, frac, pct, scale = m.groups()
        digits = whole.replace(",", "") + (frac or "")
        out.append({"raw": m.group(0).strip(), "value": float(digits), "decimals": len(frac) - 1 if frac else 0, "percent": bool(pct), "currency": cur, "scale": (scale or "").lower() or None, "span": m.span()})
    return out


def _round(x: float, d: int) -> Decimal:
    q = Decimal(1).scaleb(-d)
    return Decimal(repr(x)).quantize(q, rounding=ROUND_HALF_UP)


def _in_cited(op: Dict[str, Any], cited: Sequence[Dict[str, Any]]) -> bool:
    for c in cited:
        if abs(c["value"] - op["value"]) < 1e-9 and (op["scale"] is None or c["scale"] is None or op["scale"] == c["scale"] or c["scale"] is None):
            return True
    return False


def verify(figure: Dict[str, Any], stated: Sequence[Dict[str, Any]], cited_text: str, question: str = "", answer_text: str = "") -> Optional[Dict[str, Any]]:
    """``figure``: a number dict (``numbers``) that the cited text does not contain.  ``stated``: the numbers the answer states in its passage (the figure's own occurrence excluded).  Returns the derivation or None."""
    # The current grounding contract accepts at most two displayed decimals
    # for a derived result.  More precision is not justified by the source
    # tables and is a deterministic unsupported-precision mutation.
    if figure["decimals"] > MAX_DISPLAY_DECIMALS:
        return None
    cited = numbers(cited_text)
    qvals = {n["value"] for n in numbers(question)}
    ops = [n for n in stated if n["span"] != figure["span"] and abs(n["value"] - figure["value"]) > 1e-9 and (_in_cited(n, cited))]
    uniq: List[Dict[str, Any]] = []
    for n in ops:                                                              # one entry per distinct (value, scale)
        if not any(abs(u["value"] - n["value"]) < 1e-9 and u["scale"] == n["scale"] for u in uniq):
            uniq.append(n)
    uniq = uniq[:8]
    d, want = figure["decimals"], figure["value"]
    explicit = EXPLICIT_EXPR.search(answer_text or "")
    explicit_ops = None
    explicit_values = None
    if explicit:
        a = float(explicit.group("a").replace(",", ""))
        b = float(explicit.group("b").replace(",", ""))
        op = explicit.group("op")
        explicit_values = (a, b)
        if op == "/":
            explicit_ops = {"share_percent"} if explicit.group("percent") else {"ratio"}
        elif op in ("-", "−"):
            explicit_ops = {"difference"}
        elif op == "+":
            explicit_ops = {"sum"}
        else:
            explicit_ops = set()
    matches: List[Dict[str, Any]] = []
    for a, b in itertools.permutations(uniq, 2):
        if a["scale"] != b["scale"] and not (a["percent"] or b["percent"]):
            continue                                                           # operands of different scale words are not combined
        cand = []
        if b["value"] != 0 and not a["percent"] and not b["percent"]:
            cand += [("share_percent", a["value"] / b["value"] * 100.0, True), ("ratio", a["value"] / b["value"], False), ("relative_change_percent", (a["value"] - b["value"]) / b["value"] * 100.0, True)]
        cand += [("difference", a["value"] - b["value"], False), ("sum", a["value"] + b["value"], False)]
        for op, val, is_pct in cand:
            if explicit_ops is not None:
                same_order = abs(a["value"] - explicit_values[0]) < 1e-9 and abs(b["value"] - explicit_values[1]) < 1e-9
                if op not in explicit_ops or not same_order:
                    continue
            if is_pct != figure["percent"] and op in ("share_percent", "relative_change_percent"):
                continue                                                       # a percentage operation must produce a percentage figure
            if figure["percent"] and op in ("difference", "sum", "ratio"):
                continue
            if _round(val, d) == _round(want, d) or (op == "difference" and _round(abs(val), d) == _round(want, d)):
                matches.append({"operation": op, "operands": [{"raw": a["raw"], "value": a["value"], "scale": a["scale"]}, {"raw": b["raw"], "value": b["value"], "scale": b["scale"]}], "computed": float(val), "displayed": figure["raw"],
                                "rounding": f"half-up to {d} decimal(s)"})
    if not matches:
        return None
    ops_found = sorted({m["operation"] for m in matches})
    return {"figure": figure["raw"], "derivation": matches[0], "n_matching_derivations": len(matches), "operations_matching": ops_found, "ambiguous": len(ops_found) > 1,
            "verified": ["operands stated in the answer", "operands occur in the cited text", "operation fits the unit", "rounding reproduces the displayed figure"],
            "not_verified": "that these are the right quantities for the question (meaning)"}


def verify_passage(missing: Sequence[str], sentence: str, passage: str, cited_text: str, question: str = "") -> Dict[str, Optional[Dict[str, Any]]]:
    """For each figure string in ``missing`` (the guard's normalised figures) the derivation found, or None."""
    stated = numbers(passage)
    sent = numbers(sentence)
    out: Dict[str, Optional[Dict[str, Any]]] = {}
    for fig in missing:
        if fig == "100" and re.search(r"(?:×|\*|\bx\b)\s*100\b", sentence):          # the factor of a percentage written out ("(a / b) × 100") is part of the operation, not a claimed figure
            out[fig] = {"figure": "100", "constant": "percentage factor of the written-out operation", "derivation": {"operation": "percentage_factor", "operands": []}, "n_matching_derivations": 1, "operations_matching": ["percentage_factor"], "ambiguous": False,
                        "verified": ["it is the factor 100 of a written-out percentage"], "not_verified": "n/a"}
            continue
        f = next((n for n in sent if _norm(n) == fig), None)
        if f is None:
            out[fig] = None
            continue
        out[fig] = verify(f, [n for n in stated], cited_text, question, answer_text=sentence)
    return out


def _norm(n: Dict[str, Any]) -> str:
    s = f"{n['value']:.{n['decimals']}f}" if n["decimals"] else str(int(n["value"]))
    return s.rstrip("0").rstrip(".") if "." in s else s
