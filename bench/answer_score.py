"""Deterministic scoring of an answer against a reviewer's oracle cells: number, row, period.

Companion to the reviewer's labels, not a replacement: it says whether the figure asked for is in the
answer (as printed, or in another scale), and where in the page's table the answer's figure actually
sits, so a wrong figure can be called a wrong row, a wrong period or a figure that is not in the table.
Inputs are the cells from ``bench.review_labels`` and, for the location step, the ``grid`` that
``bench.table_render.render_page`` returns for the gold page.  No model, no network.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.gateway.claim_check import _NUMBER, _readings

Grid = Sequence[Tuple[str, str, str]]   # (row label, column name, printed cell)
_SCALES = (1.0, 1e3, 1e-3, 1e6, 1e-6, 1e9, 1e-9)
_CITATION = re.compile(r"\[[^\]]*\]")
_STOP = {"total", "net", "the", "and", "for", "from", "with", "of", "in"}


def answer_figures(answer: str) -> List[Tuple[str, List[Tuple[float, int]]]]:
    """Every figure written in the answer (citation tokens removed), with its possible readings."""
    out = []
    for m in _NUMBER.finditer(_CITATION.sub(" ", answer or "")):
        token = m.group(0).strip()
        readings = _readings(token)
        if readings:
            out.append((token, readings))
    return out


def _close(a: float, b: float, decimals: int) -> bool:
    return abs(abs(a) - abs(b)) <= 0.5 * 10 ** (-decimals) + 1e-9


def match_value(answer: str, value: float) -> Dict[str, Any]:
    """Does the answer state ``value``?  kind: exact (under any reading of its separators: 3,631 and 3.631 are both
    read both ways, so a comma/point swap is not caught here), scaled (the same digits in another scale), or none."""
    best = {"matched": False, "kind": "none", "token": None}
    for token, readings in answer_figures(answer):
        for a, decimals in readings:
            if _close(a, value, decimals):
                best = {"matched": True, "kind": "exact", "token": token}
            elif any(_close(a * s, value, decimals) for s in _SCALES[1:]) and not best["matched"]:
                best = {"matched": True, "kind": "scaled", "token": token}
        if best["kind"] == "exact":
            break
    return best


def _words(text: str) -> set:
    return {w for w in re.findall(r"[a-z][a-z-]{3,}", (text or "").lower()) if w not in _STOP}


def row_period_mentions(answer: str, cell: Dict[str, Any]) -> Dict[str, Optional[bool]]:
    """Heuristic only: does the answer name the cell's row (half of its content words) and period (its years)?"""
    row_words = _words(cell.get("row", ""))
    row_hit = bool(row_words) and len(row_words & _words(answer)) * 2 >= len(row_words)
    years = re.findall(r"(?:19|20)\d{2}", cell.get("column", ""))
    period_hit = all(y in (answer or "") for y in years) if years else None
    return {"row_named": row_hit, "period_named": period_hit}


def locate(value: float, grid: Grid) -> List[Tuple[str, str, str]]:
    """Grid cells whose figure reads as ``value`` (any scale)."""
    hits = []
    for row, column, printed in grid:
        for _, readings in answer_figures(printed):
            if any(_close(a, value, d) for a, d in readings):
                hits.append((row, column, printed))
                break
    return hits


def classify_miss(answer: str, cell: Dict[str, Any], grid: Grid) -> str:
    """Why the oracle figure is not in the answer: wrong-period, wrong-row, wrong-cell, not-in-table or no-figure.

    ``wrong-period``: the answer's figure sits in the oracle row, another column.  ``wrong-row``: same column,
    another row.  The oracle cell is found in the grid by its value; if that is ambiguous nothing is claimed."""
    targets = locate(cell["value"], grid)
    if len(targets) != 1:
        return "oracle-cell-not-unique-in-table" if targets else "oracle-cell-not-in-table"
    t_row, t_col, _ = targets[0]
    figures = answer_figures(answer)
    if not figures:
        return "no-figure"
    for token, readings in figures:
        for value, _ in readings:
            for row, col, _printed in locate(value, grid):
                if row == t_row and col != t_col:
                    return "wrong-period"
                if col == t_col and row != t_row:
                    return "wrong-row"
    if any(locate(v, grid) for _, rs in figures for v, _ in rs):
        return "wrong-cell"
    return "not-in-table"


def reference_figures(answer: str, reference: str) -> Dict[str, Any]:
    """Judge-free check against the dataset's reference answer: which of the reference's figures does the answer state?

    A figure counts as stated when it matches under any reading of its separators, in the same or another scale
    (``match_value``).  Years and the day of a date are not figures.  Questions whose reference has no figure return
    ``scored: False``.  This sees only numbers: a right figure for the wrong thing counts, a correct answer in words does not."""
    from bench.table_render import figures

    wanted = []
    for token in figures(_CITATION.sub(" ", reference or "")):
        readings = _readings(token)
        if readings:
            wanted.append((token, readings[0][0]))
    if not wanted:
        return {"scored": False}
    found = [bool(any(match_value(answer, v)["matched"] for v in {r[0] for r in _readings(t)})) for t, _ in wanted]
    return {"scored": True, "figures": len(wanted), "stated": sum(found), "share": round(sum(found) / len(found), 4), "all_stated": all(found)}


def render_fidelity(oracle_cells: Sequence[Dict[str, Any]], rendered_cells: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Did the rebuilt table put each oracle figure under the right row and period?  (An evaluation of arm B itself.)

    ``rendered_cells`` is ``render_page(...)['cells']`` of the gold page.  Per oracle cell: ``absent`` (the figure is in no
    rebuilt cell: not rebuilt, unaligned or dropped), ``aligned`` (some rebuilt cell with that figure has the oracle's row and
    its period), ``misaligned`` (the figure is there but never under both).  Used after the renderer is frozen; its rules
    are not tuned on these labels."""
    out = []
    for cell in (c for c in oracle_cells if "value" in c):
        hits = [r for r in rendered_cells if any(_close(a, cell["value"], d) for _, rs in answer_figures(r["printed"]) for a, d in rs)]
        row_words = _words(cell.get("row", ""))
        years = re.findall(r"(?:19|20)\d{2}", cell.get("column", ""))
        verdict, detail = "absent", None
        if hits:
            def row_ok(h):
                return bool(row_words) and len(row_words & _words(h["row"])) * 2 >= len(row_words)

            def period_ok(h):
                return all(y in h["column"] for y in years) if years else True
            good = [h for h in hits if row_ok(h) and period_ok(h)]
            verdict = "aligned" if good else "misaligned"
            detail = {"row_found": any(map(row_ok, hits)), "period_found": any(map(period_ok, hits)), "candidates": len(hits)}
            if good and "%" in str(cell.get("printed", "")):
                detail["percent_unit"] = all(h.get("unit") == "%" for h in good)
        out.append({"row": cell["row"], "column": cell["column"], "value": cell["value"], "verdict": verdict, "detail": detail})
    return {"cells": out, **{k: sum(c["verdict"] == k for c in out) for k in ("aligned", "misaligned", "absent")}}


def score_answer(answer: str, cells: Sequence[Dict[str, Any]], grid: Optional[Grid] = None) -> Dict[str, Any]:
    """Per question: every oracle cell found in the answer?  Plus, for each miss, where the answer's figure came from."""
    targets = [c for c in cells if "value" in c]
    if not targets:
        return {"scored": False}
    per_cell = []
    for cell in targets:
        m = match_value(answer, cell["value"])
        entry = {"row": cell["row"], "column": cell["column"], "value": cell["value"], **m, **row_period_mentions(answer, cell)}
        if not m["matched"] and grid is not None:
            entry["miss"] = classify_miss(answer, cell, grid)
        per_cell.append(entry)
    return {
        "scored": True,
        "numbers_correct": all(c["matched"] for c in per_cell),
        "numbers_exact": all(c["kind"] == "exact" for c in per_cell),
        "cells": per_cell,
    }
