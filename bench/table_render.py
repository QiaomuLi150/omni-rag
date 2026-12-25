"""Deterministic table repair for page text (arms B and C of the reader diagnosis).

Page text from the PDF-to-markdown step keeps tables as ``| a | b |`` lines with the usual damage:
a merged cell's label repeated in two columns, ``$`` signs detached from their number or sitting in a
neighbouring cell, rows whose label is empty, and a year header that sits over a group of columns
rather than over each one.  The reader (an 8B model) then has to infer which year a figure belongs to.

This module rebuilds each table block as a well-formed markdown table: one header naming every data
column once (period, plus the column's own heading), rows kept in their columns, duplicates and
empty cells removed, the stated scale and the negative convention said once.  Prose is passed through
unchanged, in page order.  It never guesses: a row whose cell count does not match the header is
printed unaligned and flagged; a table it cannot rebuild is left as it was.

Safety nets, both per block, either one keeps the original block: (1) the multiset of figures (years
excluded) in a rebuilt block must equal the original's; (2) every rebuilt cell must be traceable to the source
cell it came from (``cells``: source line and column, the raw text, the cleaned text) and ``verify`` must find the
same raw text there.  Each cell also carries its row label, column name, reporting period and unit, with where the
unit came from, so the scorer and a reviewer can check alignment, period and unit independently of the prompt text.
Nothing here calls a model, reads a label or a reference answer, or touches a shared service.

Arm C adds a crop of the table region (``bench.table_crop``) in place of the full-page image.
"""

from __future__ import annotations

import copy
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.gateway.claim_check import _NUMBER

_MONTHS = r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?"
PERIOD = re.compile(
    rf"^(?:(?:FY|Q[1-4]|H[12])\s*)?(?:19|20)\d{{2}}[A-Za-z]?$"
    rf"|^(?:Q[1-4]|[1-4]Q)\s*'?\d{{2,4}}$"
    rf"|^{_MONTHS}\s+\d{{1,2}},?\s*(?:(?:19|20)\d{{2}})?$"
    rf"|^(?:As of |At |Year ended |Three months ended )?{_MONTHS}\s+\d{{1,2}},\s*(?:19|20)\d{{2}}$",
    re.I,
)
# a data cell: optional currency, optional parentheses (negative), figure, optional % and footnote marker
_CELL = re.compile(r"^\$?\s*\(?\s*\$?\s*[-−]?\d[\d.,  ]*\s*\)?\s*%?\s*\$?(?:\s*\([a-z0-9]{1,2}\))?$")
_DASH = re.compile(r"^(?:[—–-]+|n/?[ma]|nm|na)$", re.I)       # a dash or "n/m", "n/a": a figure's place held without a figure
# a heading that names a change column: short, and about a change ("Change 2024 vs. 2023", "% Change", "Variance"); a prose fragment that
# happens to contain the word "change" is not one
_CHANGE = re.compile(r"^\W*(?:%\s*|percent(?:age)?\s+)?(?:change|chg\.?|variance|growth|y/?o/?y)\b|\bvs\.?\s+(?:prior|(?:19|20)\d{2})", re.I)
MAX_CHANGE_HEADING = 45
_SCALE = re.compile(
    r"\(?\s*(?:\$\s*)?in\s+(thousands|millions|billions)(?:\s+of\s+(?:U\.?S\.?\s+)?dollars)?\b[^)|\n]{0,40}\)?", re.I)
YEARS = range(1900, 2101)
MAX_CELL = 80          # a longer cell is prose from a multi-column layout, not a table cell
MIN_ALIGNED = 0.8      # share of figure rows that must have the header's width


def figures(text: str) -> List[str]:
    """Figures written in ``text`` (as the claim check reads them), years excluded, as printed."""
    out = []
    text = re.sub(rf"(?i)\b{_MONTHS}\s+\d{{1,2}}\b", " ", text)           # the day in "December 31" is not a figure
    for m in _NUMBER.finditer(text):
        token = m.group(0).strip().lstrip("-−")
        if token.isdigit() and int(token) in YEARS:
            continue
        out.append(token)
    return out


def conserved(before: str, after: str) -> bool:
    """Same figures, same number of times (years excluded: a rebuilt header may repeat them)."""
    return Counter(figures(before)) == Counter(figures(after))


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

def split_row(line: str) -> List[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def is_table_line(line: str) -> bool:
    """A pipe row whose cells are all short; a row with a prose cell is left in the page as it is."""
    return line.lstrip().startswith("|") and line.count("|") >= 2 and all(len(c) <= MAX_CELL for c in split_row(line))


def kind(cell: str) -> str:
    """empty | period | number | dash | text"""
    c = cell.strip()
    if not c:
        return "empty"
    if PERIOD.match(c):
        return "period"
    if _DASH.match(c):
        return "dash"
    if _CELL.match(c) and re.search(r"\d", c):
        return "number"
    return "text"


def clean_cell(cell: str) -> str:
    """A data cell without a detached currency sign or stray spaces; the figure itself is untouched."""
    c = cell.replace("$", " ").replace(" ", " ")
    return re.sub(r"\s+", " ", c).strip()


def _scale_in(text: str) -> Optional[str]:
    m = _SCALE.search(text)
    return f"in {m.group(1).lower()}" if m else None


def _scale_phrase(text: str) -> Optional[str]:
    """The scale statement as printed ("in millions of dollars, except per share data"), parentheses and edges trimmed.

    ``text`` must keep cell boundaries (cells joined with " | "); a phrase with a digit in it, or a long one, is not a scale statement."""
    m = _SCALE.search(text)
    phrase = re.sub(r"\s+", " ", m.group(0)).strip(" ()|").lower() if m else None
    return phrase if phrase and len(phrase) <= 80 and not re.search(r"\d", phrase) else None


_ROW_UNITS = (
    (re.compile(r"per\s+(?:common\s+|diluted\s+|basic\s+)?share|\bEPS\b", re.I), "per share"),
    (re.compile(r"\(\s*in\s+(thousands|millions|billions)\b[^)]*\)", re.I), None),   # the row states its own scale
    (re.compile(r"basis points|\bbps\b", re.I), "basis points"),
)


def cell_unit(printed: str, row_label: str, scale: Optional[str]) -> Tuple[Optional[str], str]:
    """(unit, where it came from): a % in the cell, a unit named by the row, else the table's stated scale, else none."""
    if "%" in printed:
        return "%", "cell"
    for pattern, unit in _ROW_UNITS:
        m = pattern.search(row_label)
        if m:
            return (unit or f"in {m.group(1).lower()}"), "row label"
    return (scale, "table header") if scale else (None, "none")


@dataclass
class Block:
    rows: List[List[str]]
    start: int                      # first line of the block in the page
    end: int                        # one past the last line
    row_lines: List[int] = field(default_factory=list)   # source line of each row (separator lines are not rows)


def table_blocks(lines: Sequence[str]) -> List[Block]:
    blocks: List[Block] = []
    i = 0
    while i < len(lines):
        if is_table_line(lines[i]):
            j = i
            rows, row_lines = [], []
            while j < len(lines) and is_table_line(lines[j]):
                if not re.match(r"^\s*\|?\s*:?-{3,}", lines[j]):          # a |---| separator carries nothing
                    rows.append(split_row(lines[j]))
                    row_lines.append(j)
                j += 1
            blocks.append(Block(rows, i, j, row_lines))
            i = j
        else:
            i += 1
    return blocks


@dataclass
class Rendered:
    text: str
    scale: Optional[str] = None
    columns: List[str] = field(default_factory=list)
    unaligned: int = 0
    rebuilt: bool = True
    reason: str = ""
    grid: List[Tuple[str, str, str]] = field(default_factory=list)   # (row label, column name, printed cell) of a rebuilt block
    cells: List[Dict[str, Any]] = field(default_factory=list)        # the same cells with period, unit and source position
    scale_phrase: Optional[str] = None


def _is_header_row(row: Sequence[str]) -> bool:
    kinds = [kind(c) for c in row]
    return "number" not in kinds and "dash" not in kinds and (kinds.count("period") >= 1 or all(k in ("text", "empty", "period") for k in kinds))


def _dedupe(cells: Sequence[str]) -> List[str]:
    out: List[str] = []
    for c in cells:
        if c and (not out or out[-1] != c):
            out.append(c)
    return out


def _data_columns(body: Sequence[Sequence[str]], width: int) -> List[int]:
    counts = Counter()
    for row in body:
        if len(row) == width:
            for i, c in enumerate(row):
                if kind(c) in ("number", "dash"):
                    counts[i] += 1
    need = max(2, int(0.3 * len(body)))
    dense = sorted(i for i, n in counts.items() if n >= need)
    if not dense:
        return []
    last = max(i for i, n in counts.items())                # a sparse column to the right still holds figures
    return list(range(dense[0], last + 1))


def _periods_for(columns: Sequence[int], header: Sequence[Sequence[str]]) -> Dict[int, str]:
    """Period of each data column, from period cells in the header rows.

    One period per column when the counts match.  When the columns divide evenly into as many equal groups
    as there are periods, the groups are consecutive and each period cell must sit inside its own group
    (a header over a span of columns).  Anything else is not guessed."""
    cells = [(i, c) for row in header for i, c in enumerate(row) if kind(c) == "period"]
    seen, periods = set(), []
    for i, c in sorted(cells):
        if (i, c) not in seen:
            seen.add((i, c))
            periods.append((i, c))
    # a period repeated over two merged cells appears twice, side by side
    merged: List[Tuple[int, str]] = []
    for i, c in periods:
        if merged and merged[-1][1] == c and i - merged[-1][0] == 1:
            continue
        merged.append((i, c))
    k, n = len(merged), len(columns)
    if k == 0 or n == 0:
        return {}
    if k == n and all(merged[g][0] == columns[g] for g in range(k)):
        return {columns[g]: merged[g][1] for g in range(k)}
    if n % k == 0:
        size = n // k
        out: Dict[int, str] = {}
        for g, (pos, label) in enumerate(merged):
            group = list(columns[g * size:(g + 1) * size])
            if pos not in group:
                return {}
            out.update({c: label for c in group})
        return out
    return {}


def _mostly_percent(rows: Sequence[Sequence[str]]) -> bool:
    cells = [c for r in rows for c in r if kind(c) == "number"]
    return bool(cells) and sum("%" in c for c in cells) * 2 >= len(cells)


def render_block(block: Block, near_scale: Optional[str] = None) -> Rendered:
    """Rebuild one table block, or return it unchanged (``rebuilt=False``, with the reason) when not confident.

    Confident means all of: a row-label column; a header with periods over every period column; most figure rows
    have the header's width.  Columns whose heading says change, variance or growth carry no period of their own and
    are named by their heading.  Rows with a prose cell never reach this function (``is_table_line``)."""
    rows = block.rows
    row_lines = block.row_lines or [block.start + i for i in range(len(rows))]
    original = "\n".join("| " + " | ".join(r) + " |" for r in rows)

    def keep(reason: str) -> Rendered:
        return Rendered(original, rebuilt=False, reason=reason)

    width = Counter(len(r) for r in rows).most_common(1)[0][0]
    top = 0
    while top < len(rows) and _is_header_row(rows[top]):
        top += 1
    columns = _data_columns(rows[top:], width)
    if len(rows) <= top or len(columns) < 2:
        return keep("fewer than two data columns")
    # the header ends with the last top row that has something over a data column; later text-only rows are section labels
    top = max((i + 1 for i in range(top) if len(rows[i]) == width and any(rows[i][c].strip() for c in columns)), default=0)
    header, body = rows[:top], rows[top:]
    figure_rows = [r for r in body if any(kind(c) == "number" for c in r)]
    if not figure_rows or sum(len(r) == width for r in figure_rows) < MIN_ALIGNED * len(figure_rows):
        return keep("figure rows do not match the header width")
    first = columns[0]
    if first == 0:
        return keep("no row-label column")                       # every row would be anonymous
    full_header = [r for r in header if len(r) == width]
    # a row of column labels fills at least half of the data columns; a sparser row is a fragment of text above the table
    label_rows = [r for r in full_header if sum(bool(r[c].strip()) for c in columns) * 2 >= len(columns)]
    heading = {c: _dedupe([r[c] for r in label_rows if kind(r[c]) == "text"]) for c in columns}
    # change / variance columns are named by their heading; the periods are matched to the other columns only
    derived = [c for c in columns if len(" ".join(heading[c])) <= MAX_CHANGE_HEADING and _CHANGE.search(" ".join(heading[c]))
               and not any(kind(r[c]) == "period" for r in full_header)]
    period_cols = [c for c in columns if c not in derived]
    if derived and (not period_cols or min(derived) < min(period_cols)):
        derived, period_cols = [], list(columns)                  # a change column left of every period is not what this rule is for
    periods = _periods_for(period_cols, full_header) if period_cols else {}
    if any(kind(c) == "period" for r in header for c in r) and len(periods) != len(period_cols):
        return keep("period header not mappable")          # rebuilding would drop the periods
    shared = Counter(periods.values())
    if any(shared[periods[c]] > 1 and not heading[c] for c in period_cols if c in periods):
        return keep("a period spans columns that have no sub-headings")   # which column is which would be a guess
    names: List[str] = []
    for c in columns:
        names.append(" ".join(([periods[c]] if c in periods else []) + [h for h in heading[c] if h != periods.get(c)]))
    if not all(names) or len(set(names)) != len(names):
        return keep("a data column has no name, or two share one")
    # the scale printed in this table's own header or just above it; never a page-wide guess (a ratio table sits on pages "in millions")
    header_text = " | ".join(" | ".join(r) for r in header)
    scale = _scale_in(header_text) or near_scale
    if scale and _mostly_percent(figure_rows):
        scale = None                                              # a table of ratios is not "in millions"
    phrase = (_scale_phrase(header_text) if _scale_in(header_text) else None) or scale
    lines = ["| Row | " + " | ".join(names) + " |", "| --- |" + " --- |" * len(names)]
    negatives = False
    unaligned = 0
    grid: List[Tuple[str, str, str]] = []
    cells: List[Dict[str, Any]] = []
    for offset, row in enumerate(body):
        line_no = row_lines[top + offset]
        if len(row) != width:
            nums = [clean_cell(c) for c in row if kind(c) in ("number", "dash")]
            label = " ".join(_dedupe([c for c in row if kind(c) == "text"]))
            if nums or label:
                unaligned += 1
                lines.append(f"| {label or '(row label missing)'} | unaligned: " + " ; ".join(nums) + " |" + " |" * (len(names) - 1))
            continue
        label = re.sub(r"\s*\$\s*$", "", " ".join(_dedupe(row[:first])))
        values = [clean_cell(row[c]) for c in columns]
        extra = [clean_cell(c) for c in row[columns[-1] + 1:] if c.strip()]
        if not label and not any(values) and not extra:
            continue                                              # an empty row
        negatives = negatives or any(re.match(r"^\(\s*[\d.,]", v) for v in values)
        shown = label or "(row label missing)"
        lines.append(f"| {shown}{' ' + ' '.join(extra) if extra else ''} | " + " | ".join(values) + " |")
        for col, name, v in zip(columns, names, values):
            if not v:
                continue
            unit, unit_from = cell_unit(v, label, scale)
            grid.append((label, name, v))
            cells.append({"row": label, "column": name, "period": periods.get(col), "printed": v, "original": row[col],
                          "line": line_no, "col": col, "unit": unit, "unit_from": unit_from})
    stub = _dedupe([c for r in full_header for c in r[:first] if kind(c) == "text"])
    notes = []
    if stub:
        notes.append(" / ".join(stub)[:160])
    if phrase:
        notes.append(f"amounts as printed: {phrase}")
    if negatives:
        notes.append("parentheses mean negative")
    head = f"[Table: {'; '.join(notes)}]\n" if notes else ""
    return Rendered(head + "\n".join(lines), scale=scale, columns=names, unaligned=unaligned, grid=grid, cells=cells, scale_phrase=phrase)


def verify(markdown_lines: Sequence[str], cells: Sequence[Dict[str, Any]]) -> List[str]:
    """Check every rebuilt cell against its source: the raw text must be at the stated line and column, the cleaned text
    must follow from it by ``clean_cell`` alone, and a column name must always come from the same source column."""
    problems: List[str] = []
    source_col: Dict[Tuple[Any, str], int] = {}
    for c in cells:
        if not 0 <= c["line"] < len(markdown_lines):
            problems.append(f"line {c['line']} is outside the page")
            continue
        row = split_row(markdown_lines[c["line"]])
        if c["col"] >= len(row) or row[c["col"]] != c["original"]:
            problems.append(f"line {c['line']} column {c['col']}: expected {c['original']!r}")
        elif clean_cell(c["original"]) != c["printed"]:
            problems.append(f"line {c['line']} column {c['col']}: {c['printed']!r} is not {c['original']!r} cleaned")
        key = (c.get("block"), c["column"])             # a page may hold several tables with a "2024" column each
        if source_col.setdefault(key, c["col"]) != c["col"]:
            problems.append(f"column {c['column']!r} was built from source columns {source_col[key]} and {c['col']}")
    return problems


def render_page(markdown: str, page_id: Optional[str] = None) -> Dict[str, Any]:
    """The page text with its table blocks rebuilt.  Returns the text, a per-block account and every rebuilt cell with its source."""
    import hashlib

    lines = markdown.split("\n")
    out: List[str] = []
    account = []
    grid: List[Tuple[str, str, str]] = []
    cells: List[Dict[str, Any]] = []
    cursor = 0
    for number, block in enumerate(table_blocks(lines)):
        out.extend(lines[cursor:block.start])
        before = "\n".join(lines[block.start:block.end])
        preceding = " ".join(lines[max(0, block.start - 4):block.start])
        res = render_block(block, _scale_in(preceding) if len(preceding) <= 400 else None)
        problems = verify(lines, res.cells) if res.rebuilt else []
        ok = conserved(before, res.text)
        if res.rebuilt and not ok:
            res = Rendered(before, rebuilt=False, reason="figures changed; original kept")
        elif res.rebuilt and problems:
            res = Rendered(before, rebuilt=False, reason="source check failed; original kept: " + problems[0])
        offset = sum(len(x) + 1 for x in out)                  # where this block starts in the text the reader gets
        out.append(res.text)
        if res.rebuilt:
            grid.extend(res.grid)
            cells.extend({**c, "block": number, "page": page_id} for c in res.cells)
        account.append({"block": number, "start": block.start, "end": block.end, "offset": offset, "rows": len(block.rows), "rebuilt": res.rebuilt, "reason": res.reason,
                        "columns": res.columns, "unaligned": res.unaligned, "scale": res.scale, "scale_phrase": res.scale_phrase,
                        "source_sha256": hashlib.sha256(before.encode()).hexdigest(), "rendered_sha256": hashlib.sha256(res.text.encode()).hexdigest()})
        cursor = block.end
    out.extend(lines[cursor:])
    text = "\n".join(out)
    return {"page": page_id, "text": text, "blocks": account, "conserved": conserved(markdown, text), "grid": grid, "cells": cells,
            "source_sha256": hashlib.sha256(markdown.encode()).hexdigest(), "rendered_sha256": hashlib.sha256(text.encode()).hexdigest()}


# ---------------------------------------------------------------------------
# Arms for bench.reader_replay
# ---------------------------------------------------------------------------

def arm_b(case: Dict[str, Any], evidence: list, citations: list):
    """All delivered pages with their tables rebuilt; images, order and citations unchanged."""
    out = []
    for e in evidence:
        e = copy.copy(e)
        e.text = render_page(e.text or "", str(e.candidate_id).replace("vidore_", ""))["text"]
        out.append(e)
    return out, citations


def arm_c(case: Dict[str, Any], evidence: list, citations: list):
    """Arm B, and the image the reader gets is a crop of the table region of that same page.

    Boxes come from a cache filled offline (``case['boxes']``: page id -> box); a page without one keeps its
    full-page image and is reported (``metadata['crop']``)."""
    from bench import table_crop

    out, citations = arm_b(case, evidence, citations)
    for e in out:
        if not e.image_path:
            continue
        pid = str(e.candidate_id).replace("vidore_", "")
        box = (case.get("boxes") or {}).get(pid)
        e.metadata = dict(e.metadata or {})
        if box is None:
            e.metadata["crop"] = "missing"
            continue
        cropped = table_crop.crop_to_file(e.image_path, box, case.get("crop_dir"))
        if cropped is None:
            e.metadata["crop"] = "unusable"
            continue
        e.image_path = e.metadata["image_path"] = cropped
        e.metadata["crop"] = list(box)
    return out, citations


# ---------------------------------------------------------------------------
# Offline report: what B does to the development pages (no model, no label, no outcome)
# ---------------------------------------------------------------------------

def report() -> Dict[str, Any]:
    """Coverage and size on the gold pages of the ``rules`` partition (the only pages rule writing may read)."""
    import glob
    import json

    import bench.page_qa as pq
    from bench import partitions

    rules = set(json.loads(partitions.OUT.read_text())["roles"]["rules"])
    gold = {g for q in pq.questions() if q["case_id"] in rules for g in q["gold"]}
    pages = {}
    for path in sorted(glob.glob(str(pq.VIDORE / "corpus/*/*/*.arrow"))):
        t = pq._arrow(path).select(["corpus_id", "markdown"])
        pages.update({str(c): m for c, m in zip(t.column("corpus_id").to_pylist(), t.column("markdown").to_pylist()) if str(c) in gold})
    window = 2400
    reasons: Counter = Counter()
    changed = conserved_pages = in_window_before = in_window_after = 0
    ratios = []
    for md in pages.values():
        out = render_page(md)
        changed += out["text"] != md
        conserved_pages += out["conserved"]
        ratios.append(len(out["text"]) / max(1, len(md)))
        in_window_before += len(figures(md[:window]))
        in_window_after += len(figures(out["text"][:window]))
        reasons.update(b["reason"] or "rebuilt" for b in out["blocks"])
    ratios.sort()
    return {
        "pages": len(pages), "pages_changed": changed, "pages_with_figures_conserved": conserved_pages,
        "blocks": dict(reasons), "size_ratio_min_median_max": [round(ratios[0], 3), round(ratios[len(ratios) // 2], 3), round(ratios[-1], 3)],
        "figures_in_first_2400_chars_before": in_window_before, "figures_in_first_2400_chars_after": in_window_after,
    }


if __name__ == "__main__":
    import json
    import sys as _sys
    from pathlib import Path as _Path

    summary = report()
    out_dir = _Path(__file__).resolve().parent / "results" / "b_render_offline"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))
