"""Cell-level accuracy of the PDF table readers on tables typed from the page images.

Compares the reader in ``src/documents/pdf.py`` (cell lines, or rows rebuilt
from word positions) with Docling's table output (``scripts/docparse_worker.py
convert``), table by table, against ``bench/pdf_smoke/table_truth.json``.

A truth row is matched to the predicted row that looks most like it (it must
share at least half of its text); its cells then count as right when the
predicted cell in the same column holds the same text (spaces and the minus
sign ignored).  "Content" ignores the column and asks only whether the truth
cell appears somewhere in the matched row.

Usage (from the core_system folder):
    python -m bench.table_extraction PAPER.pdf DOCLING.json
"""

from __future__ import annotations

import difflib
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TRUTH = ROOT / "bench" / "pdf_smoke" / "table_truth.json"


def norm(text: str) -> str:
    return re.sub(r"[\s−]+", "", str(text)).replace("–", "-").lower()


def score_table(predicted: Sequence[Sequence[str]], truth: Sequence[Sequence[str]]) -> Dict[str, float]:
    used: set = set()
    cells = right = content = rows_found = 0
    for row in truth:
        joined = norm("".join(row))
        best, best_i = 0.0, None
        for i, cand in enumerate(predicted):
            if i in used:
                continue
            ratio = difflib.SequenceMatcher(None, joined, norm("".join(cand))).ratio()
            if ratio > best:
                best, best_i = ratio, i
        cells += len(row)
        if best_i is None or best < 0.5:
            continue
        used.add(best_i)
        rows_found += 1
        cand = list(predicted[best_i])
        for j, cell in enumerate(row):
            right += j < len(cand) and norm(cand[j]) == norm(cell)
            content += any(norm(cell) == norm(c) for c in cand)
    return {"rows_found": rows_found, "rows": len(truth), "cell_accuracy": right / cells, "content_accuracy": content / cells}


def rows_of_markdown(text: str) -> List[List[str]]:
    out = []
    for line in text.splitlines():
        if line.startswith("|") and not re.fullmatch(r"[|\s:-]+", line):
            out.append([c.strip() for c in line.strip().strip("|").split("|")])
    return out


def own_tables(pdf: str) -> Dict[Tuple[int, str], Tuple[List[List[str]], Tuple[float, ...]]]:
    import pymupdf

    from src.documents.pdf import read_page

    found = {}
    with pymupdf.open(pdf) as doc:
        for n, page in enumerate(doc, start=1):
            _, elements, _ = read_page(page, 100000, 0)
            for e in elements:
                if e.kind == "table" and e.label:
                    found[(n, e.label)] = (rows_of_markdown(e.text), e.bbox)
    return found


def docling_table_near(data: Dict[str, Any], page: int, bbox: Sequence[float]) -> Optional[List[List[str]]]:
    best, best_d = None, 1e9
    cx, cy = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
    for item in data["pages"][str(page)]["items"]:
        if item["kind"] != "table":
            continue
        b = item["bbox"]
        d = abs((b[0] + b[2]) / 2 - cx) + abs((b[1] + b[3]) / 2 - cy)
        if d < best_d:
            best, best_d = item["rows"], d
    return best


def main(argv: List[str]) -> int:
    pdf, docling_json = argv[0], argv[1]
    truth = json.loads(TRUTH.read_text())["tables"]
    data = json.loads(Path(docling_json).read_text())
    own = own_tables(pdf)
    print(f"{'table':9s} {'reader':8s} rows found  cells right  content")
    totals: Dict[str, List[float]] = {"reader": [0, 0, 0], "docling": [0, 0, 0]}
    for label, spec in truth.items():
        rows, bbox = own.get((spec["page"], label), ([], None))
        reader = score_table(rows, spec["rows"])
        d_rows = docling_table_near(data, spec["page"], bbox) if bbox else None
        if d_rows:  # as the ingester stores it: a cell that spans columns is one cell, not repeated
            from src.documents.external import _collapse_spans

            d_rows = _collapse_spans(d_rows)
        docling = score_table(d_rows or [], spec["rows"])
        n = sum(len(r) for r in spec["rows"])
        for name, s in (("reader", reader), ("docling", docling)):
            print(f"{label:9s} {name:8s} {s['rows_found']:2d}/{s['rows']:<2d}      {s['cell_accuracy']:.2f}         {s['content_accuracy']:.2f}")
            totals[name][0] += s["cell_accuracy"] * n
            totals[name][1] += s["content_accuracy"] * n
            totals[name][2] += n
    for name, (right, content, n) in totals.items():
        print(f"all tables {name:8s} cells right {right / n:.3f}  content {content / n:.3f}  ({int(n)} cells)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
