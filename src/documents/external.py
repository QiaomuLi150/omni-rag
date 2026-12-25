"""OCR and Docling through the isolated worker environment.

Both live in a separate environment (``.venv-docparse`` by default; set
``MMR_DOCPARSE_PYTHON`` to another Python) and are reached by running
``scripts/docparse_worker.py`` as a subprocess that prints JSON.  Nothing heavy
is imported here, so the serving environment is unchanged and, when the worker
environment is absent, everything reports "not available" instead of failing.

``docling_page`` and ``ocr_page`` turn what the worker returns into the same
(text, elements, notes) a PyMuPDF page gives (``pdf.read_page``), so the
ingester treats the readers alike.  Captions are paired with their tables and
figures here, by the rules of ``pdf.py``: Docling's own caption links were
wrong for one of nine tables on the project's test paper.
"""

from __future__ import annotations

import json
import os
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .elements import Element, caption_label, chunk, drop_lonely_headings, merge_short, plain
from .elements import table_groups
from .pdf import MIN_FIGURE_AREA, MIN_FIGURE_SIDE, _area, _markdown_rows, _union, _upper_ratio, _x_overlap, reading_order

ROOT = Path(__file__).resolve().parents[2]
DOCLING_PARSER = "docling"


def worker_python() -> Optional[Path]:
    override = os.environ.get("MMR_DOCPARSE_PYTHON", "").strip()
    path = Path(override) if override else ROOT / ".venv-docparse" / "bin" / "python"
    return path if path.exists() else None


def worker_script() -> Path:
    return Path(os.environ.get("MMR_DOCPARSE_WORKER", "").strip() or ROOT / "scripts" / "docparse_worker.py")


def available() -> bool:
    return worker_python() is not None and worker_script().exists()


@lru_cache(maxsize=8)
def capability_status(python: str, script: str) -> Dict[str, Any]:
    """Check optional parser packages in the isolated worker, without model loading."""
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    try:
        done = subprocess.run(
            [python, script, "capabilities"], capture_output=True, text=True,
            timeout=10.0, env=env,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"worker_available": False, "ocr_available": False, "reason": type(exc).__name__}
    if done.returncode != 0:
        return {
            "worker_available": False,
            "ocr_available": False,
            "reason": done.stderr.strip().splitlines()[-1] if done.stderr.strip() else f"worker exit {done.returncode}",
        }
    try:
        result = json.loads(done.stdout)
    except ValueError:
        return {"worker_available": False, "ocr_available": False, "reason": "worker returned invalid capability JSON"}
    return {"worker_available": True, **result}


def capabilities() -> Dict[str, Any]:
    python, script = worker_python(), worker_script()
    if python is None or not script.is_file():
        return {"worker_available": False, "ocr_available": False, "reason": "document-parsing worker is not installed"}
    return capability_status(str(python), str(script))


class WorkerError(RuntimeError):
    """The worker could not be run or returned something unreadable."""


def run_worker(args: Sequence[str], timeout: float = 3600.0) -> Dict[str, Any]:
    python = worker_python()
    if python is None:
        raise WorkerError("the document-parsing environment is not installed (.venv-docparse or MMR_DOCPARSE_PYTHON)")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}  # the worker never uses the GPUs
    try:
        done = subprocess.run([str(python), str(worker_script()), *args], capture_output=True, text=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired as exc:
        raise WorkerError(f"the document-parsing worker did not finish in {timeout:.0f} s") from exc
    if done.returncode != 0:
        raise WorkerError(f"the document-parsing worker failed: {done.stderr.strip().splitlines()[-1] if done.stderr.strip() else done.returncode}")
    try:
        return json.loads(done.stdout)
    except ValueError as exc:
        raise WorkerError("the document-parsing worker returned no JSON") from exc


def docling_convert(pdf: Path | str, ocr: bool = True) -> Dict[str, Any]:
    return run_worker(["convert", str(pdf), *([] if ocr else ["--no-ocr"])])


def ocr_images(paths: Sequence[Path | str]) -> Dict[str, Dict[str, Any]]:
    """{image path: {width, height, lines}}, read in one worker run."""
    if not paths:
        return {}
    result = run_worker(["ocr", *[str(p) for p in paths]])
    return {item["file"]: {**item, "engine": result["engine"]} for item in result["images"]}


LOW_CONFIDENCE = 0.8


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def merge_reads(first: Dict[str, Any], second: Dict[str, Any], low: float = LOW_CONFIDENCE) -> Dict[str, Any]:
    """``first`` with each low-confidence line replaced by the overlapping line of ``second`` when that one is surer.

    The two reads are of the same page at different sizes, so boxes are compared
    as fractions of the image.  Lines of ``second`` that overlap nothing in
    ``first`` and are confident are added.
    """
    def fractions(read: Dict[str, Any], line: Dict[str, Any]) -> List[float]:
        w, h = float(read["width"]), float(read["height"])
        b = line["bbox"]
        return [b[0] / w, b[1] / h, b[2] / w, b[3] / h]

    lines = [dict(line) for line in first["lines"]]
    boxes = [fractions(first, line) for line in lines]
    for other in second["lines"]:
        box = fractions(second, other)
        overlaps = [i for i, b in enumerate(boxes) if _iou(b, box) > 0.4]
        if not overlaps:
            if other["score"] >= low:
                scale_x, scale_y = first["width"] / second["width"], first["height"] / second["height"]
                lines.append({**other, "bbox": [other["bbox"][0] * scale_x, other["bbox"][1] * scale_y, other["bbox"][2] * scale_x, other["bbox"][3] * scale_y]})
                boxes.append(box)
            continue
        i = max(overlaps, key=lambda k: _iou(boxes[k], box))
        if lines[i]["score"] < low and other["score"] > lines[i]["score"]:
            lines[i] = {**lines[i], "text": other["text"], "score": other["score"]}
    return {**first, "lines": lines}


def ocr_images_robust(paths: Sequence[Path | str], scales: Sequence[float] = (0.6, 0.4)) -> Dict[str, Dict[str, Any]]:
    """``ocr_images`` with further looks at pages that have low-confidence lines.

    The text detector can mangle a long line at one size and read it cleanly at
    another (on the test pages, a 16-point line failed at 100 dpi and above and
    read perfectly at 80 dpi; on dense pages all sizes read alike).  A page with
    a line below ``LOW_CONFIDENCE`` is read again at each of ``scales`` of its
    size, in turn while it still has such a line, and the surer reading of each
    overlapping line is kept.
    """
    import tempfile

    from PIL import Image

    reads = ocr_images(paths)
    weak = lambda read: any(line["score"] < LOW_CONFIDENCE for line in read["lines"])
    for scale in scales:
        again = [path for path, read in reads.items() if weak(read)]
        if not again:
            break
        with tempfile.TemporaryDirectory() as tmp:
            smaller = {}
            for path in again:
                with Image.open(path) as image:
                    target = Path(tmp) / (Path(path).stem + ".low.png")
                    image.resize((max(1, int(image.width * scale)), max(1, int(image.height * scale))), Image.LANCZOS).save(target)
                smaller[str(target)] = path
            for low_path, read in ocr_images(list(smaller)).items():
                original = smaller[low_path]
                reads[original] = {**merge_reads(reads[original], read), "second_look": True}
    return reads


# ---------------------------------------------------------------------------
# OCR text
# ---------------------------------------------------------------------------

def ocr_page(read: Dict[str, Any], chunk_chars: int, overlap: int) -> Tuple[str, List[Element], Dict[str, Any]]:
    """The OCR'd page as (text in reading order, passages, notes).  Tables are not recognised from OCR lines."""
    blocks = [{"bbox": tuple(line["bbox"]), "text": plain(line["text"])} for line in read["lines"] if plain(line["text"])]
    ordered, two_columns = reading_order(blocks, float(read["width"]))
    text = "\n".join(b["text"] for b in ordered)
    elements = [Element("text", piece, bbox=None, method="ocr") for piece in chunk(text, chunk_chars, overlap)]
    scores = [line["score"] for line in read["lines"]]
    notes = {"engine": read.get("engine", "rapidocr"), "lines": len(blocks), "two_columns": two_columns,
             "confidence": round(sum(scores) / len(scores), 3) if scores else 0.0,
             "low_confidence_lines": sum(1 for x in scores if x < LOW_CONFIDENCE)}
    return text, merge_short(elements, chunk_chars), notes


# ---------------------------------------------------------------------------
# Docling pages
# ---------------------------------------------------------------------------

def _collapse_spans(rows: List[List[str]]) -> List[List[str]]:
    """A cell that spans columns arrives repeated in each of them; a row of one repeated text is one cell."""
    out = []
    for row in rows:
        filled = [c for c in row if c]
        out.append([filled[0]] if len(row) > 1 and filled and len(set(filled)) == 1 and len(filled) == len(row) else list(row))
    return [r for r in out if any(c for c in r)]


def _near(box: Sequence[float], caption: Sequence[float], caption_usually: str) -> Optional[float]:
    """Distance of a caption from a table or figure box, with the usual side strongly preferred.

    Tables have their caption above, figures below ("above"/"below" is where the
    caption stands); a caption on the other side counts 40 points further away,
    so the caption of the next table never wins over the one above its own.
    """
    if not _x_overlap(tuple(box), tuple(caption), 2.0):
        return None
    caption_above, caption_below = box[1] - caption[3], caption[1] - box[3]
    found = []
    if -4 <= caption_above <= 70:
        found.append(max(caption_above, 0.0) + (0.0 if caption_usually == "above" else 40.0))
    if -4 <= caption_below <= 70:
        found.append(max(caption_below, 0.0) + (0.0 if caption_usually == "below" else 40.0))
    return min(found) if found else None


def merge_caption_items(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Captions with their continuation: {label, text, bbox, members}.

    Docling often emits "TABLE VII" and the rest of the caption as separate
    items, and other items can sit between them in reading order.  A text item
    continues a caption when it touches it from below (gap of at most 8 points)
    and is a Docling caption or, for a caption in capitals, set in capitals.
    """
    pool = [i for i in items if i["kind"] in ("caption", "text", "heading") and i.get("text")]
    consumed: set = set()
    captions = []
    for item in pool:
        label = caption_label(item["text"])
        if not label or id(item) in consumed:
            continue
        entry = {"label": label, "text": item["text"], "bbox": tuple(item["bbox"]), "members": [item]}
        shouting = _upper_ratio(item["text"]) >= 0.7
        grew = True
        while grew:
            grew = False
            for other in pool:
                if id(other) in consumed or any(other is m for m in entry["members"]) or caption_label(other["text"]):
                    continue
                gap = other["bbox"][1] - entry["bbox"][3]
                if gap < -2 or gap > 8 or not _x_overlap(tuple(other["bbox"]), entry["bbox"], 2.0):
                    continue
                if not (other["kind"] == "caption" or (shouting and _upper_ratio(other["text"]) >= 0.7)):
                    continue
                entry["members"].append(other)
                entry["text"] += " " + other["text"]
                entry["bbox"] = _union([entry["bbox"], tuple(other["bbox"])])
                consumed.add(id(other))
                grew = True
                break
        captions.append(entry)
    return captions


def docling_page(page: Dict[str, Any], text_layer: bool, chunk_chars: int, overlap: int, heading: str = "", section: int = 0
                 ) -> Tuple[str, List[Element], Dict[str, Any]]:
    """A page of the worker's ``convert`` output as (text, elements, notes), like ``pdf.read_page``."""
    items = page["items"]
    figures = [i for i in items if i["kind"] == "figure" and _area(tuple(i["bbox"])) >= MIN_FIGURE_AREA
               and min(i["bbox"][2] - i["bbox"][0], i["bbox"][3] - i["bbox"][1]) >= MIN_FIGURE_SIDE]
    tables = [i for i in items if i["kind"] == "table"]
    captions = merge_caption_items(items)
    index_of = {id(t): n for n, t in enumerate(tables + figures)}
    figure_ids = {id(f) for f in figures}
    pairs = []
    for index, target in enumerate(tables + figures):
        want = "table" if target["kind"] == "table" else "figure"
        for c, cap in enumerate(captions):
            if cap["label"].startswith(want):
                distance = _near(target["bbox"], cap["bbox"], "above" if want == "table" else "below")
                if distance is not None:
                    pairs.append((distance, index, c))
    pairs.sort()
    caption_of: Dict[int, Dict[str, Any]] = {}
    claimed: set = set()
    for _, index, c in pairs:
        if index not in caption_of and c not in claimed:
            caption_of[index] = captions[c]
            claimed.add(c)
    claimed_ids = {id(m) for c in claimed for m in captions[c]["members"]}
    inner_ids = {id(i) for fig in figures for i in items if i.get("text") and id(i) not in claimed_ids
                 and fig["bbox"][0] - 2 <= i["bbox"][0] and i["bbox"][2] <= fig["bbox"][2] + 2
                 and fig["bbox"][1] - 2 <= i["bbox"][1] and i["bbox"][3] <= fig["bbox"][3] + 2}

    elements: List[Element] = []
    page_text: List[str] = []
    table_count = fig_count = 0
    for item in items:
        kind = item["kind"]
        if kind == "furniture" or id(item) in claimed_ids or id(item) in inner_ids:
            continue
        if kind in ("text", "list", "footnote", "caption", "heading"):
            text = plain(item.get("text", ""))
            if not text:
                continue
            if kind == "heading":
                heading, section = text, section + 1
            page_text.append(text)
            label = caption_label(text) if kind == "caption" else ""
            for piece in chunk(text, chunk_chars, overlap):
                elements.append(Element("text", piece, heading=heading, bbox=tuple(item["bbox"]), label=label, method=DOCLING_PARSER, section=section))
        elif kind == "table":
            cap = caption_of.get(index_of[id(item)])
            caption = cap["text"] if cap else ""
            rows = _collapse_spans(item["rows"])
            if not rows:
                continue
            table_count += 1
            body = _markdown_rows(rows)
            for group in table_groups(body, max(chunk_chars * 2, 400)):
                elements.append(Element("table", "\n".join(t for t in (caption, group) if t), heading=heading, bbox=tuple(item["bbox"]),
                                        label=cap["label"] if cap else "", caption=caption, method="docling-grid", section=section))
            page_text.append("\n".join(t for t in (caption, "\n".join(body)) if t))
        elif kind == "figure" and id(item) in figure_ids:
            cap = caption_of.get(index_of[id(item)])
            caption = cap["text"] if cap else ""
            inner = plain(" ".join(i["text"] for i in items if id(i) in inner_ids and i.get("text")
                                   and item["bbox"][0] - 2 <= i["bbox"][0] and i["bbox"][2] <= item["bbox"][2] + 2
                                   and item["bbox"][1] - 2 <= i["bbox"][1] and i["bbox"][3] <= item["bbox"][3] + 2))
            fig_count += 1
            text = "\n".join(t for t in (caption, inner) if t)
            elements.append(Element("figure", text, heading=heading, bbox=tuple(item["bbox"]), label=cap["label"] if cap else "",
                                    caption=caption, inner_text=inner, method=DOCLING_PARSER, section=section, crop=tuple(item["bbox"])))
            page_text.append(text)
    notes = {
        "text_layer": text_layer, "two_columns": False, "figures": fig_count, "tables": table_count,
        "table_methods": ["docling-grid"] if table_count else [], "page_width": page["width"], "page_height": page["height"],
        "heading": heading, "section": section, "image_only": not text_layer and not page_text,
    }
    return "\n".join(page_text), merge_short(drop_lonely_headings(elements), chunk_chars), notes
