"""A PDF page as elements: text in reading order, tables, and figures with their captions.

Built on PyMuPDF only (no model, no OCR).  What it relies on:

* A **caption** is a text block that opens "Fig. 3", "Figure 3", "Table II" and
  so on.  A figure caption owns the graphics (pictures, drawn charts) next to
  it, a table caption the table next to it.  That is how pieces are told apart
  when a page holds a drawn chart, a table without cell lines and a two-column
  text; PyMuPDF's own table finder reports flowchart boxes as tables and
  misses tables drawn with rules only.
* Graphics are clustered (pieces within 36 points belong together) and the
  cluster nearest a figure caption is that figure.  Drawn shapes that cross a
  caption are ignored (charts use clipped pattern tiles that reach past the
  figure).  The words inside the figure (axis labels, legend) stay with it.
* A table is a table PyMuPDF found by its cell lines, kept when it is not part
  of a figure and has at least two rows and columns; or, for a table caption
  with no such table, the words below the caption rebuilt into rows and cells
  from their positions.  Which of the two it was is recorded in ``method``.
* Text is read left column before right column between full-width blocks.

Everything is a heuristic and is reported as such: ``method`` says how an
element was found, and a page with no text is reported, not guessed at.
"""

from __future__ import annotations

import statistics
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .elements import (BBox, Element, caption_label, chunk, drop_lonely_headings, heading_like, lines, merge_short, plain,
                       table_groups)

PARSER_VERSION = "pdf-elements-1"
CLUSTER_GAP = 36.0  # points
MIN_FIGURE_AREA = 2500.0
MIN_FIGURE_SIDE = 28.0


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

def _area(b: BBox) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _union(boxes: Sequence[BBox]) -> BBox:
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))


def _intersection(a: BBox, b: BBox) -> float:
    return _area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def _center(b: BBox) -> Tuple[float, float]:
    return (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0


def _x_overlap(a: BBox, b: BBox, slack: float = 2.0) -> bool:
    return a[0] < b[2] + slack and b[0] < a[2] + slack


def _x_share(a: BBox, b: BBox) -> float:
    """Width the two boxes have in common (0 when they only touch)."""
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0]))


def _inside(inner: BBox, outer: BBox, slack: float = 0.0) -> bool:
    return (inner[0] >= outer[0] - slack and inner[1] >= outer[1] - slack
            and inner[2] <= outer[2] + slack and inner[3] <= outer[3] + slack)


def _expand(b: BBox, by: float) -> BBox:
    return (b[0] - by, b[1] - by, b[2] + by, b[3] + by)


def _clip(b: BBox, page: BBox) -> Optional[BBox]:
    out = (max(b[0], page[0]), max(b[1], page[1]), min(b[2], page[2]), min(b[3], page[3]))
    return out if out[2] > out[0] and out[3] > out[1] else None


def _gap(a: BBox, b: BBox) -> float:
    """Distance between two boxes (0 when they touch or overlap)."""
    dx = max(0.0, max(a[0], b[0]) - min(a[2], b[2]))
    dy = max(0.0, max(a[1], b[1]) - min(a[3], b[3]))
    return max(dx, dy)


def reading_order(blocks: List[Dict[str, Any]], width: float) -> Tuple[List[Dict[str, Any]], bool]:
    """Blocks in reading order: bands between full-width blocks, left column before right."""
    mid, slack = width / 2.0, width * 0.02

    def side(block: Dict[str, Any]) -> str:
        x0, _, x1, _ = block["bbox"]
        if x1 <= mid + slack:
            return "L"
        if x0 >= mid - slack:
            return "R"
        return "F"

    ordered: List[Dict[str, Any]] = []
    band: List[Dict[str, Any]] = []
    two_columns = False

    def flush() -> None:
        nonlocal two_columns
        left = sorted((b for b in band if side(b) == "L"), key=lambda b: b["bbox"][1])
        right = sorted((b for b in band if side(b) == "R"), key=lambda b: b["bbox"][1])
        if left and right:
            two_columns = True
        ordered.extend(left + right)
        band.clear()

    for block in sorted(blocks, key=lambda b: (b["bbox"][1], b["bbox"][0])):
        if side(block) == "F":
            flush()
            ordered.append(block)
        else:
            band.append(block)
    flush()
    return ordered, two_columns


# ---------------------------------------------------------------------------
# Graphics and figures
# ---------------------------------------------------------------------------

def _cluster(boxes: List[BBox], gap: float) -> List[Tuple[BBox, int]]:
    """Boxes joined when they are within ``gap`` of each other; each group as (union, members)."""
    groups: List[List[BBox]] = []
    for box in sorted(boxes, key=lambda b: (b[1], b[0])):
        touching = [g for g in groups if any(_gap(box, member) <= gap for member in g)]
        merged = [box]
        for group in touching:
            merged.extend(group)
            groups.remove(group)
        groups.append(merged)
    return [(_union(g), len(g)) for g in groups]


def page_graphics(page: Any, text_blocks: List[Dict[str, Any]], captions: List[Dict[str, Any]]) -> List[BBox]:
    """Pictures and drawn shapes of the page, without page-sized backgrounds and shapes that cross a caption."""
    rect = page.rect
    bounds = (float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1))
    page_area = _area(bounds)
    boxes: List[BBox] = []
    for block in page.get_text("blocks"):
        if len(block) > 6 and block[6] == 1:
            boxes.append((float(block[0]), float(block[1]), float(block[2]), float(block[3])))
    try:
        boxes.extend(tuple(float(v) for v in info["bbox"]) for info in page.get_image_info())  # type: ignore[misc]
    except Exception:
        pass
    try:
        boxes.extend(tuple(float(v) for v in d["rect"]) for d in page.get_drawings())  # type: ignore[misc]
    except Exception:
        pass
    out: List[BBox] = []
    caption_boxes = [c["bbox"] for c in captions]
    for box in boxes:
        clipped = _clip(box, bounds)
        if clipped is None or _area(clipped) > 0.85 * page_area:
            continue
        if any(_intersection(clipped, c) > min(0.2 * _area(c), 0.3 * _area(clipped)) for c in caption_boxes):
            continue  # a shape that covers a caption is a clipped tile or a background, not part of the figure
        out.append(clipped)
    return out


def figure_regions(page_bounds: BBox, graphics: List[BBox], captions: List[Dict[str, Any]],
                   text_blocks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Figures: each figure caption with the cluster of graphics nearest to it, plus uncaptioned large pictures."""
    clusters = [(box, n) for box, n in _cluster(graphics, CLUSTER_GAP)
                if _area(box) >= MIN_FIGURE_AREA and min(box[2] - box[0], box[3] - box[1]) >= MIN_FIGURE_SIDE]
    pairs = []
    for ci, cap in enumerate(c for c in captions if c["kind"] == "figure"):
        span_box = cap["bbox"]
        for cj, (box, _) in enumerate(clusters):
            if not _x_overlap(box, _expand(span_box, 12)):
                continue
            above = span_box[1] - box[3]  # figure above the caption
            below = box[1] - span_box[3]  # figure below the caption
            if -4 <= above <= 70:
                pairs.append((max(above, 0.0), ci, cj, "above", cap))
            elif -4 <= below <= 70:
                pairs.append((max(below, 0.0) + 8.0, ci, cj, "below", cap))  # figures usually sit above their caption
    pairs.sort(key=lambda p: p[0])
    used_caps, used_clusters, regions = set(), set(), []
    for _, ci, cj, side, cap in pairs:
        if ci in used_caps or cj in used_clusters:
            continue
        used_caps.add(ci)
        used_clusters.add(cj)
        box, n = clusters[cj]
        regions.append({"bbox": box, "caption": cap, "members": n, "method": "caption+graphics"})
    for cj, (box, n) in enumerate(clusters):
        if cj in used_clusters:
            continue
        page_area = _area(page_bounds)
        is_picture = n <= 3 and _area(box) >= 0.06 * page_area
        is_drawing = n >= 12 and _area(box) >= 0.08 * page_area
        if is_picture or is_drawing:
            regions.append({"bbox": box, "caption": None, "members": n, "method": "graphics"})
    # words inside or right around a figure (axis labels, legend) belong to it
    for region in regions:
        grown = _expand(region["bbox"], 14)
        inner = [b for b in text_blocks
                 if not b.get("caption") and (_inside(b["bbox"], region["bbox"], 2) or
                                              (_inside(b["bbox"], grown) and len(b["text"].split()) <= 16))]
        region["inner"] = inner
        region["bbox"] = _clip(_union([region["bbox"]] + [b["bbox"] for b in inner]), page_bounds) or region["bbox"]
    return regions


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

def column_span(caption: BBox, bounds: BBox) -> Tuple[float, float]:
    """x-range of the column a caption sits in: the whole page for a wide or centred caption, else its half."""
    width = bounds[2] - bounds[0]
    mid = bounds[0] + width / 2.0
    centre = (caption[0] + caption[2]) / 2.0
    if caption[2] - caption[0] >= 0.6 * width or abs(centre - mid) <= 0.08 * width:
        return bounds[0], bounds[2]
    return (bounds[0], mid) if centre < mid else (mid, bounds[2])


def _upper_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    return sum(c.isupper() for c in letters) / len(letters) if letters else 0.0


def merge_caption_blocks(text_blocks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Blocks that continue a caption are folded into it.

    A long caption comes from the PDF as several blocks one under the other.  A
    block continues the caption above it when it touches it (gap of at most 8
    points), starts at about the same left edge and is set in the same case
    (captions in capitals continue in capitals).
    """
    ordered = sorted(text_blocks, key=lambda b: (b["bbox"][1], b["bbox"][0]))
    consumed: set = set()
    for cap in [b for b in ordered if b["caption"]]:
        shouting = _upper_ratio(cap["text"]) >= 0.7
        tail = cap
        for block in ordered:
            if id(block) in consumed or block is cap or block["caption"]:
                continue
            gap = block["bbox"][1] - tail["bbox"][3]
            if (gap < -2 or gap > 8 or abs(block["bbox"][0] - cap["bbox"][0]) > 40
                    or not _x_overlap(block["bbox"], cap["bbox"])):
                continue
            if not shouting or _upper_ratio(block["text"]) < 0.7:
                break
            consumed.add(id(block))
            cap["text"] += " " + block["text"]
            cap["bbox"] = _union([cap["bbox"], block["bbox"]])
            tail = block
    return [b for b in text_blocks if id(b) not in consumed]


def _is_paragraph(block: Dict[str, Any]) -> bool:
    """Running text: long, with long physical lines (the body of a table comes as many short ones)."""
    raw = block.get("raw") or block["text"]
    line_count = max(1, len([ln for ln in raw.splitlines() if ln.strip()]))
    return len(block["text"]) > 150 and len(block["text"]) / line_count >= 35


def _markdown_rows(rows: List[List[str]]) -> List[str]:
    width = max(len(r) for r in rows)
    out = []
    for row in rows:
        cells = list(row) + [""] * (width - len(row))
        out.append("| " + " | ".join(plain(c) for c in cells) + " |")
    return out


def words_table(page: Any, region: BBox, skip: Sequence[BBox] = ()) -> Optional[Tuple[str, List[List[str]], BBox]]:
    """(caption continuation, rows of cells, extent of the rows) rebuilt from word positions in ``region``.

    For tables drawn with rules only.  A caption that wraps onto further lines
    arrives as one-cell rows before the table; it is returned separately.
    """
    words = [w for w in page.get_text("words", clip=region)
             if not any(_inside((w[0], w[1], w[2], w[3]), s, 1.5) for s in skip)]
    if len(words) < 6:
        return None
    heights = [w[3] - w[1] for w in words]
    row_tol = 0.55 * statistics.median(heights)
    rows: List[Dict[str, Any]] = []
    for w in sorted(words, key=lambda w: ((w[1] + w[3]) / 2, w[0])):
        mid = (w[1] + w[3]) / 2
        if rows and abs(mid - statistics.fmean(rows[-1]["ys"])) <= row_tol:
            rows[-1]["ys"].append(mid)
            rows[-1]["words"].append((w[0], w[2], w[4]))
            rows[-1]["box"] = _union([rows[-1]["box"], (w[0], w[1], w[2], w[3])])
        else:
            rows.append({"ys": [mid], "words": [(w[0], w[2], w[4])], "box": (w[0], w[1], w[2], w[3])})
    char_widths = [(w[2] - w[0]) / max(1, len(w[4])) for w in words]
    gap = max(4.5, 1.4 * statistics.median(char_widths))
    table: List[List[str]] = []
    for row in rows:
        cells: List[List[str]] = []
        last_end = None
        for x0, x1, text in sorted(row["words"]):
            if last_end is not None and x0 - last_end <= gap:
                cells[-1].append(text)
            else:
                cells.append([text])
            last_end = x1
        table.append([" ".join(c) for c in cells])
    boxes = [row["box"] for row in rows]
    continuation = 0
    while (continuation < len(table) and len(table[continuation]) == 1
           and (len(table[continuation][0]) > 20 or _upper_ratio(table[continuation][0]) >= 0.7)):
        continuation += 1  # a caption that wraps onto further lines
    rest = table[continuation:]
    last_cells = max((i for i, r in enumerate(rest) if len(r) >= 2), default=-1)
    end = last_cells + 1
    while end < len(rest) and len(rest[end]) == 1 and len(rest[end][0]) <= 25:
        end += 1  # a short one-cell row right under the table (a total, a note)
    rest = rest[:end]  # running text below the table is not part of it
    if len(rest) < 3:
        return None
    multi = sum(1 for r in rest if len(r) >= 2)
    if multi < 0.6 * len(rest):
        return None
    extent = _union(boxes[continuation:continuation + len(rest)])
    return " ".join(r[0] for r in table[:continuation]), rest, extent


def structured_tables(page: Any, regions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Tables PyMuPDF finds by cell lines, minus those inside a figure."""
    try:
        found = page.find_tables().tables
    except Exception:
        return []
    out = []
    for table in found:
        bbox = tuple(float(v) for v in table.bbox)
        if any(_intersection(bbox, r["bbox"]) >= 0.5 * _area(bbox) for r in regions):
            continue  # flowchart boxes and chart legends are not tables
        rows = [[(c or "") for c in row] for row in table.extract()]
        if len(rows) < 2 or table.col_count < 2:
            continue
        filled = sum(1 for row in rows for cell in row if cell and str(cell).strip())
        if filled < 0.3 * len(rows) * table.col_count:
            continue
        markdown = "\n".join(_markdown_rows([[plain(c) for c in row] for row in rows if any(c and str(c).strip() for c in row)]))
        if markdown:
            out.append({"bbox": bbox, "markdown": markdown, "method": "lines"})
    return out


# ---------------------------------------------------------------------------
# A page
# ---------------------------------------------------------------------------

def read_page(page: Any, chunk_chars: int, overlap: int, heading: str = "", section: int = 0
              ) -> Tuple[str, List[Element], Dict[str, Any]]:
    """The page's text in reading order, its elements, and notes about the page.

    ``heading`` and ``section`` carry the heading in force at the top of the
    page; the notes return the ones in force at its end.
    """
    rect = page.rect
    bounds = (float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1))
    width = bounds[2] - bounds[0]
    text_blocks = [
        {"bbox": tuple(float(v) for v in b[:4]), "text": plain(b[4]), "raw": str(b[4])}
        for b in page.get_text("blocks") if len(b) > 6 and b[6] == 0 and str(b[4]).strip()
    ]
    for block in text_blocks:
        block["label"] = caption_label(block["text"])
        block["caption"] = bool(block["label"])
        block["kind"] = block["label"].split(" ")[0] if block["label"] else ""
    text_blocks = merge_caption_blocks(text_blocks)
    captions = [b for b in text_blocks if b["caption"]]

    graphics = page_graphics(page, text_blocks, captions)
    figures = figure_regions(bounds, graphics, captions, text_blocks)
    used_captions = {id(f["caption"]) for f in figures if f["caption"] is not None}
    inner_ids = {id(b) for f in figures for b in f["inner"]}

    tables = structured_tables(page, figures)
    table_captions = [c for c in captions if c["kind"] == "table"]
    taken: set = set()
    for table in tables:
        best = None
        for cap in table_captions:
            if id(cap) in taken or not _x_overlap(cap["bbox"], table["bbox"]):
                continue
            above, below = table["bbox"][1] - cap["bbox"][3], cap["bbox"][1] - table["bbox"][3]
            distance = above if -4 <= above <= 70 else (below + 10 if -4 <= below <= 40 else None)
            if distance is not None and (best is None or distance < best[0]):
                best = (distance, cap)
        if best:
            taken.add(id(best[1]))
            table["caption"] = best[1]
    # a table caption with no table found by lines: rebuild the table from the words below it
    for cap in table_captions:
        if id(cap) in taken:
            continue
        x0, x1 = column_span(cap["bbox"], bounds)
        floor = bounds[3]
        for fig in figures:  # a figure below the caption ends the table
            if fig["bbox"][1] > cap["bbox"][3] and _x_share(fig["bbox"], (x0, 0, x1, 0)) >= 20:
                floor = min(floor, fig["bbox"][1] - 1)
        for other in text_blocks:
            if other is cap or other["bbox"][1] <= cap["bbox"][3] or _x_share(other["bbox"], (x0, 0, x1, 0)) < 20:
                continue
            if other["caption"] or (_is_paragraph(other) and abs(other["bbox"][0] - cap["bbox"][0]) < 40):
                floor = min(floor, other["bbox"][1])
        region = (x0, cap["bbox"][3] + 1, x1, floor)
        if region[3] - region[1] < 20:
            continue
        rows = words_table(page, region, skip=[c["bbox"] for c in captions] + [f["bbox"] for f in figures])
        if rows:
            continuation, rows, extent = rows
            if continuation:
                cap = dict(cap, text=cap["text"] + " " + continuation)
            tables.append({"bbox": extent, "markdown": "\n".join(_markdown_rows(rows)), "method": "words", "caption": cap})
            taken.add(id(cap))
    table_boxes = [t["bbox"] for t in tables]
    table_text_ids = {id(b) for b in text_blocks if not b["caption"] and any(_inside(b["bbox"], tb, 2) for tb in table_boxes)}
    taken_captions = used_captions | {id(t["caption"]) for t in tables if t.get("caption")}

    items: List[Dict[str, Any]] = []
    for block in text_blocks:
        if id(block) in inner_ids or id(block) in table_text_ids or id(block) in taken_captions:
            continue
        items.append({"kind": "text", "bbox": block["bbox"], "text": block["text"]})
    for fig in figures:
        items.append({"kind": "figure", "bbox": fig["bbox"], "fig": fig})
    for table in tables:
        items.append({"kind": "table", "bbox": table["bbox"], "table": table})
    ordered, two_columns = reading_order(items, width)

    elements: List[Element] = []
    page_text: List[str] = []
    for item in ordered:
        if item["kind"] == "text":
            if heading_like(item["text"]):
                heading = item["text"]
                section += 1
            page_text.append(item["text"])
            for piece in chunk(item["text"], chunk_chars, overlap):
                elements.append(Element("text", piece, heading=heading, bbox=item["bbox"], method="blocks", section=section))
        elif item["kind"] == "figure":
            fig = item["fig"]
            cap = fig["caption"]
            caption = cap["text"] if cap else ""
            inner = plain(" ".join(b["text"] for b in sorted(fig["inner"], key=lambda b: (round(b["bbox"][1]), b["bbox"][0]))))
            text = "\n".join(t for t in (caption, inner) if t)
            elements.append(Element("figure", text, heading=heading, bbox=item["bbox"], label=cap["label"] if cap else "",
                                    caption=caption, inner_text=inner, method=fig["method"], section=section, crop=item["bbox"]))
            page_text.append(text)
        else:
            table = item["table"]
            cap = table.get("caption")
            caption = cap["text"] if cap else ""
            body_rows = table["markdown"].splitlines()
            for group in table_groups(body_rows, max(chunk_chars * 2, 400)):
                elements.append(Element("table", "\n".join(t for t in (caption, group) if t), heading=heading, bbox=item["bbox"],
                                        label=cap["label"] if cap else "", caption=caption, method=table["method"], section=section))
            page_text.append("\n".join(t for t in (caption, table["markdown"]) if t))
    for cap in captions:  # captions that belong to nothing found stay as text
        if id(cap) not in taken_captions:
            page_text.append(cap["text"])
            for piece in chunk(cap["text"], chunk_chars, overlap):
                elements.append(Element("text", piece, heading=heading, bbox=cap["bbox"], label=cap["label"], method="blocks", section=section))
    notes = {
        "text_layer": sum(len(b["text"]) for b in text_blocks) >= 20,
        "two_columns": two_columns,
        "figures": len(figures), "tables": len(tables), "table_methods": sorted({t["method"] for t in tables}),
        "page_width": width, "page_height": bounds[3] - bounds[1], "heading": heading, "section": section,
        "image_only": not text_blocks and bool(page.get_image_info()),
    }
    return "\n".join(page_text), merge_short(drop_lonely_headings(elements), chunk_chars), notes


def document_kind(notes: Sequence[Dict[str, Any]]) -> str:
    """born_digital, scanned (no page has text) or mixed, from the per-page notes."""
    if not notes:
        return "empty"
    with_text = sum(1 for n in notes if n["text_layer"])
    if with_text == len(notes):
        return "born_digital"
    return "scanned" if with_text == 0 else "mixed"
