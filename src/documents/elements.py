"""Elements of a document and the text rules that cut markdown or plain text into them.

An element is a table (with its header rows), a figure (with its caption and
the words inside it) or a passage of text, together with the heading above it.
Nothing here reads files; the PDF reader is in ``pdf.py``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

BBox = Tuple[float, float, float, float]


@dataclass
class Element:
    """A table, a figure or a passage of a page or document, with the heading above it."""

    kind: str  # "table", "figure" or "text"
    text: str
    heading: str = ""
    bbox: Optional[BBox] = None
    label: str = ""  # "figure 3", "table 1": how the document refers to it
    caption: str = ""
    inner_text: str = ""  # words inside a figure (axis labels, legend)
    method: str = ""  # how it was found: "lines", "words", "markdown", "caption+graphics", ...
    section: int = 0  # index of the heading above it within the document
    crop: Optional[BBox] = None  # region of the page to cut out as an image (figures)
    extra: Dict[str, Any] = field(default_factory=dict)


_HAS_LETTER = re.compile(r"[^\W\d_]", re.UNICODE)
_TOKEN_SPLIT = re.compile(r"\s+")


def plain(text: str) -> str:
    return " ".join(str(text or "").split())


def lines(text: str) -> str:
    """Whitespace tidied within lines; line breaks (table rows, paragraphs) kept."""
    return "\n".join(" ".join(line.split()) for line in str(text or "").splitlines() if line.strip())


def chunk(text: str, size: int, overlap: int) -> List[str]:
    """Passages of about ``size`` characters, cut at sentence or word ends."""
    text = plain(text)
    if not text:
        return []
    if len(text) <= size:
        return [text]
    pieces, start = [], 0
    while start < len(text):
        end = min(len(text), start + size)
        if end < len(text):
            window = text[start:end]
            cut = max(window.rfind(". "), window.rfind("? "), window.rfind("! "))
            if cut < size * 0.5:
                cut = window.rfind(" ")
            if cut > size * 0.3:
                end = start + cut + 1
        pieces.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
        # do not begin a passage in the middle of a word
        while start < len(text) and start > 0 and text[start - 1] != " ":
            start += 1
    return [p for p in pieces if p]


def heading_like(line: str) -> bool:
    """A short line that names what follows: a markdown heading or a title-like line."""
    s = line.strip()
    if s.startswith("#"):
        return True
    return (
        len(s) <= 100 and len(s.split()) <= 12 and bool(_HAS_LETTER.search(s))
        and not s.endswith((".", ",", ";", ":")) and not s.startswith("|")
    )


_FIGURE_CELL = re.compile(r"[$€£(\-−]*\s*\d[\d,.\s]*\s*%?\)?\s*[a-zA-Z]{0,3}")
_YEAR = re.compile(r"(19|20)\d\d")


def _data_row(row: str) -> bool:
    """A table row that holds a figure (an amount, a percentage), not only labels or years."""
    cells = [c.strip() for c in row.strip().strip("|").split("|")]
    values = cells[1:] if len(cells) > 1 else cells
    return any(c and _FIGURE_CELL.fullmatch(c) and not _YEAR.fullmatch(c) for c in values)


def table_groups(rows: Sequence[str], max_chars: int) -> List[str]:
    """A table as row groups of about ``max_chars``; every group after the first repeats the header.

    The header is the (at most three) rows just before the first row that
    holds a figure; anything above it is kept in the first group only.
    """
    rows = [r for r in rows if r.strip()]
    if not rows:
        return []
    first_data = next((i for i, row in enumerate(rows) if _data_row(row)), len(rows))
    header = list(rows[max(0, first_data - 3):first_data])
    groups, current = [], list(rows[:first_data])
    size = sum(len(r) + 1 for r in current)
    for row in rows[first_data:]:
        if len(current) > len(header) and size + len(row) + 1 > max_chars:
            groups.append("\n".join(current))
            current = list(header)
            size = sum(len(r) + 1 for r in current)
        current.append(row)
        size += len(row) + 1
    if current:
        groups.append("\n".join(current))
    return groups


def merge_short(elements: List[Element], chunk_chars: int) -> List[Element]:
    """Adjacent passages joined while they fit in one passage (short label lines are not items of their own)."""
    merged: List[Element] = []
    for element in elements:
        last = merged[-1] if merged else None
        if (last is not None and last.kind == element.kind == "text" and last.section == element.section
                and len(last.text) + 1 + len(element.text) <= chunk_chars):
            bbox = None
            if last.bbox and element.bbox:
                bbox = (min(last.bbox[0], element.bbox[0]), min(last.bbox[1], element.bbox[1]),
                        max(last.bbox[2], element.bbox[2]), max(last.bbox[3], element.bbox[3]))
            merged[-1] = Element("text", last.text + "\n" + element.text, last.heading or element.heading, bbox,
                                 method=last.method, section=last.section)
        else:
            merged.append(element)
    return merged


def drop_lonely_headings(elements: List[Element]) -> List[Element]:
    """A heading that stands alone before a table or figure labels it (``heading``); it is not a passage."""
    kept = []
    for i, element in enumerate(elements):
        following = elements[i + 1] if i + 1 < len(elements) else None
        if (element.kind == "text" and element.heading and plain(element.text) == plain(element.heading)
                and following is not None and following.kind != "text" and following.section == element.section):
            continue
        kept.append(element)
    return kept


def markdown_elements(text: str, chunk_chars: int, overlap: int) -> List[Element]:
    """Tables (markdown pipe rows) and passages of a page's or document's text."""
    elements: List[Element] = []
    heading = ""
    section = 0
    paragraph: List[str] = []
    table: List[str] = []

    def flush_paragraph() -> None:
        if paragraph:
            for piece in chunk(" ".join(paragraph), chunk_chars, overlap):
                elements.append(Element("text", piece, heading=heading, method="markdown", section=section))
            paragraph.clear()

    def flush_table() -> None:
        if table:
            for group in table_groups(table, max(chunk_chars * 2, 400)):
                elements.append(Element("table", group, heading=heading, method="markdown", section=section))
            table.clear()

    for raw in str(text or "").splitlines():
        line = " ".join(raw.split())
        if not line:
            flush_paragraph()
            continue
        if line.startswith("|"):
            flush_paragraph()
            table.append(line)
            continue
        flush_table()
        if heading_like(line):
            flush_paragraph()
            heading = line.lstrip("#").strip()
            section += 1
        paragraph.append(line)
    flush_paragraph()
    flush_table()
    return merge_short(drop_lonely_headings(elements), chunk_chars)


# ---------------------------------------------------------------------------
# How a document refers to its figures and tables
# ---------------------------------------------------------------------------

_ROMAN = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100}
_CAPTION = re.compile(
    r"^\s*(?P<kind>fig(?:ure|\.)?|table|exhibit|chart|scheme|diagram)\s*\.?\s*"
    r"(?P<num>\d+(?:\.\d+)?|[ivxlc]+)\b(?P<after>\s*[.:\-–—)])?",
    re.IGNORECASE,
)
_MENTION = re.compile(r"\b(?P<kind>(?i:fig(?:ure)?s?\.?|table))s?\s*(?P<num>\d+(?:\.\d+)?|[IVXL]+)\b")


def _number(token: str) -> str:
    token = token.strip().lower()
    if token.isdigit() or "." in token:
        return token
    total, previous = 0, 0
    for ch in reversed(token):
        value = _ROMAN.get(ch, 0)
        total += -value if value < previous else value
        previous = max(previous, value)
    return str(total)


def _kind(word: str) -> str:
    return "table" if word.lower().startswith("table") else "figure"


def caption_label(text: str) -> str:
    """"figure 3" for a block that opens like "Fig. 3. What protection costs", else ""."""
    match = _CAPTION.match(text or "")
    if not match:
        return ""
    # "Table II turns these results into ..." is a sentence; a caption is "Table 2: ...", "Fig. 3. ..." or "TABLE II ..."
    if not match.group("after") and not match.group("kind").isupper():
        return ""
    return f"{_kind(match.group('kind'))} {_number(match.group('num'))}"


def mentioned_labels(text: str) -> List[str]:
    """Labels of the figures and tables a passage refers to ("see Fig. 3 and Table II")."""
    out: List[str] = []
    for match in _MENTION.finditer(text or ""):
        label = f"{_kind(match.group('kind'))} {_number(match.group('num'))}"
        if label not in out:
            out.append(label)
    return out
