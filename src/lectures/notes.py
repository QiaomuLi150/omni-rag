"""Typed lecture notes (PDF) into sections.

A heading is a line set noticeably larger than the body text of the document (the notes of OCW 6.006 use 14.3 pt headings over
12 pt body, and a 17.2 pt title).  The first very large line is the document title, not a section.  Running page headers
("Lecture 15: Recursive Algorithms" at the top of every page) and bare page numbers are dropped.  A section's body is every
line after its heading up to the next heading, across pages; the section is placed on the page of its heading.  With no
heading found a page becomes one section ("Page n").  Pure PyMuPDF; no model.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:                                     # the current import name; older installs only have ``fitz``
    import pymupdf as _mupdf
except Exception:                        # pragma: no cover
    import fitz as _mupdf

from .schema import Kind, Unit, notes_position, unit_id

NOTICE_RE = re.compile(r"ocw\.mit\.edu/terms|for information about citing these materials", re.I)
HEADER_BAND = 85.0                       # points from the top of a page: running headers live here
HEADING_RATIO = 1.12                     # a heading is at least this much larger than the body font
TITLE_RATIO = 1.35


@dataclass
class Section:
    title: str
    text: str
    page: int
    ordinal: int
    level: int = 1
    pages: List[int] = field(default_factory=list)


def clean_text(text: str) -> str:
    """Whitespace collapsed, and NFKC folding the typographic ligatures of TeX output (fi, fl, ff, ffi) back into letters: "\ufb01rst" must be searchable as "first"."""
    return unicodedata.normalize("NFKC", re.sub(r"\s+", " ", text).strip())


def _lines(page) -> List[Tuple[float, float, float, str, bool]]:
    """(y, x, size, text, bold) of every text line of a page in reading order (top to bottom, then left to right)."""
    out = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            spans = [s for s in line["spans"] if s["text"].strip()]
            if not spans:
                continue
            # whitespace-only spans carry the word gaps in these PDFs, so they stay in the text (not in the size/font votes)
            text = clean_text("".join(s["text"] for s in line["spans"]))
            size = max(s["size"] for s in spans)
            bold = any(s["flags"] & 16 for s in spans) or "Medi" in spans[0]["font"] or "Bold" in spans[0]["font"]
            out.append((line["bbox"][1], line["bbox"][0], size, text, bold))
    out.sort(key=lambda t: (round(t[0] / 3.0), t[1]))
    return out


def parse_notes_pdf(path: Path) -> Tuple[Optional[str], List[Section]]:
    """(document title, sections)."""
    doc = _mupdf.open(str(path))
    pages = [_lines(p) for p in doc]
    # the closing page of OCW notes is the citation / Terms of Use notice, not lecture content: it is recorded by the licence audit, never indexed
    notice_pages = {n for n, lines in enumerate(pages) if len(lines) <= 8 and NOTICE_RE.search(" ".join(t for _, _, _, t, _ in lines))}
    pages = [[] if n in notice_pages else lines for n, lines in enumerate(pages)]
    sizes: Dict[float, int] = {}
    for lines in pages:
        for _, _, size, text, _ in lines:
            sizes[round(size, 1)] = sizes.get(round(size, 1), 0) + len(text)
    body = max(sizes, key=sizes.get) if sizes else 12.0
    running = _running_headers(pages)
    title: Optional[str] = None
    sections: List[Section] = []
    current: Optional[Section] = None
    ordinals: Dict[int, int] = {}
    for pno, lines in enumerate(pages, start=1):
        for y, x, size, text, bold in lines:
            if (y < HEADER_BAND and (text in running or re.fullmatch(r"\d{1,3}", text))) or re.fullmatch(r"\d{1,3}", text) and y > 700:
                continue
            if size >= body * TITLE_RATIO and title is None and not sections:
                title = text
                continue
            if size >= body * HEADING_RATIO and (bold or size >= body * 1.2) and len(text) <= 110:
                ordinals[pno] = ordinals.get(pno, 0) + 1
                current = Section(text, "", pno, ordinals[pno], 1 if size >= body * 1.3 else 2, [pno])
                sections.append(current)
                continue
            if current is None:
                continue
            current.text = f"{current.text}\n{text}" if current.text else text
            if pno not in current.pages:
                current.pages.append(pno)
    if not sections:
        for pno, lines in enumerate(pages, start=1):
            body_text = "\n".join(t for y, _, _, t, _ in lines if not (y < HEADER_BAND and t in running))
            if body_text.strip():
                sections.append(Section(f"Page {pno}", body_text, pno, 1, 1, [pno]))
    for s in sections:
        s.text = re.sub(r"[ \t]+", " ", s.text).strip()
    return title, [s for s in sections if s.text or s.title]


def _running_headers(pages: Sequence[Sequence[Tuple[float, float, float, str, bool]]]) -> set:
    """Texts that sit in the header band of at least half of the pages."""
    counts: Dict[str, int] = {}
    for lines in pages:
        for y, _, _, text, _ in lines:
            if y < HEADER_BAND:
                counts[text] = counts.get(text, 0) + 1
    need = max(2, len(pages) // 2)
    return {t for t, n in counts.items() if n >= need and len(pages) > 1}


def section_units(sections: Sequence[Section], lecture_id: str, course_id: str, acl_scope: str, asset_ids: Sequence[str], license_keys: Sequence[str],
                  language: str = "en") -> List[Unit]:
    units: List[Unit] = []
    for s in sections:
        if not s.text.strip():
            continue                       # a heading with no body (a divider) is not evidence
        units.append(Unit(
            item_id=unit_id(lecture_id, Kind.NOTES_SECTION, notes_position(s.page, s.ordinal)), kind=Kind.NOTES_SECTION, course_id=course_id,
            lecture_id=lecture_id, source_id=lecture_id, text=s.text, section_title=s.title, page_number=s.page, asset_ids=list(asset_ids),
            license_keys=list(license_keys), acl_scope=acl_scope, language=language,
            provenance={"parser": "notes.pdf/3", "pages": s.pages, "level": s.level}))
    return units
