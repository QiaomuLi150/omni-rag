"""Typed notes into sections, on a small generated PDF."""

import pymupdf
import pytest

from src.lectures import notes as nt
from src.lectures.schema import Kind


def _pdf(path, pages):
    doc = pymupdf.open()
    for header, items in pages:
        page = doc.new_page()
        page.insert_text((72, 70), header, fontsize=12, fontname="helv")
        y = 110
        for size, bold, text in items:
            page.insert_text((72, y), text, fontsize=size, fontname="hebo" if bold else "helv")
            y += size * 1.6
    doc.save(str(path))
    doc.close()


def test_headings_title_and_bodies_are_found_and_running_headers_dropped(tmp_path):
    p = tmp_path / "notes.pdf"
    _pdf(p, [("Lecture 3: Hashing", [(18, True, "Lecture 3: Hashing"), (14, True, "Review of sets"), (12, False, "A set holds keys."), (12, False, "Operations are find and insert."),
                                     (14, True, "Hash functions"), (12, False, "Map keys to small integers.")]),
             ("Lecture 3: Hashing", [(12, False, "Collisions are resolved by chaining."), (14, True, "Open addressing"), (12, False, "Probe until an empty slot.")])])
    title, sections = nt.parse_notes_pdf(p)
    assert title == "Lecture 3: Hashing"
    assert [s.title for s in sections] == ["Review of sets", "Hash functions", "Open addressing"]
    assert "find and insert" in sections[0].text and "Lecture 3: Hashing" not in " ".join(s.text for s in sections), "running header dropped"
    assert "chaining" in sections[1].text and sections[1].pages == [1, 2], "a section continues across the page break"
    assert [s.page for s in sections] == [1, 1, 2]


def test_a_document_without_headings_becomes_one_section_per_page(tmp_path):
    p = tmp_path / "plain.pdf"
    _pdf(p, [("Header", [(12, False, "just some body text")]), ("Header", [(12, False, "more body text")])])
    _, sections = nt.parse_notes_pdf(p)
    assert [s.title for s in sections] == ["Page 1", "Page 2"]


def test_units_are_valid_stable_and_skip_empty_sections(tmp_path):
    p = tmp_path / "n.pdf"
    _pdf(p, [("H", [(18, True, "Title"), (14, True, "Alpha"), (12, False, "alpha body text that is long enough to be the dominant size"), (12, False, "and a second line of the same alpha section body"), (14, True, "Empty divider"), (14, True, "Beta"), (12, False, "beta body text that is also reasonably long for the test")])])
    _, sections = nt.parse_notes_pdf(p)
    units = nt.section_units(sections, "lec1", "c", "course:c", ["lec1:notes_pdf"], ["CC-BY-NC-SA-4.0"])
    assert [u.section_title for u in units] == ["Alpha", "Beta"]
    assert all(u.validate() == [] and u.kind == Kind.NOTES_SECTION for u in units)
    assert units[0].item_id == "lec1:ns:p001s01" and units[1].item_id == "lec1:ns:p001s03"
    assert units == nt.section_units(sections, "lec1", "c", "course:c", ["lec1:notes_pdf"], ["CC-BY-NC-SA-4.0"])


def test_the_ocw_notice_page_is_not_indexed(tmp_path):
    p = tmp_path / "ocw.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 70), "Lecture 3: Hashing", fontsize=12, fontname="helv")
    for n, (size, bold, text) in enumerate([(18, True, "Lecture 3: Hashing"), (14, True, "Chaining"), (12, False, "Collisions are resolved by chaining items in a list.")]):
        page.insert_text((72, 110 + 30 * n), text, fontsize=size, fontname="hebo" if bold else "helv")
    last = doc.new_page()
    for n, text in enumerate(["MIT OpenCourseWare", "https://ocw.mit.edu", "6.006 Introduction to Algorithms", "Spring 2020", "For information about citing these materials or our Terms of Use, visit: https://ocw.mit.edu/terms"]):
        last.insert_text((72, 100 + 20 * n), text, fontsize=12, fontname="helv")
    doc.save(str(p))
    doc.close()
    _, sections = nt.parse_notes_pdf(p)
    assert [s.title for s in sections] == ["Chaining"]
    assert "ocw.mit.edu" not in sections[0].text and "citing" not in sections[0].text and sections[0].pages == [1]


def test_typographic_ligatures_are_folded_into_letters():
    assert nt.clean_text("Speci\ufb01cation  of  e\ufb03ciency,\n a \ufb02at \ufb00set \ufb04") == "Specification of efficiency, a flat ffset ffl"
    assert nt.clean_text("  ") == "" and nt.clean_text("T(n) = 2T(n/2) + O(n) \u2264 n") == "T(n) = 2T(n/2) + O(n) \u2264 n", "maths symbols are left alone"
