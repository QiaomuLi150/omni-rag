"""Reading PDF pages into tables, figures and passages; how a document refers to them."""

import pytest

from src.documents.elements import caption_label, mentioned_labels
from src.documents.pdf import document_kind, read_page

pymupdf = pytest.importorskip("pymupdf")


@pytest.mark.parametrize("text,label", [
    ("Fig. 3. What protection costs", "figure 3"),
    ("Figure 4. Regression rate", "figure 4"),
    ("Table 2: Results by year", "table 2"),
    ("TABLE III WORKLOADS. QUALITY", "table 3"),
    ("FIG. 5 Service", "figure 5"),
    ("Table II turns these results into a checklist", ""),  # a sentence, not a caption
    ("Figure 4 shows the result", ""),
    ("Tables of contents", ""),
])
def test_what_a_caption_is(text, label):
    assert caption_label(text) == label


def test_references_to_figures_and_tables_are_found():
    assert mentioned_labels("as shown in Fig. 3 and Table II, see also Figure 4(a); tables 5; table is; Fig. x") == [
        "figure 3", "table 2", "figure 4", "table 5"]


def _page(doc, width=612, height=792):
    return doc.new_page(width=width, height=height)


def _draw_chart(page, x0, y0, x1, y1):
    """A chart made of drawn shapes: a frame, bars and a few lines (no embedded picture)."""
    page.draw_rect(pymupdf.Rect(x0, y0, x1, y1), color=(0, 0, 0), width=0.5)
    for i in range(6):
        left = x0 + 12 + i * (x1 - x0 - 24) / 6
        page.draw_rect(pymupdf.Rect(left, y1 - 20 - 14 * (i + 1), left + 14, y1 - 20), color=(0, 0, 1), fill=(0.3, 0.3, 0.9))
    page.insert_text((x0 + 8, y1 + 10), "Quarter", fontsize=7)


def _article(path, **_):
    """One two-column page: text, a chart with its caption below, a table drawn with rules only with its caption above."""
    doc = pymupdf.open()
    page = _page(doc)
    page.insert_text((72, 50), "Quarterly Report", fontsize=16)
    page.insert_textbox(pymupdf.Rect(50, 70, 290, 150), "Left column opens the story. " * 8, fontsize=9)
    page.insert_textbox(pymupdf.Rect(320, 70, 560, 150), "Right column ends the story. " * 8, fontsize=9)
    _draw_chart(page, 50, 170, 290, 300)
    page.insert_textbox(pymupdf.Rect(50, 325, 290, 360), "Fig. 1. Revenue by quarter for the retail segment.", fontsize=8)
    page.insert_textbox(pymupdf.Rect(320, 170, 560, 200), "TABLE I SEGMENT MARGINS BY REGION", fontsize=8)
    rows = [["Region", "2023", "2024"], ["North", "12.5", "14.1"], ["South", "9.8", "10.2"], ["East", "7.7", "8.9"], ["West", "5.1", "6.3"]]
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            page.insert_text((322 + c * 80, 220 + r * 14), value, fontsize=9)
    page.draw_line((320, 210), (560, 210), width=0.6)
    page.draw_line((320, 292), (560, 292), width=0.6)
    page.insert_textbox(pymupdf.Rect(320, 320, 560, 420),
                        "As Fig. 1 shows, revenue grew in every quarter. Table I lists the margins by region. " * 3, fontsize=9)
    doc.save(str(path))
    return path


def test_a_page_is_read_as_columns_a_figure_and_a_table(tmp_path):
    with pymupdf.open(str(_article(tmp_path / "a.pdf"))) as doc:
        text, elements, notes = read_page(doc[0], 1200, 100)
    assert notes["two_columns"] and notes["text_layer"] and notes["figures"] == 1 and notes["tables"] == 1
    assert text.index("Left column") < text.index("Right column"), "the left column is read first"

    figure = next(e for e in elements if e.kind == "figure")
    assert figure.label == "figure 1" and figure.method == "caption+graphics" and figure.caption.startswith("Fig. 1. Revenue")
    x0, y0, x1, y1 = figure.bbox
    assert x0 < 60 and x1 < 300 and 160 < y0 < 180 and y1 < 325, "the figure is cut out above its caption, in its own column"
    assert "Quarter" in figure.inner_text, "words inside the figure stay with it"

    table = next(e for e in elements if e.kind == "table")
    assert table.label == "table 1" and table.method == "words"
    assert table.text.splitlines()[0].startswith("TABLE I SEGMENT MARGINS")
    assert "| North | 12.5 | 14.1 |" in table.text and "| Region | 2023 | 2024 |" in table.text

    passages = " ".join(e.text for e in elements if e.kind == "text")
    assert "Revenue by quarter" not in passages and "North" not in passages, "figure and table text is not repeated as passages"
    assert "As Fig. 1 shows" in passages


def test_a_table_with_cell_lines_is_taken_as_it_is_and_a_flowchart_is_not_a_table(tmp_path):
    doc = pymupdf.open()
    page = _page(doc)
    page.insert_text((72, 50), "Report", fontsize=16)
    page.insert_textbox(pymupdf.Rect(60, 70, 300, 90), "TABLE II RESULTS", fontsize=8)
    cells = [["Item", "Value"], ["Alpha", "10"], ["Beta", "20"], ["Gamma", "30"]]
    for r, row in enumerate(cells):
        for c, value in enumerate(row):
            rect = pymupdf.Rect(60 + c * 100, 95 + r * 20, 160 + c * 100, 115 + r * 20)
            page.draw_rect(rect, color=(0, 0, 0), width=0.8)
            page.insert_text((rect.x0 + 4, rect.y1 - 6), value, fontsize=9)
    # a flowchart: boxes with text and arrows, which PyMuPDF's table finder can mistake for a table
    for i in range(3):
        for j in range(2):
            rect = pymupdf.Rect(80 + j * 110, 260 + i * 50, 170 + j * 110, 290 + i * 50)
            page.draw_rect(rect, color=(0, 0, 0), width=0.8)
            page.insert_text((rect.x0 + 6, rect.y1 - 10), f"Step {i}{j}", fontsize=8)
    page.insert_textbox(pymupdf.Rect(60, 420, 300, 450), "Fig. 2. Approval flow of the process.", fontsize=8)
    path = tmp_path / "b.pdf"
    doc.save(str(path))
    with pymupdf.open(str(path)) as pdf:
        _, elements, notes = read_page(pdf[0], 1200, 100)
    tables = [e for e in elements if e.kind == "table"]
    figures = [e for e in elements if e.kind == "figure"]
    assert [t.label for t in tables] == ["table 2"] and tables[0].method == "lines"
    assert "| Beta | 20 |" in tables[0].text
    assert [f.label for f in figures] == ["figure 2"] and "Step 10" in figures[0].inner_text, "the flowchart is a figure, not a table"
    assert notes["table_methods"] == ["lines"]


def test_a_caption_that_wraps_over_blocks_is_one_caption(tmp_path):
    doc = pymupdf.open()
    page = _page(doc)
    page.insert_text((72, 50), "Report", fontsize=16)
    page.insert_textbox(pymupdf.Rect(60, 70, 300, 84), "TABLE III WORKLOADS AND RESULTS FOR THE", fontsize=8)
    page.insert_textbox(pymupdf.Rect(60, 83, 300, 110), "TWENTY SPLITS OF THE FINAL RUN", fontsize=8)
    for r, row in enumerate([["Workload", "Queries", "Docs"], ["One", "49", "382"], ["Two", "400", "4635"], ["Three", "1535", "11344"]]):
        for c, value in enumerate(row):
            page.insert_text((62 + c * 70, 125 + r * 14), value, fontsize=9)
    page.insert_textbox(pymupdf.Rect(60, 220, 300, 300), "Running text that follows the table and goes on for a while about other things. " * 5, fontsize=9)
    path = tmp_path / "c.pdf"
    doc.save(str(path))
    with pymupdf.open(str(path)) as pdf:
        _, elements, _ = read_page(pdf[0], 1200, 100)
    table = next(e for e in elements if e.kind == "table")
    first = table.text.splitlines()[0]
    assert "WORKLOADS AND RESULTS FOR THE TWENTY SPLITS OF THE FINAL RUN" in first and first.startswith("TABLE III")
    assert "| One | 49 | 382 |" in table.text and "Running text" not in table.text


def test_a_scanned_page_is_reported_not_guessed_at(tmp_path):
    from PIL import Image

    scan = tmp_path / "scan.png"
    Image.new("RGB", (600, 800), "white").save(scan)
    doc = pymupdf.open()
    page = _page(doc)
    page.insert_image(page.rect, filename=str(scan))
    doc.new_page().insert_text((72, 72), "A page with a real text layer of some length.", fontsize=11)
    path = tmp_path / "d.pdf"
    doc.save(str(path))
    with pymupdf.open(str(path)) as pdf:
        results = [read_page(p, 1200, 100) for p in pdf]
    _, elements, notes = results[0]
    assert not notes["text_layer"] and notes["image_only"] and elements == [], "a page-sized scan is not a figure and has no invented text"
    assert document_kind([r[2] for r in results]) == "mixed"
    assert document_kind([results[0][2]]) == "scanned" and document_kind([results[1][2]]) == "born_digital"


def test_the_heading_in_force_carries_over_to_the_next_page(tmp_path):
    doc = pymupdf.open()
    page = _page(doc)
    page.insert_text((72, 60), "Methods and Data", fontsize=14)
    page.insert_textbox(pymupdf.Rect(60, 80, 300, 200), "We collected the records over two years from every branch. " * 4, fontsize=10)
    page2 = _page(doc)
    page2.insert_textbox(pymupdf.Rect(60, 60, 300, 180), "The second page continues the same section with more detail. " * 4, fontsize=10)
    path = tmp_path / "e.pdf"
    doc.save(str(path))
    with pymupdf.open(str(path)) as pdf:
        _, first, notes = read_page(pdf[0], 1200, 100)
        _, second, _ = read_page(pdf[1], 1200, 100, notes["heading"], notes["section"])
    assert notes["heading"] == "Methods and Data" and notes["section"] == 1
    assert second and all(e.heading == "Methods and Data" and e.section == 1 for e in second)
