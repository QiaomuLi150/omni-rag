"""OCR and Docling through the isolated worker: mapping, ingestion options, failure behaviour."""

import json
import os
import sys
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

import scripts.ingest_corpus as ingest
from src.documents import external
from tests.test_ingest_corpus import _args, _build, _entry, _Embedder, _Qdrant, project  # noqa: F401  (project is a fixture)

pymupdf = pytest.importorskip("pymupdf")


def _item(kind, text, bbox, label=None, **extra):
    return {"kind": kind, "label": label or kind, "bbox": list(bbox), **({"text": text} if text is not None else {}), **extra}


PAGE = {"width": 612.0, "height": 792.0, "items": [
    _item("furniture", "Journal of Retrieval 2024", (50, 20, 300, 30), "page_header"),
    _item("heading", "2. Results", (50, 60, 200, 74), "section_header"),
    _item("text", "We report the costs below.", (50, 80, 300, 100)),
    # a caption split into its label and the rest, with the table between them in reading order
    _item("caption", "TABLE I", (140, 120, 180, 128)),
    _item("table", None, (50, 160, 300, 260), rows=[["Item", "Cost", "Cost"], ["Total costs", "Total costs", "Total costs"], ["Alpha", "10", "11"]]),
    _item("caption", "COST PER ITEM IN MILLISECONDS ON THE TEST SET", (50, 129, 300, 150)),
    # the label of the next table sits just below this one: it must not take its caption
    _item("heading", "TABLE II", (140, 268, 180, 276), "section_header"),
    _item("text", "RESULTS BY SPLIT", (50, 277, 300, 290)),
    _item("table", None, (50, 300, 300, 380), rows=[["Split", "Score"], ["A", "1"], ["B", "2"]]),
    _item("figure", None, (320, 120, 560, 300), "picture"),
    _item("text", "Quarter", (330, 285, 380, 295)),
    _item("caption", "Fig. 1. Revenue by quarter.", (320, 305, 560, 320)),
    _item("figure", None, (330, 125, 340, 133), "picture"),  # a legend icon, not a figure
]}


def test_docling_items_become_the_same_elements_as_the_pdf_reader_gives():
    text, elements, notes = external.docling_page(PAGE, True, 1200, 100)
    tables = [e for e in elements if e.kind == "table"]
    assert [t.label for t in tables] == ["table 1", "table 2"], "each table gets the caption above it, not the label of the next one"
    assert tables[0].text.splitlines()[0] == "TABLE I COST PER ITEM IN MILLISECONDS ON THE TEST SET", "a split caption is one caption"
    assert tables[0].text.splitlines()[1:] == ["| Item | Cost | Cost |", "| Total costs |  |  |", "| Alpha | 10 | 11 |"], "a spanning cell is one cell, not repeated"
    assert tables[1].caption.startswith("TABLE II RESULTS BY SPLIT") and tables[0].method == "docling-grid"
    figures = [e for e in elements if e.kind == "figure"]
    assert len(figures) == 1 and figures[0].label == "figure 1" and figures[0].caption == "Fig. 1. Revenue by quarter."
    assert figures[0].inner_text == "Quarter" and figures[0].crop == (320, 120, 560, 300), "the tiny icon is not a figure"
    passages = [e for e in elements if e.kind == "text"]
    assert [p.heading for p in passages] == ["2. Results"] and "Journal of Retrieval" not in text, "page furniture is dropped"
    assert "Quarter" not in " ".join(p.text for p in passages) and "TABLE II" not in " ".join(p.text for p in passages)
    assert notes["figures"] == 1 and notes["tables"] == 2 and notes["section"] == 1 and notes["text_layer"] is True


def test_ocr_lines_are_read_left_column_first_with_their_confidence():
    read = {"width": 1700, "height": 2200, "engine": "rapidocr 3", "lines": [
        {"text": "right one", "bbox": [900, 100, 1500, 140], "score": 0.9},
        {"text": "left one", "bbox": [100, 100, 700, 140], "score": 0.98},
        {"text": "left two", "bbox": [100, 160, 700, 200], "score": 0.96},
        {"text": "right two", "bbox": [900, 160, 1500, 200], "score": 0.92}]}
    text, elements, notes = external.ocr_page(read, 1200, 100)
    assert text.splitlines() == ["left one", "left two", "right one", "right two"]
    assert notes["confidence"] == pytest.approx(0.94) and notes["lines"] == 4 and notes["two_columns"] is True
    assert elements and elements[0].method == "ocr"


@pytest.fixture()
def fake_worker(tmp_path, monkeypatch):
    """A worker that answers from a JSON file instead of running Docling or OCR."""
    data = tmp_path / "worker_data.json"
    script = tmp_path / "fake_worker.py"
    script.write_text(
        "import json, os, sys\n"
        "data = json.load(open(os.environ['FAKE_WORKER_DATA']))\n"
        "if data.get('fail'):\n    sys.stderr.write('boom: model missing\\n'); sys.exit(3)\n"
        "if sys.argv[1] == 'convert':\n    print(json.dumps(data['convert']))\n"
        "else:\n    pick = lambda f: data['ocr_low'] if f.endswith('.low.png') and 'ocr_low' in data else data['ocr']\n"
        "    print(json.dumps({'engine': 'rapidocr 3', 'images': [dict(pick(f), file=f) for f in sys.argv[2:]]}))\n"
    )
    monkeypatch.setenv("FAKE_WORKER_DATA", str(data))
    monkeypatch.setenv("MMR_DOCPARSE_PYTHON", sys.executable)
    monkeypatch.setenv("MMR_DOCPARSE_WORKER", str(script))

    def set_data(**kw):
        data.write_text(json.dumps(kw))

    return set_data


def _scanned_pdf(folder, pages=1):
    folder.mkdir(exist_ok=True)
    scan = folder.parent / "scan.png"
    Image.new("RGB", (600, 800), "white").save(scan)
    doc = pymupdf.open()
    for _ in range(pages):
        doc.new_page(width=612, height=792).insert_image(pymupdf.Rect(0, 0, 612, 792), filename=str(scan))
    doc.save(str(folder / "scan.pdf"))
    return folder


OCR_READ = {"width": 1700, "height": 2200, "lines": [
    {"text": "Quarterly revenue rose by twelve percent", "bbox": [100, 100, 900, 140], "score": 0.99},
    {"text": "The board approved the buyback plan", "bbox": [100, 160, 900, 200], "score": 0.97}]}


def _read(width, lines):
    return {"width": width, "height": width * 2, "lines": [{"text": t, "bbox": b, "score": sc} for t, b, sc in lines]}


def test_a_surer_reading_of_a_line_replaces_a_doubtful_one():
    first = _read(1000, [("Oouat e pr rn", [100, 100, 900, 140], 0.54), ("buyback plan.", [100, 200, 500, 240], 0.99)])
    second = _read(600, [("Quarterly revenue rose", [60, 60, 540, 84], 0.99), ("buyback plan", [60, 120, 300, 144], 0.5),
                         ("Footnote added", [60, 300, 300, 324], 0.95)])
    merged = external.merge_reads(first, second)
    assert [l["text"] for l in merged["lines"]] == ["Quarterly revenue rose", "buyback plan.", "Footnote added"]
    assert merged["lines"][0]["bbox"] == [100, 100, 900, 140], "the box of the first reading is kept"
    assert merged["lines"][1]["score"] == 0.99, "a line that was already sure is not replaced by a less sure one"
    assert merged["lines"][2]["bbox"][0] == pytest.approx(100.0), "a confident line the first read missed is added, in the first read's pixels"


def test_a_page_with_a_doubtful_line_is_read_a_second_time_at_another_size(project, tmp_path, fake_worker):
    fake_worker(ocr={"width": 1700, "height": 2200, "lines": [
        {"text": "Oouat e pr rn", "bbox": [100, 100, 900, 140], "score": 0.54}, {"text": "The board approved the buyback plan", "bbox": [100, 200, 900, 240], "score": 0.99}]},
        ocr_low={"width": 1020, "height": 1320, "lines": [
            {"text": "Quarterly revenue rose by twelve percent", "bbox": [60, 60, 540, 84], "score": 0.99}]})
    folder = _scanned_pdf(tmp_path / "scans")
    messages, qdrant = [], _Qdrant()
    root, registry = project
    ingest.add(_args("scans", "pages", folder, ocr="auto"), client=qdrant, gateway=_Embedder(), registry_path=registry, root=root, progress=messages.append)
    page = qdrant.payloads(_entry(project, "scans")["collection_name"])[0]
    assert page["text"].splitlines() == ["Quarterly revenue rose by twelve percent", "The board approved the buyback plan"]
    assert page["ocr_low_confidence_lines"] == 0, "after the second look nothing doubtful is left"


def test_pages_without_a_text_layer_are_read_with_ocr(project, tmp_path, fake_worker):
    fake_worker(ocr=OCR_READ)
    folder = _scanned_pdf(tmp_path / "scans")
    messages, qdrant, embedder = [], _Qdrant(), _Embedder()
    root, registry = project
    manifest = ingest.add(_args("scans", "pages", folder, ocr="auto"), client=qdrant, gateway=embedder, registry_path=registry, root=root,
                          progress=messages.append)
    page = qdrant.payloads(_entry(project, "scans")["collection_name"])[0]
    assert page["text"].startswith("Quarterly revenue rose") and page["ocr_text"] == page["text"]
    assert page["text_layer"] is False and page["ocr"] == "rapidocr 3" and page["ocr_confidence"] == pytest.approx(0.98) and page["ocr_lines"] == 2
    assert any("Quarterly revenue" in t for texts in embedder.text_calls for t in texts), "the OCR text is embedded with the page image"
    assert manifest["pages_ocr"] == 1 and manifest["pdf_documents"][0]["pdf_kind"] == "scanned" and manifest["ocr"] == "auto"
    assert any("read with OCR" in m for m in messages) and not any("searchable by their image only" in m for m in messages)


def test_ocr_text_makes_a_scanned_page_findable_by_keyword(project, tmp_path, fake_worker):
    fake_worker(ocr=OCR_READ)
    folder = _scanned_pdf(tmp_path / "scans")
    qdrant = _Qdrant()
    _build(project, "scans", "pages", folder, qdrant, ocr="auto")
    bm25 = json.loads(next((project[0] / "data/indices/corpus_scans").glob("*/bm25_model.json")).read_text())
    assert "buyback" in json.dumps(bm25).lower(), "the keyword index is built from the OCR text"


def test_without_the_worker_a_scanned_page_is_reported_as_before(project, tmp_path, monkeypatch):
    monkeypatch.setenv("MMR_DOCPARSE_PYTHON", str(tmp_path / "no" / "python"))
    folder = _scanned_pdf(tmp_path / "scans")
    messages, qdrant = [], _Qdrant()
    root, registry = project
    manifest = ingest.add(_args("scans", "pages", folder, ocr="auto"), client=qdrant, gateway=_Embedder(), registry_path=registry, root=root,
                          progress=messages.append)
    page = qdrant.payloads(_entry(project, "scans")["collection_name"])[0]
    assert page["text"] == "" and page["ocr"] == "unavailable" and manifest["pages_ocr"] == 0 and manifest["ocr"] == "off"
    assert any("OCR is not available" in m for m in messages)


def test_page_images_without_a_text_file_are_read_with_ocr(project, tmp_path, fake_worker):
    fake_worker(ocr=OCR_READ)
    pages = tmp_path / "pages"
    pages.mkdir()
    Image.new("RGB", (60, 80), "white").save(pages / "scan_1.png")
    Image.new("RGB", (60, 80), "white").save(pages / "typed_2.png")
    (pages / "typed_2.txt").write_text("Already has its text")
    qdrant = _Qdrant()
    manifest = _build(project, "scans", "pages", pages, qdrant, ocr="auto")
    by_id = {p["item_id"]: p for p in qdrant.payloads(_entry(project, "scans")["collection_name"])}
    assert by_id["scans:scan_1.png"]["text"].startswith("Quarterly revenue") and by_id["scans:scan_1.png"]["ocr"] == "rapidocr 3"
    assert by_id["scans:typed_2.png"]["text"] == "Already has its text" and "ocr" not in by_id["scans:typed_2.png"], "text that is given is not replaced"
    assert manifest["pages_ocr"] == 1


def test_a_failing_worker_stops_the_build_and_changes_nothing(project, tmp_path, fake_worker):
    fake_worker(fail=True)
    folder = _scanned_pdf(tmp_path / "scans")
    qdrant = _Qdrant()
    root, registry = project
    before = registry.read_text()
    with pytest.raises(external.WorkerError, match="boom: model missing"):
        ingest.add(_args("scans", "pages", folder, ocr="auto"), client=qdrant, gateway=_Embedder(), registry_path=registry, root=root, progress=lambda *_: None)
    assert registry.read_text() == before and qdrant.collections == {}


def test_docling_reads_the_pdf_when_asked(project, tmp_path, fake_worker):
    fake_worker(convert={"parser": "docling 2.143.0", "ocr": "rapidocr", "pages": {"1": PAGE}})
    folder = tmp_path / "pdfs"
    folder.mkdir()
    doc = pymupdf.open()
    doc.new_page(width=612, height=792).insert_text((72, 72), "A page with a text layer of some length.", fontsize=11)
    doc.save(str(folder / "report.pdf"))
    qdrant, embedder = _Qdrant(), _Embedder()
    manifest = _build(project, "filings", "pages", folder, qdrant, embedder, elements=True, parser="docling")
    stored = {p["item_id"]: p for p in qdrant.payloads(_entry(project, "filings")["collection_name"])}
    tables = [p for p in stored.values() if p.get("element_type") == "table"]
    figure = next(p for p in stored.values() if p.get("element_type") == "figure")
    assert sorted(t["label"] for t in tables) == ["table 1", "table 2"] and all(t["extraction"] == "docling-grid" for t in tables)
    assert all(t["parser_version"] == "docling 2.143.0" for t in tables) and figure["label"] == "figure 1"
    assert Path(figure["image_path"]).parent.name == "figures", "a figure is cut out of the page by its box"
    page = stored["filings:report.pdf#p1"]
    assert "TABLE I COST PER ITEM" in page["text"] and page["text_layer"] is True
    assert manifest["parser"] == "docling" and manifest["parser_version"] == "docling 2.143.0"


def test_docling_without_its_environment_is_refused_clearly(project, tmp_path, monkeypatch):
    monkeypatch.setenv("MMR_DOCPARSE_PYTHON", str(tmp_path / "missing" / "python"))
    folder = tmp_path / "pdfs"
    folder.mkdir()
    with pytest.raises(SystemExit, match="document-parsing environment"):
        _build(project, "filings", "pages", folder, _Qdrant(), parser="docling")


def test_a_scanned_pdf_read_by_docling_is_marked_as_ocr(project, tmp_path, fake_worker):
    page = {"width": 612.0, "height": 792.0, "items": [_item("text", "Text that Docling read from the scan", (50, 80, 400, 100))]}
    fake_worker(convert={"parser": "docling 2.143.0", "ocr": "rapidocr", "pages": {"1": page}})
    folder = _scanned_pdf(tmp_path / "scans")
    qdrant = _Qdrant()
    _build(project, "scans", "pages", folder, qdrant, parser="docling")
    stored = qdrant.payloads(_entry(project, "scans")["collection_name"])[0]
    assert stored["text"] == "Text that Docling read from the scan" and stored["text_layer"] is False and stored["ocr"] == "rapidocr (docling)"


# ---------------------------------------------------------------------------
# The real worker (slow: loads the models; run with MMR_TEST_DOCPARSE=1)
# ---------------------------------------------------------------------------

real = pytest.mark.skipif(os.environ.get("MMR_TEST_DOCPARSE") != "1" or not external.available(),
                          reason="set MMR_TEST_DOCPARSE=1 with the document-parsing environment installed")


@real
def test_real_docling_finds_a_ruled_table(tmp_path):
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((60, 60), "TABLE I SCORES BY SPLIT", fontsize=10)
    for r, row in enumerate([["Split", "Score"], ["Alpha", "10"], ["Beta", "20"], ["Gamma", "30"]]):
        for c, value in enumerate(row):
            rect = pymupdf.Rect(60 + c * 120, 80 + r * 24, 180 + c * 120, 104 + r * 24)
            page.draw_rect(rect, color=(0, 0, 0), width=0.8)
            page.insert_text((rect.x0 + 6, rect.y1 - 8), value, fontsize=11)
    path = tmp_path / "t.pdf"
    doc.save(str(path))
    data = external.docling_convert(path)
    tables = [i for i in data["pages"]["1"]["items"] if i["kind"] == "table"]
    assert len(tables) == 1 and [c.lower() for c in tables[0]["rows"][2]] == ["beta", "20"]


@real
def test_real_ocr_second_look_repairs_a_sparse_page(tmp_path):
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.insert_textbox(pymupdf.Rect(60, 60, 550, 300), "Quarterly revenue rose by twelve percent. The board approved the buyback plan.", fontsize=16)
    target = tmp_path / "page.png"
    page.get_pixmap(matrix=pymupdf.Matrix(200 / 72, 200 / 72)).save(str(target))
    read = external.ocr_images_robust([target])[str(target)]
    text = " ".join(line["text"] for line in read["lines"]).lower()
    assert "quarterly revenue" in text and "buyback" in text


# ------------------------------------------- image pages whose text layer is nearly empty
def _labelled_scan(folder, label, image=True):
    """One page: a full-page image (or none) under a text layer holding only ``label``."""
    folder.mkdir(exist_ok=True)
    scan = folder.parent / "scan.png"
    Image.new("RGB", (600, 800), "white").save(scan)
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    if image:
        page.insert_image(pymupdf.Rect(0, 0, 612, 792), filename=str(scan))
    page.insert_text((290, 770), label, fontsize=10)
    doc.save(str(folder / "labelled.pdf"))
    return folder


def _ingest_one(project, tmp_path, folder, kind="pages", ocr="auto"):
    qdrant, root_registry = _Qdrant(), project
    manifest = ingest.add(_args("scans", kind, folder, ocr=ocr), client=qdrant, gateway=_Embedder(),
                          registry_path=root_registry[1], root=root_registry[0], progress=lambda _message: None)
    return qdrant.payloads(_entry(project, "scans")["collection_name"])[0], manifest


@pytest.mark.parametrize("kind", ["pages", "text"])
@pytest.mark.parametrize("label", ["2", "Page 2", "- 12 of 340 -"])
def test_a_scan_with_only_a_page_number_is_read_with_ocr(project, tmp_path, fake_worker, kind, label):
    fake_worker(ocr=OCR_READ)

    page, manifest = _ingest_one(project, tmp_path, _labelled_scan(tmp_path / "scans", label), kind=kind)

    assert page["text"].startswith("Quarterly revenue rose")
    assert page["ocr"] == "rapidocr 3" and page["ocr_reason"] == "NEAR_EMPTY_TEXT_LAYER"
    assert page["ocr_replaced_text"] == label, "what the text layer held is kept apart from what OCR read"
    assert manifest["pages_ocr"] == 1


@pytest.mark.parametrize("label,image", [
    ("The board approved the buyback plan in March.", True),   # real text beside a picture
    ("Page 2", False),                                          # a short page that is not an image
])
def test_pages_that_are_not_nearly_empty_scans_keep_their_text(project, tmp_path, fake_worker, label, image):
    fake_worker(ocr=OCR_READ)

    page, manifest = _ingest_one(project, tmp_path, _labelled_scan(tmp_path / "scans", label, image))

    assert page["text"] == label and "ocr" not in page and manifest["pages_ocr"] == 0


def test_an_unreadable_picture_keeps_the_page_number_and_claims_no_ocr_text(project, tmp_path, fake_worker):
    fake_worker(ocr={"width": 1700, "height": 2200, "lines": []})

    page, manifest = _ingest_one(project, tmp_path, _labelled_scan(tmp_path / "scans", "Page 2"))

    assert page["text"] == "Page 2" and "ocr" not in page and manifest["pages_ocr"] == 0


@pytest.mark.parametrize("ocr", ["missing-only", "off"])
def test_the_earlier_policies_are_still_available(project, tmp_path, fake_worker, ocr):
    fake_worker(ocr=OCR_READ)

    page, manifest = _ingest_one(project, tmp_path, _labelled_scan(tmp_path / "scans", "Page 2"), ocr=ocr)

    assert page["text"] == "Page 2" and manifest["pages_ocr"] == 0 and manifest["ocr"] == ocr
