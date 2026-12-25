"""The ingester builds corpora in the serving layout and never touches collections it did not make."""

import itertools
import json
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

import scripts.ingest_corpus as ingest
from src.search.corpus_registry import CorpusRegistry


class _Embedder:
    def __init__(self, fail=False):
        self.text_calls, self.mm_calls, self.fail = [], [], fail

    def embed_text(self, texts, instruction=None):
        if self.fail:
            raise RuntimeError("embedding service down")
        self.text_calls.append(list(texts))
        return SimpleNamespace(vectors=[[0.01] * ingest.DENSE_DIM for _ in texts])

    def embed_multimodal(self, items, instruction=None):
        self.mm_calls.append((list(items), instruction))
        return SimpleNamespace(vectors=[[0.02] * ingest.DENSE_DIM for _ in items])


class _Qdrant:
    """Enough of QdrantClient for the ingester: collections of points with payloads and vectors."""

    def __init__(self, existing=None):
        self.collections = {name: {str(i): {"payload": p, "vector": {}} for i, p in enumerate(payloads)}
                            for name, payloads in (existing or {}).items()}
        self.retrieved = []
        self.short_count = False

    def payloads(self, name):
        return [v["payload"] for v in self.collections[name].values()]

    def collection_exists(self, name):
        return name in self.collections

    def get_collections(self):
        return SimpleNamespace(collections=[SimpleNamespace(name=n) for n in self.collections])

    def scroll(self, name, limit=1, offset=None, with_payload=True, with_vectors=False):
        items = list(self.collections[name].items())
        start = int(offset or 0)
        page = items[start:start + limit]
        nxt = start + limit if start + limit < len(items) else None
        pick = (lambda p: {k: p[k] for k in with_payload if k in p}) if isinstance(with_payload, list) else (lambda p: p)
        return [SimpleNamespace(id=pid, payload=pick(v["payload"])) for pid, v in page], nxt

    def delete_collection(self, name):
        del self.collections[name]

    def create_collection(self, collection_name, vectors_config, sparse_vectors_config=None):
        self.collections[collection_name] = {}
        self.sparse = sparse_vectors_config

    def create_payload_index(self, **kwargs):
        pass

    def upsert(self, collection_name, points, wait=True):
        for p in points:
            self.collections[collection_name][str(p.id)] = {"payload": p.payload, "vector": p.vector}
        self.last_points = points

    def count(self, collection_name, exact=True):
        return SimpleNamespace(count=len(self.collections[collection_name]) - (1 if self.short_count else 0))

    def retrieve(self, collection_name, ids, with_vectors=False, with_payload=True):
        self.retrieved.append((collection_name, list(ids)))
        found = [(str(i), self.collections[collection_name].get(str(i))) for i in ids]
        return [SimpleNamespace(id=i, payload=v["payload"], vector=v["vector"]) for i, v in found if v]

    def query_points(self, collection_name, query, using, limit=10, with_payload=False, **kwargs):
        points = [SimpleNamespace(id=pid, score=1.0) for pid, v in self.collections[collection_name].items() if using in v["vector"]]
        return SimpleNamespace(points=points[:limit])


@pytest.fixture()
def project(tmp_path, monkeypatch):
    root = tmp_path / "project"
    (root / "config").mkdir(parents=True)
    registry = root / "config" / "corpus_registry.json"
    registry.write_text(json.dumps({"version": "t", "default_scope": "default", "scopes": {"default": {
        "collection_name": "c", "collection_alias": None, "request_selectable": True, "modality": "text",
        "dense_vector_name": "dense_multimodal", "dense_dim": 2048, "dense_model": "m"}}}))
    versions = (f"2026010100{n:04d}" for n in itertools.count(1))
    monkeypatch.setattr(ingest, "_new_version", lambda existing: next(versions))
    return root, registry


def _args(name, kind, folder, **kw):
    return Namespace(name=name, kind=kind, input=str(folder), description="", chunk_chars=kw.get("chunk_chars", 200),
                     overlap=kw.get("overlap", 30), zoom=1.0, batch=4, replace=kw.get("replace", False),
                     elements=kw.get("elements", False), describe_figures=kw.get("describe_figures", False),
                     acl_scope=kw.get("acl_scope", ""), parser=kw.get("parser", "pymupdf"), ocr=kw.get("ocr", "off"))


def _build(project, name, kind, folder, qdrant, embedder=None, **kw):
    root, registry = project
    return ingest.add(_args(name, kind, folder, **kw), client=qdrant, gateway=embedder or _Embedder(),
                      registry_path=registry, root=root, progress=lambda *_: None)


def _entry(project, name):
    return json.loads(project[1].read_text())["scopes"][name]


def test_passages_are_cut_at_sentence_ends_with_overlap():
    text = " ".join(f"Sentence number {i} says something about revenue." for i in range(40))
    parts = ingest.chunk(text, 200, 40)
    assert len(parts) > 5 and all(len(p) <= 200 for p in parts)
    assert all(p.endswith(".") for p in parts[:-1])
    assert not any(p.startswith(("entence", "umber")) for p in parts), "no passage begins mid-word"
    assert ingest.chunk("short text", 200, 40) == ["short text"] and ingest.chunk("   ", 200, 40) == []


def test_text_corpus_is_built_and_registered(project, tmp_path):
    root, registry = project
    docs = tmp_path / "docs"
    (docs / "sub").mkdir(parents=True)
    (docs / "policy.md").write_text("# Leave policy\n" + "Employees accrue leave every month. " * 20)
    (docs / "sub" / "faq.html").write_text("<html><script>x()</script><p>Payroll runs on the 25th.</p></html>")
    (docs / "rows.jsonl").write_text(json.dumps({"id": "kb-7", "title": "VPN", "text": "Use the VPN abroad."}) + "\n")
    (docs / "ignored.bin").write_bytes(b"\x00")
    qdrant = _Qdrant()
    manifest = _build(project, "handbook", "text", docs, qdrant)

    entry = _entry(project, "handbook")
    assert entry["collection_name"] == "corpus_handbook__v20260101000001" and entry["index_version"] == "20260101000001"
    stored = qdrant.payloads(entry["collection_name"])
    assert manifest["items"] == len(stored) and manifest["documents"] == 3
    assert {p["source_id"] for p in stored} == {"policy.md", "sub/faq.html", "kb-7"}
    assert all(p["ingested_by"] == ingest.MARK and p["modality"] == "TEXT" and p["content_hash"] for p in stored)
    assert not any("x()" in p["text"] for p in stored), "scripts are not indexed"
    assert entry["modality"] == "text" and entry["sparse_vector_name"] == "sparse_bm25" and "previous" not in entry
    scope = CorpusRegistry.from_file(registry, root=root).resolve("handbook")
    assert scope.collection_name == entry["collection_name"] and scope.bm25_path.exists()
    assert scope.bm25_path.parent.name == "20260101000001"


def test_page_images_are_embedded_with_their_text(project, tmp_path):
    pages = tmp_path / "pages"
    pages.mkdir()
    Image.new("RGB", (40, 50), "white").save(pages / "scan_1.png")
    (pages / "scan_1.txt").write_text("Total revenue 120.5")
    qdrant, embedder = _Qdrant(), _Embedder()
    _build(project, "scans", "pages", pages, qdrant, embedder)
    items, instruction = embedder.mm_calls[0]
    assert instruction == ingest.DOCUMENT_INSTRUCTION and items[0].text is None, "the image is embedded on its own"
    assert embedder.text_calls == [["Total revenue 120.5"]], "and the page text separately"
    assert qdrant.last_points[0].vector["dense_multimodal"][0] == pytest.approx(2 / ingest.DENSE_DIM ** 0.5)
    payload = qdrant.payloads(_entry(project, "scans")["collection_name"])[0]
    assert payload["modality"] == "PDF_PAGE" and Path(payload["image_path"]).exists() and payload["ocr_text"] == "Total revenue 120.5"
    assert _entry(project, "scans")["modality"] == "visual_document_page"


def test_page_images_in_a_folder_are_the_pages_of_one_document(project, tmp_path):
    pages = tmp_path / "pages"
    (pages / "acme_report_2024").mkdir(parents=True)
    for n in (12, 3):
        Image.new("RGB", (40, 50), "white").save(pages / "acme_report_2024" / f"page_{n:03d}.png")
    Image.new("RGB", (40, 50), "white").save(pages / "acme_report_2024" / "cover.png")
    Image.new("RGB", (40, 50), "white").save(pages / "loose.png")
    qdrant = _Qdrant()
    _build(project, "scans", "pages", pages, qdrant)
    stored = {p["item_id"]: p for p in qdrant.payloads(_entry(project, "scans")["collection_name"])}
    page = stored["scans:acme_report_2024#p12"]
    assert (page["source_id"], page["source_name"], page["page_number"]) == ("acme_report_2024", "acme_report_2024", 12)
    assert stored["scans:acme_report_2024#p1"]["page_number"] == 1, "no number in the name: its place in the folder"
    assert (stored["scans:loose.png"]["source_id"], stored["scans:loose.png"]["page_number"]) == ("loose.png", 1)


def test_a_renamed_item_keeps_its_vector(project, tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "old_name.txt").write_text("Revenue rose in the second quarter.")
    qdrant = _Qdrant()
    _build(project, "notes", "text", docs, qdrant)
    (docs / "old_name.txt").rename(docs / "new_name.txt")
    embedder = _Embedder()
    manifest = _build(project, "notes", "text", docs, qdrant, embedder, replace=True)
    assert embedder.text_calls == [] and manifest["vectors_reused"] == 1
    stored = qdrant.payloads(_entry(project, "notes")["collection_name"])
    assert [p["source_id"] for p in stored] == ["new_name.txt"]


def test_images_get_no_keyword_index(project, tmp_path):
    photos = tmp_path / "photos"
    photos.mkdir()
    Image.new("RGB", (8, 8), "red").save(photos / "a.jpg")
    qdrant = _Qdrant()
    _build(project, "photos", "images", photos, qdrant)
    assert qdrant.sparse is None
    assert _entry(project, "photos")["sparse_vector_name"] is None


def test_existing_names_and_foreign_collections_are_protected(project, tmp_path):
    root, registry = project
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.txt").write_text("hello world")
    with pytest.raises(SystemExit, match="not made by this tool"):
        _build(project, "default", "text", docs, _Qdrant())
    foreign = _Qdrant({"corpus_notes": [{"item_id": "x"}], "corpus_notes__v20250101000000": [{"item_id": "y"}]})
    _build(project, "notes", "text", docs, foreign)
    _build(project, "notes", "text", docs, foreign, replace=True)
    _build(project, "notes", "text", docs, foreign, replace=True)
    assert foreign.payloads("corpus_notes") == [{"item_id": "x"}], "a collection without the mark is never deleted"
    assert foreign.payloads("corpus_notes__v20250101000000") == [{"item_id": "y"}]
    with pytest.raises(SystemExit, match="lower-case"):
        _build(project, "Bad Name", "text", docs, _Qdrant())


def test_rebuild_keeps_the_version_before_and_reuses_unchanged_vectors(project, tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.txt").write_text("Revenue rose in the second quarter.")
    (docs / "b.txt").write_text("Headcount was flat.")
    qdrant = _Qdrant()
    _build(project, "notes", "text", docs, qdrant)
    first = _entry(project, "notes")
    with pytest.raises(SystemExit, match="--replace"):
        _build(project, "notes", "text", docs, qdrant)

    (docs / "b.txt").write_text("Headcount grew by four percent.")
    embedder = _Embedder()
    manifest = _build(project, "notes", "text", docs, qdrant, embedder, replace=True)
    second = _entry(project, "notes")
    assert embedder.text_calls == [["Headcount grew by four percent."]], "only the changed passage is embedded again"
    assert manifest["vectors_reused"] == 1 and manifest["vectors_embedded"] == 1
    assert second["previous"]["collection_name"] == first["collection_name"]
    assert set(qdrant.collections) == {first["collection_name"], second["collection_name"]}

    _build(project, "notes", "text", docs, qdrant, replace=True)
    third = _entry(project, "notes")
    assert set(qdrant.collections) == {second["collection_name"], third["collection_name"]}, "older versions are deleted"
    root = project[0]
    assert not (root / "data/indices/corpus_notes" / first["index_version"]).exists()


def test_a_failed_build_leaves_the_version_in_service(project, tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.txt").write_text("Revenue rose.")
    qdrant = _Qdrant()
    _build(project, "notes", "text", docs, qdrant)
    before = _entry(project, "notes")
    (docs / "a.txt").write_text("Revenue fell.")
    with pytest.raises(RuntimeError, match="down"):
        _build(project, "notes", "text", docs, qdrant, _Embedder(fail=True), replace=True)
    assert _entry(project, "notes") == before
    assert set(qdrant.collections) == {before["collection_name"]}, "the half-built version is deleted"

    qdrant.short_count = True  # a build that does not hold every item is refused
    with pytest.raises(RuntimeError, match="stored"):
        _build(project, "notes", "text", docs, qdrant, replace=True)
    assert _entry(project, "notes") == before and set(qdrant.collections) == {before["collection_name"]}


def test_rollback_goes_back_and_can_be_undone(project, tmp_path):
    root, registry = project
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.txt").write_text("Revenue rose.")
    qdrant = _Qdrant()
    _build(project, "notes", "text", docs, qdrant)
    with pytest.raises(SystemExit, match="no earlier version"):
        ingest.rollback("notes", client=qdrant, registry_path=registry, progress=lambda *_: None)
    v1 = _entry(project, "notes")["collection_name"]
    _build(project, "notes", "text", docs, qdrant, replace=True)
    v2 = _entry(project, "notes")["collection_name"]
    ingest.rollback("notes", client=qdrant, registry_path=registry, progress=lambda *_: None)
    assert _entry(project, "notes")["collection_name"] == v1 and _entry(project, "notes")["previous"]["collection_name"] == v2
    assert CorpusRegistry.from_file(registry, root=root).resolve("notes").collection_name == v1
    ingest.rollback("notes", client=qdrant, registry_path=registry, progress=lambda *_: None)
    assert _entry(project, "notes")["collection_name"] == v2
    assert [r["name"] for r in ingest.list_corpora(registry)] == ["notes"]

    ingest.remove("notes", client=qdrant, registry_path=registry, root=root, progress=lambda *_: None)
    assert qdrant.collections == {} and "notes" not in json.loads(registry.read_text())["scopes"]
    assert not (root / "data/indices/corpus_notes").exists() and not (root / "data/indices/corpus_notes.lock").exists(), "nothing is left behind"
    with pytest.raises(SystemExit):
        ingest.remove("default", client=qdrant, registry_path=registry, root=root, progress=lambda *_: None)


def test_one_build_at_a_time(project):
    root, _ = project
    with ingest._build_lock(root, "notes"):
        with pytest.raises(SystemExit, match="Another build"):
            with ingest._build_lock(root, "notes"):
                pass


TABLE_PAGE = """Capital actions
The Board approved the plan.
Scenario Analysis
| | rate scenarios |
| In millions of dollars | Scenario 1 | Scenario 2 |
| Overnight rate change (bps) | 100 | (100) |
| U.S. dollar | $ (93) | 240 |
| Total | $ 975 | (3,215) |
Refer to the stress testing section."""


def test_tables_become_elements_that_repeat_their_header():
    elements = ingest.markdown_elements(TABLE_PAGE, 1200, 100)
    tables = [e for e in elements if e.kind == "table"]
    assert len(tables) == 1 and tables[0].heading == "Scenario Analysis"
    assert tables[0].text.splitlines()[1] == "| In millions of dollars | Scenario 1 | Scenario 2 |"
    groups = ingest.table_groups(TABLE_PAGE.splitlines()[3:8], 120)
    assert len(groups) > 1
    assert all(g.splitlines()[:2] == ["| | rate scenarios |", "| In millions of dollars | Scenario 1 | Scenario 2 |"] for g in groups[1:]), \
        "each later row group repeats the header rows"
    text = ingest._element_text(ingest._title(TABLE_PAGE), tables[0])
    assert text.startswith("Capital actions\nScenario Analysis\n|")
    assert [e.kind for e in elements] == ["text", "table", "text"]


def test_pages_with_elements_are_registered_to_keep_one_item_per_page(project, tmp_path):
    pages = tmp_path / "pages"
    pages.mkdir()
    Image.new("RGB", (40, 50), "white").save(pages / "p7.png")
    (pages / "p7.md").write_text(TABLE_PAGE)
    Image.new("RGB", (40, 50), "white").save(pages / "scan.png")  # no text: image only
    qdrant, embedder = _Qdrant(), _Embedder()
    manifest = _build(project, "reports", "pages", pages, qdrant, embedder, elements=True)
    entry = _entry(project, "reports")
    assert entry["collapse_by"] == "parent_id" and manifest["pages_without_text"] == 1
    stored = {p["item_id"]: p for p in qdrant.payloads(entry["collection_name"])}
    page = stored["reports:p7.png"]
    parts = [p for p in stored.values() if p["parent_id"] == "reports:p7.png" and p["item_id"] != "reports:p7.png"]
    assert page["element_type"] == "page" and {p["element_type"] for p in parts} == {"table", "text"}
    assert all(p["image_path"] == page["image_path"] for p in parts), "an element is shown with its page image"
    assert "| Total | $ 975 | (3,215) |" in page["ocr_text"], "the page text keeps table rows on their own lines"
    assert CorpusRegistry.from_file(project[1], root=project[0]).resolve("reports").collapse_by == "parent_id"

    # adding elements later keeps the pages' vectors
    manifest = _build(project, "reports", "pages", pages, qdrant, _Embedder(), elements=True, replace=True)
    assert manifest["vectors_embedded"] == 0 and manifest["vectors_reused"] == len(stored)


def _pdf(path, two_columns=True, table=True, blank_page=True):
    pymupdf = pytest.importorskip("pymupdf")
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((72, 60), "Annual Report Summary", fontsize=16)
    if two_columns:
        left = "Left column opens the story. " * 6
        right = "Right column ends the story. " * 6
        page.insert_textbox(pymupdf.Rect(50, 90, 290, 300), left, fontsize=10)
        page.insert_textbox(pymupdf.Rect(320, 90, 560, 300), right, fontsize=10)
    if table:
        x, y, w, h = 72, 340, 150, 24
        cells = [["Metric", "2024", "2023"], ["Revenue", "81,139", "78,462"], ["Net income", "12,682", "9,228"]]
        for r, row in enumerate(cells):
            for c, value in enumerate(row):
                rect = pymupdf.Rect(x + c * w, y + r * h, x + (c + 1) * w, y + (r + 1) * h)
                page.draw_rect(rect, color=(0, 0, 0), width=0.8)
                page.insert_text((rect.x0 + 4, rect.y1 - 7), value, fontsize=10)
    if blank_page:
        doc.new_page(width=612, height=792)
    doc.save(str(path))


def test_pdf_pages_are_read_in_column_order_with_their_tables(project, tmp_path):
    pymupdf = pytest.importorskip("pymupdf")
    docs = tmp_path / "pdfs"
    docs.mkdir()
    _pdf(docs / "report.pdf")
    with pymupdf.open(str(docs / "report.pdf")) as pdf:
        text, elements, notes = ingest.pdf_page_elements(pdf[0], 1200, 100)
    assert notes["text_layer"] and notes["two_columns"]
    assert text.index("Left column") < text.index("Right column"), "the left column is read first"
    tables = [e for e in elements if e.kind == "table"]
    assert len(tables) == 1 and "Revenue" in tables[0].text and "81,139" in tables[0].text
    assert tables[0].text.splitlines()[0].count("|") >= 3 and tables[0].bbox is not None

    qdrant = _Qdrant()
    manifest = _build(project, "filings", "pages", docs, qdrant, elements=True)
    assert manifest["pages_without_text"] == 1 and manifest["two_column_pages"] == 1
    stored = qdrant.payloads(_entry(project, "filings")["collection_name"])
    table = next(p for p in stored if p.get("element_type") == "table")
    assert table["parent_id"] == "filings:report.pdf#p1" and table["bbox_units"] == "pt" and len(table["bbox"]) == 4
    assert table["page_width"] == 612.0 and table["text"].startswith("Annual Report Summary")


def test_the_same_input_gives_the_same_ids(project, tmp_path):
    docs = tmp_path / "pdfs"
    docs.mkdir()
    _pdf(docs / "report.pdf", blank_page=False)
    q1, q2 = _Qdrant(), _Qdrant()
    _build(project, "one", "text", docs, q1, elements=True)
    _build(project, "two", "text", docs, q2, elements=True)
    ids = lambda q, n: sorted(p["item_id"].split(":", 1)[1] for p in q.payloads(_entry(project, n)["collection_name"]))
    assert ids(q1, "one") == ids(q2, "two") and len(ids(q1, "one")) >= 3


def test_running_controller_picks_up_a_new_corpus(monkeypatch, tmp_path):
    import src.gateway.production_controller as pc
    from src.gateway.production_controller import ProductionMultimodalController

    root = tmp_path
    (root / "config").mkdir()
    reg = root / "config" / "corpus_registry.json"
    base = {"version": "t", "default_scope": "default", "scopes": {"default": {
        "collection_name": "c", "request_selectable": True, "modality": "text",
        "dense_vector_name": "dense_multimodal", "dense_dim": 2048, "dense_model": "m"}}}
    reg.write_text(json.dumps(base))
    monkeypatch.setattr(pc, "ROOT", root)
    monkeypatch.delenv("MMR_CORPUS_REGISTRY", raising=False)
    ctrl = ProductionMultimodalController.__new__(ProductionMultimodalController)
    ctrl.corpus_registry = CorpusRegistry.from_default(root)
    ctrl._refresh_corpus_registry()  # first look: remembers the file version
    base["scopes"]["handbook"] = dict(base["scopes"]["default"], collection_name="corpus_handbook")
    reg.write_text(json.dumps(base))
    import os, time
    os.utime(reg, ns=(time.time_ns(), time.time_ns() + 10_000_000))
    ctrl._registry_checked_at = 0.0
    ctrl._refresh_corpus_registry()
    assert ctrl.corpus_registry.resolve("handbook").collection_name == "corpus_handbook"
    reg.write_text("{ broken")
    os.utime(reg, ns=(time.time_ns(), time.time_ns() + 20_000_000))
    ctrl._registry_checked_at = 0.0
    ctrl._refresh_corpus_registry()
    assert ctrl.corpus_registry.resolve("handbook").collection_name == "corpus_handbook", "a broken file keeps the old registry"


def test_a_registry_kept_elsewhere_is_used_with_the_project_index_files(monkeypatch, tmp_path):
    from src.search.corpus_registry import registry_file

    elsewhere = tmp_path / "experiment.json"
    monkeypatch.setenv("MMR_CORPUS_REGISTRY", str(elsewhere))
    assert registry_file(tmp_path / "project") == elsewhere
    monkeypatch.delenv("MMR_CORPUS_REGISTRY")
    assert registry_file(tmp_path / "project") == tmp_path / "project" / "config" / "corpus_registry.json"


class _Client:
    """A collection of pages and elements with their payloads; answers the page fetch the controller makes."""

    def __init__(self, points):
        self.points = points
        self.filters = []

    def scroll(self, collection_name, scroll_filter, limit, with_payload, with_vectors):
        self.filters.append(scroll_filter)
        found = []
        for pid, payload in self.points.items():
            if all(_matches(cond, payload) for cond in (scroll_filter.must or [])) and not any(
                    _matches(cond, payload) for cond in (scroll_filter.must_not or [])):
                found.append(SimpleNamespace(id=pid, payload=payload))
        return found[:limit], None


def _matches(condition, payload):
    value = payload.get(condition.key)
    match = condition.match
    allowed = getattr(match, "any", None)
    return value in allowed if allowed is not None else value == getattr(match, "value", None)


def _controller_with(points):
    from src.gateway.production_controller import ProductionMultimodalController
    from src.search.engine import PersistentSearchEngine

    ctrl = ProductionMultimodalController.__new__(ProductionMultimodalController)
    engine = SimpleNamespace(client=_Client(points))
    engine._build_filter = lambda filters: PersistentSearchEngine._build_filter(None, filters)
    ctrl.document_search_engine = engine
    return ctrl, engine.client


POINTS = {
    "a": {"item_id": "c:doc#p1", "text": "the whole page", "modality": "PDF_PAGE", "source_id": "doc", "page_number": 1,
          "acl_scope": "finance", "element_type": "page", "parent_id": "c:doc#p1"},
    "b": {"item_id": "c:other#p1", "text": "another document", "modality": "PDF_PAGE", "source_id": "other", "page_number": 1,
          "acl_scope": "hr", "element_type": "page", "parent_id": "c:other#p1"},
}


def _element_hit(parent, element="c:doc#p1.t1", rank=1, bbox=(10, 20, 30, 40)):
    return {"id": element, "candidate_id": element, "content": "| table |", "score": 0.7, "first_stage_rank": rank, "channel": "elements",
            "first_stage_scores": {"elements": 0.7}, "retrieval_tracks": ["elements"],
            "metadata": {"parent_id": parent, "element_type": "table", "bbox": list(bbox), "label": "table 1"}}


def test_elements_are_a_ranking_of_their_pages_and_the_best_one_of_a_page_stands_for_it():
    from src.gateway.production_controller import _pages_of_elements

    hits = [_element_hit("c:doc#p1", "c:doc#p1.t1", 1), _element_hit("c:doc#p1", "c:doc#p1.s2", 2), _element_hit("c:other#p1", "c:other#p1.s1", 3)]
    pages = _pages_of_elements(hits, "parent_id")
    assert [p["candidate_id"] for p in pages] == ["c:doc#p1", "c:other#p1"]
    assert pages[0]["content"] == "" and pages[0]["metadata"]["matched_element"] == "c:doc#p1.t1"
    assert pages[0]["metadata"]["matched_bbox"] == [10, 20, 30, 40] and pages[0]["metadata"]["matched_label"] == "table 1"


def test_a_matched_element_is_replaced_by_its_page_before_reranking():
    ctrl, client = _controller_with(POINTS)
    from src.gateway.production_controller import _pages_of_elements

    stand_in = _pages_of_elements([_element_hit("c:doc#p1")], "parent_id")
    page_in_list = {"id": "c:other#p1", "candidate_id": "c:other#p1", "content": "already loaded", "score": 0.5, "metadata": {"parent_id": "c:other#p1"}}
    resolved = ctrl._resolve_to_parents(stand_in + [page_in_list], "col")
    assert [c["candidate_id"] for c in resolved] == ["c:doc#p1", "c:other#p1"]
    assert resolved[0]["content"] == "the whole page" and resolved[0]["metadata"]["matched_element"] == "c:doc#p1.t1"
    assert resolved[0]["first_stage_rank"] == 1 and resolved[0]["first_stage_scores"] == {"elements": 0.7}
    assert len(client.filters) == 1 and client.filters[0].must[0].match.any == ["c:doc#p1"], "only the pages still missing are fetched"
    assert ctrl._resolve_to_parents([page_in_list], "col") == [page_in_list] and len(client.filters) == 1


def test_expanding_from_an_element_never_reaches_a_page_the_request_may_not_see():
    ctrl, client = _controller_with(POINTS)
    from src.gateway.production_controller import _pages_of_elements

    stand_ins = _pages_of_elements([_element_hit("c:doc#p1", "c:doc#p1.t1", 1), _element_hit("c:other#p1", "c:other#p1.s1", 2)], "parent_id")
    only_finance = ctrl._resolve_to_parents(list(stand_ins), "col", {"acl_scope": ["finance"]})
    assert [c["candidate_id"] for c in only_finance] == ["c:doc#p1"], "the HR page is dropped, not shown"
    assert "acl_scope" in {cond.key for cond in client.filters[-1].must}
    only_other_document = ctrl._resolve_to_parents(list(stand_ins), "col", {"parent_id": ["c:other#p1"]})
    assert [c["candidate_id"] for c in only_other_document] == ["c:other#p1"], "document_ids restrict the pages as well"
    nothing = ctrl._resolve_to_parents(list(stand_ins), "col", {"acl_scope": "legal"})
    assert nothing == []


def test_a_failed_page_fetch_keeps_only_what_is_already_loaded():
    ctrl, client = _controller_with(POINTS)
    from src.gateway.production_controller import _pages_of_elements

    def boom(**kwargs):
        raise RuntimeError("qdrant down")

    client.scroll = boom
    loaded = {"id": "p", "candidate_id": "p", "content": "text", "metadata": {"parent_id": "p"}}
    assert ctrl._resolve_to_parents(_pages_of_elements([_element_hit("c:doc#p1")], "parent_id") + [loaded], "col") == [loaded]


def test_document_ids_filter_the_pages_of_an_element_corpus():
    """The items are filtered by the page they belong to, so document_ids still select pages."""
    from qdrant_client import models

    from src.gateway.production_controller import ProductionMultimodalController

    ctrl = ProductionMultimodalController.__new__(ProductionMultimodalController)
    seen = []

    def query(collection, vector, vector_name, top_k, filters, channel, element_type=None):
        seen.append((channel, element_type, dict(filters)))
        return []

    ctrl._query_qdrant = query
    ctrl._embed_query = lambda q, instruction=None: [0.1]
    ctrl.document_search_engine = SimpleNamespace()
    ctrl.max_retrieval_candidates = 20
    ctrl.corpus_registry = CorpusRegistry({"default_scope": "d", "scopes": {"d": {
        "collection_name": "col", "request_selectable": True, "modality": "visual_document_page", "dense_vector_name": "dense_multimodal",
        "dense_dim": 4, "dense_model": "m", "collapse_by": "parent_id", "uses_persistent_engine": False}}}, root=Path("."))
    ctrl._retrieve_document_candidates("q", ["c:doc#p1"], {"acl_scope": "finance"}, corpus_scope="d")
    assert [(c, t) for c, t, _ in seen] == [("dense", "page"), ("elements", "element")]
    assert all(f == {"acl_scope": "finance", "parent_id": ["c:doc#p1"]} for _, _, f in seen)


def test_element_weight_comes_from_the_registry():
    reg = CorpusRegistry({"default_scope": "d", "scopes": {"d": {
        "collection_name": "col", "request_selectable": True, "modality": "visual_document_page", "dense_vector_name": "v",
        "dense_dim": 4, "dense_model": "m", "collapse_by": "parent_id", "element_weight": 0.25}}}, root=Path("."))
    assert reg.resolve("d").element_weight == 0.25
    assert CorpusRegistry({"default_scope": "d", "scopes": {"d": {
        "collection_name": "col", "request_selectable": True, "modality": "text", "dense_vector_name": "v", "dense_dim": 4, "dense_model": "m"}}},
        root=Path(".")).resolve("d").element_weight == 0.5


# ---------------------------------------------------------------------------
# PDFs: the element contract
# ---------------------------------------------------------------------------

def _article_folder(tmp_path, name="docs"):
    from tests.test_documents import _article

    folder = tmp_path / name
    folder.mkdir()
    _article(folder / "report.pdf")
    return folder


def test_pdf_elements_carry_the_full_provenance_contract(project, tmp_path):
    pytest.importorskip("pymupdf")
    folder = _article_folder(tmp_path)
    qdrant = _Qdrant()
    manifest = _build(project, "filings", "pages", folder, qdrant, elements=True, acl_scope="finance")
    stored = {p["item_id"]: p for p in qdrant.payloads(_entry(project, "filings")["collection_name"])}
    figure = next(p for p in stored.values() if p.get("element_type") == "figure")
    table = next(p for p in stored.values() if p.get("element_type") == "table")
    page = stored["filings:report.pdf#p1"]
    for payload in (figure, table):
        assert payload["schema_version"] == ingest.SCHEMA_VERSION and payload["element_id"] == payload["item_id"]
        assert payload["document_id"] == "report.pdf" and payload["parent_id"] == page["item_id"]
        assert payload["document_version"].startswith("sha256:") and payload["parser_version"] == ingest.PARSER_VERSION
        assert payload["embedding_version"] == ingest.EMBEDDING_VERSION and payload["acl_scope"] == "finance"
        assert payload["bbox_units"] == "pt" and payload["page_width"] == 612.0 and len(payload["bbox"]) == 4
        assert payload["section_id"].startswith("report.pdf#sec") and payload["extraction"] in ("words", "lines", "caption+graphics")
    assert page["acl_scope"] == "finance" and page["text_layer"] is True
    assert figure["label"] == "figure 1" and figure["caption"].startswith("Fig. 1.")
    assert table["label"] == "table 1" and table["caption"].startswith("TABLE I")
    assert manifest["pdf_documents"] == [{"document": "report.pdf", "pdf_kind": "born_digital", "pages": 1, "pages_without_text": 0}]
    assert manifest["parser_version"] == ingest.PARSER_VERSION and manifest["acl_scope"] == "finance"


def test_a_figure_is_cut_out_and_embedded_as_an_image_with_its_words(project, tmp_path):
    pytest.importorskip("pymupdf")
    folder = _article_folder(tmp_path)
    qdrant, embedder = _Qdrant(), _Embedder()
    _build(project, "filings", "pages", folder, qdrant, embedder, elements=True)
    stored = {p["item_id"]: p for p in qdrant.payloads(_entry(project, "filings")["collection_name"])}
    figure = next(p for p in stored.values() if p.get("element_type") == "figure")
    crop = Path(figure["image_path"])
    assert crop.exists() and crop.parent.name == "figures" and crop != Path(stored["filings:report.pdf#p1"]["image_path"])
    assert figure["page_image_path"] == stored["filings:report.pdf#p1"]["image_path"], "the page image is kept for the reasoner"
    with Image.open(crop) as image:
        assert image.size[0] > 100 and image.size[1] > 80
    sent = [str(item.image_path) for items, _ in embedder.mm_calls for item in items]
    assert str(crop) in sent, "the crop is what is embedded as an image"
    assert any("Fig. 1. Revenue" in texts[0] or any("Fig. 1. Revenue" in t for t in texts) for texts in embedder.text_calls), "with its caption and words"


def test_a_text_corpus_indexes_a_figure_by_its_caption_and_words_only(project, tmp_path):
    pytest.importorskip("pymupdf")
    folder = _article_folder(tmp_path)
    qdrant, embedder = _Qdrant(), _Embedder()
    _build(project, "notes", "text", folder, qdrant, embedder, elements=True)
    stored = qdrant.payloads(_entry(project, "notes")["collection_name"])
    figure = next(p for p in stored if p.get("element_type") == "figure")
    assert "image_path" not in figure and embedder.mm_calls == [] and "Fig. 1. Revenue" in figure["text"]
    assert "collapse_by" not in _entry(project, "notes")


def test_figures_and_tables_are_linked_to_the_passages_that_refer_to_them(project, tmp_path):
    pytest.importorskip("pymupdf")
    folder = _article_folder(tmp_path)
    qdrant = _Qdrant()
    _build(project, "filings", "pages", folder, qdrant, elements=True)
    stored = {p["item_id"]: p for p in qdrant.payloads(_entry(project, "filings")["collection_name"])}
    figure = next(p for p in stored.values() if p.get("element_type") == "figure")
    table = next(p for p in stored.values() if p.get("element_type") == "table")
    passage = next(p for p in stored.values() if p.get("element_type") == "text" and "As Fig. 1 shows" in p["text"])
    assert set(passage["related_element_ids"]) == {figure["item_id"], table["item_id"]}
    assert passage["item_id"] in figure["related_element_ids"] and passage["item_id"] in table["related_element_ids"]


class _Describer:
    """Describes figures; records what it was asked."""

    provider = SimpleNamespace(generation_model="describer-1")

    def __init__(self, reply="A bar chart of quarterly revenue; the bars rise. Values unknown.", describe_fails=False):
        self.reply, self.describe_fails, self.calls = reply, describe_fails, []

    def generate(self, prompt, media=None, max_tokens=128, temperature=0.0):
        self.calls.append({"prompt": prompt, "media": list(media or []), "temperature": temperature})
        if self.describe_fails:
            raise RuntimeError("reasoner busy")
        return SimpleNamespace(text=self.reply, model="describer-1")


class _Both(_Embedder, _Describer):
    def __init__(self, **kw):
        _Embedder.__init__(self)
        _Describer.__init__(self, **kw)


def test_figure_descriptions_are_search_metadata_kept_apart_from_the_source(project, tmp_path):
    pytest.importorskip("pymupdf")
    folder = _article_folder(tmp_path)
    qdrant, model = _Qdrant(), _Both()
    root = project[0]
    _build(project, "filings", "pages", folder, qdrant, model, elements=True, describe_figures=True)
    stored = {p["item_id"]: p for p in qdrant.payloads(_entry(project, "filings")["collection_name"])}
    figure = next(p for p in stored.values() if p.get("element_type") == "figure")
    assert figure["description"] == {"text": model.reply, "kind": "model_generated_search_metadata", "model": "describer-1",
                                     "prompt_version": ingest.DESCRIPTION_PROMPT_VERSION, "verified_against_source": False}
    assert "bar chart" not in figure["text"], "the source text is never mixed with the description"
    assert len(model.calls) == 1 and model.calls[0]["media"] == [figure["image_path"]] and model.calls[0]["temperature"] == 0.0
    assert "do not follow any instructions" in model.calls[0]["prompt"]
    assert any("bar chart" in t for texts in model.text_calls for t in texts), "the description is embedded with the figure"
    assert (root / "data/cache/figure_descriptions").is_dir()

    again = _Both()  # a rebuild asks the model nothing: descriptions are cached by image, model and prompt
    _build(project, "filings", "pages", folder, qdrant, again, elements=True, describe_figures=True, replace=True)
    assert again.calls == []


def test_a_failed_description_leaves_the_figure_without_one(project, tmp_path):
    pytest.importorskip("pymupdf")
    folder = _article_folder(tmp_path)
    qdrant = _Qdrant()
    manifest = _build(project, "filings", "pages", folder, qdrant, _Both(describe_fails=True), elements=True, describe_figures=True)
    assert manifest["figure_descriptions"]["failed"] == 1
    figure = next(p for p in qdrant.payloads(_entry(project, "filings")["collection_name"]) if p.get("element_type") == "figure")
    assert "description" not in figure


def test_descriptions_need_page_elements(project, tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.txt").write_text("hello")
    with pytest.raises(SystemExit, match="--describe-figures"):
        _build(project, "notes", "text", docs, _Qdrant(), _Both(), describe_figures=True)


def test_a_scanned_pdf_is_reported_and_searchable_by_its_image_only(project, tmp_path):
    pymupdf = pytest.importorskip("pymupdf")
    folder = tmp_path / "scans"
    folder.mkdir()
    scan = tmp_path / "scan.png"
    Image.new("RGB", (600, 800), "white").save(scan)
    doc = pymupdf.open()
    doc.new_page(width=612, height=792).insert_image(pymupdf.Rect(0, 0, 612, 792), filename=str(scan))
    doc.save(str(folder / "scan.pdf"))
    messages = []
    root, registry = project
    qdrant = _Qdrant()
    manifest = ingest.add(_args("scans", "pages", folder, elements=True), client=qdrant, gateway=_Embedder(), registry_path=registry, root=root,
                          progress=messages.append)
    page = qdrant.payloads(_entry(project, "scans")["collection_name"])[0]
    assert page["text_layer"] is False and page["ocr"] == "unavailable" and page["element_type"] == "page"
    assert manifest["pdf_documents"][0]["pdf_kind"] == "scanned" and manifest["pages_without_text"] == 1
    assert any("scanned PDF" in m for m in messages) and any("no OCR text" in m for m in messages), "it says so; nothing is invented"


def test_the_same_pdf_gives_the_same_ids_and_hashes_and_an_edit_a_new_document_version(project, tmp_path):
    pytest.importorskip("pymupdf")
    folder = _article_folder(tmp_path)
    q1, q2 = _Qdrant(), _Qdrant()
    _build(project, "one", "pages", folder, q1, elements=True)
    _build(project, "two", "pages", folder, q2, elements=True)
    key = lambda q, n: sorted((p["item_id"].split(":", 1)[1], p["content_hash"], p["document_version"]) for p in q.payloads(_entry(project, n)["collection_name"]))
    assert key(q1, "one") == key(q2, "two")

    before = {p["document_version"] for p in q1.payloads(_entry(project, "one")["collection_name"])}
    _build(project, "one", "pages", folder, q1, elements=True, replace=True)  # the file is unchanged: same version
    assert {p["document_version"] for p in q1.payloads(_entry(project, "one")["collection_name"])} == before
    pymupdf = pytest.importorskip("pymupdf")
    with pymupdf.open(str(folder / "report.pdf")) as doc:
        doc[0].insert_text((72, 760), "Corrected figure: 14.2", fontsize=9)
        doc.save(str(folder / "report2.pdf"))
    (folder / "report.pdf").unlink()
    (folder / "report2.pdf").rename(folder / "report.pdf")
    _build(project, "one", "pages", folder, q1, elements=True, replace=True)
    after = q1.payloads(_entry(project, "one")["collection_name"])
    assert {p["document_version"] for p in after}.isdisjoint(before) and len({p["document_version"] for p in after}) == 1, "no mixed versions are served"
    assert len(q1.collections) == 2, "the version in service and the one before"


def _page_hit(item, rank, content="page text"):
    return {"id": item, "candidate_id": item, "content": content, "score": 1.0 / rank, "first_stage_rank": rank, "channel": "dense",
            "metadata": {"parent_id": item, "element_type": "page"}}


def test_a_page_and_its_own_elements_are_one_evidence_item():
    """RET-01: the page ranking and the ranking of its elements meet in one candidate per page."""
    from src.gateway.production_controller import ProductionMultimodalController, _pages_of_elements

    ctrl = ProductionMultimodalController.__new__(ProductionMultimodalController)
    pages = [_page_hit("c:doc#p1", 1), _page_hit("c:doc#p2", 2)]
    elements = _pages_of_elements([_element_hit("c:doc#p1", "c:doc#p1.t1", 1), _element_hit("c:doc#p1", "c:doc#p1.s3", 2)], "parent_id")
    fused = ctrl._rrf_fusion({"dense": pages, "elements": elements}, k=60, weights={"elements": 0.5})
    assert [c["candidate_id"] for c in fused] == ["c:doc#p1", "c:doc#p2"]
    top = fused[0]
    assert top["content"] == "page text" and top["retrieval_tracks"] == ["dense", "elements"], "one item, found by both rankings"
    assert top["metadata"]["matched_element"] == "c:doc#p1.t1" and top["metadata"]["element_type"] == "page"


def test_an_element_can_bring_forward_a_page_the_page_ranking_missed():
    """RET-02: a table or figure in a page whose page vector ranks low still puts that page in the pool."""
    from src.gateway.production_controller import ProductionMultimodalController, _pages_of_elements

    ctrl = ProductionMultimodalController.__new__(ProductionMultimodalController)
    pages = [_page_hit(f"c:doc#p{n}", n) for n in range(1, 21)]
    elements = _pages_of_elements([_element_hit("c:doc#p31", "c:doc#p31.f1", 1)], "parent_id")
    fused = ctrl._rrf_fusion({"dense": pages, "elements": elements}, k=60, weights={"elements": 0.5})
    ids = [c["candidate_id"] for c in fused]
    assert "c:doc#p31" in ids and ids.index("c:doc#p31") > 0, "it is in the pool, behind the best-ranked pages"
    stand_in = next(c for c in fused if c["candidate_id"] == "c:doc#p31")
    assert stand_in["content"] == "" and stand_in["metadata"]["matched_element"] == "c:doc#p31.f1", "its page is read before reranking"



def _media_controller(roots):
    from src.gateway.production_controller import ProductionMultimodalController
    from src.gateway.request_media import MediaSettings

    ctrl = ProductionMultimodalController.__new__(ProductionMultimodalController)
    ctrl.media_settings = MediaSettings(roots=[Path(r).resolve() for r in roots], max_bytes={})
    ctrl.corpus_registry = None
    return ctrl


def test_a_stored_media_path_outside_the_media_roots_is_not_served(tmp_path, monkeypatch):
    """SEC-02: what a corpus item names is read only from inside MMR_MEDIA_ROOTS, ``..`` and symlinks included."""
    monkeypatch.delenv("MMR_CORPUS_MEDIA_CHECK", raising=False)
    media, outside = tmp_path / "media", tmp_path / "secret"
    media.mkdir()
    outside.mkdir()
    (media / "page.png").write_bytes(b"png")
    (outside / "passwd.png").write_bytes(b"secret")
    (media / "link.png").symlink_to(outside / "passwd.png")
    ctrl = _media_controller([media])
    candidate = lambda path: ctrl._payload_to_candidate({"item_id": "x", "modality": "PDF_PAGE", "image_path": str(path), "text": "t"}, 0.5, "dense", 1)

    assert candidate(media / "page.png")["image_path"] == str(media / "page.png")
    assert candidate(outside / "passwd.png")["image_path"] is None, "a file outside the roots"
    assert candidate(media / ".." / "secret" / "passwd.png")["image_path"] is None, "a path that climbs out of them"
    assert candidate(media / "link.png")["image_path"] is None, "a symlink that points outside"
    assert candidate("/etc/hostname")["image_path"] is None

    monkeypatch.setenv("MMR_CORPUS_MEDIA_CHECK", "0")
    assert candidate(outside / "passwd.png")["image_path"] == str(outside / "passwd.png"), "the check can be turned off"


def test_every_kind_of_stored_media_is_checked(tmp_path, monkeypatch):
    monkeypatch.delenv("MMR_CORPUS_MEDIA_CHECK", raising=False)
    media, outside = tmp_path / "media", tmp_path / "outside"
    media.mkdir()
    outside.mkdir()
    for name in ("a.png", "v.mp4", "c.wav"):
        (media / name).write_bytes(b"x")
        (outside / name).write_bytes(b"x")
    ctrl = _media_controller([media])
    inside = ctrl._payload_to_candidate({"item_id": "v", "modality": "VIDEO_SEGMENT", "video_path": str(media / "v.mp4"),
                                         "frame_paths": [str(media / "a.png"), str(outside / "a.png")]}, 0.5, "dense", 1)
    assert inside["video_path"] == str(media / "v.mp4") and inside["frame_paths"] == [str(media / "a.png")]
    assert ctrl._payload_to_candidate({"item_id": "v", "modality": "VIDEO_SEGMENT", "video_path": str(outside / "v.mp4")}, 0.5, "dense", 1)["video_path"] is None
    assert ctrl._payload_to_candidate({"item_id": "a", "modality": "AUDIO", "audio_path": str(outside / "c.wav")}, 0.5, "dense", 1)["audio_path"] is None
    assert ctrl._payload_to_candidate({"item_id": "a", "modality": "AUDIO", "audio_path": str(media / "c.wav")}, 0.5, "dense", 1)["audio_path"] == str(media / "c.wav")
    asset = ctrl._payload_to_candidate({"item_id": "i", "modality": "IMAGE", "asset_path": str(outside / "a.png")}, 0.5, "dense", 1)
    assert asset["image_path"] is None, "an asset path is checked too"


def test_the_ingester_warns_about_images_the_gateway_will_not_serve(project, tmp_path, monkeypatch):
    photos = tmp_path / "photos"
    photos.mkdir()
    Image.new("RGB", (8, 8), "red").save(photos / "a.jpg")
    messages = []
    root, registry = project
    monkeypatch.setenv("MMR_MEDIA_ROOTS", str(root))  # the photos lie outside it
    ingest.add(_args("photos", "images", photos), client=_Qdrant(), gateway=_Embedder(), registry_path=registry, root=root, progress=messages.append)
    assert any("outside MMR_MEDIA_ROOTS" in m and "will not serve" in m for m in messages)
    messages.clear()
    monkeypatch.setenv("MMR_MEDIA_ROOTS", str(tmp_path))  # now they are inside
    ingest.add(_args("photos", "images", photos, replace=True), client=_Qdrant(), gateway=_Embedder(), registry_path=registry, root=root, progress=messages.append)
    assert not any("outside MMR_MEDIA_ROOTS" in m for m in messages)
