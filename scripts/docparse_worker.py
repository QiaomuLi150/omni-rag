"""Document parsing in an isolated environment (Docling, RapidOCR); prints JSON.

Run with the Python of the separate environment that holds those packages
(``.venv-docparse``), never the gateway's: the ingester calls it as a
subprocess (``src/documents/external.py``) so the heavy dependencies stay out
of the serving environment.  GPUs are hidden from it; it runs on the CPU.

    python scripts/docparse_worker.py convert FILE.pdf [--no-ocr]
    python scripts/docparse_worker.py ocr IMAGE.png [IMAGE.png ...]

``convert`` prints, per page (1-based), the page size in points and the items
Docling found in reading order, each with its kind (text, heading, caption,
table, figure, list, footnote, furniture), its box in points with the origin at
the top left, and for tables the grid of cells.  ``ocr`` prints, for each image,
its size and the lines RapidOCR read, each with its box (pixels) and score.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import os
import sys
import warnings

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # CPU only: the GPUs belong to the serving stack
warnings.filterwarnings("ignore")

KINDS = {
    "text": "text", "paragraph": "text", "section_header": "heading", "title": "heading", "caption": "caption",
    "list_item": "list", "footnote": "footnote", "page_header": "furniture", "page_footer": "furniture",
    "formula": "text", "code": "text", "table": "table", "picture": "figure", "chart": "figure",
}


def _box(prov, height: float):
    box = prov.bbox.to_top_left_origin(page_height=height)
    return [round(float(box.l), 1), round(float(box.t), 1), round(float(box.r), 1), round(float(box.b), 1)]


def convert(path: str, ocr: bool) -> dict:
    import docling
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    options = PdfPipelineOptions()
    options.do_ocr = ocr
    options.do_table_structure = True
    converter = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})
    document = converter.convert(path).document
    pages = {n: {"width": float(p.size.width), "height": float(p.size.height), "items": []} for n, p in document.pages.items()}
    for item, _level in document.iterate_items():
        if not getattr(item, "prov", None):
            continue
        prov = item.prov[0]
        page = pages[prov.page_no]
        label = str(getattr(item.label, "value", item.label))
        entry = {"kind": KINDS.get(label, "text"), "label": label, "bbox": _box(prov, page["height"])}
        if entry["kind"] == "table":
            grid = [[(cell.text or "").strip() for cell in row] for row in item.data.grid]
            entry.update({"rows": grid, "markdown": item.export_to_markdown(document)})
        elif entry["kind"] == "figure":
            entry["text"] = ""
        else:
            entry["text"] = (item.text or "").strip()
        pages[prov.page_no]["items"].append(entry)
    return {"parser": f"docling {docling.__version__}", "ocr": "rapidocr" if ocr else None,
            "pages": {str(n): p for n, p in sorted(pages.items())}}


def ocr(paths: list) -> dict:
    """One model load for any number of images: [{file, width, height, lines: [{text, bbox, score}]}]."""
    import rapidocr
    from PIL import Image
    from rapidocr import RapidOCR

    engine = RapidOCR()
    images = []
    for path in paths:
        with Image.open(path) as image:
            width, height = image.size
        result = engine(path)
        lines = []
        if result is not None and result.txts:
            for text, box, score in zip(result.txts, result.boxes, result.scores):
                xs, ys = [float(p[0]) for p in box], [float(p[1]) for p in box]
                lines.append({"text": text, "bbox": [round(min(xs), 1), round(min(ys), 1), round(max(xs), 1), round(max(ys), 1)],
                              "score": round(float(score), 3)})
        images.append({"file": path, "width": width, "height": height, "lines": lines})
    return {"engine": f"rapidocr {getattr(rapidocr, '__version__', '')}".strip(), "images": images}


def capabilities() -> dict:
    """Report isolated-worker packages without loading parser or OCR models."""
    packages = {}
    for module, distribution in (("rapidocr", "rapidocr"), ("docling", "docling")):
        try:
            installed = importlib.util.find_spec(module) is not None
        except (ImportError, ValueError):
            installed = False
        try:
            version = importlib.metadata.version(distribution) if installed else None
        except importlib.metadata.PackageNotFoundError:
            version = "unknown"
        packages[module] = {"available": installed, "version": version}
    ocr_available = packages["rapidocr"]["available"]
    return {
        "worker": "docparse_worker",
        "ocr_available": ocr_available,
        "ocr_engine": "RapidOCR" if ocr_available else None,
        "pdf_parser_available": packages["docling"]["available"],
        "packages": packages,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("convert")
    c.add_argument("file")
    c.add_argument("--no-ocr", action="store_true")
    o = sub.add_parser("ocr")
    o.add_argument("files", nargs="+")
    sub.add_parser("capabilities")
    args = parser.parse_args()
    if args.command == "convert":
        out = convert(args.file, not args.no_ocr)
    elif args.command == "ocr":
        out = ocr(args.files)
    else:
        out = capabilities()
    sys.stdout.write(json.dumps(out, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
