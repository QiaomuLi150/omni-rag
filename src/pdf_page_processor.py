from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional
import pymupdf  # PyMuPDF (fitz)

from .multimodal_schema import ModalityType, MultimodalUnit


class PDFProcessingError(RuntimeError):
    pass


class PDFPageProcessor:
    def __init__(self, output_dir: str = "data/rendered_pages", dpi: int = 150):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.dpi = dpi
        self.zoom = dpi / 72.0

    def process_pdf(
        self,
        pdf_path: str | Path,
        doc_id: Optional[str] = None,
        source_name: Optional[str] = None,
    ) -> List[MultimodalUnit]:
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        doc_id = doc_id or pdf_path.stem
        source_name = source_name or pdf_path.name

        try:
            doc = pymupdf.open(str(pdf_path))
        except Exception as exc:
            raise PDFProcessingError(f"Failed to open PDF {pdf_path}: {exc}") from exc

        if len(doc) == 0:
            doc.close()
            raise PDFProcessingError(f"PDF {pdf_path} contains 0 pages.")

        units: List[MultimodalUnit] = []
        try:
            matrix = pymupdf.Matrix(self.zoom, self.zoom)
            for page_idx in range(len(doc)):
                page = doc[page_idx]
                page_num = page_idx + 1
                text = page.get_text("text").strip()

                # Render page to PNG image
                pix = page.get_pixmap(matrix=matrix, alpha=False)
                image_filename = f"{doc_id}_page_{page_num:04d}.png"
                image_path = self.output_dir / image_filename
                pix.save(str(image_path))

                unit = MultimodalUnit(
                    item_id=f"{doc_id}_p{page_num:04d}",
                    source_id=doc_id,
                    source_name=source_name,
                    modality=ModalityType.PDF_PAGE,
                    parent_id=doc_id,
                    page_number=page_num,
                    text=text,
                    image_path=str(image_path),
                    media_path=str(pdf_path),
                    metadata={
                        "dpi": self.dpi,
                        "width": pix.width,
                        "height": pix.height,
                    },
                )
                units.append(unit)
        finally:
            doc.close()

        return units


def process_pdf_pages(
    pdf_path: str | Path,
    output_dir: str = "data/rendered_pages",
    dpi: int = 150,
    doc_id: Optional[str] = None,
    source_name: Optional[str] = None,
) -> List[MultimodalUnit]:
    processor = PDFPageProcessor(output_dir=output_dir, dpi=dpi)
    return processor.process_pdf(pdf_path, doc_id=doc_id, source_name=source_name)
