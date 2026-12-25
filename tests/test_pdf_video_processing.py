from __future__ import annotations

import tempfile
from pathlib import Path
import numpy as np
import pytest
from PIL import Image
import pymupdf

from src.multimodal_schema import ModalityType
from src.pdf_page_processor import PDFPageProcessor, PDFProcessingError, process_pdf_pages
from src.video_segmenter import VideoSegmenter, VideoSegmentationError, segment_video


def test_pdf_page_processor_renders_and_extracts_text():
    # Create a small temporary PDF using PyMuPDF
    with tempfile.TemporaryDirectory() as tmp_dir:
        pdf_path = Path(tmp_dir) / "test_doc.pdf"
        doc = pymupdf.open()
        p1 = doc.new_page()
        p1.insert_text((50, 50), "Page 1 Multimodal Architecture Overview")
        p2 = doc.new_page()
        p2.insert_text((50, 50), "Page 2 Vector Storage and Indexing Details")
        doc.save(str(pdf_path))
        doc.close()

        render_dir = Path(tmp_dir) / "rendered"
        processor = PDFPageProcessor(output_dir=str(render_dir), dpi=72)
        units = processor.process_pdf(pdf_path)

        assert len(units) == 2
        assert units[0].page_number == 1
        assert "Page 1" in units[0].text
        assert units[0].image_path is not None
        assert Path(units[0].image_path).exists()
        assert units[0].modality == ModalityType.PDF_PAGE

        assert units[1].page_number == 2
        assert "Page 2" in units[1].text


def test_pdf_page_processor_corrupted_file():
    with tempfile.TemporaryDirectory() as tmp_dir:
        corrupt_path = Path(tmp_dir) / "corrupt.pdf"
        corrupt_path.write_bytes(b"%PDF-1.4\ncorrupted content that cannot be parsed")
        processor = PDFPageProcessor(output_dir=tmp_dir)
        with pytest.raises(PDFProcessingError):
            processor.process_pdf(corrupt_path)


def test_video_segmenter_handles_nonexistent_and_corrupt():
    with pytest.raises(FileNotFoundError):
        segment_video("non_existent_file.mp4")

    with tempfile.TemporaryDirectory() as tmp_dir:
        fake_video = Path(tmp_dir) / "fake.mp4"
        fake_video.write_bytes(b"not a valid video format")
        with pytest.raises(VideoSegmentationError):
            segment_video(fake_video)


def test_video_segmenter_on_sample_video():
    video_path = Path("assets/screen-recording-2026-04-30-at-150253-kfpgqw1z_TlZ3N0AA.mp4")
    if not video_path.exists():
        pytest.skip("Test video fixture not found")

    with tempfile.TemporaryDirectory() as tmp_dir:
        units = segment_video(
            video_path,
            output_frame_dir=tmp_dir,
            segment_duration_sec=5.0,
            segment_overlap_sec=1.0,
            frames_per_segment=2,
        )
        assert len(units) > 0
        first_unit = units[0]
        assert first_unit.modality == ModalityType.VIDEO_SEGMENT
        assert first_unit.start_timestamp == 0.0
        assert first_unit.end_timestamp > 0.0
        assert len(first_unit.frame_paths) == 2
        for fp in first_unit.frame_paths:
            assert Path(fp).exists()
