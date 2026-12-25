from __future__ import annotations

from functools import lru_cache
import shutil

from PIL import Image
import numpy as np


OCR_ENGINE = "rapidocr_or_pytesseract.optional"


def extract_image_text(image: Image.Image) -> tuple[str, str]:
    try:
        engine = _rapidocr_engine()
        ocr_result, _elapsed = engine(np.array(image.convert("RGB")))
        lines = []
        for item in ocr_result or []:
            if len(item) >= 2 and isinstance(item[1], str):
                text = item[1].strip()
                if text:
                    lines.append(text)
        text = "\n".join(lines).strip()
        if text:
            return text, "OCR completed with rapidocr-onnxruntime."
    except Exception:
        pass

    try:
        import pytesseract

        text = pytesseract.image_to_string(image).strip()
    except Exception as exc:
        return "", f"OCR unavailable: {exc}"
    if not text:
        return "", "OCR found no readable text."
    return text, "OCR completed with pytesseract."


@lru_cache(maxsize=1)
def _rapidocr_engine():
    """The RapidOCR engine, created once: constructing it loads three models."""
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR()


@lru_cache(maxsize=1)
def ocr_status() -> dict:
    """Which OCR engine, if any, can run here.

    ``extract_image_text`` returns empty text when no engine is installed, so
    callers cannot tell "no text in the image" from "no OCR on this machine"
    without asking.
    """
    try:
        import rapidocr_onnxruntime  # noqa: F401

        return {"available": True, "engine": "rapidocr-onnxruntime"}
    except Exception:
        pass
    try:
        import pytesseract  # noqa: F401

        if shutil.which("tesseract"):
            return {"available": True, "engine": "pytesseract"}
        return {"available": False, "engine": None, "reason": "the tesseract program is not installed"}
    except Exception:
        return {"available": False, "engine": None, "reason": "neither rapidocr-onnxruntime nor pytesseract is installed"}
