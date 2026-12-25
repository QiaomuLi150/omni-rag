"""Deterministic P30G context-budget and feature-flag tests."""

from pathlib import Path

from api.schemas import RequestOptions
from src.gateway.context_budget import (
    EVIDENCE_TRUNCATED,
    PACKED_SUCCESSFULLY,
    ContextBudgetConfig,
    TokenAwareEvidencePackager,
)


ROOT = Path(__file__).resolve().parents[1]


def _evidence(cid: str, text: str, image_path: str | None = None) -> dict:
    return {
        "candidate_id": cid,
        "evidence_id": cid,
        "citation_token": f"[{cid}]",
        "source_id": "doc_a",
        "source_name": "doc_a",
        "page_number": 7,
        "modality": "PDF_PAGE",
        "text": text,
        "image_path": image_path,
        "metadata": {"image_path": image_path, "modality": "PDF_PAGE"},
    }


def test_p30g_text_pack_preserves_identity_and_is_bounded():
    packer = TokenAwareEvidencePackager(ContextBudgetConfig(model_context_limit=1024, prompt_overhead_tokens=100, generation_token_reservation=64))
    result = packer.pack([_evidence("doc_a_7", "| Year | Value |\n| 2023 | 10 |\n| 2024 | 12 |\n" + "long text " * 300)], mode="structured", query="what changed")
    assert result.status in {PACKED_SUCCESSFULLY, EVIDENCE_TRUNCATED}
    assert "doc_a_7" in result.serialized_text
    assert "[doc_a_7]" in result.serialized_text
    assert result.estimated_total_tokens <= 1024
    assert result.blocks[0].table_structure_available is True


def test_p30g_missing_image_degrades_to_text_without_fabrication():
    packer = TokenAwareEvidencePackager()
    result = packer.pack([_evidence("doc_a_7", "source text", "/does/not/exist.jpg")], mode="text_plus_visual", include_images=True)
    assert not result.images
    assert any(item["event"] == "IMAGE_NOT_AVAILABLE" for item in result.diagnostics)
    assert "[doc_a_7]" in result.serialized_text


def test_p30g_request_flag_is_opt_in():
    assert RequestOptions().enable_context_budget is None
    assert RequestOptions(context_budget_mode="bounded_visual", enable_context_budget=True).enable_context_budget is True
