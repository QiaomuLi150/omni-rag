# core_system: tests that audit milestone report files or evaluation scripts were removed from this copy; the full file is in the original RAG_system/tests/.
"""P30I contract tests; live indexing and gateway runs stay in the runner."""

import json
from pathlib import Path

import pytest

from src.search.corpus_registry import CorpusRegistry, CorpusScopeError


ROOT = Path(__file__).resolve().parents[1]


def test_docvqa_scope_is_explicit_and_default_is_unchanged():
    registry = CorpusRegistry.from_default(ROOT)
    assert registry.resolve(None).scope_id == "default"
    spec = registry.resolve("docvqa_cert")
    assert spec.collection_name == "eval_p3_docvqa_v0005"
    assert spec.modality == "visual_document_page"
    assert spec.request_selectable is True
    assert spec.authorization_mode == "explicit_scope_only"
    assert spec.uses_persistent_engine is False
    assert spec.allow_degraded_fallback is False


@pytest.mark.parametrize("scope,code", [
    ("p30i_unknown_scope", "UNKNOWN_CORPUS_SCOPE"),
    ("eval_p3_images", "UNAUTHORIZED_CORPUS_SCOPE"),
    ("p29a_native_audio", "UNAUTHORIZED_CORPUS_SCOPE"),
])
def test_docvqa_authorization_fails_closed(scope, code):
    with pytest.raises(CorpusScopeError) as exc:
        CorpusRegistry.from_default(ROOT).resolve(scope)
    assert exc.value.code == code


def test_registry_json_contains_required_docvqa_payload_contract():
    config = json.loads((ROOT / "config" / "corpus_registry.json").read_text())
    scope = config["scopes"]["docvqa_cert"]
    assert scope["required_payload"] == {
        "p30i_scope": "docvqa_cert",
        "source_dataset": "lmms-lab/DocVQA",
        "dataset_split": "validation",
    }
    assert config["default_scope"] == "default"


def test_visual_delivery_telemetry_is_audit_only_and_numerical_module_is_not_imported():
    from src.gateway.production_controller import RequestTelemetry

    telemetry = RequestTelemetry(
        request_id="p30i-test",
        timestamp="now",
        route_selected="QWEN_IMAGE",
        routing_reason="test",
        input_modality="TEXT",
        query_length=1,
        retrieval_channels=[],
        context_image_candidate_ids=["doc_1_p1.png"],
    ).to_dict()
    assert telemetry["context_image_candidate_ids"] == ["doc_1_p1.png"]
    controller_text = (ROOT / "src" / "gateway" / "production_controller.py").read_text()
    assert "src.gateway.numerical_reasoning" not in controller_text
