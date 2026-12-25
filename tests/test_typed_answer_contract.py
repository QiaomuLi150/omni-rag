"""Deterministic tests for the opt-in typed answer/citation contract."""

import json
from types import SimpleNamespace

import pytest

from src.gateway.typed_answer_contract import (
    ANSWERED,
    CONTRACT_ANSWER_CITATIONS,
    CONTRACT_ANSWER_ONLY,
    INSUFFICIENT_EVIDENCE,
    TypedContractError,
    attach_authorized_citations,
    json_schema,
    parse,
    response_format,
)
from src.agent.schemas import SearchEvidence
from src.gateway.production_controller import ProductionMultimodalController, ProductionRoute, release_public_answer


class _TypedReaderGateway:
    def __init__(self, text):
        self.text = text
        self.calls = []

    def generate(self, prompt, media=None, max_tokens=128, temperature=0.0, response_format=None):
        self.calls.append({"prompt": prompt, "media": list(media or []), "max_tokens": max_tokens, "response_format": response_format})
        return SimpleNamespace(
            text=self.text,
            model="fake-reader",
            backend="fake",
            request_id=f"fake-{len(self.calls)}",
            prompt_tokens=10,
            completion_tokens=5,
            latency_ms=1.0,
            finish_reason="stop",
        )


def _typed_controller(monkeypatch, text):
    monkeypatch.setenv("MMR_READER_FINGERPRINT_KEY", "typed-test-secret")
    monkeypatch.setenv("MMR_READER_TYPED_CONTRACT", CONTRACT_ANSWER_CITATIONS)
    ctrl = ProductionMultimodalController.__new__(ProductionMultimodalController)
    ctrl.gateway = _TypedReaderGateway(text)
    ctrl.max_model_calls = 4
    ctrl.max_generation_tokens = 128
    ctrl.max_image_pages = 1
    return ctrl


def _typed_evidence():
    return [SearchEvidence(evidence_id="d1", candidate_id="d1", source_id="source-d1", source_name="source-d1", modality="TEXT", text="Supported source claim.", citation_token="[d1]", metadata={})]


def test_answer_only_schema_is_strict_and_minimal():
    schema = json_schema(CONTRACT_ANSWER_ONLY)
    assert schema["additionalProperties"] is False
    assert schema["required"] == ["answer", "status"]
    assert "citations" not in schema["properties"]


def test_citation_schema_enumerates_request_scoped_ids():
    schema = json_schema(CONTRACT_ANSWER_CITATIONS, ["request_context_1"])
    assert schema["properties"]["citations"]["items"]["enum"] == ["request_context_1"]
    fmt = response_format(CONTRACT_ANSWER_CITATIONS, ["request_context_1"])
    assert fmt["type"] == "json_schema" and fmt["json_schema"]["strict"] is True


def test_parse_requires_valid_json_and_exact_fields():
    with pytest.raises(TypedContractError):
        parse("not-json", CONTRACT_ANSWER_ONLY)
    with pytest.raises(TypedContractError):
        parse(json.dumps({"answer": "x", "status": ANSWERED, "extra": 1}), CONTRACT_ANSWER_ONLY)


def test_status_answer_consistency_is_strict():
    with pytest.raises(TypedContractError):
        parse(json.dumps({"answer": "", "status": ANSWERED}), CONTRACT_ANSWER_ONLY)
    with pytest.raises(TypedContractError):
        parse(json.dumps({"answer": "guess", "status": INSUFFICIENT_EVIDENCE}), CONTRACT_ANSWER_ONLY)
    parsed = parse(json.dumps({"answer": "INSUFFICIENT_EVIDENCE", "status": INSUFFICIENT_EVIDENCE}), CONTRACT_ANSWER_ONLY)
    assert parsed.answer == "INSUFFICIENT_EVIDENCE"


def test_unknown_and_duplicate_citations_are_rejected():
    with pytest.raises(TypedContractError):
        parse(json.dumps({"answer": "x", "citations": ["other"], "status": ANSWERED}), CONTRACT_ANSWER_CITATIONS, ["authorized"])
    with pytest.raises(TypedContractError):
        parse(json.dumps({"answer": "x", "citations": ["authorized", "authorized"], "status": ANSWERED}), CONTRACT_ANSWER_CITATIONS, ["authorized"])


def test_answered_typed_citation_requires_authorized_citation():
    parsed = parse(json.dumps({"answer": "x", "citations": ["authorized"], "status": ANSWERED}), CONTRACT_ANSWER_CITATIONS, ["authorized"])
    assert parsed.citations == ("authorized",)


def test_insufficient_evidence_cannot_carry_citations():
    with pytest.raises(TypedContractError):
        parse(json.dumps({"answer": "", "citations": ["authorized"], "status": INSUFFICIENT_EVIDENCE}), CONTRACT_ANSWER_CITATIONS, ["authorized"])


def test_typed_citations_are_serialized_without_inventing_ids():
    parsed = parse(json.dumps({"answer": "x", "citations": ["authorized"], "status": ANSWERED}), CONTRACT_ANSWER_CITATIONS, ["authorized"])
    assert attach_authorized_citations(parsed, {"authorized": "[authorized]"}) == "x [authorized]"
    with pytest.raises(TypedContractError):
        attach_authorized_citations(parsed, {})


def test_canonical_release_separates_single_and_multiple_values_from_citations():
    single = parse(json.dumps({"answer": "single value", "citations": ["authorized"], "status": ANSWERED}), CONTRACT_ANSWER_CITATIONS, ["authorized"])
    multiple = parse(json.dumps({"answer": "first value; second value", "citations": ["authorized"], "status": ANSWERED}), CONTRACT_ANSWER_CITATIONS, ["authorized"])
    assert release_public_answer(attach_authorized_citations(single, {"authorized": "[authorized]"}), {"enabled": True, "status": ANSWERED}, single.answer) == "single value"
    assert release_public_answer(attach_authorized_citations(multiple, {"authorized": "[authorized]"}), {"enabled": True, "status": ANSWERED}, multiple.answer) == "first value; second value"
    assert attach_authorized_citations(multiple, {"authorized": "[authorized]"}).endswith("[authorized]")


def test_canonical_release_preserves_legacy_and_abstention_behavior():
    assert release_public_answer("legacy [authorized]", {"enabled": False, "status": "NOT_APPLICABLE"}, "ignored") == "legacy [authorized]"
    assert release_public_answer("", {"enabled": True, "status": INSUFFICIENT_EVIDENCE}, "") == ""


def test_parser_does_not_claim_factual_grounding():
    parsed = parse(json.dumps({"answer": "unsupported", "citations": ["authorized"], "status": ANSWERED}), CONTRACT_ANSWER_CITATIONS, ["authorized"])
    assert parsed.answer == "unsupported"


def test_opt_in_gateway_path_passes_schema_and_keeps_hmac_payload_bound(monkeypatch):
    ctrl = _typed_controller(monkeypatch, json.dumps({"answer": "Supported answer", "citations": ["d1"], "status": "answered"}))
    answer, meta = ctrl._generate_answer("What is supported?", ProductionRoute.QWEN_TEXT, _typed_evidence(), 30.0)
    assert answer == "Supported answer [d1]"
    call = ctrl.gateway.calls[0]
    assert call["response_format"]["type"] == "json_schema"
    assert call["response_format"]["json_schema"]["schema"]["properties"]["citations"]["items"]["enum"] == ["d1"]
    dispatch = meta["reader_dispatches"][0]
    assert dispatch["answer_contract"] == CONTRACT_ANSWER_CITATIONS
    assert dispatch["structured_output"]["enabled"] is True
    assert dispatch["reader_input_fingerprint_status"] == "RECORDED"
    assert meta["typed_contract"]["status"] == "answered"


def test_opt_in_gateway_path_supports_qwen_image(monkeypatch):
    ctrl = _typed_controller(monkeypatch, json.dumps({"answer": "Supported image answer", "citations": ["d1"], "status": "answered"}))
    answer, meta = ctrl._generate_answer("What is shown?", ProductionRoute.QWEN_IMAGE, _typed_evidence(), 30.0)
    assert answer == "Supported image answer [d1]"
    call = ctrl.gateway.calls[0]
    assert call["response_format"]["json_schema"]["schema"]["properties"]["citations"]["items"]["enum"] == ["d1"]
    assert meta["typed_contract"]["enabled"] is True
    assert meta["typed_contract"]["status"] == "answered"
    assert meta["typed_contract"]["citations"] == ["d1"]
    assert meta["typed_contract"]["schema_sha256"]


def test_multi_hop_hint_is_single_call_and_default_off(monkeypatch):
    response = json.dumps({"answer": "Supported answer", "citations": ["d1"], "status": "answered"})
    ctrl = _typed_controller(monkeypatch, response)
    monkeypatch.delenv("MMR_M15K_MULTI_HOP_HINT", raising=False)
    answer, meta = ctrl._generate_answer("What is supported?", ProductionRoute.QWEN_TEXT, _typed_evidence(), 30.0)
    assert answer == "Supported answer [d1]"
    assert len(ctrl.gateway.calls) == 1
    assert meta["reader_intervention"] == {"name": "M15_I_K_MULTI_HOP_REASONING_HINT", "enabled": False}
    assert "Multi-hop evidence hint" not in ctrl.gateway.calls[0]["prompt"]

    ctrl = _typed_controller(monkeypatch, response)
    monkeypatch.setenv("MMR_M15K_MULTI_HOP_HINT", "1")
    answer, meta = ctrl._generate_answer("What is supported?", ProductionRoute.QWEN_TEXT, _typed_evidence(), 30.0)
    assert answer == "Supported answer [d1]"
    assert len(ctrl.gateway.calls) == 1
    assert meta["reader_intervention"] == {"name": "M15_I_K_MULTI_HOP_REASONING_HINT", "enabled": True}
    assert "Multi-hop evidence hint" in ctrl.gateway.calls[0]["prompt"]
    assert meta["reader_dispatches"][0]["reader_intervention"]["enabled"] is True


def test_gold_blind_canonicalization_is_opt_in_and_non_interfering(monkeypatch):
    response = json.dumps({"answer": "Kareena Kapoor", "citations": ["d1"], "status": "answered"})
    ctrl = _typed_controller(monkeypatch, response)
    evidence = [
        SearchEvidence(
            evidence_id="d1",
            candidate_id="d1",
            source_id="source-d1",
            source_name="source-d1",
            modality="TEXT",
            text="Kareena Kapoor, also credited by her married name Kareena Kapoor Khan, is an Indian actress.",
            citation_token="[d1]",
            metadata={},
        )
    ]
    monkeypatch.delenv("MMR_M15L_CANONICALIZE", raising=False)
    answer, meta = ctrl._generate_answer("Which actress earned a debut award?", ProductionRoute.QWEN_TEXT, evidence, 30.0)
    assert answer == "Kareena Kapoor [d1]"
    assert len(ctrl.gateway.calls) == 1
    assert "answer_canonicalization" not in meta

    ctrl = _typed_controller(monkeypatch, response)
    monkeypatch.setenv("MMR_M15L_CANONICALIZE", "1")
    answer, meta = ctrl._generate_answer("Which actress earned a debut award?", ProductionRoute.QWEN_TEXT, evidence, 30.0)
    assert answer == "Kareena Kapoor Khan [d1]"
    assert len(ctrl.gateway.calls) == 1
    assert meta["answer_canonicalization"] == {
        "name": "M15_I_L_GOLD_BLIND_EVIDENCE_CANONICALIZER",
        "enabled": True,
        "changed": True,
        "reason": "EXPLICIT_EVIDENCE_ALIAS",
    }
    assert meta["typed_contract"]["citations"] == ["d1"]
    assert len(meta["reader_dispatches"]) == 1


def test_opt_in_canonicalization_uses_only_typed_citations(monkeypatch):
    response = json.dumps({"answer": "Kareena Kapoor", "citations": ["d1"], "status": "answered"})
    ctrl = _typed_controller(monkeypatch, response)
    evidence = [
        SearchEvidence(
            evidence_id="d1",
            candidate_id="d1",
            source_id="source-d1",
            source_name="source-d1",
            modality="TEXT",
            text="Kareena Kapoor is an Indian actress.",
            citation_token="[d1]",
            metadata={},
        ),
        SearchEvidence(
            evidence_id="d2",
            candidate_id="d2",
            source_id="source-d2",
            source_name="source-d2",
            modality="TEXT",
            text="Kareena Kapoor, also known as Kareena Kapur, is a different source statement.",
            citation_token="[d2]",
            metadata={},
        ),
    ]
    monkeypatch.setenv("MMR_M15L_CANONICALIZE", "1")
    answer, meta = ctrl._generate_answer("Which actress earned a debut award?", ProductionRoute.QWEN_TEXT, evidence, 30.0)
    assert answer == "Kareena Kapoor [d1]"
    assert meta["answer_canonicalization"]["changed"] is False


def test_opt_in_gateway_path_withholds_invalid_typed_citation(monkeypatch):
    ctrl = _typed_controller(monkeypatch, json.dumps({"answer": "Unsupported answer", "citations": ["forged"], "status": "answered"}))
    answer, meta = ctrl._generate_answer("What is supported?", ProductionRoute.QWEN_TEXT, _typed_evidence(), 30.0)
    assert answer == ""
    assert meta["typed_contract"]["status"] == "INVALID"
