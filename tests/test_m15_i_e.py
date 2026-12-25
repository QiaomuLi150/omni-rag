"""Deterministic M15-I-E evidence-representation checks."""

from types import SimpleNamespace

from src.agent.schemas import EvidenceCitation, SearchEvidence
from src.gateway.production_controller import ProductionMultimodalController, ProductionRoute


class _ReaderGateway:
    def __init__(self):
        self.calls = []

    def generate(self, prompt, media=None, max_tokens=128, temperature=0.0):
        self.calls.append({"prompt": prompt, "media": list(media or []), "max_tokens": max_tokens})
        return SimpleNamespace(
            text="Supported answer [d1].",
            model="fake-reader",
            request_id=f"fake-{len(self.calls)}",
            prompt_tokens=10,
            completion_tokens=5,
            finish_reason="stop",
        )


def _controller(monkeypatch):
    monkeypatch.setenv("MMR_READER_FINGERPRINT_KEY", "m15-i-e-test-secret")
    monkeypatch.setenv("MMR_READER_OBSERVABILITY", "1")
    monkeypatch.delenv("MMR_READER_ANSWER_CONTRACT", raising=False)
    ctrl = ProductionMultimodalController.__new__(ProductionMultimodalController)
    ctrl.gateway = _ReaderGateway()
    ctrl.max_model_calls = 4
    ctrl.max_generation_tokens = 128
    ctrl.max_image_pages = 1
    return ctrl


def _evidence(text, candidate_id="d1", metadata=None):
    return SearchEvidence(
        evidence_id=candidate_id,
        candidate_id=candidate_id,
        source_id=f"source-{candidate_id}",
        source_name=f"source-{candidate_id}",
        modality="TEXT",
        text=text,
        citation_token=f"[{candidate_id}]",
        metadata=metadata or {},
    )


def test_evidence_format_is_legacy_by_default(monkeypatch):
    ctrl = _controller(monkeypatch)
    monkeypatch.delenv("MMR_READER_EVIDENCE_FORMAT", raising=False)
    _, meta = ctrl._generate_answer("What is supported?", ProductionRoute.QWEN_TEXT, [_evidence("original source")], 30.0)
    prompt = ctrl.gateway.calls[0]["prompt"]
    assert "<SOURCE_DOCUMENT>" not in prompt
    assert "original source" in prompt
    dispatch = meta["reader_dispatches"][0]
    assert dispatch["evidence_format"] == "legacy"
    assert dispatch["evidence_contract"]["evidence_format"] == "legacy"


def test_source_structured_format_preserves_selection_and_content(monkeypatch):
    ctrl = _controller(monkeypatch)
    monkeypatch.setenv("MMR_READER_EVIDENCE_FORMAT", "source_structured_v1")
    _, meta = ctrl._generate_answer(
        "What is supported?",
        ProductionRoute.QWEN_TEXT,
        [_evidence("first source", "d1"), _evidence("second source", "d2")],
        30.0,
    )
    prompt = ctrl.gateway.calls[0]["prompt"]
    assert prompt.count("<SOURCE_DOCUMENT>") == 2
    assert prompt.count("<SOURCE_COMPONENT index=0>") == 2
    assert "first source" in prompt and "second source" in prompt
    dispatch = meta["reader_dispatches"][0]
    contract = dispatch["evidence_contract"]
    assert dispatch["evidence_format"] == "source_structured_v1"
    assert contract["selected_evidence_ids"] == ["d1", "d2"]
    assert contract["delivered_canonical_evidence_ids"] == ["d1", "d2"]
    assert contract["evidence_order"] == ["[d1]", "[d2]"]
    assert contract["pack_observation"]["source_component_count"] == 2


def test_source_structured_format_separates_combined_oracle_components(monkeypatch):
    ctrl = _controller(monkeypatch)
    monkeypatch.setenv("MMR_READER_EVIDENCE_FORMAT", "source_structured_v1")
    source_context = {
        "title": "HotpotQA supporting context",
        "text": "Source title: Alpha\nAlpha passage.\n\nSource title: Beta\nBeta passage.",
    }
    summary = ctrl._source_context_component_summary(source_context)
    evidence = _evidence(
        "HotpotQA supporting context\n\nSource title: Alpha\nAlpha passage.\n\nSource title: Beta\nBeta passage.",
        "request_context_1",
        {"source_context": True, "source_context_component_summary": summary},
    )
    _, meta = ctrl._generate_answer("What follows?", ProductionRoute.QWEN_TEXT, [evidence], 30.0)
    prompt = ctrl.gateway.calls[0]["prompt"]
    assert prompt.count("<SOURCE_DOCUMENT>") == 1
    assert prompt.count("<SOURCE_COMPONENT index=") == 2
    assert "Alpha passage." in prompt and "Beta passage." in prompt
    block = meta["reader_dispatches"][0]["evidence_contract"]["evidence_blocks"][0]
    assert block["authorized_source_id"] == "source-request_context_1"
    assert block["source_context_components"]["count"] == 2
    assert meta["reader_dispatches"][0]["evidence_contract"]["pack_observation"]["source_component_count"] == 2


def test_invalid_citation_still_rejects_unsupported_answer(monkeypatch):
    ctrl = _controller(monkeypatch)
    evidence = _evidence("A source claim.")
    citation = EvidenceCitation(
        citation_id="d1",
        evidence_id="d1",
        source_name="source-d1",
        candidate_id="d1",
        citation_token="[d1]",
    )
    valid, cited, status, cleaned = ctrl._verify_answer("Unsupported claim [not-authorized].", [citation], [evidence])
    assert valid is False
    assert cited == []
    assert status == "INVALID_CITATIONS"
    assert "Unsupported claim" in cleaned
