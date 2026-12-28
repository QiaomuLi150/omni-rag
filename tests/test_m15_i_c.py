"""Deterministic M15-I-C reader-contract observability tests."""

from types import SimpleNamespace
import json

from research.experiments import omni_m15_i_c as m
from src.agent.schemas import SearchEvidence
from src.gateway.production_controller import ProductionMultimodalController, ProductionRoute


class _ReaderGateway:
    def __init__(self, text="The answer is supported [d1]."):
        self.text = text
        self.calls = []

    def generate(self, prompt, media=None, max_tokens=128, temperature=0.0):
        self.calls.append({"prompt": prompt, "media": list(media or []), "max_tokens": max_tokens})
        return SimpleNamespace(
            text=self.text,
            model="fake-reader",
            request_id=f"fake-{len(self.calls)}",
            prompt_tokens=10,
            completion_tokens=5,
            finish_reason="stop",
        )


def _controller(monkeypatch, gateway=None):
    monkeypatch.setenv("MMR_READER_FINGERPRINT_KEY", "m15-i-c-test-secret")
    monkeypatch.setenv("MMR_READER_OBSERVABILITY", "1")
    ctrl = ProductionMultimodalController.__new__(ProductionMultimodalController)
    ctrl.gateway = gateway or _ReaderGateway()
    ctrl.max_model_calls = 4
    ctrl.max_generation_tokens = 128
    ctrl.max_image_pages = 1
    return ctrl


def _evidence(text="source text", candidate_id="d1", metadata=None):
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


def test_reader_dispatch_records_actual_payload_identity_and_order(monkeypatch):
    ctrl = _controller(monkeypatch)
    answer, meta = ctrl._generate_answer(
        "What is supported?",
        ProductionRoute.QWEN_TEXT,
        [_evidence("first", "d1"), _evidence("second", "d2")],
        30.0,
    )
    assert answer
    dispatch = meta["reader_dispatches"][0]
    assert dispatch["reader_input_fingerprint_status"] == "RECORDED"
    assert len(dispatch["reader_input_fingerprint"]) == 64
    assert dispatch["evidence_contract"]["selected_evidence_ids"] == ["d1", "d2"]
    assert dispatch["evidence_contract"]["delivered_canonical_evidence_ids"] == ["d1", "d2"]
    assert dispatch["evidence_contract"]["evidence_order"] == ["[d1]", "[d2]"]
    assert dispatch["terminal_state"] == "COMPLETED"
    assert dispatch["provider_call_count"] == 1
    assert "prompt" not in dispatch
    assert "first" not in str(dispatch)


def test_reader_dispatch_reports_truncation_without_source_text(monkeypatch):
    ctrl = _controller(monkeypatch)
    _, meta = ctrl._generate_answer(
        "What is supported?",
        ProductionRoute.QWEN_TEXT,
        [_evidence("x" * 13000)],
        30.0,
    )
    block = meta["reader_dispatches"][0]["evidence_contract"]["pack_observation"]["blocks"][0]
    assert block["source_text_chars"] == 13000
    assert block["truncated"] is True
    assert block["delivered_text_chars"] < block["source_text_chars"]
    assert "x" * 100 not in str(meta["reader_dispatches"])


def test_oracle_context_summary_counts_supporting_passages_and_is_keyed(monkeypatch):
    monkeypatch.setenv("MMR_READER_FINGERPRINT_KEY", "m15-i-c-test-secret")
    summary = ProductionMultimodalController._source_context_component_summary({
        "title": "HotpotQA supporting context",
        "text": "Source title: Ida\nThe Ida is a sword.\n\nSource title: Yoruba people\nThe Yoruba use it.",
    })
    assert summary["count"] == 2
    assert summary["identity_status"] == "RECORDED"
    assert all(len(item["hmac_sha256"]) == 64 for item in summary["components"])


def test_public_row_does_not_include_raw_answer_or_source_text():
    record = {"target_ids": ["d1"], "gold_aliases": ["blue whale"]}
    request = {"query": "Which animal?"}
    body = {
        "request_id": "m15ic_test_normal_rag",
        "outcome": "ANSWERED_SUPPORTED",
        "abstained": False,
        "answer": "Blue whale [d1]",
        "citations": [{"candidate_id": "d1"}],
        "evidence": [{"candidate_id": "d1", "text": "private source text"}],
        "timings_ms": {},
        "telemetry": {
            "citation_verifier_status": "VERIFIED",
            "reader_dispatches": [{
                "terminal_state": "COMPLETED",
                "reader_input_fingerprint_status": "RECORDED",
                "reader_input_fingerprint": "a" * 64,
                "provider_call_count": 1,
                "evidence_contract": {
                    "selected_evidence_ids": ["d1"],
                    "delivered_canonical_evidence_ids": ["d1"],
                    "evidence_order": ["[d1]"],
                    "evidence_blocks": [{"candidate_id": "d1"}],
                },
            }],
        },
    }
    public, private = m._public_row(
        case_id="case",
        arm="normal_rag",
        request=request,
        record=record,
        body=body,
        elapsed_ms=1.0,
        private_gateway={"model_answer_before_release_validation": "Blue whale [d1]"},
    )
    assert public["pre_release_answer"]["hotpot_em"] is True
    assert public["released_answer"]["hotpot_em"] is True
    assert "private source text" not in str(public)
    assert "Blue whale" not in str(public)
    assert private["response"]["answer"] == "Blue whale [d1]"


def test_private_gateway_record_loader_reads_restricted_record(tmp_path):
    record_dir = tmp_path / "private"
    record_dir.mkdir()
    (record_dir / "request_1.json").write_text(json.dumps({"request_id": "request/1", "dispatches": []}))
    loaded = m._private_gateway_record(record_dir, "request/1")
    assert loaded == {"request_id": "request/1", "dispatches": []}
