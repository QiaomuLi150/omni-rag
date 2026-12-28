"""Deterministic M15-I-D answer-contract checks."""

from types import SimpleNamespace

from research.experiments import omni_m15_i_b as m15_i_b
from research.experiments import omni_m15_i_d as m15_i_d
from src.agent.schemas import SearchEvidence
from src.gateway import answer_prompts
from src.gateway.production_controller import ProductionMultimodalController, ProductionRoute


class _ReaderGateway:
    def __init__(self):
        self.calls = []

    def generate(self, prompt, media=None, max_tokens=128, temperature=0.0):
        self.calls.append({"prompt": prompt, "media": list(media or []), "max_tokens": max_tokens})
        return SimpleNamespace(
            text="Blue whale [d1].",
            model="fake-reader",
            request_id=f"fake-{len(self.calls)}",
            prompt_tokens=10,
            completion_tokens=5,
            finish_reason="stop",
        )


def _controller(monkeypatch):
    monkeypatch.setenv("MMR_READER_FINGERPRINT_KEY", "m15-i-d-test-secret")
    monkeypatch.setenv("MMR_READER_OBSERVABILITY", "1")
    ctrl = ProductionMultimodalController.__new__(ProductionMultimodalController)
    ctrl.gateway = _ReaderGateway()
    ctrl.max_model_calls = 4
    ctrl.max_generation_tokens = 128
    ctrl.max_image_pages = 1
    return ctrl


def _evidence():
    return [
        SearchEvidence(
            evidence_id="d1",
            candidate_id="d1",
            source_id="source-d1",
            source_name="source-d1",
            modality="TEXT",
            text="A blue whale is an animal.",
            citation_token="[d1]",
        )
    ]


def test_concise_contract_is_opt_in_and_default_prompt_is_unchanged(monkeypatch):
    ctrl = _controller(monkeypatch)
    monkeypatch.delenv("MMR_READER_ANSWER_CONTRACT", raising=False)
    _, default_meta = ctrl._generate_answer("Which animal?", ProductionRoute.QWEN_TEXT, _evidence(), 30.0)
    assert default_meta["reader_dispatches"][0]["answer_contract"] == "default"
    assert "Concise answer contract" not in ctrl.gateway.calls[0]["prompt"]

    monkeypatch.setenv("MMR_READER_ANSWER_CONTRACT", "concise_v1")
    _, concise_meta = ctrl._generate_answer("Which animal?", ProductionRoute.QWEN_TEXT, _evidence(), 30.0)
    assert concise_meta["reader_dispatches"][0]["answer_contract"] == "concise_v1"
    assert "Concise answer contract" in ctrl.gateway.calls[1]["prompt"]


def test_concise_table_contract_preserves_calculation_and_citation_rules():
    prompt = answer_prompts.table_prompt("What is the total?", "value: 2", ["[d1]"], concise=True)
    assert "Concise answer contract" in prompt
    assert "<calc>" in prompt
    assert "Allowed citation tokens: [d1]" in prompt
    assert "exactly two lines" in prompt


def test_answer_extraction_keeps_factual_tokens_and_strips_only_known_citation():
    answer = answer_prompts.final_answer("Working: stated.\nAnswer: Blue whale [d1].")
    assert answer == "Blue whale [d1]."
    assert m15_i_b._strip_known_citations(answer, ["d1"]) == "Blue whale."
    assert m15_i_b._strip_known_citations("Blue whale [unknown].", ["d1"]) != "Blue whale."


def test_offline_diagnosis_does_not_promote_substring_signal_to_em():
    public = {"released": True, "released_answer": {"hotpot_em": False}, "first_failure_stage": "READER_GENERATION_ERROR"}
    private = {
        "case_id": "case",
        "arm": "normal_rag",
        "gold_aliases": ["blue whale"],
        "response": {"citations": [{"candidate_id": "d1"}], "telemetry": {"citation_verifier_status": "VERIFIED"}},
        "gateway_private_reader_record": {
            "model_answer_before_release_validation": "The animal is a blue whale among other details [d1].",
            "dispatches": [{"raw_response": "The animal is a blue whale among other details [d1]."}],
            "prompt_kind": "grounded",
        },
    }
    diagnosis = m15_i_d._diagnose_record(private, public)
    assert diagnosis["category"] == "EXTRA_EXPLANATION"
    assert diagnosis["confidence"] == "DIAGNOSTIC_SIGNAL_ONLY"
    assert diagnosis["pre_release_em"] is False
