"""M14-N offline tests for the typed audio final-reader contract.

All providers in this file are local fakes.  No model, embedding, CLAP,
reranker, Qdrant, or shared service is contacted.
"""

from __future__ import annotations

import json

import pytest

from src.gateway.canonical_evidence import CanonicalEvidence
from src.omni.channels import ChannelCandidate, ChannelResult, OK
from src.omni.multichannel import MultiChannelRunner, MultiConfig
from src.omni.observer import ObserverResult
from src.omni.reader_contract import parse_reader_contract


EVIDENCE_ID = "obs:m14n-segment:answer"


@pytest.mark.parametrize(
    "task_type,answer,expected",
    [
        ("binary_event", "yes", True),
        ("binary_event", "no", True),
        ("temporal", "engine before horn", True),
        ("temporal", "no", True),
        ("sound_identification", "bird", True),
        ("count", "3", True),
        ("sound_identification", "not a bird", False),
        ("count", "three", False),
        ("binary_event", "yes, not no", False),
    ],
)
def test_task_specific_answer_validation_preserves_polarity_order_label_and_count(task_type, answer, expected):
    result = parse_reader_contract(
        json.dumps({"status": "answered", "answer": answer, "evidence_ids": [EVIDENCE_ID]}),
        task_type,
        {EVIDENCE_ID},
    )
    assert result["valid"] is expected


def test_contract_distinguishes_uncertainty_from_answer_and_rejects_contradictions():
    insufficient = parse_reader_contract(
        '{"status":"insufficient_evidence","answer":null,"evidence_ids":[],"explanation":"uncertain"}',
        "sound_identification",
        {EVIDENCE_ID},
    )
    contradictory = parse_reader_contract(
        '{"status":"insufficient_evidence","answer":"bird","evidence_ids":[]}',
        "sound_identification",
        {EVIDENCE_ID},
    )
    assert insufficient["valid"] and insufficient["status"] == "insufficient_evidence"
    assert not contradictory["valid"] and contradictory["reason_code"] == "contradictory_status_answer"


@pytest.mark.parametrize(
    "raw,reason",
    [
        ("not json", "malformed_json"),
        ('{"status":"answered","answer":"yes"}', "missing_required_field"),
        ('{"status":"answered","answer":"yes","evidence_ids":["obs:missing"]}', "unknown_evidence_id"),
        ('{"status":"answered","answer":"yes","evidence_ids":[],"extra":"x"}', "unknown_fields"),
    ],
)
def test_malformed_missing_extra_and_hallucinated_evidence_fail_closed(raw, reason):
    result = parse_reader_contract(raw, "binary_event", {EVIDENCE_ID})
    assert not result["valid"] and result["reason_code"] == reason


class _LectureChannel:
    backend = "lecture"

    def __init__(self):
        evidence = CanonicalEvidence.from_candidate(
            {"candidate_id": "m14n-segment", "source_id": "lecture", "modality": "AUDIO_VIDEO_SEGMENT", "text": "source transcript"}
        )
        self.candidate = ChannelCandidate(
            "lecture", "lecture", 1, {"moment_score": 1.0}, evidence,
            "audio_video_segment", "source transcript", "speech_transcript", "lecture",
            {"moment_id": "m14n-segment", "lecture_id": "lecture", "t0": 0.0, "t1": 10.0},
            acl_scope="lecture:m14n", license_keys=["test"], extra={"moment": {"moment_id": "m14n-segment"}},
        )

    def search(self, query, spec, quota, deadline_s, request_id):
        return ChannelResult("lecture", self.backend, OK, [self.candidate], quota=quota)


class _QuestionAwareObserver:
    def __init__(self, answer="yes"):
        self.calls = 0
        self.answer = answer

    def observe(self, candidate, question, timeout_s):
        self.calls += 1
        return ObserverResult(
            "ok", [{"text": "voices", "kind": "heard", "t0": 0.0, "t1": 10.0, "link": "clip"}],
            {"moment_id": candidate.candidate_id, "t0": 0.0, "t1": 10.0, "mode": "audio_only", "segments": [[0.0, 10.0]]},
            "- Heard: voices\n- Heard: answer: yes", None, "MiniCPM-o",
            question_result={"request_type": "binary_event", "status": "reported", "answer": self.answer, "verified": False},
            prompt_mode="binary_audio", model_calls=1,
        )


class _StructuredReader:
    def __init__(self, payload):
        self.payload = payload
        self.calls = []

    def read(self, prompt, media=None):
        self.calls.append((prompt, list(media or [])))
        return {"text": self.payload, "model": "m14-n-fake", "finish_reason": "stop"}


def _runner(reader, observer=None):
    return MultiChannelRunner(
        {"lecture": _LectureChannel()}, observer or _QuestionAwareObserver(), reader,
        MultiConfig(final_max_tokens=120, safety_tokens=20),
    )


def test_real_runner_path_uses_compact_contract_and_preserves_model_derived_grounding():
    reader = _StructuredReader(json.dumps({"status": "answered", "answer": "yes", "evidence_ids": [EVIDENCE_ID], "explanation": "short"}))
    observer = _QuestionAwareObserver()
    result = _runner(reader, observer).run(
        "Are people talking?", [{"channel": "lecture", "lectures": ["lecture"]}], "m14-n-valid", 60.0,
    )
    assert observer.calls == 1 and len(reader.calls) == 1
    assert "TASK-AWARE FINAL-READER CONTRACT" in reader.calls[0][0]
    assert "TASK ANSWER FIELD [obs:m14n-segment:answer]" in reader.calls[0][0]
    assert result["reader_contract"]["result"]["valid"] is True
    assert result["outcome"] == "answered"
    assert "model-derived native observation" in result["answer"]
    assert all(not row["can_assert_as_fact"] for row in result["claim_status"]["claims"] if row["status"] == "model_observation")
    assert result["reader_budget"]["made"] == ["observer", "final_reader"]


def test_invalid_structured_output_is_safe_abstention_and_does_not_authorize_a_fake_citation():
    reader = _StructuredReader(json.dumps({"status": "answered", "answer": "yes", "evidence_ids": ["obs:missing"]}))
    result = _runner(reader).run("Are people talking?", [{"channel": "lecture", "lectures": ["lecture"]}], "m14-n-invalid", 60.0)
    assert result["reader_contract"]["result"]["reason_code"] == "unknown_evidence_id"
    assert result["outcome"] == "abstained" and result["outcome_code"] == "ABSTAINED_NO_SUPPORT"
    assert result["citations"]["invalid_ids"] == []
    assert "obs:missing" not in result["answer"]


def test_structured_insufficient_evidence_stays_an_abstention():
    reader = _StructuredReader(json.dumps({"status": "insufficient_evidence", "answer": None, "evidence_ids": []}))
    result = _runner(reader).run("Are people talking?", [{"channel": "lecture", "lectures": ["lecture"]}], "m14-n-insufficient", 60.0)
    assert result["reader_contract"]["result"]["status"] == "insufficient_evidence"
    assert result["outcome"] == "abstained" and result["outcome_code"] == "ABSTAINED_NO_SUPPORT"

