"""CPU-only acceptance tests for the disabled-by-default M14-Q native-direct path."""

from __future__ import annotations

import json

from src.gateway.canonical_evidence import CanonicalEvidence
from src.omni.channels import ChannelCandidate, ChannelResult, OK
from src.omni.multichannel import MultiChannelRunner, MultiConfig
from src.omni.native_direct import build_contract
from src.omni.observer import ObserverResult
from src.omni.grounding import ground_answer


ANSWER_ID = "obs:m14q-segment:answer"


def test_native_direct_contract_is_valid_and_stays_model_derived():
    result = build_contract(
        "binary_event",
        {"request_type": "binary_event", "status": "reported", "answer": "yes", "verified": False},
        ANSWER_ID,
        observations=[{"text": "answer: yes", "kind": "heard"}],
    )
    assert result["valid"] and result["answer"] == "yes"
    assert result["native_verified"] is False and result["model_derived"] is True


def test_model_observation_lexical_overlap_never_sets_grounding_verified():
    result = ground_answer(
        "The model-derived native observation reports the task answer: yes [obs:m14q].",
        "Is the sound from a machine?",
        {"obs:m14q": {"text": "task_type=binary_event; answer=yes; verified=false", "channel": "av", "origin": "model_derived", "kind": "heard"}},
    )
    assert result["claims"][0]["status"] == "supported_lexical"
    assert result["claims"][0]["verified"] is False


def test_native_direct_contract_rejects_contradictions_uncertainty_and_disabled_counts():
    bad = build_contract(
        "binary_event",
        {"request_type": "binary_event", "status": "reported", "answer": "no", "verified": False},
        ANSWER_ID,
        observations=[{"text": "answer: yes", "kind": "heard"}],
    )
    uncertain = build_contract(
        "binary_event",
        {"request_type": "binary_event", "status": "uncertain", "answer": None, "verified": False},
        ANSWER_ID,
    )
    count = build_contract(
        "count",
        {"request_type": "count", "status": "counted", "count": 3, "verified": False},
        ANSWER_ID,
    )
    assert bad["reason_code"] == "native_answer_contradicts_observation"
    assert uncertain["reason_code"] == "native_answer_not_explicit"
    assert count["reason_code"] == "task_not_enabled"


def test_native_direct_contract_rejects_hallucinated_or_verified_inputs():
    missing = build_contract("sound_identification", {"request_type": "sound_identification", "status": "reported", "answer": "bird"}, "")
    verified = build_contract(
        "sound_identification",
        {"request_type": "sound_identification", "status": "reported", "answer": "bird", "verified": True},
        ANSWER_ID,
    )
    assert missing["valid"] is False and verified["valid"] is False
    assert verified["reason_code"] == "native_answer_claimed_verified"


class _Channel:
    backend = "lecture"

    def __init__(self, *, authorized: bool = True):
        evidence = CanonicalEvidence.from_candidate(
            {"candidate_id": "m14q-segment", "source_id": "lecture", "modality": "AUDIO_VIDEO_SEGMENT", "text": "source transcript"}
        )
        self.candidate = ChannelCandidate(
            "lecture", "lecture", 1, {"moment_score": 1.0}, evidence,
            "audio_video_segment", "source transcript", "speech_transcript", "lecture",
            {"moment_id": "m14q-segment", "segment_id": "m14q-segment", "lecture_id": "lecture", "t0": 0.0, "t1": 10.0},
            acl_scope="lecture:m14q" if authorized else None, license_keys=["test"],
            license_status="recorded" if authorized else "blocked",
            extra={"moment": {"moment_id": "m14q-segment"}, "asset_sha256": "a" * 64},
        )

    def search(self, query, spec, quota, deadline_s, request_id):
        return ChannelResult("lecture", self.backend, OK, [self.candidate], quota=quota)


class _Observer:
    def __init__(self, answer="yes", status="reported"):
        self.calls = 0
        self.answer = answer
        self.status = status

    def observe(self, candidate, question, timeout_s):
        self.calls += 1
        answer_line = f"- Heard: answer: {self.answer}" if self.answer is not None else "- Heard: answer: uncertain"
        return ObserverResult(
            "ok", [{"text": "mechanical sound", "kind": "heard", "t0": 0.0, "t1": 10.0, "link": "clip"},
                    {"text": answer_line.split(":", 1)[1].strip(), "kind": "heard", "t0": 0.0, "t1": 10.0, "link": "clip"}],
            {"moment_id": candidate.candidate_id, "t0": 0.0, "t1": 10.0, "mode": "audio_only", "segments": [[0.0, 10.0]]},
            answer_line, None, "MiniCPM-o",
            question_result={"request_type": "binary_event", "status": self.status, "answer": self.answer, "verified": False, "model_reported": True},
            prompt_mode="binary_audio", model_calls=1,
        )


class _Reader:
    def __init__(self, payload=None):
        self.calls = 0
        self.payload = payload or json.dumps({"status": "answered", "answer": "yes", "evidence_ids": [ANSWER_ID]})

    def read(self, prompt, media=None):
        self.calls += 1
        return {"text": self.payload, "model": "m14q-fake", "finish_reason": "stop"}


def _run(*, direct: bool, observer=None, reader=None, authorized=True):
    obs = observer or _Observer()
    rd = reader or _Reader()
    runner = MultiChannelRunner(
        {"lecture": _Channel(authorized=authorized)}, obs, rd,
        MultiConfig(native_direct_enabled=direct, final_max_tokens=120, safety_tokens=20),
    )
    return runner.run("Is the sound from a machine?", [{"channel": "lecture", "lectures": ["lecture"]}], "m14-q-test", 60.0), obs, rd


def test_native_direct_skips_qwen_and_preserves_attribution_and_citation():
    result, observer, reader = _run(direct=True)
    assert observer.calls == 1 and reader.calls == 0
    assert result["native_direct"]["released_to_grounding"] is True
    assert result["reader_budget"]["made"] == ["observer"]
    assert result["reader_plan"]["final_reader"]["native_direct"] is True
    assert result["citations"]["invalid_ids"] == []
    assert result["claim_status"]["summary"]["model_observation"] == 1
    assert all(not c.get("can_assert_as_fact") for c in result["claim_status"]["claims"])


def test_native_direct_is_disabled_by_default_and_legacy_reader_still_runs():
    result, observer, reader = _run(direct=False)
    assert observer.calls == 1 and reader.calls == 1
    assert not (result.get("native_direct") or {}).get("released_to_grounding", False)


def test_native_direct_does_not_bypass_source_authorization():
    result, observer, reader = _run(direct=True, authorized=False)
    assert observer.calls == 1 and reader.calls == 1
    assert result["reader_budget"]["made"] == ["observer", "final_reader"]


def test_qwen_path_rejects_a_definite_answer_that_contradicts_native_observation():
    reader = _Reader(json.dumps({"status": "answered", "answer": "yes", "evidence_ids": [ANSWER_ID]}))
    result, observer, reader = _run(direct=False, observer=_Observer(answer="no"), reader=reader)
    contract = result["reader_contract"]["result"]
    assert observer.calls == 1 and reader.calls == 1
    assert contract["valid"] is False and contract["reason_code"] == "reader_answer_contradicts_native"
    assert result["answer"] == "The available evidence does not support a safe answer to this question."


def test_qwen_path_rejects_a_definite_answer_when_native_observation_is_uncertain():
    reader = _Reader(json.dumps({"status": "answered", "answer": "yes", "evidence_ids": [ANSWER_ID]}))
    result, observer, reader = _run(direct=False, observer=_Observer(answer=None, status="uncertain"), reader=reader)
    contract = result["reader_contract"]["result"]
    assert observer.calls == 1 and reader.calls == 1
    assert contract["valid"] is False and contract["reason_code"] == "native_answer_not_explicit"
