"""CPU-only M14-R consistency and optional guided-output tests."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from src.gateway.base import ModelUnavailableError, StructuredOutputUnsupportedError
from src.gateway.vllm_provider import VLLMProvider
from src.omni import claims
from src.omni.grounding import ground_answer
from src.omni.native_direct import provenance_is_valid, validate_reader_consistency
from src.omni.reader_contract import json_schema_response_format, parse_reader_contract


def _response(status=200, content="{}"):
    body = {"choices": [{"message": {"content": content}, "finish_reason": "stop"}], "usage": {}}
    return SimpleNamespace(
        status_code=status,
        text="unsupported structured output" if status != 200 else "",
        content=json.dumps(body).encode("utf-8"),
        json=lambda: body,
    )


def test_reader_schema_is_strict_and_has_no_extra_fields():
    fmt = json_schema_response_format()
    schema = fmt["json_schema"]["schema"]
    assert fmt["type"] == "json_schema" and fmt["json_schema"]["strict"] is True
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == {"status", "answer", "evidence_ids"}
    assert set(schema["properties"]) == {"status", "answer", "evidence_ids", "explanation"}


def test_provider_legacy_payload_is_unchanged(monkeypatch):
    provider = VLLMProvider(max_retries=0, resend_on_500=False)
    sent = []
    monkeypatch.setattr(provider, "_post_with_retry", lambda url, payload, request_id, timeout=None: sent.append(payload) or _response(200, "ok"))
    provider.generate("q", max_tokens=7)
    assert set(sent[0]) == {"model", "messages", "max_tokens", "temperature"}


def test_provider_forwards_schema_only_when_requested_and_does_not_retry_guided_media(monkeypatch):
    provider = VLLMProvider(max_retries=0, resend_on_500=True)
    sent = []
    monkeypatch.setattr("src.gateway.vllm_provider.encode_image_to_data_uri", lambda **kw: "data:image/png;base64,AAAA")
    monkeypatch.setattr("src.gateway.vllm_provider.validate_media_url_security", lambda uri: None)

    def post(url, payload, request_id, timeout=None):
        sent.append(payload)
        return _response(500 if len(sent) == 1 else 200, "ok")

    monkeypatch.setattr(provider, "_post_with_retry", post)
    with pytest.raises(ModelUnavailableError):
        provider.generate("q", media=[b"png"], response_format=json_schema_response_format())
    assert len(sent) == 1
    assert sent[0]["response_format"]["json_schema"]["schema"]["additionalProperties"] is False


def test_provider_reports_request_level_guidance_rejection_distinctly(monkeypatch):
    provider = VLLMProvider(max_retries=0, resend_on_500=False)
    monkeypatch.setattr(provider, "_post_with_retry", lambda url, payload, request_id, timeout=None: _response(400))
    with pytest.raises(StructuredOutputUnsupportedError):
        provider.generate("q", response_format=json_schema_response_format())


def test_schema_is_passed_through_reader_only_when_opted_in():
    from src.omni.multichannel import QwenFinalReader

    seen = {}

    class Provider:
        def generate(self, prompt, **kwargs):
            seen.update(kwargs)
            return SimpleNamespace(text="{}", model="fake", finish_reason="stop", prompt_tokens=1, completion_tokens=1)

    fmt = json_schema_response_format()
    QwenFinalReader(Provider(), response_format=fmt).read("q")
    assert seen["response_format"] == fmt


def test_reader_contract_still_rejects_extra_fields_with_or_without_guidance():
    raw = '{"status":"answered","answer":"yes","evidence_ids":["obs:x"],"extra":"bad"}'
    result = parse_reader_contract(raw, "binary_event", {"obs:x"})
    assert result["valid"] is False and result["reason_code"] == "unknown_fields"


def test_contradictory_explanation_fails_closed():
    result = parse_reader_contract(
        '{"status":"answered","answer":"yes","evidence_ids":["obs:x"],"explanation":"No, the sound is not present."}',
        "binary_event",
        {"obs:x"},
    )
    assert result["valid"] is False and result["reason_code"] == "contradictory_explanation"


def test_qwen_answer_must_match_the_explicit_native_answer():
    valid = parse_reader_contract('{"status":"answered","answer":"yes","evidence_ids":["obs:x"]}', "binary_event", {"obs:x"})
    mismatch = validate_reader_consistency("binary_event", {"status": "reported", "answer": "no", "verified": False}, valid)
    abstention = validate_reader_consistency(
        "binary_event", {"status": "reported", "answer": "no", "verified": False},
        parse_reader_contract('{"status":"insufficient_evidence","answer":null,"evidence_ids":[]}', "binary_event", {"obs:x"}),
    )
    assert mismatch["consistent"] is False and mismatch["reason_code"] == "reader_answer_contradicts_native"
    assert abstention["consistent"] is True and abstention["reason_code"] == "reader_abstention"


def test_native_provenance_rejects_wrong_hash_acl_license_and_metadata_only_claims():
    parent = {"entry_id": "seg", "origin": "original", "source_id": "src", "acl_scope": "corpus:x", "license_status": "cleared",
              "locator": {"segment_id": "seg", "asset_sha256": "a" * 64}}
    answer = {"entry_id": "obs:answer", "origin": "model_derived", "derived_from": ["seg"], "notes": {"verified": False},
              "locator": {"segment_id": "seg", "asset_sha256": "a" * 64}}
    assert provenance_is_valid(answer, parent)
    assert not provenance_is_valid({**answer, "locator": {"segment_id": "seg", "asset_sha256": "b" * 64}}, parent)
    assert not provenance_is_valid(answer, {**parent, "acl_scope": None})
    assert not provenance_is_valid(answer, {**parent, "license_status": "blocked"})

    grounding = ground_answer(
        "The recording's description confirms that the sound is from a machine [metadata].",
        "Is the sound from a machine?",
        {"metadata": {"text": "audio recording metadata answer=yes", "channel": "av", "origin": "original", "kind": "description"}},
    )
    assessed = claims.assess(grounding, {"metadata": {"text": "audio recording metadata answer=yes", "channel": "av", "origin": "original", "kind": "description"}})
    assert grounding["claims"][0]["status"] == "supported_lexical"
    assert assessed["claims"][0]["status"] == claims.INSUFFICIENT
