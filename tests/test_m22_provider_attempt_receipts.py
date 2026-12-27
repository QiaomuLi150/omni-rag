from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import urllib.error

import cv2
import numpy as np
import pytest
import requests

from src.gateway.provider_attempt_receipts import (
    DuplicateProviderAttempt,
    ProviderAttemptReceiptHook,
    ReceiptError,
)
from src.gateway.vllm_provider import VLLMProvider
from src.agent.schemas import SearchEvidence
from src.gateway.request_media import MediaSettings
from src.gateway.production_controller import ProductionMultimodalController, ProductionRoute
from src.minicpmo_client import MiniCPMOClient, MiniCPMOProviderResponse, MiniCPMOMalformedResponseError


@pytest.fixture(autouse=True)
def _approve_fixture_media(monkeypatch, tmp_path):
    # Server media is read only from folders the operator names; these tests keep theirs in tmp_path.
    monkeypatch.setenv("MMR_MEDIA_ROOTS", str(tmp_path))


KEY = "m22-test-key-with-enough-entropy-0123456789"


def _context(media_path: Path):
    return {
        "request_id": "m22-case-001",
        "route": "MINICPM_AV",
        "stage_id": "MINICPM_AV:minicpm_video",
        "step_id": "minicpm_video",
        "reason": "video_question_answering",
        "provider_profile": "minicpm_o",
        "model_id": "openbmb/MiniCPM-o-4_5",
        "prompt": "PRIVATE_PROMPT_MUST_NOT_BE_RETAINED",
        "media": [str(media_path)],
        "sources": [{
            "source_id": "PRIVATE_SOURCE_ID_MUST_NOT_BE_RETAINED",
            "source_sha256": "a" * 64,
        }],
        "generation": {"max_tokens": 128, "temperature": 0.0},
    }


def _result(**overrides):
    fields = {
        "text": "PRIVATE_MODEL_OUTPUT_MUST_NOT_BE_RETAINED",
        "model": "openbmb/MiniCPM-o-4_5",
        "finish_reason": "stop",
        "provider_status": 200,
        "provider_call_count": 1,
        "provider_call_count_exact": True,
        "provider_response_sha256": "b" * 64,
        "usage_available": True,
        "prompt_tokens": 91,
        "completion_tokens": 12,
        "latency_ms": 87.5,
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _records(hook):
    files = list(hook.root.rglob("*.json"))
    return files, [json.loads(path.read_text(encoding="utf-8")) for path in files]


def test_private_intent_precedes_fake_dispatch_and_records_only_fingerprints(tmp_path):
    hook = ProviderAttemptReceiptHook(tmp_path / "private", KEY)
    media = tmp_path / "source.mp4"
    media.write_bytes(b"PRIVATE_VIDEO_BYTES")
    context = _context(media)
    sent = []

    def fake_provider():
        intents = list((hook.root / "attempts").glob("*.intent.json"))
        assert len(intents) == 1
        intent = json.loads(intents[0].read_text(encoding="utf-8"))
        assert intent["state"] == "DISPATCH_INTENT_DURABLE"
        assert intent["remote_execution"] == "UNOBSERVABLE_UNTIL_PROVIDER_RESPONSE"
        sent.append(1)
        return _result()

    result, handle = hook.dispatch_once(context, fake_provider)
    assert result.model == "openbmb/MiniCPM-o-4_5"
    assert len(sent) == 1
    terminal = json.loads((hook.attempt_dir / f"{handle.attempt_id}.terminal.json").read_text())
    assert terminal["state"] == "COMPLETED"
    assert terminal["physical_http_attempts"] == 1
    assert terminal["physical_http_attempts_exact"] is True
    assert terminal["usage"] == {"prompt_tokens": 91, "completion_tokens": 12}
    assert terminal["remote_execution"] == "UNOBSERVABLE"
    assert (hook.root.stat().st_mode & 0o777) == 0o700
    assert all(path.stat().st_mode & 0o777 == 0o600 for path in hook.root.rglob("*.json"))
    _, records = _records(hook)
    serialized = json.dumps(records)
    for private_value in (
        "PRIVATE_PROMPT_MUST_NOT_BE_RETAINED",
        "PRIVATE_VIDEO_BYTES",
        "PRIVATE_SOURCE_ID_MUST_NOT_BE_RETAINED",
        "PRIVATE_MODEL_OUTPUT_MUST_NOT_BE_RETAINED",
        str(media),
    ):
        assert private_value not in serialized
    intent = json.loads(handle.intent_path.read_text())
    assert intent["media"][0]["sha256"] == hashlib.sha256(media.read_bytes()).hexdigest()
    assert intent["sources"][0]["source_sha256"] == "a" * 64


def test_started_attempt_after_simulated_crash_is_unresolved_and_not_replayed(tmp_path):
    hook = ProviderAttemptReceiptHook(tmp_path / "private", KEY)
    context = _context(tmp_path / "missing.mp4")
    handle = hook.reserve(**context)
    assert hook.unresolved_attempts() == [{
        "attempt_id": handle.attempt_id,
        "request_id": "m22-case-001",
        "stage_id": "MINICPM_AV:minicpm_video",
        "state": "UNRESOLVED_NO_REPLAY",
    }]
    called = []
    with pytest.raises(DuplicateProviderAttempt):
        hook.dispatch_once(context, lambda: called.append("must-not-send"))
    assert called == []


@pytest.mark.parametrize(
    ("error_factory", "expected_state"),
    [
        (lambda: TimeoutError("PRIVATE_TIMEOUT_DETAILS"), "PROVIDER_INTERRUPTED"),
        (lambda: _classified_error("UNPARSEABLE_PROVIDER_ENVELOPE"), "UNPARSEABLE_PROVIDER_ENVELOPE"),
        (lambda: _classified_error("INCOMPLETE_PROVIDER_CONTENT"), "INCOMPLETE_PROVIDER_CONTENT"),
    ],
)
def test_interrupted_and_malformed_provider_failures_are_terminal_without_raw_error(tmp_path, error_factory, expected_state):
    hook = ProviderAttemptReceiptHook(tmp_path / expected_state, KEY)
    context = _context(tmp_path / "missing.mp4")
    expected = error_factory()

    def fail():
        raise expected

    with pytest.raises(type(expected)):
        hook.dispatch_once(context, fail)
    intent = next((hook.root / "attempts").glob("*.intent.json"))
    terminal = next((hook.root / "attempts").glob("*.terminal.json"))
    persisted = json.loads(terminal.read_text())
    assert persisted["state"] == expected_state
    assert persisted["raw_error_message_retained"] is False
    assert "PRIVATE_" not in json.dumps(json.loads(intent.read_text()) | persisted)


def _classified_error(classification):
    error = ValueError("PRIVATE_MALFORMED_BODY")
    error.provider_call_count = 1
    error.provider_call_count_exact = True
    error.provider_status = 200
    error.provider_response_sha256 = "c" * 64
    error.provider_response_classification = classification
    return error


def test_truncated_provider_output_and_usage_are_explicit(tmp_path):
    hook = ProviderAttemptReceiptHook(tmp_path / "private", KEY)
    context = _context(tmp_path / "missing.mp4")
    _, handle = hook.dispatch_once(
        context,
        lambda: _result(finish_reason="length", completion_tokens=128),
    )
    terminal = json.loads((hook.attempt_dir / f"{handle.attempt_id}.terminal.json").read_text())
    assert terminal["state"] == "TRUNCATED_PROVIDER_OUTPUT"
    assert terminal["finish_reason"] == "length"
    assert terminal["usage"]["completion_tokens"] == 128


def test_public_release_failure_is_separate_from_provider_completion(tmp_path):
    hook = ProviderAttemptReceiptHook(tmp_path / "private", KEY)
    _, handle = hook.dispatch_once(_context(tmp_path / "missing.mp4"), lambda: _result())
    failure = PermissionError("PRIVATE_RELEASE_FAILURE_DETAILS")
    hook.application_outcome(
        handle,
        status="APPLICATION_RELEASE_FAILED",
        raw_answer="PRIVATE_MODEL_OUTPUT_MUST_NOT_BE_RETAINED",
        error=failure,
    )
    terminal = json.loads((hook.attempt_dir / f"{handle.attempt_id}.terminal.json").read_text())
    application = json.loads((hook.application_dir / f"{handle.attempt_id}.json").read_text())
    assert terminal["state"] == "COMPLETED"
    assert application["status"] == "APPLICATION_RELEASE_FAILED"
    assert application["error_type"] == "PermissionError"
    assert "PRIVATE_" not in json.dumps(application)
    with pytest.raises(DuplicateProviderAttempt):
        hook.application_outcome(handle, status="RELEASED", public_answer="different")


def test_hook_is_disabled_by_default_and_partial_configuration_fails_closed(monkeypatch, tmp_path):
    monkeypatch.delenv("MMR_PROVIDER_ATTEMPT_RECEIPT_DIR", raising=False)
    monkeypatch.delenv("MMR_PROVIDER_ATTEMPT_RECEIPT_KEY", raising=False)
    assert ProviderAttemptReceiptHook.from_environment() is None
    monkeypatch.setenv("MMR_PROVIDER_ATTEMPT_RECEIPT_DIR", str(tmp_path / "private"))
    with pytest.raises(ReceiptError, match="require both"):
        ProviderAttemptReceiptHook.from_environment()


class _FakeHTTPResponse:
    status = 200

    def __init__(self, body):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def read(self):
        return self.body


def test_minicpm_client_exposes_exact_transport_attempt_count(monkeypatch):
    body = b'{"text":"ok","model":"openbmb/MiniCPM-o-4_5"}'
    monkeypatch.setattr("urllib.request.urlopen", lambda *_args, **_kwargs: _FakeHTTPResponse(body))
    client = MiniCPMOClient(base_url="http://fake-minicpm")
    response = client.generate_video("question", "/unused/video.mp4")
    assert response.provider_call_count == 1
    assert response.provider_call_count_exact is True
    assert response.provider_status == 200
    assert response.provider_response_sha256 == hashlib.sha256(body).hexdigest()


def test_minicpm_failover_counts_every_local_http_attempt(monkeypatch):
    calls = []
    body = b'{"text":"ok"}'

    def post(url, **_kwargs):
        calls.append(url.full_url)
        if len(calls) == 1:
            raise urllib.error.URLError("connection refused")
        return _FakeHTTPResponse(body)

    monkeypatch.setattr("urllib.request.urlopen", post)
    client = MiniCPMOClient(base_url="http://fake-a,http://fake-b")
    response = client.generate_video("question", "/unused/video.mp4")
    assert len(calls) == 2
    assert response.provider_call_count == 2
    assert response.provider_call_count_exact is True


def test_minicpm_malformed_response_keeps_hash_and_call_count(monkeypatch):
    body = b"not json"
    monkeypatch.setattr("urllib.request.urlopen", lambda *_args, **_kwargs: _FakeHTTPResponse(body))
    client = MiniCPMOClient(base_url="http://fake-minicpm")
    with pytest.raises(MiniCPMOMalformedResponseError) as raised:
        client.generate_video("question", "/unused/video.mp4")
    assert raised.value.provider_call_count == 1
    assert raised.value.provider_call_count_exact is True
    assert raised.value.provider_response_classification == "UNPARSEABLE_PROVIDER_ENVELOPE"
    assert raised.value.provider_response_sha256 == hashlib.sha256(body).hexdigest()


def _requests_response(body: bytes, status: int = 200):
    response = requests.Response()
    response.status_code = status
    response._content = body
    response._content_consumed = True
    response.headers["Content-Type"] = "application/json"
    response.raw = SimpleNamespace(retries=SimpleNamespace(history=[]))
    return response


def test_qwen_provider_result_contains_response_hash_and_physical_count(monkeypatch):
    body = json.dumps({
        "model": "Qwen/Qwen3.5-9B",
        "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 21, "completion_tokens": 2},
    }).encode()
    provider = VLLMProvider(max_retries=0, resend_on_500=False)
    monkeypatch.setattr(provider, "_post_with_retry", lambda *_args, **_kwargs: _requests_response(body))
    result = provider.generate("question", max_tokens=8)
    assert result.provider_call_count == 1
    assert result.provider_call_count_exact is True
    assert result.provider_response_sha256 == hashlib.sha256(body).hexdigest()
    assert result.usage_available is True


def test_qwen_malformed_response_has_classification_and_hash(monkeypatch):
    body = b"not json"
    provider = VLLMProvider(max_retries=0, resend_on_500=False)
    monkeypatch.setattr(provider, "_post_with_retry", lambda *_args, **_kwargs: _requests_response(body))
    with pytest.raises(ValueError) as raised:
        provider.generate("question", max_tokens=8)
    assert raised.value.provider_call_count == 1
    assert raised.value.provider_call_count_exact is True
    assert raised.value.provider_response_classification == "UNPARSEABLE_PROVIDER_ENVELOPE"
    assert raised.value.provider_response_sha256 == hashlib.sha256(body).hexdigest()


def test_main_gateway_video_dispatch_writes_provider_and_release_receipts(tmp_path, monkeypatch):
    media = tmp_path / "source.mp4"
    writer = cv2.VideoWriter(str(media), cv2.VideoWriter_fourcc(*"mp4v"), 6.0, (64, 48))
    for index in range(24):
        writer.write(np.full((48, 64, 3), index * 10, dtype="uint8"))
    writer.release()
    monkeypatch.setenv("MMR_TEMPORAL_HANDOFF_DIR", str(tmp_path / "excerpts"))
    hook_dir = tmp_path / "gateway-private"
    monkeypatch.setenv("MMR_PROVIDER_ATTEMPT_RECEIPT_DIR", str(hook_dir))
    monkeypatch.setenv("MMR_PROVIDER_ATTEMPT_RECEIPT_KEY", KEY)

    class FakeMiniCPM:
        def __init__(self):
            self.calls = 0

        def generate_video(self, _prompt, **_kwargs):
            self.calls += 1
            return MiniCPMOProviderResponse(
                {"text": "A person waves [video_seg_1]", "model": "openbmb/MiniCPM-o-4_5"},
                provider_status=200,
                provider_response_sha256="d" * 64,
                provider_call_count=1,
                provider_call_count_exact=True,
            )

    controller = ProductionMultimodalController.__new__(ProductionMultimodalController)
    controller.minicpm = FakeMiniCPM()
    controller.gateway = SimpleNamespace(provider=SimpleNamespace(generation_model="Qwen/Qwen3.5-9B"))
    controller.max_sampled_video_frames = 2
    controller.media_settings = MediaSettings(roots=[tmp_path.resolve()], max_bytes={})
    controller.max_model_calls = 3
    controller.max_generation_tokens = 64
    evidence = SearchEvidence(
        evidence_id="video_seg_1",
        candidate_id="video_seg_1",
        source_id="video-source-1",
        source_name="video-source-1",
        modality="VIDEO_SEGMENT",
        text="selected video evidence",
        start_timestamp=0.0,
        end_timestamp=2.0,
        citation_token="[video_seg_1]",
        metadata={"video_path": str(media), "parent_id": "video-source-1", "source_sha256": "e" * 64},
    )
    answer, _ = controller._generate_answer(
        "What happens?", ProductionRoute.MINICPM_AV, [evidence], 30.0
    )
    assert answer
    assert controller.minicpm.calls == 1
    intent = next((hook_dir / "attempts").glob("*.intent.json"))
    terminal = next((hook_dir / "attempts").glob("*.terminal.json"))
    application = next((hook_dir / "application").glob("*.json"))
    assert json.loads(intent.read_text())["provider_profile"] == "minicpm_o"
    assert json.loads(terminal.read_text())["physical_http_attempts"] == 1
    assert json.loads(application.read_text())["status"] == "RELEASED"
