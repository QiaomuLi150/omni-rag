"""Deployment switches of the production controller, health truthfulness and telemetry."""

from types import SimpleNamespace

import pytest

import api.dependencies as deps
from api.schemas import DependencyStatus
from src.gateway.production_controller import ProductionMultimodalController, ProductionRoute


class _Gateway:
    def __init__(self, answer="Revenue was 12 [request_context_x]"):
        self.answer = answer
        self.provider = SimpleNamespace(generation_url="http://gen.example:8003")
        self.prompts = []

    def generate(self, prompt, media=None, max_tokens=128, temperature=0.0):
        self.prompts.append(prompt)
        # cite whatever single evidence token the prompt offers
        token = prompt.split("Allowed citation tokens: ", 1)[1].split(".", 1)[0].split(",")[0].strip()
        return SimpleNamespace(text=f"Revenue was 12 {token}", prompt_tokens=120, completion_tokens=9, model="Qwen/Qwen3-VL-8B-Instruct")

    def embed_text(self, *a, **k):
        raise AssertionError("caller-supplied evidence needs no retrieval")

    def rerank(self, *a, **k):
        raise AssertionError("caller-supplied evidence needs no reranking")


class _Router:
    """Stands in for the keyword router so no model service is contacted."""

    def route_request(self, **kwargs):
        from src.gateway.hierarchical_router import ProductionRoute as Route

        return SimpleNamespace(route=Route.QWEN_TEXT, reason="TEST_ROUTER", retrieval_channels=["text_dense", "bm25"])


def _controller(**env):
    ctrl = ProductionMultimodalController(model_gateway=_Gateway(), minicpm_client=SimpleNamespace(base_url="http://cpm.example:8004"))
    ctrl.hierarchical_router = _Router()
    return ctrl


CONTEXT = {"table": [["year", "revenue"], ["2024", "12"]]}


def test_caller_supplied_evidence_is_used_by_default():
    ctrl = _controller()
    resp = ctrl.execute(query="What was revenue in 2024?", source_context=CONTEXT)
    assert resp.status.value == "ANSWERED"
    assert resp.evidence[0].candidate_id.startswith("request_context_")


def test_caller_supplied_evidence_can_be_switched_off():
    ctrl = _controller()
    ctrl.allow_source_context = False
    resp = ctrl.execute(query="What was revenue in 2024?", source_context=CONTEXT)
    assert resp.metrics["primary_failure_reason"] == "INVALID_REQUEST"
    assert "source_context" in resp.answer
    assert ctrl.gateway.prompts == []


def test_route_hint_is_honoured_by_default_and_ignored_when_switched_off():
    ctrl = _controller()
    filters = {"p30c_task": "chart_qa"}
    hinted = ctrl.execute(query="What was revenue in 2024?", source_context=CONTEXT, filters=filters)
    assert hinted.metrics["route_selected"] == ProductionRoute.QWEN_IMAGE.value
    assert hinted.metrics["routing_reason"] == "P30C_CHART_QA_HINT"

    ctrl.allow_route_hints = False
    plain = ctrl.execute(query="What was revenue in 2024?", source_context=CONTEXT, filters=filters)
    assert plain.metrics["route_selected"] == ProductionRoute.QWEN_TEXT.value
    assert plain.metrics["routing_reason"] == "REQUEST_SOURCE_CONTEXT"


def test_switches_are_read_from_the_environment(monkeypatch):
    monkeypatch.setenv("MMR_ALLOW_ROUTE_HINTS", "0")
    monkeypatch.setenv("MMR_ALLOW_SOURCE_CONTEXT", "false")
    monkeypatch.setenv("MMR_HONOR_MODEL_ABSTENTION", "no")
    ctrl = ProductionMultimodalController.__new__(ProductionMultimodalController)
    ctrl._init_media_settings()
    assert (ctrl.allow_route_hints, ctrl.allow_source_context, ctrl.honor_model_abstention) == (False, False, False)
    assert ctrl._task_hint({"p30c_task": "chart_qa"}) == ""


def test_telemetry_reports_measured_values_not_constants():
    ctrl = _controller()
    resp = ctrl.execute(query="What was revenue in 2024?", source_context=CONTEXT)
    metrics = resp.metrics
    assert metrics["reasoner_gpu"] == "http://gen.example:8003", "the endpoint that served the answer, not a fixed GPU label"
    assert metrics["vram_process_mb"] == 0
    assert metrics["tokens"] == {"input_tokens": 120, "output_tokens": 9, "total_tokens": 129, "evidence_tokens": metrics["tokens"]["evidence_tokens"], "estimated": False, "usage_status": "AVAILABLE"}
    assert metrics["media"]["audio_seconds"] == 0.0 and metrics["media"]["video_frames"] == 0


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

def _minicpm(ready):
    return DependencyStatus(ready=ready, endpoint="http://127.0.0.1:8004")


@pytest.fixture()
def _asr_env(monkeypatch):
    import src.audio as audio

    for name in list(audio.os.environ):
        if name.startswith("MMR_ASR_"):
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(audio, "_runtime", {"loaded": False})
    monkeypatch.setattr(audio, "_last_backend", {})
    return audio


def test_health_names_minicpm_when_it_does_the_transcription(_asr_env):
    status = deps._asr_status(_minicpm(True))
    assert status.ready and status.model_id == "openbmb/MiniCPM-o-4_5"
    assert status.endpoint == "http://127.0.0.1:8004"
    assert status.details["fallback"] == "faster-whisper base"


def test_health_reports_the_fallback_when_minicpm_is_down(_asr_env):
    status = deps._asr_status(_minicpm(False))
    assert status.ready and status.model_id == "faster-whisper base" and status.endpoint == "in-process"
    assert "MiniCPM-o is unavailable" in status.details["degraded"]


def test_health_reports_a_whisper_backend_as_configured(_asr_env, monkeypatch):
    monkeypatch.setenv("MMR_ASR_BACKEND", "whisper")
    monkeypatch.setenv("MMR_ASR_MODEL", "large-v3")
    status = deps._asr_status(_minicpm(True))
    assert status.model_id == "faster-whisper large-v3" and "degraded" not in status.details


def test_health_is_not_ready_when_no_recogniser_can_load(_asr_env, monkeypatch):
    monkeypatch.setattr(_asr_env, "_runtime", {"loaded": False, "load_errors": ["base on cpu:0 (int8): missing"]})
    status = deps._asr_status(_minicpm(False))
    assert status.ready is False and "missing" in status.error


def test_capabilities_say_whether_ocr_can_run():
    report = deps.capability_report()
    assert set(report) == {"ocr"} and isinstance(report["ocr"]["available"], bool)
    assert isinstance(report["ocr"]["serving_available"], bool)
    assert isinstance(report["ocr"]["document_ingestion_available"], bool)
    assert "serving" in report["ocr"] and "document_ingestion" in report["ocr"]
    if not report["ocr"]["available"]:
        assert report["ocr"]["reason"]
