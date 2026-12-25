"""Offline checks for in-memory multimodal attachment handling in Streamlit."""

import base64
from types import SimpleNamespace

import pytest

from ui import prototype


def _upload(name, mime, data):
    return SimpleNamespace(name=name, type=mime, getvalue=lambda: data)


def test_audio_attachment_is_encoded_as_an_audio_data_uri():
    content = b"RIFF\x00\x00\x00\x00WAVE"
    uri = prototype._data_uri(_upload("sample.wav", "audio/wav", content), "audio")

    assert uri == "data:audio/wav;base64," + base64.b64encode(content).decode("ascii")


def test_audio_attachment_rejects_wrong_mime_and_oversize(monkeypatch):
    with pytest.raises(ValueError, match="does not look like audio"):
        prototype._data_uri(_upload("sample.wav", "image/png", b"data"), "audio")

    monkeypatch.setattr(prototype, "MAX_AUDIO_BYTES", 3)
    with pytest.raises(ValueError, match="smaller than"):
        prototype._data_uri(_upload("sample.wav", "audio/wav", b"four"), "audio")


def test_attachment_data_uri_rejects_unknown_kind():
    with pytest.raises(ValueError, match="Unsupported media attachment type"):
        prototype._data_uri(_upload("sample.bin", "application/octet-stream", b"x"), "binary")


@pytest.mark.parametrize("url", [
    "http://127.0.0.1:8005",
    "http://[::1]:8005",
])
def test_prototype_api_url_accepts_loopback_addresses(url):
    assert prototype._is_loopback_api_url(url)


@pytest.mark.parametrize("url", [
    "http://example.com:8005",
    "http://localhost:8005",
    "http://127.0.0.1:8005/private-path",
    "http://user:password@127.0.0.1:8005",
    "http://127.0.0.1:99999",
])
def test_prototype_api_url_rejects_nonlocal_or_ambiguous_destinations(url):
    assert not prototype._is_loopback_api_url(url)


def test_api_endpoint_label_redacts_credentials_and_paths():
    assert prototype._api_endpoint_label("http://user:password@127.0.0.1:8005/private?token=secret") == "http://127.0.0.1:8005"


def test_search_guard_refuses_non_loopback_api_before_network(monkeypatch):
    monkeypatch.setattr(prototype, "API_BASE_IS_LOOPBACK", False)
    monkeypatch.setattr(
        prototype.requests,
        "post",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("network must not be called")),
    )
    with pytest.raises(RuntimeError, match="loopback IP"):
        prototype._post_search({"query": "private sentinel"})


def test_operator_trace_lookup_is_disabled_without_separate_key(monkeypatch):
    monkeypatch.setattr(prototype.st, "session_state", {})
    monkeypatch.setattr(
        prototype.requests,
        "get",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("operator endpoint must not be called")),
    )
    trace, message = prototype._get_operator_trace("req-1", "")
    assert trace is None
    assert "session-scoped operator key" in message


def test_operator_trace_sends_separate_operator_and_prototype_credentials(monkeypatch):
    calls = []

    class Response:
        status_code = 200

        @staticmethod
        def json():
            return {"request_id": "req-1", "trace_completeness": "CONTROLLER_RESULT"}

    monkeypatch.setattr(prototype, "API_BASE_IS_LOOPBACK", True)
    monkeypatch.setattr(
        prototype, "_headers", lambda: {"X-Prototype-API-Key": "prototype-secret", "X-API-Key": "search-secret"}
    )
    monkeypatch.setattr(prototype.requests, "get", lambda url, **kwargs: (calls.append((url, kwargs)) or Response()))

    trace, message = prototype._get_operator_trace("req-1", "operator-secret")

    assert message is None
    assert trace["request_id"] == "req-1"
    assert len(calls) == 1
    headers = calls[0][1]["headers"]
    assert headers["X-Prototype-API-Key"] == "prototype-secret"
    assert headers["X-API-Key"] == "search-secret"
    assert headers["Authorization"] == "Bearer operator-secret"


def test_corpus_only_streamlit_submit_sends_scope_without_media(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("PROTOTYPE_API_KEY", "p" * 32)
    # The host's PyArrow wheel is for Python 3.8; keep the route/UI state test
    # independent of dataframe serialization in this Python 3.12 harness.
    monkeypatch.setattr(prototype.st, "dataframe", lambda *args, **kwargs: None)
    corpora = [{"scope": "proto_text_demo", "modality": "text"}]
    captured = []

    class Response:
        status_code = 200
        ok = True
        text = ""
        headers = {}

        def __init__(self, body):
            self.body = body

        def json(self):
            return self.body

    def fake_get(url, **kwargs):
        assert url.endswith("/prototype/corpora")
        return Response({"corpora": list(corpora)})

    def fake_post(url, **kwargs):
        assert url.endswith("/v1/search")
        captured.append(kwargs["json"])
        return Response({"request_id": "search-ui-1", "route": "QWEN_TEXT", "outcome": "ANSWERED_SUPPORTED",
                         "answer": "North has 3 more orders [orders-1]", "abstained": False,
                         "citations": [], "evidence": [], "public_action_trace": [],
                         "timings_ms": {}, "usage": {}, "telemetry": {}})

    monkeypatch.setattr(prototype.requests, "get", fake_get)
    monkeypatch.setattr(prototype.requests, "post", fake_post)
    page = AppTest.from_file(str(prototype.__file__)).run()
    page.text_area[0].set_value("Which region has more orders, and by how many?")
    next(button for button in page.button if button.label == "Ask Omni-RAG").click().run()

    assert not page.exception
    assert len(captured) == 1
    assert captured[0]["corpus_scope"] == "proto_text_demo"
    assert captured[0]["query"] == "Which region has more orders, and by how many?"
    assert not {"image", "audio", "video"}.intersection(captured[0])


def test_failed_new_submission_clears_previous_answer(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("PROTOTYPE_API_KEY", "p" * 32)
    monkeypatch.setattr(prototype.st, "dataframe", lambda *args, **kwargs: None)

    class Response:
        status_code = 200
        ok = True
        text = ""

        @staticmethod
        def json():
            return {"corpora": [{"scope": "proto_text_demo", "modality": "text"}]}

    monkeypatch.setattr(prototype.requests, "get", lambda *args, **kwargs: Response())
    monkeypatch.setattr(
        prototype.requests,
        "post",
        lambda *args, **kwargs: (_ for _ in ()).throw(prototype.requests.ConnectionError("offline")),
    )
    page = AppTest.from_file(str(prototype.__file__)).run()
    page.session_state["omni_prototype_last"] = {
        "query": "old question", "mode": "Ask an ingested corpus", "elapsed_ms": 1,
        "response": {"answer": "STALE_ANSWER", "request_id": "old", "route": "QWEN_TEXT"},
    }
    page.text_area[0].set_value("new question")
    next(button for button in page.button if button.label == "Ask Omni-RAG").click().run()

    assert not page.exception
    assert "omni_prototype_last" not in page.session_state
    assert any("Could not reach the prototype API" in item.value for item in page.error)
    assert not any("STALE_ANSWER" in str(item.value) for item in page.markdown)


def test_ingest_publish_refresh_select_and_ask_workflow_in_one_session(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("PROTOTYPE_API_KEY", "p" * 32)
    monkeypatch.setenv("SEARCH_API_KEY", "s" * 32)
    monkeypatch.setattr(prototype.st, "dataframe", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        prototype.st,
        "file_uploader",
        lambda label, *args, **kwargs: [_upload("orders.txt", "text/plain", b"North has 12 orders. South has 9 orders.")]
        if label == "Documents" else None,
    )
    corpora = []
    calls = []

    class Response:
        status_code = 200
        ok = True
        text = ""

        def __init__(self, body, headers=None):
            self._body = body
            self.headers = headers or {}

        def json(self):
            return self._body

    def fake_get(url, **kwargs):
        assert url.endswith("/prototype/corpora")
        return Response({"corpora": list(corpora)})

    def fake_post(url, **kwargs):
        payload = kwargs["json"]
        calls.append((url, payload))
        if url.endswith("/prototype/corpora"):
            assert payload["files"][0]["filename"] == "orders.txt"
            corpora.append({"scope": "proto_orders_0123456789abcdef", "modality": "text"})
            return Response(
                {"scope": "proto_orders_0123456789abcdef", "items": 1, "documents": 1},
                {"X-Request-ID": "ingest-ui-1"},
            )
        assert url.endswith("/v1/search")
        return Response({
            "request_id": "search-ui-1", "route": "QWEN_TEXT", "outcome": "ANSWERED_SUPPORTED",
            "answer": "North has 3 more orders [orders-1]", "abstained": False, "citations": [],
            "evidence": [], "public_action_trace": [], "timings_ms": {}, "usage": {}, "telemetry": {},
        })

    monkeypatch.setattr(prototype.requests, "get", fake_get)
    monkeypatch.setattr(prototype.requests, "post", fake_post)
    page = AppTest.from_file(str(prototype.__file__)).run()
    next(item for item in page.text_input if item.label == "New corpus label").set_value("orders")
    next(button for button in page.button if button.label == "Build searchable corpus").click().run()

    assert not page.exception
    scope_picker = next(item for item in page.selectbox if item.label == "Indexed corpus")
    assert scope_picker.options[0].startswith("proto_orders_0123456789abcdef")
    scope_picker.set_value("proto_orders_0123456789abcdef")
    page.text_area[0].set_value("Which region has more orders, and by how many?")
    next(button for button in page.button if button.label == "Ask Omni-RAG").click().run()

    assert not page.exception
    assert [url.rsplit("/", 1)[-1] for url, _ in calls] == ["corpora", "search"]
    assert calls[1][1]["corpus_scope"] == "proto_orders_0123456789abcdef"
    assert not {"image", "audio", "video"}.intersection(calls[1][1])


def test_attachment_context_picker_exposes_only_supported_text_scopes():
    corpora = [
        {"scope": "proto_text", "modality": "text"},
        {"scope": "proto_mixed", "modality": "text_and_visual_documents"},
        {"scope": "proto_image", "modality": "image"},
        {"scope": "proto_audio", "modality": "audio"},
        {"scope": "proto_video", "modality": "video"},
    ]

    assert prototype._compatible_attachment_contexts(corpora) == {
        "proto_text": corpora[0],
    }


def test_attachment_context_picker_handles_no_compatible_scope():
    assert prototype._compatible_attachment_contexts([
        {"scope": "proto_image", "modality": "image"},
        {"scope": "proto_audio", "modality": "audio"},
    ]) == {}


def test_usage_observability_labels_estimates_and_incomplete_physical_receipts():
    lines = prototype._usage_observability({
        "usage": {"input_tokens": 900, "output_tokens": 80, "model_calls": 1, "estimated": True},
        "telemetry": {"reader_dispatches": [{"provider_call_count": 1, "provider_call_count_exact": False}]},
    })
    assert "Tokens in/out: 900/80 (estimated)" in lines
    assert "Application model calls: 1" in lines
    assert "Provider-side physical call count: not reported" in lines


def test_streamlit_page_renders_cleanly_when_api_is_unavailable(monkeypatch):
    from streamlit.testing.v1 import AppTest

    class UnavailableResponse:
        status_code = 503
        ok = False
        text = "offline test response"

        @staticmethod
        def json():
            return {"detail": "offline test response"}

    monkeypatch.setattr(prototype.requests, "get", lambda *args, **kwargs: UnavailableResponse())
    page = AppTest.from_file(str(prototype.__file__)).run()

    assert not page.exception
    assert any("Omni-RAG" in item.value for item in page.title)
    assert any("Ingest documents" in item.label for item in page.tabs)


def test_streamlit_renders_answer_and_ingestion_pipeline_records(monkeypatch):
    from streamlit.testing.v1 import AppTest

    # PyArrow in the available user site is a CPython 3.8 wheel, while tests
    # execute on CPython 3.12. Rendering itself is outside this UI-state test.
    monkeypatch.setattr(prototype.st, "dataframe", lambda *args, **kwargs: None)

    class UnavailableResponse:
        status_code = 503
        ok = False
        text = "offline test response"

        @staticmethod
        def json():
            return {"detail": "offline test response"}

    monkeypatch.setattr(prototype.requests, "get", lambda *args, **kwargs: UnavailableResponse())
    page = AppTest.from_file(str(prototype.__file__)).run()
    page.session_state["omni_prototype_last"] = {
        "query": "private test query",
        "mode": "Ask an ingested corpus",
        "elapsed_ms": 120.0,
        "response": {
            "request_id": "ui-test-1", "route": "QWEN_TEXT", "outcome": "ANSWERED_SUPPORTED",
            "answer": "Answer [doc-1]", "abstained": False,
            "citations": [{"citation_id": "doc-1", "citation_valid": True}],
            "evidence": [{"candidate_id": "doc-1", "modality": "TEXT", "snippet": "bounded test source"}],
            "public_action_trace": [{"step": 1, "action": "SEARCH_TEXT", "candidates_returned": 3,
                                     "new_evidence_count": 1, "latency_ms": 25.0}],
            "timings_ms": {"total_server_ms": 90.0}, "usage": {"model_calls": 1}, "telemetry": {},
        },
        "operator_trace": {"trace_completeness": "CONTROLLER_RESULT", "retrieval_depth": {"candidate_count_after_fusion": 3}},
    }
    page.session_state["omni_prototype_last_ingest"] = {
        "request_id": "ui-ingest-1",
        "result": {"scope": "proto_demo_1234567890abcdef", "items": 2, "documents": 1, "elapsed_seconds": 0.4},
        "operator_trace": {"stages": [{"stage": "parse_chunk", "status": "COMPLETED", "elapsed_ms": 12.0, "items": 2}]},
    }
    page.run()

    assert not page.exception
    assert len(page.expander) >= 3
