"""M14-A deterministic regression tests for final evidence delivery.

These tests use only the local fake document backend and a counting reader.
They do not start a service or make a model request.
"""

from __future__ import annotations

from src.omni.channels import DocumentChannel
from src.omni.multichannel import MultiChannelRunner, MultiConfig


class CountingReader:
    def __init__(self) -> None:
        self.calls = []

    def read(self, prompt, media=None):
        self.calls.append((prompt, list(media or [])))
        return {"text": "answer [p1]", "model": "m14-fake", "finish_reason": "stop", "prompt_tokens": len(prompt) // 4}


class FixedDocumentBackend:
    def __init__(self, text: str) -> None:
        self.text = text

    def __call__(self, query, scope, deadline_s, request_id, opts, attachments=None):
        return {
            "outcome": "ANSWERED_SUPPORTED",
            "evidence": [{"candidate_id": "p1", "source_id": "pages", "page_number": 1,
                          "modality": "TEXT", "text": self.text, "image_path": None}],
            "telemetry": {"stage_ledger": [], "primary_failure_reason": "NONE"},
        }


def make_runner(reader: CountingReader, *, context_tokens: int) -> MultiChannelRunner:
    backend = FixedDocumentBackend(" ".join(["question relevant evidence"] * 300))
    return MultiChannelRunner(
        {"document": DocumentChannel(backend, ("pages",))},
        None,
        reader,
        MultiConfig(context_tokens=context_tokens, final_max_tokens=80, safety_tokens=20),
    )


def test_final_reader_is_not_dispatched_when_the_prompt_cannot_fit_the_configured_context():
    reader = CountingReader()
    result = make_runner(reader, context_tokens=300).run(
        "question relevant evidence",
        [{"channel": "document", "corpus_scope": "pages"}],
        "m14-overflow",
        60.0,
    )

    assert reader.calls == []
    assert result["reader_calls"][-1]["status"] == "failed"
    assert result["reader_calls"][-1]["made"] is False
    assert result["reader_calls"][-1]["error"]["code"] == "READER_CONTEXT_OVERFLOW"
    estimate = result["evidence_funnel"]["reader_input"]["context_estimate"]
    assert estimate["total_tokens_est"] > estimate["available_tokens"]
    assert any("context budget" in x for x in result["limits"])


def test_final_reader_still_receives_a_fitting_evidence_block():
    reader = CountingReader()
    result = make_runner(reader, context_tokens=4096).run(
        "question relevant evidence",
        [{"channel": "document", "corpus_scope": "pages"}],
        "m14-fit",
        60.0,
    )

    assert len(reader.calls) == 1
    assert result["reader_calls"][-1]["status"] == "ok"
    assert result["reader_calls"][-1]["made"] is True
    assert result["evidence_funnel"]["reader_input"]["context_estimate"]["fits"] is True
