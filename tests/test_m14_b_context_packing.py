"""M14-B CPU-only reader-context and evidence-packing regressions.

The providers in this file are local fakes.  No model service, Qdrant
endpoint, media service, or shared configuration is touched.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.gateway.canonical_evidence import CanonicalEvidence
from src.omni.channels import ChannelCandidate, ChannelResult, DocumentChannel, OK
from src.omni.multichannel import MultiChannelRunner, MultiConfig
from src.omni.observer import ObserverResult


LECTURE_ID = "L15_m4_reuse"
TRANSCRIPT = (
    "When we solve the first sub-problem, we write the result in a table. "
    "When the same problem appears again, we reuse that value instead of recomputing it."
)


class CaptureReader:
    def __init__(self, text: str = "The evidence is [p1].") -> None:
        self.calls: list[tuple[str, list[str]]] = []
        self.text = text

    def read(self, prompt: str, media=None):
        self.calls.append((prompt, list(media or [])))
        return {"text": self.text, "model": "m14-b-fake", "finish_reason": "stop", "prompt_tokens": len(prompt) // 4}


class FixedDocumentBackend:
    def __init__(self, pages):
        self.pages = list(pages)

    def __call__(self, query, scope, deadline_s, request_id, opts, attachments=None):
        return {"outcome": "ANSWERED_SUPPORTED", "evidence": self.pages, "telemetry": {"stage_ledger": []}}


class FixedLectureChannel:
    backend = "lecture"

    def __init__(self, *, text: str = TRANSCRIPT, candidate_id: str = LECTURE_ID):
        self.candidate = self._candidate(text, candidate_id)

    @staticmethod
    def _candidate(text: str, candidate_id: str) -> ChannelCandidate:
        ev = CanonicalEvidence.from_candidate({
            "candidate_id": candidate_id,
            "source_id": "ocw6006s20_l15",
            "modality": "AUDIO_VIDEO_SEGMENT",
            "text": text,
            "start_ms": 958000,
            "end_ms": 1001000,
        })
        return ChannelCandidate(
            "lecture", "lecture", 1, {"moment_score": 1.0}, ev,
            "audio_video_segment", text, "speech_transcript", "ocw6006s20_l15",
            {"moment_id": candidate_id, "lecture_id": "ocw6006s20_l15", "t0": 958.0, "t1": 1001.0},
            acl_scope="lecture:ocw6006s20", license_keys=["ocw"],
            extra={"moment": {"moment_id": candidate_id}, "units": ["ocw6006s20_l15:tw:000963580"]},
        )

    def search(self, query, spec, quota, deadline_s, request_id):
        return ChannelResult("lecture", self.backend, OK, [self.candidate], quota=quota)


class FixedObserver:
    def __init__(self):
        self.calls = []

    def observe(self, candidate, question, timeout_s):
        self.calls.append(candidate.candidate_id)
        return ObserverResult(
            "ok",
            [{"text": "the lecturer says reuse the stored value", "kind": "heard", "t0": 980.0, "t1": 985.0, "link": "time_tag"}],
            {"moment_id": candidate.candidate_id, "t0": 958.0, "t1": 1001.0, "mode": "joint_av", "segments": [[958.0, 1001.0]]},
            "- Heard: reuse the stored value",
            None,
            "m14-observer-fake",
        )


def _document_runner(reader, pages, **config):
    backend = FixedDocumentBackend(pages)
    return MultiChannelRunner(
        {"document": DocumentChannel(backend, ("pages",))}, None, reader,
        MultiConfig(**config),
    )


def _lecture_runner(reader, observer=None, **config):
    return MultiChannelRunner(
        {"lecture": FixedLectureChannel()}, observer or FixedObserver(), reader,
        MultiConfig(**config),
    )


def _page(cid: str, text: str, page: int = 1):
    return {"candidate_id": cid, "source_id": "pages", "page_number": page, "modality": "TEXT", "text": text, "image_path": None}


def test_successful_native_lecture_read_keeps_source_transcript_alongside_observation():
    reader = CaptureReader("The table value is reused [L15_m4_reuse].")
    observer = FixedObserver()
    result = _lecture_runner(reader, observer).run(
        "How does the table reuse value make the algorithm efficient?",
        [{"channel": "lecture", "lectures": ["ocw6006s20_l15"]}], "m14-b-native-text", 60.0,
    )

    assert len(reader.calls) == 1 and observer.calls == [LECTURE_ID]
    prompt = reader.calls[0][0]
    assert f"SOURCE TEXT [{LECTURE_ID}]" in prompt
    assert "OBSERVATION [obs:L15_m4_reuse:1]" in prompt
    entry = next(e for e in result["manifest"]["entries"] if e["entry_id"] == LECTURE_ID)
    assert entry["origin"] == "original"
    assert any(s.get("form") == "text_shadow" and "also read" in s["reason"] for s in entry["states"] if s["state"] == "delivered")
    derived = [e for e in result["manifest"]["entries"] if e["origin"] == "model_derived"]
    assert derived and all(e["derived_from"] == [LECTURE_ID] for e in derived)


def test_reader_input_ids_describe_actual_payload_not_prepared_blocks_on_overflow():
    reader = CaptureReader()
    runner = _document_runner(reader, [_page("p1", "question relevant evidence " * 300)], context_tokens=300, final_max_tokens=80, safety_tokens=20)
    result = runner.run("question relevant evidence", [{"channel": "document", "corpus_scope": "pages"}], "m14-b-overflow", 60.0)

    funnel = result["evidence_funnel"]["reader_input"]
    assert reader.calls == []
    assert funnel["packing_status"] == "not_dispatched_context_overflow"
    assert funnel["delivered_entry_ids"] == []
    assert "p1" in funnel["omitted_entry_ids"]
    assert result["delivered_evidence"] == {}


def test_reader_input_reports_truncated_source_window_without_claiming_whole_source():
    reader = CaptureReader("The relevant page says this [p1].")
    text = "unrelated preface " * 100 + "the query-specific conclusion is here"
    result = _document_runner(reader, [_page("p1", text)], doc_block_chars=180).run(
        "query-specific conclusion", [{"channel": "document", "corpus_scope": "pages"}], "m14-b-truncated", 60.0,
    )

    funnel = result["evidence_funnel"]["reader_input"]
    assert reader.calls and funnel["delivered_entry_ids"] == ["p1"]
    assert funnel["truncated_entry_ids"] == ["p1"]
    state = next(s for s in result["manifest"]["entries"][0]["states"] if s["state"] == "delivered" and s["stage"] == "final_reader")
    assert state["delivered_chars"] < state["source_chars"]


def test_multiple_source_blocks_keep_opaque_ids_and_evidence_types_in_funnel():
    reader = CaptureReader("The pages provide the answer [p1] [p2].")
    result = _document_runner(reader, [_page("p1", "first relevant page"), _page("p2", "second relevant page", 2)]).run(
        "relevant page", [{"channel": "document", "corpus_scope": "pages"}], "m14-b-ids", 60.0,
    )

    prompt = reader.calls[0][0]
    assert "SOURCE TEXT [p1]" in prompt and "SOURCE TEXT [p2]" in prompt
    funnel = result["evidence_funnel"]["reader_input"]
    assert funnel["delivered_entry_ids"] == ["p1", "p2"]
    assert {row["entry_id"] for row in funnel["evidence_types"]} == {"p1", "p2"}
    assert all("text" not in row for row in funnel["evidence_types"])


def test_funnel_preserves_all_six_stage_sections_without_raw_text():
    reader = CaptureReader("The page says so [p1].")
    result = _document_runner(reader, [_page("p1", "the page says so")]).run(
        "page says", [{"channel": "document", "corpus_scope": "pages"}], "m14-b-funnel", 60.0,
    )

    funnel = result["evidence_funnel"]
    assert set(funnel) >= {"retrieval", "selection", "native_observation", "reader_input", "raw_answer", "guarded_answer"}
    assert "the page says so" not in str(funnel)


def test_context_estimate_records_output_reserve_and_media_uncertainty(tmp_path):
    import cv2
    import numpy as np

    image = tmp_path / "frame.png"
    cv2.imwrite(str(image), np.zeros((320, 640, 3), dtype=np.uint8))
    estimate = MultiChannelRunner._reader_context_estimate(
        "Question: what is shown?", [str(image)], MultiConfig(context_tokens=4096, final_max_tokens=100, safety_tokens=30),
    )

    assert estimate["configured_context_tokens"] == 4096
    assert estimate["reserved_output_tokens"] == 100 and estimate["safety_tokens"] == 30
    assert estimate["media_count"] == 1 and estimate["media_tokens_est"] > 0
    assert "heuristic" in estimate["media_accounting"]


def test_context_estimate_can_use_an_explicit_local_tokenizer_without_model_loading(tmp_path):
    tokenizers = pytest.importorskip("tokenizers")
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer = tokenizers.Tokenizer(tokenizers.models.WordLevel({"[UNK]": 0, "hello": 1, "world": 2}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    tokenizer.save(str(tokenizer_path))

    estimate = MultiChannelRunner._reader_context_estimate(
        "hello world", [], MultiConfig(reader_tokenizer_path=str(tokenizer_path), context_tokens=100, final_max_tokens=10, safety_tokens=5),
    )

    assert estimate["tokenizer"]["available"] is True
    assert estimate["tokenizer"]["mode"] == "local_text_tokenizer"
    assert estimate["text_tokens_est"] == 2


def test_context_estimate_counts_transformers_chat_template_tokens_not_mapping_fields(tmp_path):
    transformers = pytest.importorskip("transformers")
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("[UNK]\n[CLS]\n[SEP]\nhello\nworld\n", encoding="utf-8")
    tokenizer = transformers.BertTokenizerFast(vocab_file=str(vocab))
    tokenizer.chat_template = "{{ messages[0]['content'] }}"
    tokenizer_dir = tmp_path / "hf-tokenizer"
    tokenizer.save_pretrained(tokenizer_dir)

    estimate = MultiChannelRunner._reader_context_estimate(
        "hello world", [], MultiConfig(reader_tokenizer_path=str(tokenizer_dir), context_tokens=100, final_max_tokens=10, safety_tokens=5),
    )

    assert estimate["tokenizer"]["mode"] == "local_chat_template"
    assert estimate["text_tokens_est"] == 2


def test_deadline_before_final_dispatch_retracts_prepared_delivery():
    reader = CaptureReader()
    result = _document_runner(reader, [_page("p1", "deadline evidence")]).run(
        "deadline evidence", [{"channel": "document", "corpus_scope": "pages"}], "m14-b-deadline", 0.1,
    )

    assert reader.calls == []
    assert result["reader_calls"][-1]["status"] == "timeout"
    funnel = result["evidence_funnel"]["reader_input"]
    assert funnel["packing_status"] == "not_dispatched_deadline"
    assert funnel["delivered_entry_ids"] == []


def test_native_transcript_and_observation_keep_separate_provenance_and_evidence_levels():
    reader = CaptureReader("reuse is described in the source [L15_m4_reuse].")
    result = _lecture_runner(reader).run(
        "How is the stored value reused?", [{"channel": "lecture"}], "m14-b-levels", 60.0,
    )

    levels = result["evidence_levels"]
    assert levels[LECTURE_ID] == "source_transcript"
    assert levels["obs:L15_m4_reuse:1"] == "native_observation"
    assert result["manifest"]["entries"]
