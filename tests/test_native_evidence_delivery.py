"""Audio and video answers: only what was sent to the reader can be cited.

Fake reader, injected retrieval, real files written here; no service is used.
"""

import math
import struct
import wave
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src.gateway import production_controller as controller_module
from src.gateway.native_audio import NativeAudioRetriever
from src.gateway.production_controller import ProductionMultimodalController
from src.gateway.request_media import MediaSettings
from src.search.corpus_registry import CorpusRegistry
from tests.prompt_names import record_prompt_names, with_canonical_tokens

MB = 1024 * 1024
FPS = 6
BAR = 3  # pixels of white bar per second of video


class _Gateway:
    def embed_text(self, *_a, **_k):
        raise AssertionError("retrieval is injected")

    embed_multimodal = rerank = generate = embed_text


class _Reader:
    """Records what it was sent; reads it while the file still exists."""

    base_url = "http://minicpm.test.invalid"

    def __init__(self, cite):
        self.cite = cite
        self.calls = []

    def generate_video(self, prompt, video_path=None, **_kwargs):
        capture = cv2.VideoCapture(str(video_path))
        seconds = []
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            lit = np.flatnonzero(frame.mean(axis=(0, 2)) > 128)
            seconds.append(int(lit.mean()) // BAR)
        capture.release()
        self.calls.append({"kind": "video", "path": str(video_path), "prompt": prompt,
                           "seconds": seconds})
        return {"text": f"Something happens [{self.cite}]"}

    def generate_audio(self, prompt, audio_path=None, **_kwargs):
        self.calls.append({"kind": "audio", "path": str(audio_path), "prompt": prompt})
        return {"text": f"Something is heard [{self.cite}]"}

    def generate_text(self, prompt, **_kwargs):
        raise AssertionError("there is no text to answer from")


@pytest.fixture(autouse=True)
def _default_video_settings(monkeypatch):
    for name in ("MMR_TEMPORAL_VIDEO_HANDOFF", "MMR_TEMPORAL_HANDOFF_DIR", "MMR_NATIVE_JOINT_AV"):
        monkeypatch.delenv(name, raising=False)
    build = controller_module.prepare_temporal_handoff_from_evidence

    def build_in_the_test_folder(evidence, *, workdir, **kwargs):
        return build(evidence, workdir=Path(kwargs["allowed_roots"][0]) / "excerpts", **kwargs)

    monkeypatch.setattr("src.gateway.controller_answering.prepare_temporal_handoff_from_evidence", build_in_the_test_folder)


def _video(path: Path, seconds: int = 20) -> str:
    """A white bar moves once a second, so a frame says when it was filmed."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), float(FPS), (64, 48))
    assert writer.isOpened()
    for index in range(seconds * FPS):
        frame = np.zeros((48, 64, 3), dtype="uint8")
        frame[:, (index // FPS) * BAR:(index // FPS + 1) * BAR] = 255
        writer.write(frame)
    writer.release()
    return str(path)


def _wav(path: Path, hz: int) -> str:
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16_000)
        handle.writeframes(b"".join(struct.pack("<h", int(4000 * math.sin(2 * math.pi * hz * i / 16_000)))
                                    for i in range(1600)))
    return str(path)


def _hit(cid, modality, path, start, end, rank, **extra):
    key = "video_path" if modality == "VIDEO_SEGMENT" else "audio_path"
    return {
        "id": cid, "candidate_id": cid, "source_id": extra.pop("source_id", Path(path).stem),
        "content": "", "modality": modality, key: path, "start_ms": int(start * 1000), "end_ms": int(end * 1000),
        "score": 1.0 - rank / 10, "first_stage_rank": rank, "first_stage_ranks": {"dense": rank},
        "first_stage_scores": {"dense": 1.0 - rank / 10}, "retrieval_tracks": ["dense"], "metadata": {}, **extra,
    }


def _scope(modality):
    return {"collection_name": f"corpus_{modality}", "modality": modality, "dense_vector_name": "dense_multimodal",
            "dense_dim": 2048, "dense_model": "Qwen/Qwen3-VL-Embedding-2B", "request_selectable": True,
            "authorization_mode": "explicit"}


def _ask(tmp_path, modality, hits, cite, **request):
    reader = _Reader(cite)
    ctrl = ProductionMultimodalController(model_gateway=_Gateway(), minicpm_client=reader)
    ctrl.corpus_registry = CorpusRegistry(
        {"default_scope": "text", "scopes": {"text": _scope("text"), "media": _scope(modality)}}, root=tmp_path)
    ctrl.media_settings = MediaSettings(
        roots=[tmp_path.resolve()], max_bytes={"image": 20 * MB, "audio": 100 * MB, "video": 500 * MB})
    ctrl.attachment_evidence_enabled = True
    ctrl.attachment_corpus_retrieval = "auto"
    ctrl._check_minicpm_ready = lambda: True
    ctrl._retrieve_media_visual_channel = lambda *_a, **_k: [dict(hit) for hit in hits]
    ctrl._retrieve_media_audio_channel = lambda *_a, **_k: [dict(hit) for hit in hits]
    ctrl._rerank_candidates = lambda _q, candidates, *_a, **_k: (candidates, False, "FAKE_APPLIED")
    response = ctrl.execute(query="What happens?", corpus_scope="media", max_evidence_segments=5, **request)
    return response, reader


def _withheld(response):
    return {row["candidate_id"]: row["reason"]
            for row in response.metrics.get("reader_delivery", {}).get("withheld", [])}


def _cited(response):
    return [citation.candidate_id for citation in response.citations]


def _two_videos(tmp_path):
    first, second = _video(tmp_path / "first.mp4"), _video(tmp_path / "second.mp4")
    return first, second, [
        _hit("first:a", "VIDEO_SEGMENT", first, 10, 12, 1, source_id="first"),
        _hit("second:a", "VIDEO_SEGMENT", second, 2, 4, 2, source_id="second"),
        _hit("first:b", "VIDEO_SEGMENT", first, 16, 18, 3, source_id="first"),
    ]


def test_the_reader_gets_the_retrieved_times_of_one_video(tmp_path, monkeypatch):
    names = record_prompt_names(monkeypatch)
    first, _second, hits = _two_videos(tmp_path)

    response, reader = _ask(tmp_path, "video", hits, "first:a")

    (call,) = reader.calls
    assert call["kind"] == "video" and call["path"] != first
    assert set(call["seconds"]) == {10, 11, 16, 17}
    assert "bounded temporal excerpt" in call["prompt"]
    assert response.status.value == "ANSWERED" and _cited(response) == ["first:a"]
    assert response.metrics["temporal_video_handoff"]["selected_intervals_s"] == [[10.0, 12.0], [16.0, 18.0]]
    assert _withheld(response) == {"second:a": "VIDEO_NOT_SENT"}
    assert "[second:a]" not in with_canonical_tokens(call["prompt"], names)
    assert not Path(call["path"]).exists() and not Path(call["path"]).parent.exists()


def test_a_video_that_was_not_sent_cannot_be_cited(tmp_path):
    _first, _second, hits = _two_videos(tmp_path)

    response, reader = _ask(tmp_path, "video", hits, "second:a")

    assert len(reader.calls) == 1
    assert response.status.value == "INSUFFICIENT_EVIDENCE" and response.citations == []


def test_the_whole_video_can_still_be_sent(tmp_path, monkeypatch):
    monkeypatch.setenv("MMR_TEMPORAL_VIDEO_HANDOFF", "0")
    names = record_prompt_names(monkeypatch)
    first, _second, hits = _two_videos(tmp_path)

    # Every frame of the file was shown, so the file is what is cited, not a segment inside it.
    probe = cv2.VideoCapture(first)
    length = probe.get(cv2.CAP_PROP_FRAME_COUNT) / probe.get(cv2.CAP_PROP_FPS)
    probe.release()
    whole = f"first:a@00000000-{int(round(length * 1000)):08d}"
    response, reader = _ask(tmp_path, "video", hits, whole)

    assert reader.calls[0]["path"] == first
    assert _cited(response) == [whole]
    assert "[first:b]" not in with_canonical_tokens(reader.calls[0]["prompt"], names)
    (citation,) = response.citations
    assert (citation.start_timestamp, citation.end_timestamp) == (0.0, pytest.approx(length, abs=0.01))
    assert _withheld(response) == {"second:a": "VIDEO_NOT_SENT"}


def test_times_beyond_what_one_excerpt_holds_are_not_citable(tmp_path, monkeypatch):
    monkeypatch.setenv("MMR_TEMPORAL_HANDOFF_MAX_INTERVALS", "1")
    _first, _second, hits = _two_videos(tmp_path)

    response, _reader = _ask(tmp_path, "video", hits, "first:a")

    assert _withheld(response) == {"second:a": "VIDEO_NOT_SENT", "first:b": "EXCERPT_LIMIT"}


def test_a_missing_top_video_is_not_replaced_by_the_next_one(tmp_path):
    first, _second, hits = _two_videos(tmp_path)
    frame = tmp_path / "frame.jpg"
    cv2.imwrite(str(frame), np.zeros((48, 64, 3), dtype="uint8"))
    for hit in hits:
        hit["frame_paths"] = [str(frame)]  # something of it remains, so it keeps its rank
    Path(first).unlink()

    response, reader = _ask(tmp_path, "video", hits, "second:a")

    assert reader.calls == []
    assert response.status.value == "INSUFFICIENT_EVIDENCE" and response.citations == []
    assert _withheld(response)["first:a"] == "MEDIA_FILE_MISSING"
    assert _withheld(response)["second:a"] == "TOP_MATCH_UNAVAILABLE"


def test_nothing_is_sent_when_the_excerpt_cannot_be_made(tmp_path):
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"not a video")

    response, reader = _ask(tmp_path, "video", [_hit("x", "VIDEO_SEGMENT", str(broken), 0, 2, 1)], "x")

    assert reader.calls == [], "the whole source must not stand in for the excerpt"
    assert response.status.value == "INSUFFICIENT_EVIDENCE"
    assert _withheld(response) == {"x": "VIDEO_EXCERPT_FAILED"}
    assert response.metrics["temporal_video_handoff"]["status"] == "REFUSED"


def test_an_attached_video_is_sent_whole_and_corpus_videos_are_not_cited(tmp_path):
    attached = _video(tmp_path / "attached.mp4", seconds=4)
    _first, _second, hits = _two_videos(tmp_path)

    response, reader = _ask(tmp_path, "video", hits, "first:a", video=attached)

    assert reader.calls[0]["path"] == str(Path(attached).resolve())
    assert response.status.value == "INSUFFICIENT_EVIDENCE" and response.citations == []


def _recordings(tmp_path):
    paths = [_wav(tmp_path / f"window{n}.wav", 200 + 100 * n) for n in range(3)]
    return paths, [_hit(f"w{n}", "AUDIO", path, 6 * n, 6 * n + 8, n + 1) for n, path in enumerate(paths)]


def test_only_the_recording_that_is_sent_can_be_cited(tmp_path, monkeypatch):
    names = record_prompt_names(monkeypatch)
    paths, hits = _recordings(tmp_path)

    response, reader = _ask(tmp_path, "audio", hits, "w0")
    assert [call["path"] for call in reader.calls] == [str(Path(paths[0]).resolve())]
    assert _cited(response) == ["w0"]
    assert _withheld(response) == {"w1": "AUDIO_NOT_SENT", "w2": "AUDIO_NOT_SENT"}
    assert "[w1]" not in with_canonical_tokens(reader.calls[0]["prompt"], names)

    other, _reader = _ask(tmp_path, "audio", hits, "w1")
    assert other.status.value == "INSUFFICIENT_EVIDENCE" and other.citations == []


def test_a_missing_top_recording_is_not_replaced_by_the_next_one(tmp_path):
    paths, hits = _recordings(tmp_path)
    Path(paths[0]).unlink()
    hits[0]["content"] = ""

    response, reader = _ask(tmp_path, "audio", hits, "w1")

    assert reader.calls == []
    assert response.status.value == "INSUFFICIENT_EVIDENCE" and response.citations == []


def test_citations_name_the_file_and_the_time(tmp_path):
    paths, hits = _recordings(tmp_path)
    for hit in hits:
        hit.update(source_id="av:0123@media", source_name="/somewhere/interview.wav")

    response, _reader = _ask(tmp_path, "audio", hits, "w0")

    (citation,) = [c.to_dict() for c in response.citations]
    assert citation["source_name"] == "interview.wav" and citation["source_id"] == "av:0123@media"
    assert (citation["start_timestamp"], citation["end_timestamp"]) == (0.0, 8.0)
    assert response.evidence[0].source_name == "interview.wav"
    assert response.evidence[0].source_id == "av:0123@media"


def test_the_audio_search_returns_file_name_and_time():
    point = SimpleNamespace(id="p1", score=0.9, payload={
        "candidate_id": "av:0123@media#0", "source_name": "interview.wav",
        "start_timestamp": 6.0, "end_timestamp": 14.0, "audio_path": "/media/w1.wav"})
    retriever = NativeAudioRetriever(manifest_path=Path("/nonexistent"))
    retriever._client = SimpleNamespace(query_points=lambda **_k: SimpleNamespace(points=[point]))

    (row,) = retriever._query([0.0] * 512, 1)

    assert row["source_name"] == "interview.wav"
    assert (row["start_timestamp"], row["end_timestamp"]) == (6.0, 14.0)


def test_the_page_says_what_was_sent_and_why_the_rest_was_not():
    from ui import prototype

    reply = {"route": "MINICPM_AV", "telemetry": {"reader_physical_dispatch_count": 1}}
    assert prototype._delivery_recorded(reply)
    assert not prototype._delivery_recorded({"route": "MINICPM_AV", "telemetry": {}})
    for reason in ("AUDIO_NOT_SENT", "VIDEO_NOT_SENT", "IMAGE_NOT_SENT", "EXCERPT_LIMIT",
                   "TOP_MATCH_UNAVAILABLE", "VIDEO_EXCERPT_FAILED"):
        assert reason in prototype.WITHHELD_REASONS
