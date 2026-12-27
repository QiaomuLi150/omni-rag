"""Offline regressions for prototype cross-modal evidence handoff."""

import base64
import io
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PIL import Image

from src.gateway.answer_prompts import ATTACHMENT, GROUNDED, VISUAL
from src.gateway.production_controller import ProductionMultimodalController, ProductionRoute
from src.gateway.request_media import MediaSettings
from tests.real_media import mp4_bytes, wav_bytes
from src.search.corpus_registry import CorpusRegistry

MB = 1024 * 1024


class FakeQwen:
    def __init__(self, answer):
        self.answer = answer
        self.calls = []

    def generate(self, prompt, media=None, max_tokens=128, temperature=0.0):
        self.calls.append({"prompt": prompt, "media": list(media or [])})
        return SimpleNamespace(text=self.answer, prompt_tokens=80, completion_tokens=16)

    def embed_text(self, *_args, **_kwargs):
        raise AssertionError("the test must retrieve from its injected scoped corpus")

    def embed_multimodal(self, *_args, **_kwargs):
        raise AssertionError("the test must retrieve from its injected scoped corpus")

    def rerank(self, *_args, **_kwargs):
        raise AssertionError("the test injects deterministic reranker output")


class FakeMiniCPM:
    def __init__(self, answer):
        self.answer = answer
        self.calls = []

    def generate_audio(self, prompt, audio_path=None, **_kwargs):
        self.calls.append({"kind": "audio", "prompt": prompt, "path": audio_path})
        return {"text": self.answer}

    def generate_video(self, prompt, video_path=None, **_kwargs):
        self.calls.append({"kind": "video", "prompt": prompt, "path": video_path})
        return {"text": self.answer}


def _scope(modality, collection):
    return {
        "collection_name": collection,
        "modality": modality,
        "dense_vector_name": "dense_multimodal",
        "dense_dim": 2048,
        "dense_model": "Qwen/Qwen3-VL-Embedding-2B",
        "request_selectable": True,
        "authorization_mode": "explicit",
    }


def _registry(tmp_path, *, selected_modality="text"):
    return CorpusRegistry(
        {
            "default_scope": "default",
            "scopes": {
                "default": _scope("text", "corpus_default"),
                "demo_scope": _scope(selected_modality, f"corpus_demo_{selected_modality}"),
            },
        },
        root=tmp_path,
    )


def _controller(tmp_path, gateway, *, modality="text", minicpm=None):
    ctrl = ProductionMultimodalController(model_gateway=gateway, minicpm_client=minicpm)
    ctrl.corpus_registry = _registry(tmp_path, selected_modality=modality)
    ctrl.media_settings = MediaSettings(
        roots=[tmp_path.resolve()],
        max_bytes={"image": 20 * MB, "audio": 100 * MB, "video": 500 * MB},
    )
    ctrl.attachment_evidence_enabled = True
    ctrl.attachment_corpus_retrieval = "auto"
    return ctrl


def _image_uri():
    buffer = io.BytesIO()
    Image.new("RGB", (80, 60), "blue").save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _audio_file(tmp_path):
    path = tmp_path / "clip.wav"
    path.write_bytes(wav_bytes())
    return str(path)


def _video_file(tmp_path):
    path = tmp_path / "clip.mp4"
    path.write_bytes(mp4_bytes())
    return str(path)


def _playable_video(path, *, seconds):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 6.0, (64, 48))
    for index in range(seconds * 6):
        writer.write(np.full((48, 64, 3), index % 255, dtype="uint8"))
    writer.release()


def _text_candidate():
    return {
        "id": "ops:aster-zone",
        "candidate_id": "ops:aster-zone",
        "source_id": "ops-handbook",
        "source_name": "ops-handbook.txt",
        "content": "The visual label ASTER maps to warehouse zone 73.",
        "modality": "TEXT",
        "score": 0.9,
        "first_stage_rank": 1,
        "first_stage_ranks": {"dense": 1},
        "first_stage_scores": {"dense": 0.9},
        "metadata": {"item_id": "ops:aster-zone"},
    }


def _inject_text_retrieval(ctrl, calls):
    def retrieve(query, document_ids, filters, top_k=None, corpus_scope=None, **_kwargs):
        calls.append({
            "query": query,
            "document_ids": document_ids,
            "filters": filters,
            "top_k": top_k,
            "corpus_scope": corpus_scope,
        })
        return [_text_candidate()]

    def rerank(_query, candidates, *_args, **_kwargs):
        ranked = []
        for rank, candidate in enumerate(candidates, start=1):
            item = dict(candidate)
            item["rerank_rank"] = rank
            item["rerank_score"] = 0.9
            ranked.append(item)
        return ranked, False, "APPLIED"

    ctrl._retrieve_document_candidates = retrieve
    ctrl._rerank_candidates = rerank
    ctrl._retrieve_media_text_channel = lambda *_a, **_k: (_ for _ in ()).throw(
        AssertionError("must not fall back to the unrelated default text collection")
    )


def test_attached_image_retrieves_only_selected_text_scope_and_delivers_both_sources(tmp_path):
    gateway = FakeQwen("Warehouse zone 73 is associated with ASTER [user_image] [ops:aster-zone]")
    ctrl = _controller(tmp_path, gateway)
    retrieval_calls = []
    _inject_text_retrieval(ctrl, retrieval_calls)

    response = ctrl.execute(
        query="Which warehouse zone corresponds to the label shown on this card?",
        image=_image_uri(),
        corpus_scope="demo_scope",
    )

    assert response.status.value == "ANSWERED"
    assert response.metrics["route_selected"] == ProductionRoute.QWEN_IMAGE.value
    assert response.metrics["retrieval_channels"] == ["attachment", "scoped_text"]
    assert retrieval_calls == [{
        "query": "Which warehouse zone corresponds to the label shown on this card?",
        "document_ids": None,
        "filters": {},
        "top_k": 20,
        "corpus_scope": "demo_scope",
    }]
    assert {item.candidate_id for item in response.evidence} == {"user_image", "ops:aster-zone"}
    assert {item.candidate_id for item in response.citations} == {"user_image", "ops:aster-zone"}
    assert response.metrics["citation_verifier_status"] == "VERIFIED"
    assert len(gateway.calls) == 1 and gateway.calls[0]["media"]
    assert "document: ops-handbook" in gateway.calls[0]["prompt"]
    assert "cite every block that supplied a fact used in the answer" in gateway.calls[0]["prompt"]
    assert "cite both the attachment ID and the retrieved-text ID" in gateway.calls[0]["prompt"]
    assert "Allowed citation tokens" in gateway.calls[0]["prompt"]


def test_scoped_text_attachment_retrieval_preserves_document_id_restriction(tmp_path):
    gateway = FakeQwen("Zone 73 [user_image] [ops:aster-zone]")
    ctrl = _controller(tmp_path, gateway)
    calls = []
    _inject_text_retrieval(ctrl, calls)
    response = ctrl.execute(
        query="Which zone?",
        image=_image_uri(),
        corpus_scope="demo_scope",
        document_ids=["ops:aster-zone"],
    )
    assert response.status.value == "ANSWERED"
    assert calls[0]["document_ids"] == ["ops:aster-zone"]


def test_attachment_without_a_selected_corpus_does_not_search_scoped_text(tmp_path):
    gateway = FakeQwen("The image is blue [user_image]")
    ctrl = _controller(tmp_path, gateway)
    ctrl.attachment_corpus_retrieval = "never"
    ctrl._retrieve_scoped_text_channel = lambda *_a, **_k: (_ for _ in ()).throw(
        AssertionError("attachment-only mode must not retrieve corpus text")
    )
    response = ctrl.execute(query="What color is the image?", image=_image_uri())
    assert response.status.value == "ANSWERED"
    assert response.metrics["retrieval_channels"] == ["attachment"]


def test_never_setting_keeps_a_selected_text_scope_out_of_attachment_retrieval(tmp_path):
    gateway = FakeQwen("The image is blue [user_image]")
    ctrl = _controller(tmp_path, gateway)
    ctrl.attachment_corpus_retrieval = "never"
    ctrl._retrieve_scoped_text_channel = lambda *_a, **_k: (_ for _ in ()).throw(
        AssertionError("never mode must not retrieve corpus text")
    )
    response = ctrl.execute(
        query="What color is the image?",
        image=_image_uri(),
        corpus_scope="demo_scope",
    )
    assert response.status.value == "ANSWERED"
    assert response.metrics["retrieval_channels"] == ["attachment"]


@pytest.mark.parametrize(
    ("kind", "route", "candidate_id", "call_kind"),
    [
        ("audio", ProductionRoute.MINICPM_AUDIO, "user_audio", "audio"),
        ("video", ProductionRoute.MINICPM_AV, "user_video", "video"),
    ],
)
def test_attached_audio_and_video_can_combine_with_the_selected_text_scope(
    tmp_path, kind, route, candidate_id, call_kind
):
    text_id = "ops:aster-zone"
    minicpm = FakeMiniCPM(f"Warehouse zone 73 maps to ASTER [{candidate_id}] [{text_id}]")
    ctrl = _controller(tmp_path, FakeQwen("unused"), minicpm=minicpm)
    retrieval_calls = []
    _inject_text_retrieval(ctrl, retrieval_calls)
    ctrl._attachment_too_long = lambda _media: None
    ctrl._inspect_attached_recording = lambda *_args, **_kwargs: []
    media_path = _audio_file(tmp_path) if kind == "audio" else _video_file(tmp_path)

    response = ctrl.execute(
        query="Which warehouse zone corresponds to the label shown?",
        corpus_scope="demo_scope",
        **{kind: media_path},
    )

    assert response.status.value == "ANSWERED"
    assert response.metrics["route_selected"] == route.value
    assert response.metrics["retrieval_channels"] == ["attachment", "scoped_text"]
    assert {item.candidate_id for item in response.evidence} == {candidate_id, text_id}
    assert {item.candidate_id for item in response.citations} == {candidate_id, text_id}
    assert retrieval_calls and retrieval_calls[0]["corpus_scope"] == "demo_scope"
    assert len(minicpm.calls) == 1 and minicpm.calls[0]["kind"] == call_kind
    assert "cite every block that supplied a fact used in the answer" in minicpm.calls[0]["prompt"]
    assert "cite both the attachment ID and the retrieved-text ID" in minicpm.calls[0]["prompt"]
    assert Path(minicpm.calls[0]["path"]).is_file()


def test_explicit_video_corpus_uses_video_retrieval_and_native_reader(tmp_path, monkeypatch):
    monkeypatch.delenv("MMR_TEMPORAL_VIDEO_HANDOFF", raising=False)
    monkeypatch.setenv("MMR_TEMPORAL_HANDOFF_DIR", str(tmp_path / "excerpts"))  # kept, to look at
    video_path = tmp_path / "indexed_video.mp4"
    _playable_video(video_path, seconds=8)
    frame_path = tmp_path / "indexed_video_frame.jpg"
    Image.new("RGB", (80, 60), "green").save(frame_path, format="JPEG")
    minicpm = FakeMiniCPM("A person walks into the room [video:segment-1]")
    ctrl = _controller(tmp_path, FakeQwen("unused"), modality="video", minicpm=minicpm)
    ctrl._check_minicpm_ready = lambda: True
    ctrl._retrieve_media_visual_channel = lambda *_args, **_kwargs: [{
        "id": "video:segment-1",
        "candidate_id": "video:segment-1",
        "source_id": "walkthrough.mp4",
        "source_name": "walkthrough.mp4",
        "content": "Video segment from walkthrough.mp4",
        "modality": "VIDEO_SEGMENT",
        "video_path": str(video_path),
        "frame_paths": [str(frame_path)],
        "start_ms": 0,
        "end_ms": 5000,
        "score": 0.95,
        "first_stage_rank": 1,
        "first_stage_ranks": {"visual_dense": 1},
        "first_stage_scores": {"visual_dense": 0.95},
        "retrieval_tracks": ["visual_dense"],
        "metadata": {"item_id": "video:segment-1"},
    }]
    ctrl._rerank_candidates = lambda _query, candidates, *_args, **_kwargs: (candidates, False, "FAKE_APPLIED")

    response = ctrl.execute(query="What happens in the video?", corpus_scope="demo_scope")

    assert response.status.value == "ANSWERED"
    assert response.metrics["route_selected"] == ProductionRoute.MINICPM_AV.value
    assert response.metrics["retrieval_channels"] == ["visual_dense"]
    assert len(minicpm.calls) == 1
    assert minicpm.calls[0]["kind"] == "video"
    sent = Path(minicpm.calls[0]["path"])
    assert sent != video_path and sent.is_relative_to(tmp_path / "excerpts")
    assert response.metrics["temporal_video_handoff"]["selected_intervals_s"] == [[0.0, 5.0]]
    assert response.citations[0].candidate_id == "video:segment-1"


def test_single_retrieved_image_uses_visual_prompt_and_still_requires_a_valid_citation(tmp_path):
    image_path = tmp_path / "retrieved.png"
    Image.new("RGB", (80, 60), "blue").save(image_path)
    cid = "demo_scope:retrieved.png"

    def run(answer):
        gateway = FakeQwen(answer)
        ctrl = _controller(tmp_path, gateway, modality="image")

        def retrieve(*_args, **_kwargs):
            return [{
                "id": cid,
                "candidate_id": cid,
                "source_id": "retrieved.png",
                "source_name": "retrieved.png",
                "content": "A geometric card with a triangle.",
                "modality": "IMAGE",
                "image_path": str(image_path),
                "score": 0.9,
                "first_stage_rank": 1,
                "first_stage_ranks": {"dense": 1},
                "first_stage_scores": {"dense": 0.9},
                "metadata": {},
            }]

        ctrl._retrieve_media_visual_channel = retrieve
        response = ctrl.execute(query="What color is the triangle?", corpus_scope="demo_scope")
        return response, gateway

    good, good_gateway = run(f"The triangle is blue [{cid}]")
    assert good.status.value == "ANSWERED"
    assert good.metrics["answer_prompt"] == VISUAL
    assert good.metrics["citation_verifier_status"] == "VERIFIED"
    assert "Inspect the supplied native visual evidence" in good_gateway.calls[0]["prompt"]
    assert "Source description (context only)" in good_gateway.calls[0]["prompt"]

    missing_citation, _ = run("The triangle is blue")
    assert missing_citation.status.value == "INSUFFICIENT_EVIDENCE"
    assert missing_citation.metrics["primary_failure_reason"] == "UNSUPPORTED_ANSWER"
    assert missing_citation.metrics["citation_verifier_status"] == "NO_CITATIONS"


def test_direct_image_keeps_its_existing_attachment_prompt():
    gateway = FakeQwen("It is blue [user_image]")
    ctrl = ProductionMultimodalController(model_gateway=gateway)
    from src.agent.schemas import SearchEvidence

    evidence = [SearchEvidence(
        evidence_id="user_image",
        candidate_id="user_image",
        source_id="user_image",
        source_name="uploaded image",
        modality="IMAGE",
        image_path="/tmp/image.png",
        metadata={"attachment": True, "attachment_kind": "image"},
    )]
    assert ctrl._choose_answer_prompt("What is shown?", ProductionRoute.QWEN_IMAGE, evidence, "") == ATTACHMENT


def test_single_text_evidence_still_uses_grounded_prompt(tmp_path):
    gateway = FakeQwen("Zone 73 [ops:aster-zone]")
    ctrl = _controller(tmp_path, gateway)
    from src.agent.schemas import SearchEvidence

    evidence = [SearchEvidence(
        evidence_id="ops:aster-zone",
        candidate_id="ops:aster-zone",
        source_id="ops-handbook",
        source_name="ops-handbook.txt",
        modality="TEXT",
        text="ASTER maps to zone 73.",
    )]
    assert ctrl._choose_answer_prompt("Which zone?", ProductionRoute.QWEN_TEXT, evidence, evidence[0].text) == GROUNDED
