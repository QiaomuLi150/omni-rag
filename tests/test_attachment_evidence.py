"""Requests that carry media: the attachment is the evidence.

The controller is built with fake model clients, and these requests never
touch the vector store, so the tests run without any service.
"""

import base64
import io
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

import src.audio
from src.gateway.production_controller import ProductionMultimodalController, ProductionRoute
from src.gateway.request_media import MediaSettings
from tests.real_media import mp4_bytes, wav_bytes

MB = 1024 * 1024


class FakeGateway:
    """Records generate() calls; any retrieval-side call is a test failure."""

    def __init__(self, answer="It shows a rising trend [user_image]"):
        self.answer = answer
        self.generate_calls = []

    def generate(self, prompt, media=None, max_tokens=128, temperature=0.0):
        media = list(media or [])
        self.generate_calls.append({"prompt": prompt, "media": media, "media_exists": [Path(str(m)).exists() for m in media]})
        return SimpleNamespace(text=self.answer, prompt_tokens=50, completion_tokens=10)

    def embed_text(self, *args, **kwargs):
        raise AssertionError("an attachment-only request must not embed a query")

    def embed_multimodal(self, *args, **kwargs):
        raise AssertionError("an attachment-only request must not embed a query")

    def rerank(self, *args, **kwargs):
        raise AssertionError("there is nothing to rerank for a single attachment")


class FakeMiniCPM:
    def __init__(self, answer="A door is opening [user_audio]"):
        self.answer = answer
        self.calls = []

    def generate_audio(self, prompt, audio_path=None, **kwargs):
        self.calls.append(("audio", prompt, audio_path, Path(str(audio_path)).exists()))
        return {"text": self.answer}

    def generate_video(self, prompt, video_path=None, **kwargs):
        self.calls.append(("video", prompt, video_path, Path(str(video_path)).exists()))
        return {"text": self.answer}

    def generate_text(self, prompt, **kwargs):
        raise AssertionError("an attached recording must reach the model as media, not as text only")


def _controller(tmp_path, gateway=None, minicpm=None) -> ProductionMultimodalController:
    ctrl = ProductionMultimodalController(model_gateway=gateway or FakeGateway(), minicpm_client=minicpm or FakeMiniCPM())
    ctrl.media_settings = MediaSettings(roots=[tmp_path.resolve()], max_bytes={"image": 20 * MB, "audio": 100 * MB, "video": 500 * MB})
    ctrl.attachment_evidence_enabled = True
    ctrl.attachment_corpus_retrieval = "auto"
    return ctrl


def _png_uri() -> str:
    buffer = io.BytesIO()
    Image.new("RGB", (32, 32), "blue").save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def _wav(tmp_path, name="clip.wav") -> str:
    path = tmp_path / name
    path.write_bytes(wav_bytes())
    return str(path)


def _mp4(tmp_path) -> str:
    path = tmp_path / "clip.mp4"
    path.write_bytes(mp4_bytes())
    return str(path)


def _fake_recording(monkeypatch, duration, speech_seconds, texts=()):
    """Replace the speech probe and the recogniser for one fake recording.

    Returns the list of recogniser calls so a test can assert whether, and
    how, the recording was transcribed.
    """
    calls = []

    def fake_probe(_path):
        return {"duration": float(duration), "speech_seconds": float(speech_seconds)}

    def fake_transcribe(audio_path, source_name=None, model_size=None, retry_without_vad=True, details=None):
        calls.append({"path": audio_path, "retry_without_vad": retry_without_vad})
        step = duration / max(1, len(texts))
        chunks = [
            SimpleNamespace(text=text, metadata={"chunker": "speech_window", "start_seconds": i * step, "end_seconds": (i + 1) * step})
            for i, text in enumerate(texts)
        ]
        return chunks, "ASR completed"

    monkeypatch.setattr(src.audio, "probe_speech", fake_probe)
    monkeypatch.setattr(src.audio, "transcribe_audio_path", fake_transcribe)
    return calls


# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------

def test_uploaded_image_reaches_the_answer_model_and_is_the_cited_evidence(tmp_path):
    gateway = FakeGateway()
    ctrl = _controller(tmp_path, gateway)
    resp = ctrl.execute(query="What trend does the chart show?", image=_png_uri(), request_id="t_img")

    assert resp.status.value == "ANSWERED"
    assert resp.metrics["route_selected"] == ProductionRoute.QWEN_IMAGE.value
    assert resp.metrics["routing_reason"] == "ATTACHED_IMAGE"
    assert resp.metrics["retrieval_channels"] == ["attachment"]
    assert resp.metrics["rerank_status"] == "NOT_NEEDED"
    assert [e.candidate_id for e in resp.evidence] == ["user_image"]
    assert [c.candidate_id for c in resp.citations] == ["user_image"]

    call = gateway.generate_calls[0]
    assert len(call["media"]) == 1 and call["media_exists"] == [True], "the upload must be sent to the model as an image"
    assert call["prompt"].startswith("Look at the image and answer the question about it.")
    assert "What trend does the chart show?" in call["prompt"] and call["prompt"].endswith("end it with [E1].")  # the upload's label
    assert resp.metrics["answer_prompt"] == "attachment"
    assert not Path(str(call["media"][0])).exists(), "the temporary copy of the upload is removed after the request"


def test_question_wording_does_not_send_an_image_to_the_audio_model(tmp_path):
    gateway, minicpm = FakeGateway("It says hello [user_image]"), FakeMiniCPM()
    ctrl = _controller(tmp_path, gateway, minicpm)
    resp = ctrl.execute(query="What does the letter say about the music review?", image=_png_uri())
    assert resp.metrics["route_selected"] == ProductionRoute.QWEN_IMAGE.value
    assert minicpm.calls == [] and len(gateway.generate_calls) == 1


def test_answer_without_a_citation_is_still_withheld(tmp_path):
    ctrl = _controller(tmp_path, FakeGateway("It shows a rising trend."))
    resp = ctrl.execute(query="What trend does the chart show?", image=_png_uri())
    assert resp.status.value == "INSUFFICIENT_EVIDENCE"
    assert resp.metrics["primary_failure_reason"] == "UNSUPPORTED_ANSWER"


def test_model_refusal_is_reported_as_an_abstention_with_its_explanation(tmp_path):
    ctrl = _controller(tmp_path, FakeGateway("Insufficient evidence to determine the trend from this image [user_image]."))
    resp = ctrl.execute(query="What trend does the chart show?", image=_png_uri())
    assert resp.status.value == "INSUFFICIENT_EVIDENCE"
    assert resp.outcome.value == "ABSTAINED_NO_EVIDENCE"
    assert resp.failure_type.value == "EVIDENCE_PRESENT_BUT_NOT_ENTAILING_REQUIREMENT"
    assert resp.metrics["primary_failure_reason"] == "RETRIEVAL_INSUFFICIENT"
    assert resp.metrics["citation_verifier_status"] == "VERIFIED_MODEL_DECLINED"
    assert "Insufficient evidence to determine the trend from this image." in resp.answer
    assert "[user_image]" not in resp.answer


def test_model_refusal_without_a_citation_is_also_an_abstention(tmp_path):
    ctrl = _controller(tmp_path, FakeGateway("I cannot determine the trend from this image."))
    resp = ctrl.execute(query="What trend does the chart show?", image=_png_uri())
    assert resp.status.value == "INSUFFICIENT_EVIDENCE"
    assert resp.metrics["primary_failure_reason"] == "RETRIEVAL_INSUFFICIENT"


def test_refusal_handling_can_be_switched_off(tmp_path):
    ctrl = _controller(tmp_path, FakeGateway("Insufficient evidence to determine the trend [user_image]."))
    ctrl.honor_model_abstention = False
    resp = ctrl.execute(query="What trend does the chart show?", image=_png_uri())
    assert resp.status.value == "ANSWERED"


def test_route_hint_keeps_its_route_but_the_attachment_is_still_the_evidence(tmp_path):
    gateway = FakeGateway()
    ctrl = _controller(tmp_path, gateway)
    resp = ctrl.execute(query="What trend does the chart show?", image=_png_uri(), filters={"p30c_task": "chart_qa"})
    assert resp.metrics["routing_reason"] == "P30C_CHART_QA_HINT"
    assert resp.metrics["retrieval_channels"] == ["attachment"]
    assert [e.candidate_id for e in resp.evidence] == ["user_image"]


def test_media_outside_the_allowed_folders_is_refused_before_any_model_call(tmp_path):
    outside = tmp_path.parent / f"{tmp_path.name}_outside.png"
    Image.new("RGB", (4, 4)).save(outside)
    try:
        gateway = FakeGateway()
        ctrl = _controller(tmp_path, gateway)
        resp = ctrl.execute(query="What is this?", image=str(outside))
        assert resp.metrics["primary_failure_reason"] == "UNSUPPORTED_MEDIA"
        assert str(outside) not in resp.answer
        assert gateway.generate_calls == []
    finally:
        outside.unlink()


# ---------------------------------------------------------------------------
# Audio
# ---------------------------------------------------------------------------

def test_transcription_request_returns_the_recognised_words_unedited(tmp_path, monkeypatch):
    asr_calls = _fake_recording(monkeypatch, duration=4.0, speech_seconds=3.5, texts=["You could run an interview", "that would prove it."])
    gateway = FakeGateway()
    ctrl = _controller(tmp_path, gateway)
    resp = ctrl.execute(query="Transcribe the supplied audio.", audio=_wav(tmp_path))

    assert resp.status.value == "ANSWERED"
    assert resp.answer == "You could run an interview that would prove it."
    assert gateway.generate_calls == [], "no language model may rewrite a transcript"
    assert resp.metrics["route_selected"] == ProductionRoute.ASR_QWEN.value
    assert resp.metrics["routing_reason"] == "ATTACHED_AUDIO_TRANSCRIPTION"
    assert resp.metrics["citation_verifier_status"] == "VERBATIM_TRANSCRIPT"
    assert [c.candidate_id for c in resp.citations] == ["user_audio_t1"]
    assert asr_calls == [{"path": asr_calls[0]["path"], "retry_without_vad": True}]


def test_transcription_request_without_speech_is_refused(tmp_path, monkeypatch):
    _fake_recording(monkeypatch, duration=10.0, speech_seconds=0.0, texts=[])
    ctrl = _controller(tmp_path)
    resp = ctrl.execute(query="Please transcribe this recording", audio=_wav(tmp_path))
    assert resp.status.value == "INSUFFICIENT_EVIDENCE"
    assert resp.metrics["primary_failure_reason"] == "ASR_FAILED"
    assert "No speech could be transcribed" in resp.answer


def test_short_recording_is_heard_directly_by_the_audio_model(tmp_path, monkeypatch):
    asr_calls = _fake_recording(monkeypatch, duration=6.0, speech_seconds=5.0, texts=["should not be needed"])
    gateway, minicpm = FakeGateway(), FakeMiniCPM("Guidance is unchanged [user_audio]")
    ctrl = _controller(tmp_path, gateway, minicpm)
    clip = _wav(tmp_path)
    resp = ctrl.execute(query="What was announced about next year?", audio=clip)

    assert resp.status.value == "ANSWERED"
    assert resp.metrics["route_selected"] == ProductionRoute.MINICPM_AUDIO.value
    assert resp.metrics["routing_reason"] == "ATTACHED_AUDIO"
    assert resp.metrics["retrieval_channels"] == ["attachment"]
    assert [e.candidate_id for e in resp.evidence] == ["user_audio"]
    kind, prompt, audio_path, existed = minicpm.calls[0]
    assert (kind, audio_path, existed) == ("audio", str(Path(clip).resolve()), True)
    assert "end it with [E1]." in prompt and "user_audio" not in prompt  # named E1 to the model
    assert asr_calls == [] and gateway.generate_calls == [], "one model call answers a short recording"


def test_recording_without_speech_is_heard_by_the_audio_model(tmp_path, monkeypatch):
    asr_calls = _fake_recording(monkeypatch, duration=22.0, speech_seconds=0.0)
    minicpm = FakeMiniCPM()
    ctrl = _controller(tmp_path, minicpm=minicpm)
    resp = ctrl.execute(query="What is being opened and closed repetitively?", audio=_wav(tmp_path))
    assert resp.status.value == "ANSWERED"
    assert resp.metrics["route_selected"] == ProductionRoute.MINICPM_AUDIO.value
    assert [e.candidate_id for e in resp.evidence] == ["user_audio"]
    assert asr_calls == [], "a recording without speech is never transcribed"


def test_long_spoken_recording_is_answered_from_its_transcript(tmp_path, monkeypatch):
    asr_calls = _fake_recording(
        monkeypatch, duration=300.0, speech_seconds=240.0,
        texts=["Revenue grew eight percent this quarter.", "Guidance for next year is unchanged."],
    )
    gateway, minicpm = FakeGateway("Guidance is unchanged [user_audio_t1]"), FakeMiniCPM()
    ctrl = _controller(tmp_path, gateway, minicpm)
    resp = ctrl.execute(query="What was announced about next year?", audio=_wav(tmp_path))

    assert resp.status.value == "ANSWERED"
    assert resp.metrics["route_selected"] == ProductionRoute.ASR_QWEN.value
    assert resp.metrics["routing_reason"] == "ATTACHED_AUDIO_LONG_SPEECH"
    assert resp.metrics["retrieval_channels"] == ["attachment", "asr"]
    assert [e.candidate_id for e in resp.evidence] == ["user_audio", "user_audio_t1"]
    assert "Guidance for next year is unchanged." in gateway.generate_calls[0]["prompt"]
    assert minicpm.calls == []
    assert asr_calls[0]["retry_without_vad"] is False, "a question must not make the recogniser invent speech"


def test_question_about_sounds_in_a_long_spoken_recording_uses_the_audio_model(tmp_path, monkeypatch):
    _fake_recording(monkeypatch, duration=120.0, speech_seconds=90.0, texts=["Welcome everyone to the concert tonight."])
    minicpm = FakeMiniCPM("A guitar is playing [user_audio]")
    ctrl = _controller(tmp_path, minicpm=minicpm)
    resp = ctrl.execute(query="What instrument is playing in the recording?", audio=_wav(tmp_path))
    assert resp.metrics["route_selected"] == ProductionRoute.MINICPM_AUDIO.value
    assert [e.candidate_id for e in resp.evidence] == ["user_audio", "user_audio_t1"]
    assert minicpm.calls[0][0] == "audio"


def test_unreadable_recording_still_reaches_the_audio_model(tmp_path, monkeypatch):
    def broken_probe(_path):
        raise RuntimeError("cannot decode")

    monkeypatch.setattr(src.audio, "probe_speech", broken_probe)
    minicpm = FakeMiniCPM()
    ctrl = _controller(tmp_path, minicpm=minicpm)
    resp = ctrl.execute(query="What can be heard?", audio=_wav(tmp_path))
    assert resp.metrics["route_selected"] == ProductionRoute.MINICPM_AUDIO.value
    assert minicpm.calls[0][0] == "audio"


# ---------------------------------------------------------------------------
# Video
# ---------------------------------------------------------------------------

def test_attached_video_goes_to_the_video_model(tmp_path, monkeypatch):
    asr_calls = _fake_recording(monkeypatch, duration=12.0, speech_seconds=0.0)
    minicpm = FakeMiniCPM("A person is cooking [user_video]")
    ctrl = _controller(tmp_path, minicpm=minicpm)
    clip = _mp4(tmp_path)
    resp = ctrl.execute(query="What is happening in this video?", video=clip)
    assert resp.status.value == "ANSWERED"
    assert resp.metrics["route_selected"] == ProductionRoute.MINICPM_AV.value
    assert resp.metrics["routing_reason"] == "ATTACHED_VIDEO"
    assert minicpm.calls[0][0] == "video" and minicpm.calls[0][2] == str(Path(clip).resolve())
    assert [c.candidate_id for c in resp.citations] == ["user_video"]
    assert asr_calls == []


def test_spoken_soundtrack_of_a_video_is_added_as_evidence(tmp_path, monkeypatch):
    # The video model is only shown frames, so what is said must arrive as text.
    _fake_recording(monkeypatch, duration=12.0, speech_seconds=9.0, texts=["Add two eggs and stir slowly."])
    minicpm = FakeMiniCPM("Two eggs are added [user_video_t1]")
    ctrl = _controller(tmp_path, minicpm=minicpm)
    resp = ctrl.execute(query="What does the cook say to add?", video=_mp4(tmp_path))
    assert resp.metrics["route_selected"] == ProductionRoute.MINICPM_AV.value
    assert [e.candidate_id for e in resp.evidence] == ["user_video", "user_video_t1"]
    assert "Add two eggs and stir slowly." in minicpm.calls[0][1]
    assert [c.candidate_id for c in resp.citations] == ["user_video_t1"]


def test_transcription_request_for_a_video_returns_its_spoken_words(tmp_path, monkeypatch):
    _fake_recording(monkeypatch, duration=12.0, speech_seconds=9.0, texts=["Add two eggs and stir slowly."])
    minicpm = FakeMiniCPM()
    ctrl = _controller(tmp_path, minicpm=minicpm)
    resp = ctrl.execute(query="Generate subtitles for this video", video=_mp4(tmp_path))
    assert resp.answer == "Add two eggs and stir slowly."
    assert resp.metrics["routing_reason"] == "ATTACHED_VIDEO_TRANSCRIPTION"
    assert minicpm.calls == []


def test_attachment_settings_are_read_from_the_environment(monkeypatch):
    monkeypatch.setenv("MMR_ATTACHMENT_EVIDENCE", "0")
    monkeypatch.setenv("MMR_ATTACHMENT_CORPUS_RETRIEVAL", "ALWAYS")
    ctrl = ProductionMultimodalController.__new__(ProductionMultimodalController)
    ctrl._init_media_settings()
    assert ctrl.attachment_evidence_enabled is False
    assert ctrl.attachment_corpus_retrieval == "always"
    monkeypatch.setenv("MMR_ATTACHMENT_CORPUS_RETRIEVAL", "nonsense")
    ctrl._init_media_settings()
    assert ctrl.attachment_corpus_retrieval == "auto"
