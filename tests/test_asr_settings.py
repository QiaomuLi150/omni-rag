"""Speech-recognition configuration, backends and fallback order.

No model is loaded and no service is called: Whisper and the MiniCPM-o client
are replaced by fakes.
"""

import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest

import src.audio as audio
from src.audio import AsrSettings, SAMPLE_RATE


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch):
    for name in list(audio.os.environ):
        if name.startswith("MMR_ASR_"):
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(audio, "_models", {})
    monkeypatch.setattr(audio, "_runtime", {"loaded": False})
    monkeypatch.setattr(audio, "_last_backend", {})


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

def test_defaults():
    settings = AsrSettings.from_env()
    assert (settings.backend, settings.model, settings.device) == ("auto", "auto", "auto")
    assert (settings.beam_size, settings.language, settings.window_seconds) == (5, None, 12.0)
    assert settings.merge_gap_seconds == 0.6
    assert settings.allow_download is False


def test_settings_are_read_from_the_environment(monkeypatch):
    monkeypatch.setenv("MMR_ASR_BACKEND", "WHISPER")
    monkeypatch.setenv("MMR_ASR_MODEL", "base")
    monkeypatch.setenv("MMR_ASR_DEVICE", "CUDA:3")
    monkeypatch.setenv("MMR_ASR_BEAM_SIZE", "1")
    monkeypatch.setenv("MMR_ASR_LANGUAGE", "en")
    monkeypatch.setenv("MMR_ASR_WINDOW_SECONDS", "90")
    settings = AsrSettings.from_env()
    assert (settings.backend, settings.model, settings.device) == ("whisper", "base", "cuda:3")
    assert (settings.beam_size, settings.language) == (1, "en")
    assert settings.window_seconds == 30.0, "a window longer than the model accepts is capped"


def test_unknown_backend_falls_back_to_auto(monkeypatch):
    monkeypatch.setenv("MMR_ASR_BACKEND", "something-else")
    assert AsrSettings.from_env().backend == "auto"


# ---------------------------------------------------------------------------
# Whisper: device and model selection
# ---------------------------------------------------------------------------

def test_cpu_device_uses_cpu_only():
    assert audio._device_plan(AsrSettings(device="cpu")) == [("cpu", 0, "int8")]


def test_explicit_gpu_is_tried_first_then_cpu():
    assert audio._device_plan(AsrSettings(device="cuda:3")) == [("cuda", 3, "float16"), ("cpu", 0, "int8")]


def test_automatic_device_uses_a_usable_gpu(monkeypatch):
    monkeypatch.setattr(audio, "_pick_gpu_index", lambda _min_free: 6)
    assert audio._device_plan(AsrSettings(device="auto")) == [("cuda", 6, "float16"), ("cpu", 0, "int8")]


def test_automatic_device_falls_back_to_cpu_without_a_usable_gpu(monkeypatch):
    monkeypatch.setattr(audio, "_pick_gpu_index", lambda _min_free: None)
    assert audio._device_plan(AsrSettings(device="auto")) == [("cpu", 0, "int8")]


def test_gpu_is_not_picked_when_the_gpu_runtime_is_missing(monkeypatch):
    monkeypatch.setattr(audio, "_gpu_runtime_problem", lambda: "libcublas.so.12 cannot be loaded")
    assert audio._pick_gpu_index(6000) is None


def test_automatic_model_is_large_on_gpu_and_small_on_cpu():
    gpu, cpu = ("cuda", 2, "float16"), ("cpu", 0, "int8")
    assert audio._load_attempts("auto", AsrSettings(device="cuda:2")) == [("large-v3", gpu), ("base", cpu)]
    assert audio._load_attempts("auto", AsrSettings(device="cpu")) == [("base", cpu)]


def test_named_model_is_tried_on_every_device_before_the_fallback_model():
    gpu, cpu = ("cuda", 2, "float16"), ("cpu", 0, "int8")
    assert audio._load_attempts("large-v3", AsrSettings(device="cuda:2")) == [
        ("large-v3", gpu), ("large-v3", cpu), ("base", gpu), ("base", cpu),
    ]


def _install_fake_whisper(monkeypatch, fail_load=lambda name, device: False, fail_run=lambda name, device: False):
    """Replace faster_whisper.WhisperModel with a recorder that fails on demand."""
    attempts = []

    class FakeModel:
        def __init__(self, name, device, device_index, compute_type, cpu_threads, local_files_only):
            attempts.append((name, device, device_index, compute_type, local_files_only))
            if fail_load(name, device):
                raise RuntimeError(f"cannot load {name} on {device}")
            self.name, self.device = name, device

        def transcribe(self, _audio, **_kwargs):
            if fail_run(self.name, self.device):
                raise RuntimeError("Library libcublas.so.12 is not found or cannot be loaded")
            return iter([]), None

    module = types.ModuleType("faster_whisper")
    module.WhisperModel = FakeModel
    monkeypatch.setitem(sys.modules, "faster_whisper", module)
    return attempts


def test_model_loads_once_and_reports_what_it_runs_on(monkeypatch):
    monkeypatch.setenv("MMR_ASR_DEVICE", "cuda:2")
    attempts = _install_fake_whisper(monkeypatch)
    first = audio._load_whisper_model("large-v3")
    assert audio._load_whisper_model("large-v3") is first
    assert attempts == [("large-v3", "cuda", 2, "float16", True)], "only the local cache is used, and only once"
    info = audio.asr_runtime_info()
    assert (info["loaded"], info["model"], info["device"], info["device_index"], info["degraded"]) == (True, "large-v3", "cuda", 2, False)


def test_gpu_that_loads_but_cannot_run_is_skipped(monkeypatch):
    """The failure seen on this host: the model loads on the GPU, inference fails."""
    monkeypatch.setenv("MMR_ASR_DEVICE", "cuda:2")
    attempts = _install_fake_whisper(monkeypatch, fail_run=lambda name, device: device == "cuda")
    model = audio._load_whisper_model("large-v3")
    assert (model.name, model.device) == ("large-v3", "cpu")
    assert [a[:2] for a in attempts] == [("large-v3", "cuda"), ("large-v3", "cpu")], "the broken GPU is not retried with another model"
    info = audio.asr_runtime_info()
    assert info["degraded"] is True and "loads but cannot run" in info["load_errors"][0]


def test_missing_model_falls_back_to_the_small_model(monkeypatch):
    monkeypatch.setenv("MMR_ASR_DEVICE", "cpu")
    attempts = _install_fake_whisper(monkeypatch, fail_load=lambda name, device: name == "large-v3")
    model = audio._load_whisper_model("large-v3")
    assert model.name == "base"
    assert [a[0] for a in attempts] == ["large-v3", "base"]
    assert audio.asr_runtime_info()["model"] == "base"


def test_nothing_loadable_is_an_error_and_is_reported(monkeypatch):
    monkeypatch.setenv("MMR_ASR_DEVICE", "cpu")
    _install_fake_whisper(monkeypatch, fail_load=lambda name, device: True)
    with pytest.raises(RuntimeError, match="no speech recognition model could be loaded"):
        audio._load_whisper_model("large-v3")
    info = audio.asr_runtime_info()
    assert info["loaded"] is False and len(info["load_errors"]) == 2


def test_unknown_model_name_is_rejected(monkeypatch):
    _install_fake_whisper(monkeypatch)
    with pytest.raises(ValueError, match="Unsupported ASR model"):
        audio._load_whisper_model("whisper-xxl")


# ---------------------------------------------------------------------------
# Whisper: transcription options
# ---------------------------------------------------------------------------

def test_whisper_without_vad_retry_does_not_invent_text(monkeypatch):
    monkeypatch.setenv("MMR_ASR_BACKEND", "whisper")
    calls = []

    class Model:
        def transcribe(self, _path, **kwargs):
            calls.append(kwargs["vad_filter"])
            return iter([]), None

    monkeypatch.setattr(audio, "_load_whisper_model", lambda _size: Model())
    chunks, status = audio.transcribe_audio_path("clip.wav", "clip.wav", retry_without_vad=False)
    assert calls == [True]
    assert chunks[0].metadata["chunker"] == "audio_status_fallback"
    assert "no speech text was detected" in status and "retrying" not in status


def test_whisper_decoding_options_come_from_settings(monkeypatch):
    monkeypatch.setenv("MMR_ASR_BACKEND", "whisper")
    monkeypatch.setenv("MMR_ASR_BEAM_SIZE", "3")
    monkeypatch.setenv("MMR_ASR_LANGUAGE", "de")
    seen = {}

    class Segment:
        start, end, text = 1.5, 3.0, " guten tag"

    class Model:
        def transcribe(self, _path, **kwargs):
            seen.update(kwargs)
            return iter([Segment()]), SimpleNamespace(duration=4.0, language="de", duration_after_vad=1.5)

    monkeypatch.setattr(audio, "_load_whisper_model", lambda _size: Model())
    details = {}
    chunks, _status = audio.transcribe_audio_path("clip.wav", "clip.wav", details=details)
    assert (seen["beam_size"], seen["language"], seen["condition_on_previous_text"]) == (3, "de", False)
    assert chunks[0].text == "guten tag"
    assert (chunks[0].metadata["start_seconds"], chunks[0].metadata["end_seconds"]) == (1.5, 3.0)
    assert details == {"backend": "whisper", "duration": 4.0, "language": "de", "speech_seconds": 1.5}


# ---------------------------------------------------------------------------
# MiniCPM-o backend
# ---------------------------------------------------------------------------

class _FakeClient:
    def __init__(self, texts=None, fail=False):
        self.texts = list(texts or [])
        self.fail = fail
        self.calls = []

    def generate_audio(self, prompt, audio_base64=None, max_new_tokens=128, temperature=0.0):
        if self.fail:
            raise ConnectionError("MiniCPM-o is down")
        self.calls.append({"prompt": prompt, "bytes": len(audio_base64 or ""), "temperature": temperature})
        return {"text": self.texts.pop(0) if self.texts else ""}


def _use_minicpm(monkeypatch, client, seconds, spans):
    monkeypatch.setattr(audio, "_decode_audio", lambda _path: np.zeros(int(seconds * SAMPLE_RATE), dtype=np.float32))
    monkeypatch.setattr(audio, "_speech_spans", lambda _samples, _max, _gap=None: [(int(a * SAMPLE_RATE), int(b * SAMPLE_RATE)) for a, b in spans])
    monkeypatch.setattr(audio, "_minicpm_client", lambda _timeout: client)


def test_minicpm_transcribes_each_speech_piece_with_its_time_span(monkeypatch):
    client = _FakeClient(['"Hello there."', "General Kenobi."])
    _use_minicpm(monkeypatch, client, seconds=40, spans=[(1.0, 12.0), (20.0, 33.0)])
    details = {}
    chunks, status = audio.transcribe_audio_path("talk.mp3", "talk.mp3", details=details)

    assert [c.text for c in chunks] == ["Hello there.", "General Kenobi."], "surrounding quotes are removed"
    assert [(c.metadata["start_seconds"], c.metadata["end_seconds"]) for c in chunks] == [(1.0, 12.0), (20.0, 33.0)]
    assert chunks[0].timestamp == "00:01-00:12"
    assert len(client.calls) == 2 and all(call["temperature"] == 0.0 for call in client.calls)
    assert details["backend"] == "minicpm" and details["duration"] == 40.0 and details["speech_seconds"] == 24.0
    assert status == "ASR completed with MiniCPM-o."
    assert audio.asr_runtime_info()["last_backend"] == "minicpm"


def test_minicpm_is_not_called_when_no_speech_is_found(monkeypatch):
    client = _FakeClient(["should never be requested"])
    _use_minicpm(monkeypatch, client, seconds=20, spans=[])
    details = {}
    chunks, status = audio.transcribe_audio_path("door.wav", "door.wav", retry_without_vad=False, details=details)
    assert client.calls == []
    assert chunks[0].metadata["chunker"] == "audio_status_fallback"
    assert details["speech_seconds"] == 0.0
    assert "no speech text was detected" in status


def test_minicpm_retry_without_vad_covers_the_whole_recording(monkeypatch):
    client = _FakeClient(["first part", "second part", "third part"])
    monkeypatch.setenv("MMR_ASR_WINDOW_SECONDS", "28")
    _use_minicpm(monkeypatch, client, seconds=70, spans=[])
    chunks, status = audio.transcribe_audio_path("quiet.wav", "quiet.wav", retry_without_vad=True)
    assert [c.text for c in chunks] == ["first part", "second part", "third part"]
    assert [(c.metadata["start_seconds"], c.metadata["end_seconds"]) for c in chunks] == [(0.0, 28.0), (28.0, 56.0), (56.0, 70.0)]
    assert "retrying with VAD disabled" in status


def test_automatic_backend_falls_back_to_whisper_when_minicpm_fails(monkeypatch):
    _use_minicpm(monkeypatch, _FakeClient(fail=True), seconds=5, spans=[(0.0, 5.0)])

    class Segment:
        start, end, text = 0.0, 5.0, " whisper heard this"

    class Model:
        def transcribe(self, _path, **_kwargs):
            return iter([Segment()]), None

    monkeypatch.setattr(audio, "_load_whisper_model", lambda _size: Model())
    details = {}
    chunks, status = audio.transcribe_audio_path("clip.wav", "clip.wav", details=details)
    assert [c.text for c in chunks] == ["whisper heard this"]
    assert "faster-whisper" in status
    assert details["backend"] == "whisper"
    info = audio.asr_runtime_info()
    assert info["last_backend"] == "whisper" and info["last_backend_degraded"] is True


def test_whisper_backend_never_calls_minicpm(monkeypatch):
    monkeypatch.setenv("MMR_ASR_BACKEND", "whisper")
    client = _FakeClient(["no"])
    _use_minicpm(monkeypatch, client, seconds=5, spans=[(0.0, 5.0)])

    class Model:
        def transcribe(self, _path, **_kwargs):
            return iter([]), None

    monkeypatch.setattr(audio, "_load_whisper_model", lambda _size: Model())
    audio.transcribe_audio_path("clip.wav", "clip.wav")
    assert client.calls == []


def test_neighbouring_speech_spans_are_joined_up_to_the_window_length():
    second = SAMPLE_RATE
    spans = [(0, 5 * second), (6 * second, 12 * second), (13 * second, 27 * second), (40 * second, 50 * second)]
    assert audio._merge_spans(spans, 28 * second) == [(0, 27 * second), (40 * second, 50 * second)]
    assert audio._merge_spans(spans, 10 * second) == spans


def test_speech_is_joined_only_across_short_pauses():
    second = SAMPLE_RATE
    # pauses of 0.5 s, 2 s and 0.4 s
    spans = [(0, 3 * second), (int(3.5 * second), 6 * second), (8 * second, 10 * second), (int(10.4 * second), 11 * second)]
    joined = audio._merge_spans(spans, 12 * second, max_gap=int(0.6 * second))
    assert joined == [(0, 6 * second), (8 * second, 11 * second)], "the two-second pause separates two utterances"
    assert audio._merge_spans(spans, 12 * second) == [(0, 11 * second)]
    assert audio._merge_spans(spans, 5 * second, max_gap=int(0.6 * second)) == [(0, 3 * second), (int(3.5 * second), 6 * second), (8 * second, 11 * second)]


def test_wav_encoding_round_trips():
    import io
    import wave

    samples = np.linspace(-1.0, 1.0, SAMPLE_RATE, dtype=np.float32)
    with wave.open(io.BytesIO(audio._wav_bytes(samples)), "rb") as handle:
        assert (handle.getnchannels(), handle.getsampwidth(), handle.getframerate(), handle.getnframes()) == (1, 2, SAMPLE_RATE, SAMPLE_RATE)
