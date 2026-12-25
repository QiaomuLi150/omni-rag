"""Speech recognition for attached and ingested recordings.

Two recognisers are supported and chosen with ``MMR_ASR_BACKEND``:

``minicpm``  the MiniCPM-o service that is already part of the stack.  The
             recording is cut at pauses into pieces of at most
             ``MMR_ASR_WINDOW_SECONDS`` and each piece is transcribed.  The
             pieces are kept short on purpose: given half a minute holding
             several sentences, the model often writes down the first and
             stops.  On a three-minute test recording the word error rate
             was 0.33 with 28-second pieces and 0.15 with pieces of at most
             12 seconds that are joined only across pauses under 0.6 s.
``whisper``  faster-whisper inside this process.
``auto``     (default) MiniCPM-o, falling back to faster-whisper whenever the
             service cannot be reached or fails.

On the project's Common Voice development clips MiniCPM-o made about one
seventh of the word errors of the small Whisper model, and a large Whisper
model is too slow without a GPU runtime, which is why MiniCPM-o comes first.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import io
import logging
import os
from pathlib import Path
import shutil
import subprocess
import threading
from tempfile import NamedTemporaryFile
from typing import Any, Optional
import wave

from .chunking import DocumentChunk, split_text
from .encoders import text_encoder_metadata


logger = logging.getLogger("asr")

ASR_ENGINE = "faster_whisper.optional"
MINICPM_ASR_ENGINE = "minicpm_o.asr"
ASR_MODELS = ("tiny", "base", "small", "medium", "large-v3")
# Used when the configured Whisper model cannot be loaded from the local cache.
FALLBACK_ASR_MODEL = "base"
SAMPLE_RATE = 16000
DEFAULT_MINICPM_PROMPT = "Please listen to the audio snippet carefully and transcribe the content."


@dataclass(frozen=True)
class AsrSettings:
    """Speech-recognition configuration, read from the environment.

    MMR_ASR_BACKEND        ``auto`` (default), ``minicpm`` or ``whisper``
    MMR_ASR_WINDOW_SECONDS longest piece sent to MiniCPM-o (default 12)
    MMR_ASR_MERGE_GAP_SECONDS  speech on either side of a pause is sent as
                           one piece only if the pause is at most this long
                           (default 0.6)
    MMR_ASR_MINICPM_PROMPT instruction given to MiniCPM-o
    MMR_ASR_MODEL          Whisper model: one of ASR_MODELS, or ``auto``
                           (default): ``large-v3`` on a usable GPU, ``base``
                           on CPU, where the large model takes seconds per clip
    MMR_ASR_DEVICE         Whisper device: ``auto`` (GPU when one is usable,
                           else CPU), ``cpu``, ``cuda`` or ``cuda:<index>``
    MMR_ASR_COMPUTE_TYPE   CTranslate2 compute type; default ``float16`` on GPU
                           and ``int8`` on CPU
    MMR_ASR_BEAM_SIZE      Whisper decoding beam size (default 5)
    MMR_ASR_LANGUAGE       fix the Whisper language code; default is detection
    MMR_ASR_CPU_THREADS    threads for Whisper on CPU (default 8)
    MMR_ASR_ALLOW_DOWNLOAD ``1`` lets a missing Whisper model be downloaded; by
                           default only the local model cache is used
    """

    backend: str = "auto"
    window_seconds: float = 12.0
    merge_gap_seconds: float = 0.6
    minicpm_prompt: str = DEFAULT_MINICPM_PROMPT
    minicpm_timeout: float = 60.0
    model: str = "auto"
    device: str = "auto"
    compute_type: Optional[str] = None
    beam_size: int = 5
    language: Optional[str] = None
    cpu_threads: int = 8
    allow_download: bool = False
    min_free_gpu_mb: int = 6000

    @classmethod
    def from_env(cls) -> "AsrSettings":
        env = os.environ
        backend = env.get("MMR_ASR_BACKEND", cls.backend).strip().lower() or cls.backend
        return cls(
            backend=backend if backend in ("auto", "minicpm", "whisper") else cls.backend,
            window_seconds=min(30.0, max(5.0, float(env.get("MMR_ASR_WINDOW_SECONDS", cls.window_seconds)))),
            merge_gap_seconds=max(0.0, float(env.get("MMR_ASR_MERGE_GAP_SECONDS", cls.merge_gap_seconds))),
            minicpm_prompt=env.get("MMR_ASR_MINICPM_PROMPT", cls.minicpm_prompt).strip() or cls.minicpm_prompt,
            minicpm_timeout=max(1.0, float(env.get("MMR_ASR_MINICPM_TIMEOUT", cls.minicpm_timeout))),
            model=env.get("MMR_ASR_MODEL", cls.model).strip() or cls.model,
            device=env.get("MMR_ASR_DEVICE", cls.device).strip().lower() or cls.device,
            compute_type=(env.get("MMR_ASR_COMPUTE_TYPE") or "").strip() or None,
            beam_size=max(1, int(env.get("MMR_ASR_BEAM_SIZE", cls.beam_size))),
            language=(env.get("MMR_ASR_LANGUAGE") or "").strip() or None,
            cpu_threads=max(1, int(env.get("MMR_ASR_CPU_THREADS", cls.cpu_threads))),
            allow_download=env.get("MMR_ASR_ALLOW_DOWNLOAD", "0").strip().lower() in ("1", "true", "yes"),
        )


# Kept for callers that pass a model name explicitly; "auto" resolves at load time.
DEFAULT_ASR_MODEL = AsrSettings.from_env().model

_models: dict[tuple, Any] = {}
_model_lock = threading.Lock()
_runtime: dict[str, Any] = {"loaded": False}
_last_backend: dict[str, Any] = {}


def asr_runtime_info() -> dict[str, Any]:
    """What speech recognition is configured to use and what it last ran on."""
    settings = AsrSettings.from_env()
    info: dict[str, Any] = {
        "configured_backend": settings.backend,
        "configured_model": settings.model,
        "configured_device": settings.device,
    }
    info.update(_runtime)
    info.update(_last_backend)
    return info


# ---------------------------------------------------------------------------
# Whisper (in-process)
# ---------------------------------------------------------------------------

def _gpu_runtime_problem() -> Optional[str]:
    """Why CTranslate2 cannot run on a GPU here, or None when it can.

    Loading a model onto a GPU succeeds even when the CUDA maths library the
    engine was built against is missing; the failure only shows at the first
    inference.  Probe for the library first.
    """
    try:
        import ctranslate2

        if ctranslate2.get_cuda_device_count() <= 0:
            return "no CUDA device is visible"
    except Exception as exc:
        return f"CTranslate2 is unavailable: {exc}"
    import ctypes

    for library in ("libcublas.so.12",):
        try:
            ctypes.CDLL(library)
        except OSError:
            return f"{library} cannot be loaded"
    return None


def _pick_gpu_index(min_free_mb: int) -> Optional[int]:
    """Index of the GPU with the most free memory, or None when none qualifies."""
    problem = _gpu_runtime_problem()
    if problem:
        logger.info("Whisper will not use a GPU: %s", problem)
        return None
    try:
        from .gpu_launcher import list_gpus

        candidates = [gpu for gpu in list_gpus() if gpu.free_memory_mb >= min_free_mb]
    except Exception as exc:
        logger.info("No GPU usable for speech recognition (%s)", exc)
        return None
    if not candidates:
        return None
    return max(candidates, key=lambda gpu: gpu.free_memory_mb).index


def _device_plan(settings: AsrSettings) -> list[tuple[str, int, str]]:
    """Ordered (device, device_index, compute_type) attempts for the settings."""
    cpu = ("cpu", 0, settings.compute_type if settings.device == "cpu" and settings.compute_type else "int8")
    if settings.device == "cpu":
        return [cpu]
    index: Optional[int]
    if settings.device.startswith("cuda:"):
        index = int(settings.device.split(":", 1)[1])
    else:
        index = _pick_gpu_index(settings.min_free_gpu_mb)
    if index is None:
        return [cpu]
    gpu = ("cuda", index, settings.compute_type or "float16")
    # An explicit GPU request still degrades to CPU rather than losing speech
    # recognition when that GPU cannot be used.
    return [gpu, cpu]


def _inference_works(model: Any) -> Optional[str]:
    """Run one tiny inference; return the error text if the model cannot infer."""
    try:
        import numpy as np

        segments, _info = model.transcribe(
            np.zeros(SAMPLE_RATE, dtype=np.float32), language="en", beam_size=1, vad_filter=False,
        )
        list(segments)
    except Exception as exc:
        return str(exc)
    return None


def _load_attempts(model_size: str, settings: AsrSettings) -> list[tuple[str, tuple[str, int, str]]]:
    """Ordered (model name, device) attempts.

    A named model is tried on every device before the small fallback model.
    ``auto`` means the large model on a GPU and the small one on CPU, because
    the large model takes several seconds per clip without a GPU.
    """
    plan = _device_plan(settings)
    if model_size == "auto":
        attempts = [("large-v3", device) for device in plan if device[0] == "cuda"]
        return attempts + [(FALLBACK_ASR_MODEL, device) for device in plan if device[0] == "cpu"]
    attempts = [(model_size, device) for device in plan]
    if model_size != FALLBACK_ASR_MODEL:
        attempts += [(FALLBACK_ASR_MODEL, device) for device in plan]
    return attempts


def _load_whisper_model(model_size: str):
    """Return a working faster-whisper model, loading it once per configuration."""
    from faster_whisper import WhisperModel

    if model_size != "auto" and model_size not in ASR_MODELS:
        raise ValueError(f"Unsupported ASR model: {model_size}")
    settings = AsrSettings.from_env()
    key = (model_size, settings.device, settings.compute_type, settings.cpu_threads, settings.allow_download)
    with _model_lock:
        if key in _models:
            return _models[key]
        errors: list[str] = []
        unusable_devices: set = set()
        for name, (device, index, compute_type) in _load_attempts(model_size, settings):
            if (device, index) in unusable_devices:
                continue
            try:
                model = WhisperModel(
                    name,
                    device=device,
                    device_index=index,
                    compute_type=compute_type,
                    cpu_threads=settings.cpu_threads,
                    local_files_only=not settings.allow_download,
                )
            except Exception as exc:
                errors.append(f"{name} on {device}:{index} ({compute_type}): {exc}")
                continue
            if device == "cuda":
                problem = _inference_works(model)
                if problem:
                    errors.append(f"{name} on {device}:{index} ({compute_type}) loads but cannot run: {problem}")
                    unusable_devices.add((device, index))
                    del model
                    continue
            if errors:
                logger.warning("Whisper is running in a fallback configuration; earlier attempts failed: %s", "; ".join(errors))
            _models[key] = model
            _runtime.update({
                "loaded": True, "model": name, "device": device, "device_index": index,
                "compute_type": compute_type, "degraded": bool(errors), "load_errors": errors,
            })
            return model
        _runtime.update({"loaded": False, "load_errors": errors})
        raise RuntimeError("no speech recognition model could be loaded: " + "; ".join(errors))


# ---------------------------------------------------------------------------
# MiniCPM-o (service)
# ---------------------------------------------------------------------------

def _decode_audio(audio_path: str):
    """Decode any audio or video file to 16 kHz mono float32 samples."""
    from faster_whisper.audio import decode_audio

    return decode_audio(audio_path, sampling_rate=SAMPLE_RATE)


def _silent_video_duration(audio_path: str) -> Optional[float]:
    """Return duration only for a readable video container with no audio track."""
    try:
        import av
    except ImportError:
        return None
    try:
        with av.open(str(audio_path)) as container:
            streams = list(container.streams)
            if not any(getattr(stream, "type", None) == "video" for stream in streams):
                return None
            if any(getattr(stream, "type", None) == "audio" for stream in streams):
                return None
            if container.duration is not None and container.duration > 0:
                return float(container.duration) / float(av.time_base)
            durations = [
                float(stream.duration * stream.time_base)
                for stream in streams
                if stream.duration is not None and stream.time_base is not None
            ]
            duration = max(durations, default=0.0)
            return duration if duration > 0 else None
    except Exception:
        return None


def _speech_spans(samples: Any, max_seconds: float, merge_gap_seconds: Optional[float] = None) -> list[tuple[int, int]]:
    """Sample ranges that contain speech, each at most ``max_seconds`` long."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    options = VadOptions(max_speech_duration_s=max_seconds, min_silence_duration_ms=500)
    stamps = get_speech_timestamps(samples, options)
    spans = [(int(item["start"]), int(item["end"])) for item in stamps if int(item["end"]) > int(item["start"])]
    max_gap = None if merge_gap_seconds is None else int(merge_gap_seconds * SAMPLE_RATE)
    return _merge_spans(spans, int(max_seconds * SAMPLE_RATE), max_gap)


def _merge_spans(spans: list[tuple[int, int]], max_length: int, max_gap: Optional[int] = None) -> list[tuple[int, int]]:
    """Join neighbouring spans while the joined piece stays within ``max_length``.

    With ``max_gap`` two spans are joined only if the pause between them is no
    longer than that: a long pause usually separates two utterances, and each
    is recognised better on its own.
    """
    merged: list[tuple[int, int]] = []
    for start, end in spans:
        fits = bool(merged) and end - merged[-1][0] <= max_length
        if fits and (max_gap is None or start - merged[-1][1] <= max_gap):
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return merged


def _fixed_spans(total: int, max_length: int) -> list[tuple[int, int]]:
    return [(start, min(total, start + max_length)) for start in range(0, total, max_length)]


def _wav_bytes(samples: Any) -> bytes:
    import numpy as np

    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(pcm)
    return buffer.getvalue()


def probe_speech(audio_path: str) -> dict[str, float]:
    """Length of a recording and how much of it is speech, without transcribing.

    Decoding plus voice-activity detection takes tens of milliseconds, so this
    is cheap enough to run on every attached recording.
    """
    try:
        samples = _decode_audio(audio_path)
    except IndexError:
        duration = _silent_video_duration(audio_path)
        if duration is None:
            raise
        return {"duration": duration, "speech_seconds": 0.0}
    total = int(len(samples))
    settings = AsrSettings.from_env()
    spans = _speech_spans(samples, settings.window_seconds, settings.merge_gap_seconds) if total else []
    return {
        "duration": total / SAMPLE_RATE,
        "speech_seconds": sum(end - start for start, end in spans) / SAMPLE_RATE,
    }


def _clean_transcript(text: str) -> str:
    text = " ".join(str(text or "").split())
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        text = text[1:-1].strip()
    return text


def _minicpm_client(timeout: float):
    from .minicpmo_client import MiniCPMOClient

    return MiniCPMOClient(timeout=timeout)


def _transcribe_with_minicpm(
    audio_path: str,
    source_name: str,
    retry_without_vad: bool,
    details: Optional[dict],
) -> tuple[list[DocumentChunk], str]:
    """Transcribe with the MiniCPM-o service; raises when the service fails."""
    settings = AsrSettings.from_env()
    samples = _decode_audio(audio_path)
    total = int(len(samples))
    max_length = int(settings.window_seconds * SAMPLE_RATE)
    spans = _speech_spans(samples, settings.window_seconds, settings.merge_gap_seconds) if total else []
    speech_seconds = sum(end - start for start, end in spans) / SAMPLE_RATE
    used_vad = True
    if not spans and retry_without_vad and total:
        spans, used_vad = _fixed_spans(total, max_length), False
    if details is not None:
        details.update({"duration": total / SAMPLE_RATE, "speech_seconds": speech_seconds, "language": None, "backend": "minicpm"})

    from src.gateway.minicpm_budget import current_budget
    budget = current_budget()
    spans = [(start, end) for start, end in spans if end-start >= int(0.3*SAMPLE_RATE)]
    import hashlib
    source_key = hashlib.sha256((str(Path(audio_path).resolve())+'|'+source_name).encode()).hexdigest()[:12]
    keys = [f'asr_{source_key}_window_{index:03d}' for index in range(len(spans))]
    timeout = settings.minicpm_timeout
    if budget is not None and budget.deadline_at is not None:
        timeout = min(timeout, max(0.001, budget.deadline_at-budget.clock()))
    client = _minicpm_client(timeout)
    if budget is not None:
        budget.plan([(key, '/generate_audio', 'asr_window') for key in keys],
                    stage_limit=getattr(client, 'max_model_calls', None))
    chunks: list[DocumentChunk] = []
    for index, (start, end) in enumerate(spans):
        from contextlib import nullcontext
        with budget.stage(keys[index]) if budget is not None else nullcontext():
            response = client.generate_audio(
                settings.minicpm_prompt,
                audio_base64=base64.b64encode(_wav_bytes(samples[start:end])).decode("ascii"),
                max_new_tokens=384,
                temperature=0.0,
            )
        text = _clean_transcript(response.get("text", ""))
        if not text:
            continue
        start_s, end_s = start / SAMPLE_RATE, end / SAMPLE_RATE
        chunks.append(
            DocumentChunk(
                chunk_id="",
                text=text,
                source_name=source_name,
                modality="audio_transcript",
                timestamp=f"{_format_timestamp(start_s)}-{_format_timestamp(end_s)}",
                metadata={
                    "converter": MINICPM_ASR_ENGINE,
                    "chunker": "speech_window",
                    "asr_model": "MiniCPM-o-4_5",
                    "vad_filter": used_vad,
                    "timestamp_start": _format_timestamp(start_s),
                    "timestamp_end": _format_timestamp(end_s),
                    "start_seconds": float(start_s),
                    "end_seconds": float(end_s),
                    **text_encoder_metadata(),
                },
            )
        )
    _last_backend.update({"last_backend": "minicpm", "last_backend_degraded": False})
    if not chunks:
        detail = " after retrying with VAD disabled" if not used_vad else ""
        status = f"ASR completed with MiniCPM-o, but no speech text was detected{detail}."
        return [audio_status_chunk(source_name, status, "MiniCPM-o-4_5")], status
    retry_note = " after retrying with VAD disabled" if not used_vad else ""
    return chunks, f"ASR completed with MiniCPM-o{retry_note}."


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------

def transcribe_audio_bytes(
    data: bytes,
    source_name: str,
    model_size: str = DEFAULT_ASR_MODEL,
    retry_without_vad: bool = True,
) -> tuple[list[DocumentChunk], str]:
    suffix = Path(source_name).suffix or ".wav"
    with NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(data)
        tmp_path = tmp.name
    try:
        return transcribe_audio_path(tmp_path, source_name, model_size=model_size, retry_without_vad=retry_without_vad)
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def transcribe_audio_path(
    audio_path: str,
    source_name: Optional[str] = None,
    model_size: str = DEFAULT_ASR_MODEL,
    retry_without_vad: bool = True,
    details: Optional[dict] = None,
) -> tuple[list[DocumentChunk], str]:
    """Transcribe an audio (or video) file into timestamped chunks.

    ``retry_without_vad`` re-runs once with voice-activity detection off when
    nothing was heard.  That recovers quiet speech, but on recordings without
    speech it makes a recogniser invent text, so callers that will treat the
    result as evidence about a sound recording should pass ``False``.

    When ``details`` is given it receives the recording's ``duration`` in
    seconds, ``speech_seconds`` when known, the detected ``language`` and the
    ``backend`` that produced the transcript.
    """
    source_name = source_name or Path(audio_path).name
    settings = AsrSettings.from_env()
    if settings.backend in ("auto", "minicpm"):
        try:
            return _transcribe_with_minicpm(audio_path, source_name, retry_without_vad, details)
        except Exception as exc:
            from src.gateway.minicpm_budget import current_budget
            if current_budget() is not None:
                # An admitted stage plan must not silently change models or
                # continue with incomplete speech after a failed dispatch.
                raise
            logger.warning("MiniCPM-o transcription failed for %s (%s); using Whisper instead", source_name, exc)
            _last_backend.update({"last_backend": "whisper", "last_backend_degraded": True, "last_backend_error": str(exc)[:300]})
            if details is not None:
                details.clear()
    else:
        _last_backend.update({"last_backend": "whisper", "last_backend_degraded": False})
    return _transcribe_with_whisper(audio_path, source_name, model_size, retry_without_vad, details)


def _transcribe_with_whisper(
    audio_path: str,
    source_name: str,
    model_size: str,
    retry_without_vad: bool,
    details: Optional[dict],
) -> tuple[list[DocumentChunk], str]:
    try:
        model = _load_whisper_model(model_size)
    except Exception as exc:
        status = f"ASR unavailable for {source_name}: {exc}"
        return [audio_status_chunk(source_name, status, model_size)], status

    label = _runtime.get("model") or model_size
    if details is not None:
        details["backend"] = "whisper"
    try:
        chunks = _transcribe_to_chunks(model, audio_path, source_name, label, vad_filter=True, details=details)
        retried_without_vad = False
        if not chunks and retry_without_vad:
            retried_without_vad = True
            chunks = _transcribe_to_chunks(model, audio_path, source_name, label, vad_filter=False, details=details)
        if not chunks:
            detail = " after retrying with VAD disabled" if retried_without_vad else ""
            status = f"ASR completed with faster-whisper {label}, but no speech text was detected{detail}."
            return [audio_status_chunk(source_name, status, label)], status
        retry_note = " after retrying with VAD disabled" if retried_without_vad else ""
        return chunks, f"ASR completed with faster-whisper {label}{retry_note}."
    except Exception as exc:
        status = f"ASR failed for {source_name}: {exc}"
        return [audio_status_chunk(source_name, status, label)], status


def transcribe_video_audio_bytes(
    data: bytes,
    source_name: str,
    model_size: str = DEFAULT_ASR_MODEL,
) -> tuple[list[DocumentChunk], str]:
    audio_bytes, extract_status = extract_audio_wav_from_video_bytes(data, source_name)
    if not audio_bytes:
        return [audio_status_chunk(source_name, extract_status, model_size)], extract_status
    chunks, asr_status = transcribe_audio_bytes(audio_bytes, f"{source_name}.audio.wav", model_size=model_size)
    if not chunks:
        return [audio_status_chunk(source_name, f"{extract_status} {asr_status}", model_size)], f"{extract_status} {asr_status}"
    return chunks, f"{extract_status} {asr_status}"


def audio_status_chunk(source_name: str, status: str, model_size: str) -> DocumentChunk:
    return DocumentChunk(
        chunk_id="",
        text=(
            f"Audio asset uploaded: {source_name}. {status} "
            "Upload a transcript file for retrieval if local ASR cannot run in this environment."
        ),
        source_name=source_name,
        modality="audio_transcript",
        metadata={
            "converter": ASR_ENGINE,
            "chunker": "audio_status_fallback",
            "asr_model": model_size,
            "asr_status": status,
            **text_encoder_metadata(),
        },
    )


def _transcribe_to_chunks(
    model,
    audio_path: str,
    source_name: str,
    model_size: str,
    vad_filter: bool,
    details: Optional[dict] = None,
) -> list[DocumentChunk]:
    settings = AsrSettings.from_env()
    segments, info = model.transcribe(
        audio_path,
        beam_size=settings.beam_size,
        language=settings.language,
        vad_filter=vad_filter,
        condition_on_previous_text=False,
    )
    if details is not None and info is not None:
        details["duration"] = getattr(info, "duration", None)
        details["language"] = getattr(info, "language", None)
        if vad_filter and getattr(info, "duration_after_vad", None) is not None:
            details["speech_seconds"] = getattr(info, "duration_after_vad")
    chunks: list[DocumentChunk] = []
    for segment in segments:
        text = segment.text.strip()
        if not text:
            continue
        for chunk in split_text(
            text,
            source_name=source_name,
            modality="audio_transcript",
            metadata={
                "converter": ASR_ENGINE,
                "chunker": "whisper_timestamped_segment",
                "asr_model": model_size,
                "vad_filter": vad_filter,
                "timestamp_start": _format_timestamp(segment.start),
                "timestamp_end": _format_timestamp(segment.end),
                "start_seconds": float(segment.start),
                "end_seconds": float(segment.end),
                **text_encoder_metadata(),
            },
        ):
            chunks.append(
                DocumentChunk(
                    chunk_id=chunk.chunk_id,
                    text=chunk.text,
                    source_name=chunk.source_name,
                    modality=chunk.modality,
                    timestamp=f"{_format_timestamp(segment.start)}-{_format_timestamp(segment.end)}",
                    metadata=chunk.metadata,
                )
            )
    return chunks


def extract_audio_wav_from_video_bytes(data: bytes, source_name: str) -> tuple[bytes, str]:
    suffix = Path(source_name).suffix or ".mp4"
    with NamedTemporaryFile(suffix=suffix, delete=False) as video_tmp:
        video_tmp.write(data)
        video_path = video_tmp.name
    audio_path = ""
    try:
        with NamedTemporaryFile(suffix=".wav", delete=False) as audio_tmp:
            audio_path = audio_tmp.name
        ffmpeg_binary = _ffmpeg_binary()
        command = [
            ffmpeg_binary,
            "-y",
            "-i",
            video_path,
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ar",
            "16000",
            "-ac",
            "1",
            audio_path,
        ]
        result = subprocess.run(command, capture_output=True, text=True, timeout=120, check=False)
        if result.returncode != 0:
            detail = (result.stderr or result.stdout or "unknown ffmpeg error").strip().splitlines()[-1]
            return b"", f"Video audio extraction failed: {detail}"
        return Path(audio_path).read_bytes(), "Extracted video audio with ffmpeg."
    except FileNotFoundError:
        return b"", "Video audio extraction unavailable: install ffmpeg."
    except subprocess.TimeoutExpired:
        return b"", "Video audio extraction timed out."
    except Exception as exc:
        return b"", f"Video audio extraction failed: {exc}"
    finally:
        Path(video_path).unlink(missing_ok=True)
        if audio_path:
            Path(audio_path).unlink(missing_ok=True)


def _format_timestamp(seconds: float) -> str:
    total = int(round(seconds))
    minutes, second = divmod(total, 60)
    hour, minute = divmod(minutes, 60)
    if hour:
        return f"{hour:02d}:{minute:02d}:{second:02d}"
    return f"{minute:02d}:{second:02d}"


def _ffmpeg_binary() -> str:
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise FileNotFoundError("ffmpeg") from exc
