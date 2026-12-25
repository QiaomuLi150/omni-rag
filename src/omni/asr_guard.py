"""Fail-closed ASR for the experimental omni path (M2-C).

``src.audio.transcribe_audio_path`` falls back to an in-process faster-whisper model whenever the MiniCPM-o transcription raises -- also with ``MMR_ASR_BACKEND=minicpm`` (found in the M2 pilot).  Loading
that model is a resource event on a shared host and it changes which system produced the transcript.  ``install()`` replaces, in THIS process only (the isolated omni app; the :8000 gateway is another process
and is not touched, and no file is edited), the two module-level functions that reach Whisper -- ``_transcribe_with_whisper`` and ``_load_whisper_model`` -- with functions that raise
``AsrFallbackBlocked`` and count the attempt.  The transcription then fails with a typed error instead of silently using another recogniser; the attempt is recorded on the request.

Enabled by ``MMR_OMNI_ASR_FAIL_CLOSED=1`` (``install_from_env``).  Idempotent.
"""

from __future__ import annotations

import os
import threading
import time
from typing import Any, Dict, List, Optional

ENV = "MMR_OMNI_ASR_FAIL_CLOSED"


class AsrFallbackBlocked(RuntimeError):
    """The MiniCPM-o transcription failed and the Whisper fallback is disabled in this experiment."""

    error_code = "ASR_FALLBACK_BLOCKED"


class AsrGuard:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.attempts: List[Dict[str, Any]] = []
        self.installed = False

    def blocked(self, what: str) -> AsrFallbackBlocked:
        from src.omni import recorder as rec

        with self.lock:
            self.attempts.append({"t": time.time(), "what": what})
        r = rec._current.get()
        if r is not None:
            r.note_event("asr_fallback_blocked", {"what": what})
        return AsrFallbackBlocked("MiniCPM-o transcription failed and the Whisper fallback is disabled in this experiment (MMR_OMNI_ASR_FAIL_CLOSED=1); no other recogniser was used")

    def status(self) -> Dict[str, Any]:
        with self.lock:
            return {"fail_closed": self.installed, "blocked_attempts": len(self.attempts)}


GUARD = AsrGuard()


def install() -> AsrGuard:
    import src.audio as audio

    if GUARD.installed:
        return GUARD

    def _transcribe_with_whisper(*_a: Any, **_k: Any) -> Any:
        raise GUARD.blocked("_transcribe_with_whisper")

    def _load_whisper_model(*_a: Any, **_k: Any) -> Any:
        raise GUARD.blocked("_load_whisper_model")

    audio._transcribe_with_whisper = _transcribe_with_whisper          # type: ignore[assignment]
    audio._load_whisper_model = _load_whisper_model                    # type: ignore[assignment]
    GUARD.installed = True
    return GUARD


def install_from_env() -> Optional[AsrGuard]:
    return install() if os.environ.get(ENV, "0") == "1" else None
