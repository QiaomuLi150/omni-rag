"""Speech in uploaded recordings and videos, as time-stamped text that can be searched.

The sound and picture vectors of a window are left as they are.  Each recognised
passage becomes an item of its own, with its own start and end and a text
vector, so a citation of spoken words points at when they were said.

Recognition is the project's existing path: voice activity detection, then one
MiniCPM-o request per speech span (:class:`src.omni.av_wiring.SrcAudioTranscriber`).
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

logger = logging.getLogger(__name__)

TRANSCRIPT_VECTOR = "transcript"
TRANSCRIPT_KIND = "speech_transcript"
DEFAULT_CALLS_PER_FILE = 16   # 180 s of speech in 12 s spans, with room for pauses

# Of one file.  NOT_REQUESTED: transcription is turned off.
TRANSCRIBED, NO_SPEECH, NO_AUDIO, PARTIAL, FAILED, NOT_REQUESTED = (
    "TRANSCRIBED", "NO_SPEECH", "NO_AUDIO", "PARTIAL", "FAILED", "NOT_REQUESTED")


@dataclass
class FileTranscript:
    status: str
    cues: List[Dict[str, Any]] = field(default_factory=list)   # {"start", "end", "text", ...} on the file's clock
    requests: int = 0                                          # recognition requests made
    failed_spans: int = 0
    reason: str = ""


def default_transcriber(env: Optional[Mapping[str, str]] = None) -> Optional[Any]:
    """The recogniser ingestion uses, or None when ``MMR_AV_TRANSCRIPTS`` turns it off."""
    env = os.environ if env is None else env
    if str(env.get("MMR_AV_TRANSCRIPTS", "1")).strip().lower() not in {"1", "true", "yes", "on"}:
        return None
    from src.omni.av_wiring import SrcAudioTranscriber

    cap = max(1, int(env.get("MMR_AV_ASR_MAX_CALLS_PER_FILE", DEFAULT_CALLS_PER_FILE)))
    return SrcAudioTranscriber(max_model_calls=cap, tolerate_failures=True)


def transcribe_file(path: Path, transcriber: Optional[Any], *, has_audio: bool) -> FileTranscript:
    """The speech of one file.  A failure is reported, never raised: the file stays searchable by sound and picture."""
    if not has_audio:
        return FileTranscript(NO_AUDIO)
    if transcriber is None:
        return FileTranscript(NOT_REQUESTED)
    try:
        heard = transcriber.transcribe(str(path)) or []
    except Exception as exc:
        logger.warning("Speech in an uploaded file was not transcribed: %s", type(exc).__name__)
        return FileTranscript(FAILED, requests=int(getattr(transcriber, "last_calls", 0)), reason=type(exc).__name__)
    cues = [dict(cue) for cue in heard
            if str(cue.get("text") or "").strip() and float(cue.get("end", 0)) > float(cue.get("start", 0))]
    failed = int(getattr(transcriber, "last_failed", 0))
    status = (PARTIAL if cues else FAILED) if failed else (TRANSCRIBED if cues else NO_SPEECH)
    return FileTranscript(status, cues, requests=int(getattr(transcriber, "last_calls", 0)), failed_spans=failed,
                          reason="requests failed or the per-file limit was reached" if failed else "")


def overall_status(transcripts: Sequence[FileTranscript]) -> str:
    """One word for a whole collection."""
    found = {t.status for t in transcripts} - {NO_AUDIO}
    if not found:
        return NO_AUDIO
    if NOT_REQUESTED in found:
        return NOT_REQUESTED
    if found <= {FAILED}:
        return FAILED
    if found & {FAILED, PARTIAL}:
        return PARTIAL
    return TRANSCRIBED if TRANSCRIBED in found else NO_SPEECH


def transcript_rows(
    transcript: FileTranscript,
    *,
    asset_id: str,
    source_path: Path,
    scope: str,
    kind: str,
    duration_s: float,
    asset_sha256: str,
    access: Any,
    embed_documents: Callable[[Sequence[str]], Sequence[Sequence[float]]],
) -> List[Dict[str, Any]]:
    """Index rows for one file's passages: ``kind`` is the collection's ("audio" or "video").

    ``duration_s`` is the length of the track the passage will be shown from (the
    picture track of a video), so that no passage points past its end.
    """
    cues = []
    for cue in transcript.cues:
        end = min(float(cue["end"]), duration_s)
        start = max(0.0, min(float(cue["start"]), end - 0.5))
        if end > start:
            cues.append((round(start, 3), round(end, 3), " ".join(str(cue["text"]).split()), cue))
    if not cues:
        return []
    vectors = embed_documents([text for _, _, text, _ in cues])
    if len(vectors) != len(cues):
        raise ValueError("the embedding service did not return one vector per transcript passage")
    rows = []
    for (start, end, text, cue), vector in zip(cues, vectors):
        segment_id = f"{asset_id}#speech{int(start * 1000):08d}-{int(end * 1000):08d}"
        video = kind == "video"
        rows.append({
            "segment_id": segment_id,
            "vectors": {TRANSCRIPT_VECTOR: vector},
            "payload": {
                "item_id": segment_id, "candidate_id": segment_id,
                "modality": "VIDEO_SEGMENT" if video else "AUDIO", "evidence_kind": TRANSCRIPT_KIND,
                "source_id": asset_id, "asset_id": asset_id, "video_id": asset_id,
                "source_name": source_path.name, "corpus": scope,
                "start_timestamp": start, "end_timestamp": end,
                "asset_path": str(source_path), "video_path": str(source_path) if video else None,
                "asr_transcript": text, "text": text,
                "asr_model": cue.get("asr_model"), "language": cue.get("language"),
                "acl_scope": access.acl_scope, "licence_key": access.licence_key,
                "rights_status": access.rights_status, "asset_sha256": asset_sha256,
                "vectors": [TRANSCRIPT_VECTOR], "schema": "omni.av_evidence/v1",
            },
        })
    return rows
