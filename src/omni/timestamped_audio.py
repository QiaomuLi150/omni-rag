"""Exact, bounded audio-window partitioning for the opt-in M19-A observer."""

from __future__ import annotations

import hashlib
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


class AudioWindowIntegrityError(ValueError):
    """A source or sample-partition invariant failed before provider dispatch."""


@dataclass(frozen=True)
class AudioWindowPart:
    index: int
    source_asset_id: str
    source_sha256: str
    sample_rate: int
    channels: int
    sample_width_bytes: int
    total_frames: int
    start_frame: int
    end_frame: int
    start_s: float
    end_s: float
    frame_count: int
    duration_s: float
    audio_path: str
    audio_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def partition_wav(
    full_wav: Path,
    output_dir: Path,
    *,
    source_asset_id: str,
    source_sha256: str,
    source_authorized: bool,
    max_windows: int = 4,
) -> list[AudioWindowPart]:
    """Write contiguous WAV parts whose decoded PCM concatenates byte-exactly.

    ``full_wav`` is the exact 16 kHz mono PCM waveform already used by the
    existing full-clip observer.  The helper only partitions it; it never
    decodes, resamples, crops, or selects content.  The caller must first
    authenticate source access through the corpus media store.
    """
    if source_authorized is not True:
        raise AudioWindowIntegrityError("source is not authorized for model processing")
    if not source_asset_id or len(source_sha256) != 64:
        raise AudioWindowIntegrityError("stable source identity and SHA-256 are required")
    if not 1 <= int(max_windows) <= 4:
        raise AudioWindowIntegrityError("window count must be between one and four")
    full_wav = Path(full_wav).resolve(strict=True)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with wave.open(str(full_wav), "rb") as source:
        params = source.getparams()
        total_frames = source.getnframes()
        pcm = source.readframes(total_frames)
    if params.framerate != 16000 or params.nchannels != 1 or params.sampwidth != 2:
        raise AudioWindowIntegrityError("expected the existing 16 kHz mono PCM16 observer waveform")
    if total_frames <= 0 or len(pcm) != total_frames * params.nchannels * params.sampwidth:
        raise AudioWindowIntegrityError("full waveform is empty or malformed")

    count = min(int(max_windows), total_frames)
    frame_bytes = params.nchannels * params.sampwidth
    parts: list[AudioWindowPart] = []
    reconstructed = bytearray()
    previous_end = 0
    for index in range(count):
        start = index * total_frames // count
        end = (index + 1) * total_frames // count
        if start != previous_end or end <= start:
            raise AudioWindowIntegrityError("computed audio windows contain a gap, overlap, or empty interval")
        part_pcm = pcm[start * frame_bytes:end * frame_bytes]
        path = (output_dir / f"window_{index + 1:02d}.wav").resolve()
        window_params = params._replace(nframes=end - start)
        with wave.open(str(path), "wb") as target:
            target.setparams(window_params)
            target.writeframes(part_pcm)
        with wave.open(str(path), "rb") as check:
            check_params = check.getparams()
            check_frames = check.getnframes()
            decoded_pcm = check.readframes(check_frames)
        if check_params != window_params or check_frames != end - start or decoded_pcm != part_pcm:
            raise AudioWindowIntegrityError("serialized WAV window differs from its exact source sample slice")
        reconstructed.extend(decoded_pcm)
        parts.append(AudioWindowPart(
            index=index + 1,
            source_asset_id=source_asset_id,
            source_sha256=source_sha256,
            sample_rate=params.framerate,
            channels=params.nchannels,
            sample_width_bytes=params.sampwidth,
            total_frames=total_frames,
            start_frame=start,
            end_frame=end,
            start_s=round(start / params.framerate, 9),
            end_s=round(end / params.framerate, 9),
            frame_count=end - start,
            duration_s=round((end - start) / params.framerate, 9),
            audio_path=str(path),
            audio_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        ))
        previous_end = end

    if previous_end != total_frames or bytes(reconstructed) != pcm:
        raise AudioWindowIntegrityError("window samples do not exactly cover the full waveform in source order")
    return parts
