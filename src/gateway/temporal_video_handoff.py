"""Bounded, source-authorized temporal video handoff for the native reader.

The production controller historically handed MiniCPM-o the complete source
video and let the provider sample it.  This module turns already-selected
video evidence windows into a small video containing only frames from those
windows.  It is deliberately opt-in: retrieval, selection and the default
reader path remain unchanged unless the controller enables it explicitly.

The output is a visual video clip.  It carries a manifest mapping every
delivered frame back to its source timestamp; the source and clip are hashed
for provenance.  No question text, answer, or gold label is written here.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


class TemporalHandoffError(ValueError):
    """A selected temporal handoff cannot be built safely."""


@dataclass(frozen=True)
class TemporalVideoHandoff:
    source_path: str
    clip_path: str
    source_sha256: str
    clip_sha256: str
    source_duration_s: float
    source_fps: float
    intervals: Tuple[Tuple[float, float], ...]
    frame_times_s: Tuple[float, ...]
    interval_frame_counts: Tuple[int, ...]
    output_fps: float
    max_frames: int
    source_id: Optional[str] = None

    @property
    def selected_duration_s(self) -> float:
        return round(sum(end - start for start, end in self.intervals), 6)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": "APPLIED",
            "source_path": self.source_path,
            "clip_path": self.clip_path,
            "source_sha256": self.source_sha256,
            "clip_sha256": self.clip_sha256,
            "source_id": self.source_id,
            "source_duration_s": round(self.source_duration_s, 6),
            "source_fps": round(self.source_fps, 6),
            "selected_intervals_s": [[round(a, 6), round(b, 6)] for a, b in self.intervals],
            "selected_duration_s": self.selected_duration_s,
            "frame_times_s": [round(t, 6) for t in self.frame_times_s],
            "interval_frame_counts": list(self.interval_frame_counts),
            "delivered_frame_count": len(self.frame_times_s),
            "output_fps": round(self.output_fps, 6),
            "max_frames": self.max_frames,
            "timestamp_mapping": [
                {"clip_frame_index": index, "source_timestamp_s": round(timestamp, 6)}
                for index, timestamp in enumerate(self.frame_times_s)
            ],
        }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _authorized_file(path_value: str, allowed_roots: Sequence[Path]) -> Path:
    if not path_value or not allowed_roots:
        raise TemporalHandoffError("source video is missing or no authorized media root is configured")
    try:
        path = Path(str(path_value)).expanduser().resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise TemporalHandoffError("source video is not a readable local file") from exc
    if not path.is_file():
        raise TemporalHandoffError("source video is not a regular file")
    roots = []
    for root in allowed_roots:
        try:
            roots.append(Path(root).expanduser().resolve(strict=True))
        except (OSError, RuntimeError):
            continue
    if not any(path == root or root in path.parents for root in roots):
        raise TemporalHandoffError("source video is outside the authorized media roots")
    return path


def _probe_video(path: Path) -> Tuple[float, float, int]:
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - environment contract
        raise TemporalHandoffError("OpenCV is required for temporal video handoff") from exc
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise TemporalHandoffError("source video cannot be decoded")
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    finally:
        capture.release()
    if not math.isfinite(fps) or fps <= 0 or frame_count <= 0:
        raise TemporalHandoffError("source video has no usable frame rate or frames")
    return frame_count / fps, fps, frame_count


def video_duration(path: Path) -> float:
    """Length of a video's picture track in seconds, as the excerpt writer measures it."""
    return _probe_video(Path(path))[0]


def normalize_intervals(
    intervals: Iterable[Sequence[float]],
    *,
    duration_s: float,
    max_intervals: int = 4,
    max_total_s: float = 60.0,
) -> Tuple[Tuple[float, float], ...]:
    """Validate and normalize source-time intervals without expanding them."""
    if max_intervals < 1 or max_total_s <= 0:
        raise TemporalHandoffError("temporal handoff limits must be positive")
    normalized: List[Tuple[float, float]] = []
    for raw in intervals:
        if len(raw) != 2:
            raise TemporalHandoffError("temporal interval must contain exactly start and end")
        try:
            start, end = float(raw[0]), float(raw[1])
        except (TypeError, ValueError) as exc:
            raise TemporalHandoffError("temporal interval is not numeric") from exc
        if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start:
            raise TemporalHandoffError("temporal interval is invalid")
        if start >= duration_s or end > duration_s + 0.05:
            raise TemporalHandoffError("temporal interval lies outside the source duration")
        end = min(end, duration_s)
        if end - start <= 1e-3:
            raise TemporalHandoffError("temporal interval is empty after duration validation")
        normalized.append((start, end))
    if not normalized:
        raise TemporalHandoffError("no temporal intervals were selected")
    normalized.sort()
    merged: List[Tuple[float, float]] = []
    for start, end in normalized:
        if merged and start <= merged[-1][1] + 1e-3:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    if len(merged) > max_intervals:
        raise TemporalHandoffError("selected temporal evidence exceeds the interval limit")
    total = sum(end - start for start, end in merged)
    if total > max_total_s + 1e-6:
        raise TemporalHandoffError("selected temporal evidence exceeds the clip-duration limit")
    return tuple((round(start, 6), round(end, 6)) for start, end in merged)


def _allocate_frame_counts(intervals: Sequence[Tuple[float, float]], max_frames: int) -> List[int]:
    if max_frames < len(intervals) or max_frames < 1:
        raise TemporalHandoffError("max_frames must cover every selected interval")
    lengths = [max(1e-9, end - start) for start, end in intervals]
    total = sum(lengths)
    counts = [1] * len(intervals)
    remaining = max_frames - len(intervals)
    if remaining:
        raw = [remaining * length / total for length in lengths]
        extras = [int(value) for value in raw]
        for index, extra in enumerate(extras):
            counts[index] += extra
        remainder = remaining - sum(extras)
        order = sorted(range(len(intervals)), key=lambda i: (raw[i] - extras[i], lengths[i]), reverse=True)
        for index in order[:remainder]:
            counts[index] += 1
    return counts


def _frame_times(intervals: Sequence[Tuple[float, float]], counts: Sequence[int]) -> List[float]:
    times: List[float] = []
    for (start, end), count in zip(intervals, counts):
        width = end - start
        times.extend(start + width * (index + 0.5) / count for index in range(count))
    return times


def build_temporal_handoff(
    source_video: str,
    intervals: Iterable[Sequence[float]],
    *,
    workdir: Path,
    allowed_roots: Sequence[Path],
    max_frames: int = 16,
    max_intervals: int = 4,
    max_total_s: float = 60.0,
    source_id: Optional[str] = None,
) -> TemporalVideoHandoff:
    """Create a bounded video containing only selected source-time frames.

    The output intentionally has a compact clip-relative timeline.  The
    returned manifest is the authoritative mapping back to source time; the
    model must not be allowed to infer source timestamps from the compacted
    clip's duration.
    """
    if max_frames < 1:
        raise TemporalHandoffError("max_frames must be positive")
    source = _authorized_file(source_video, allowed_roots)
    duration_s, source_fps, frame_count = _probe_video(source)
    selected = normalize_intervals(
        intervals,
        duration_s=duration_s,
        max_intervals=max_intervals,
        max_total_s=max_total_s,
    )
    counts = _allocate_frame_counts(selected, max_frames)
    # The last frame starts one frame period before the end, and a later time cannot be read.  At a low frame rate
    # the last sample of an interval that reaches the end falls after it.
    last_frame_s = (frame_count - 1) / source_fps
    frame_times = [min(timestamp, last_frame_s) for timestamp in _frame_times(selected, counts)]

    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - environment contract
        raise TemporalHandoffError("OpenCV is required for temporal video handoff") from exc

    target_dir = Path(workdir).expanduser().resolve() / ("handoff_" + re.sub(r"[^A-Za-z0-9_.-]", "_", uuid.uuid4().hex))
    target_dir.mkdir(parents=True, exist_ok=False)
    clip_path = target_dir / "selected_temporal_evidence.mp4"
    capture = cv2.VideoCapture(str(source))
    writer = None
    try:
        if not capture.isOpened():
            raise TemporalHandoffError("source video cannot be decoded")
        first_frame = None
        frames = []
        for timestamp in frame_times:
            capture.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000.0)
            ok, frame = capture.read()
            if not ok or frame is None:
                raise TemporalHandoffError(f"source video has no frame at {timestamp:.3f}s")
            if first_frame is None:
                first_frame = frame
            frames.append(frame)
        if first_frame is None:
            raise TemporalHandoffError("selected temporal evidence produced no frames")
        height, width = first_frame.shape[:2]
        output_fps = min(max(source_fps, 1.0), 30.0)
        writer = cv2.VideoWriter(
            str(clip_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            output_fps,
            (width, height),
        )
        if not writer.isOpened():
            raise TemporalHandoffError("could not create the temporal handoff clip")
        for frame in frames:
            if frame.shape[:2] != (height, width):
                frame = cv2.resize(frame, (width, height))
            writer.write(frame)
        writer.release()
        writer = None
        if not clip_path.is_file() or clip_path.stat().st_size == 0:
            raise TemporalHandoffError("temporal handoff clip was not persisted")
    except Exception:
        if clip_path.exists():
            clip_path.unlink()
        try:
            target_dir.rmdir()
        except OSError:
            pass
        raise
    finally:
        if writer is not None:
            writer.release()
        capture.release()

    return TemporalVideoHandoff(
        source_path=str(source),
        clip_path=str(clip_path),
        source_sha256=_sha256(source),
        clip_sha256=_sha256(clip_path),
        source_duration_s=duration_s,
        source_fps=source_fps,
        intervals=selected,
        frame_times_s=tuple(frame_times),
        interval_frame_counts=tuple(counts),
        output_fps=output_fps,
        max_frames=max_frames,
        source_id=source_id,
    )


def _field(item: Any, name: str, default: Any = None) -> Any:
    if isinstance(item, dict):
        return item.get(name, default)
    return getattr(item, name, default)


def _metadata(item: Any) -> Dict[str, Any]:
    value = _field(item, "metadata", {})
    return value if isinstance(value, dict) else {}


def _item_interval(item: Any) -> Optional[Tuple[float, float]]:
    start = _field(item, "start_timestamp")
    end = _field(item, "end_timestamp")
    metadata = _metadata(item)
    if start is None:
        start = metadata.get("start_timestamp")
    if end is None:
        end = metadata.get("end_timestamp")
    if start is None and metadata.get("start_ms") is not None:
        start = float(metadata["start_ms"]) / 1000.0
    if end is None and metadata.get("end_ms") is not None:
        end = float(metadata["end_ms"]) / 1000.0
    if start is None or end is None:
        return None
    try:
        return float(start), float(end)
    except (TypeError, ValueError):
        return None


def prepare_temporal_handoff_from_evidence(
    evidence: Sequence[Any],
    *,
    input_video: Optional[str],
    workdir: Path,
    allowed_roots: Sequence[Path],
    max_frames: int = 16,
    max_intervals: int = 4,
    max_total_s: float = 60.0,
) -> TemporalVideoHandoff:
    """Derive a handoff only from selected, same-parent video evidence.

    Evidence from another parent source is rejected instead of being silently
    combined.  An input attachment is accepted only when it is the sole
    source or when the selected evidence names the same resolved path.
    """
    video_items = []
    for item in evidence:
        modality = str(_field(item, "modality", "")).upper()
        metadata = _metadata(item)
        if modality not in {"VIDEO", "VIDEO_SEGMENT"} and not metadata.get("video_path"):
            continue
        if _item_interval(item) is not None:
            video_items.append(item)
    if not video_items:
        raise TemporalHandoffError("selected evidence has no bounded video interval")

    paths: List[Path] = []
    for item in video_items:
        value = _metadata(item).get("video_path") or _field(item, "video_path")
        if value:
            try:
                paths.append(Path(str(value)).expanduser().resolve(strict=True))
            except (OSError, RuntimeError):
                raise TemporalHandoffError("selected video evidence names an unreadable source")
    chosen = Path(str(input_video)).expanduser().resolve(strict=True) if input_video else (paths[0] if paths else None)
    if chosen is None:
        raise TemporalHandoffError("selected video evidence has no source path")
    if paths and any(path != chosen for path in paths):
        raise TemporalHandoffError("selected video evidence spans multiple source paths")

    parent_ids = set()
    for item in video_items:
        metadata = _metadata(item)
        parent = metadata.get("parent_id") or metadata.get("video_id") or _field(item, "source_id")
        if parent:
            parent_ids.add(str(parent))
    if len(parent_ids) > 1:
        raise TemporalHandoffError("selected video evidence spans multiple parent identities")

    intervals = [_item_interval(item) for item in video_items]
    return build_temporal_handoff(
        str(chosen),
        [interval for interval in intervals if interval is not None],
        workdir=workdir,
        allowed_roots=allowed_roots,
        max_frames=max_frames,
        max_intervals=max_intervals,
        max_total_s=max_total_s,
        source_id=next(iter(parent_ids), None),
    )
