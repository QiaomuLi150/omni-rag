from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional
import cv2
from PIL import Image

from .multimodal_schema import ModalityType, MultimodalUnit


class VideoSegmentationError(RuntimeError):
    pass


class VideoSegmenter:
    def __init__(
        self,
        output_frame_dir: str = "data/video_frames",
        segment_duration_seconds: float = 5.0,
        segment_overlap_seconds: float = 1.0,
        frames_per_segment: int = 4,
    ):
        self.output_frame_dir = Path(output_frame_dir)
        self.output_frame_dir.mkdir(parents=True, exist_ok=True)
        self.segment_duration_seconds = max(0.5, float(segment_duration_seconds))
        self.segment_overlap_seconds = max(0.0, float(segment_overlap_seconds))
        self.frames_per_segment = max(1, int(frames_per_segment))

    def segment_video(
        self,
        video_path: str | Path,
        video_id: Optional[str] = None,
        source_name: Optional[str] = None,
        asr_segments: Optional[List[Dict[str, Any]]] = None,
    ) -> List[MultimodalUnit]:
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")

        video_id = video_id or video_path.stem
        source_name = source_name or video_path.name

        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise VideoSegmentationError(f"OpenCV could not open video: {video_path}")

        try:
            total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
            if total_frames <= 0 or fps <= 0.0:
                raise VideoSegmentationError(f"Invalid video metadata: frames={total_frames}, fps={fps}")

            duration_seconds = total_frames / fps
            step = self.segment_duration_seconds - self.segment_overlap_seconds
            if step <= 0:
                step = self.segment_duration_seconds

            units: List[MultimodalUnit] = []
            segment_idx = 0
            curr_start = 0.0

            while curr_start < duration_seconds:
                curr_end = min(duration_seconds, curr_start + self.segment_duration_seconds)
                seg_id = f"{video_id}_seg_{segment_idx:04d}"

                # Sample frames within [curr_start, curr_end]
                start_frame = int(curr_start * fps)
                end_frame = min(total_frames - 1, int(curr_end * fps))
                frame_indices = [
                    int(round(start_frame + i * (end_frame - start_frame) / max(1, self.frames_per_segment - 1)))
                    for i in range(self.frames_per_segment)
                ]

                saved_frame_paths: List[str] = []
                for f_idx_local, f_pos in enumerate(frame_indices):
                    capture.set(cv2.CAP_PROP_POS_FRAMES, f_pos)
                    ok, frame = capture.read()
                    if ok and frame is not None:
                        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        img = Image.fromarray(rgb)
                        f_name = f"{video_id}_seg_{segment_idx:04d}_f{f_idx_local:02d}.jpg"
                        out_path = self.output_frame_dir / f_name
                        img.save(str(out_path), "JPEG", quality=85)
                        saved_frame_paths.append(str(out_path))

                # Align ASR transcript overlapping [curr_start, curr_end]
                matched_asr_parts: List[str] = []
                if asr_segments:
                    for asr in asr_segments:
                        a_start = asr.get("start", 0.0)
                        a_end = asr.get("end", 0.0)
                        if max(curr_start, a_start) < min(curr_end, a_end):
                            txt = asr.get("text", "").strip()
                            if txt:
                                matched_asr_parts.append(txt)
                asr_text = " ".join(matched_asr_parts) if matched_asr_parts else None

                unit = MultimodalUnit(
                    item_id=seg_id,
                    source_id=video_id,
                    source_name=source_name,
                    modality=ModalityType.VIDEO_SEGMENT,
                    parent_id=video_id,
                    start_timestamp=round(curr_start, 2),
                    end_timestamp=round(curr_end, 2),
                    text=f"Video segment [{curr_start:.1f}s - {curr_end:.1f}s] from {source_name}",
                    asr_transcript=asr_text,
                    media_path=str(video_path),
                    image_path=saved_frame_paths[0] if saved_frame_paths else None,
                    frame_paths=saved_frame_paths,
                    metadata={
                        "duration_sec": round(curr_end - curr_start, 2),
                        "fps": round(fps, 2),
                        "total_video_duration": round(duration_seconds, 2),
                    },
                )
                units.append(unit)
                segment_idx += 1
                curr_start += step

            return units
        finally:
            capture.release()


def segment_video(
    video_path: str | Path,
    output_frame_dir: str = "data/video_frames",
    segment_duration_sec: float = 5.0,
    segment_overlap_sec: float = 1.0,
    frames_per_segment: int = 4,
    video_id: Optional[str] = None,
    source_name: Optional[str] = None,
    asr_segments: Optional[List[Dict[str, Any]]] = None,
) -> List[MultimodalUnit]:
    segmenter = VideoSegmenter(
        output_frame_dir=output_frame_dir,
        segment_duration_seconds=segment_duration_sec,
        segment_overlap_seconds=segment_overlap_sec,
        frames_per_segment=frames_per_segment,
    )
    return segmenter.segment_video(
        video_path=video_path,
        video_id=video_id,
        source_name=source_name,
        asr_segments=asr_segments,
    )
