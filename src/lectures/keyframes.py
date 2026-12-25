"""Keyframes of a lecture video, chosen on CPU with OpenCV only.

One pass decodes the video at ``probe_s`` intervals and keeps a tiny gray thumbnail, a 64-bit difference hash and a motion score
(mean absolute difference to the previous probe) for each.  From those numbers, without looking at pixels again:

* **interval frames**: in every ``interval_s`` bucket, the *most stable* probe (lowest motion), so a camera pan or a moving
  instructor does not give a blurred frame when a steady one exists a second later;
* **change frames**: a stable probe whose hash differs from the last kept frame by at least ``change_bits`` (new board content,
  a new view after a pan), at least ``min_gap_s`` after it;
* **duplicates dropped**: an interval frame within ``dedupe_bits`` of the last kept frame adds nothing.
Then only the kept frames are decoded again and written as JPEG.  Each kept frame owns the span ``[t, next kept)``.

No model is used.  Thresholds are defaults to be set on the dev lectures; motion is judged against the lecture's own median.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

cv2.setNumThreads(int(os.environ.get("MMR_CV_THREADS", "2")))     # the host is shared: OpenCV defaults to every core

from .schema import Kind, Unit, time_position, unit_id


@dataclass
class KeyframeConfig:
    probe_s: float = 1.0
    interval_s: float = 10.0
    dedupe_bits: int = 4
    change_bits: int = 14
    min_gap_s: float = 2.0
    stable_factor: float = 1.5       # stable = motion <= stable_factor x the lecture's median motion (floor below)
    stable_floor: float = 1.0
    jpeg_quality: int = 85
    max_side: int = 768
    max_per_minute: float = 10.0     # frame budget: change_bits is raised (up to 40, then change frames are off) until the lecture fits; interval frames are the floor


@dataclass
class Probe:
    t: float
    dhash: int
    motion: float


@dataclass
class Keyframe:
    t: float
    reason: str              # "interval" | "change"
    dhash: int
    motion: float
    stable: bool
    path: Optional[str] = None
    span_end: float = 0.0


def dhash(gray: np.ndarray) -> int:
    """64-bit difference hash: compare horizontally adjacent pixels of a 9 x 8 thumbnail."""
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    out = 0
    for b in bits:
        out = (out << 1) | int(b)
    return out


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def probe_video(path: Path, probe_s: float = 1.0) -> Tuple[List[Probe], float, float]:
    """(probes, duration, fps).  Sequential decode; every ``probe_s`` the frame is reduced to a thumbnail and a hash."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if fps <= 0 or total <= 0:
        raise RuntimeError(f"invalid video metadata for {path}: fps={fps} frames={total}")
    step = max(1, int(round(probe_s * fps)))
    probes: List[Probe] = []
    prev: Optional[np.ndarray] = None
    idx = 0
    while True:
        if not cap.grab():
            break
        if idx % step == 0:
            ok, frame = cap.retrieve()
            if ok and frame is not None:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                thumb = cv2.resize(gray, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
                motion = float(np.abs(thumb - prev).mean()) if prev is not None else 0.0
                probes.append(Probe(idx / fps, dhash(gray), motion))
                prev = thumb
        idx += 1
    cap.release()
    return probes, total / fps, fps


def select(probes: Sequence[Probe], duration: float, cfg: KeyframeConfig = KeyframeConfig()) -> List[Keyframe]:
    """Choose interval and change frames from the probe numbers alone."""
    if not probes:
        return []
    motions = sorted(p.motion for p in probes[1:]) or [0.0]
    threshold = max(cfg.stable_floor, cfg.stable_factor * motions[len(motions) // 2])
    kept: List[Keyframe] = []

    def stable(i: int) -> bool:
        around = [probes[j].motion for j in (i, i + 1) if 0 <= j < len(probes)]
        return all(m <= threshold for m in around)

    buckets: Dict[int, List[int]] = {}
    for i, p in enumerate(probes):
        buckets.setdefault(int(p.t // cfg.interval_s), []).append(i)
    candidates: List[Tuple[float, int, str]] = []
    for b, idxs in buckets.items():
        best = min(idxs, key=lambda i: (max(probes[i].motion, probes[min(i + 1, len(probes) - 1)].motion), probes[i].t))
        candidates.append((probes[best].t, best, "interval"))
    for i in range(len(probes)):
        candidates.append((probes[i].t, i, "change"))
    candidates.sort(key=lambda c: (c[0], c[2] != "interval"))
    for t, i, reason in candidates:
        p = probes[i]
        last = kept[-1] if kept else None
        if last is not None and t - last.t < cfg.min_gap_s:
            continue
        if reason == "interval":
            if last is not None and hamming(p.dhash, last.dhash) <= cfg.dedupe_bits:
                continue
        else:
            if last is None or hamming(p.dhash, last.dhash) < cfg.change_bits or not stable(i):
                continue
        kept.append(Keyframe(round(t, 3), reason, p.dhash, round(p.motion, 3), stable(i)))
    for a, b in zip(kept, kept[1:]):
        a.span_end = b.t
    if kept:
        kept[-1].span_end = round(duration, 3)
    return kept


def select_budgeted(probes: Sequence[Probe], duration: float, cfg: KeyframeConfig = KeyframeConfig()) -> Tuple[List[Keyframe], int]:
    """``select`` with the frame budget applied: a tracking camera or a moving instructor changes the hash constantly, so the
    change threshold is raised in steps of two bits until at most ``max_per_minute`` frames per minute remain.  Returns the frames
    and the ``change_bits`` finally used (recorded in the stats so a lecture's effective sensitivity is visible)."""
    allowed = max(1, int(cfg.max_per_minute * duration / 60.0))
    bits = cfg.change_bits
    while True:
        frames = select(probes, duration, KeyframeConfig(**{**cfg.__dict__, "change_bits": bits}))
        if len(frames) <= allowed:
            return frames, bits
        if bits >= 40:       # hashes of unrelated pictures sit near 32 bits apart: past 40 only interval frames remain
            return select(probes, duration, KeyframeConfig(**{**cfg.__dict__, "change_bits": 65})), 65
        bits += 2


def write_frames(video: Path, frames: Sequence[Keyframe], out_dir: Path, cfg: KeyframeConfig = KeyframeConfig()) -> None:
    """Decode only the kept frames and save them as JPEG (long side at most ``max_side``)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    for f in frames:
        cap.set(cv2.CAP_PROP_POS_MSEC, f.t * 1000.0)
        ok, img = cap.read()
        if not ok or img is None:
            f.path = None
            continue
        h, w = img.shape[:2]
        scale = min(1.0, cfg.max_side / float(max(h, w)))
        if scale < 1.0:
            img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        target = out_dir / f"kf_{int(round(f.t * 1000)):09d}.jpg"
        cv2.imwrite(str(target), img, [cv2.IMWRITE_JPEG_QUALITY, cfg.jpeg_quality])
        f.path = str(target)
    cap.release()


def extract(video: Path, out_dir: Path, cfg: KeyframeConfig = KeyframeConfig()) -> Tuple[List[Keyframe], Dict[str, Any]]:
    probes, duration, fps = probe_video(video, cfg.probe_s)
    frames, bits_used = select_budgeted(probes, duration, cfg)
    write_frames(video, frames, out_dir, cfg)
    frames = [f for f in frames if f.path]
    reasons: Dict[str, int] = {}
    for f in frames:
        reasons[f.reason] = reasons.get(f.reason, 0) + 1
    stats = {"duration_s": round(duration, 1), "fps": round(fps, 2), "probes": len(probes), "kept": len(frames), "reasons": reasons,
             "unstable_kept": sum(not f.stable for f in frames), "change_bits_used": bits_used, "median_motion": round(sorted(p.motion for p in probes)[len(probes) // 2], 3) if probes else 0.0}
    return frames, stats


def keyframe_units(frames: Sequence[Keyframe], lecture_id: str, course_id: str, acl_scope: str, asset_ids: Sequence[str], license_keys: Sequence[str],
                   media_path: Optional[str] = None, language: str = "en") -> List[Unit]:
    units = []
    for f in frames:
        units.append(Unit(
            item_id=unit_id(lecture_id, Kind.KEYFRAME, time_position(f.t)), kind=Kind.KEYFRAME, course_id=course_id, lecture_id=lecture_id,
            source_id=lecture_id, start_timestamp=f.t, end_timestamp=max(f.t, f.span_end), image_path=f.path, media_path=media_path,
            asset_ids=list(asset_ids), license_keys=list(license_keys), acl_scope=acl_scope, language=language,
            provenance={"parser": "keyframes/1", "reason": f.reason, "dhash": f"{f.dhash:016x}", "motion": f.motion, "stable": f.stable}))
    return units
