"""Do the kept frames preserve meaningful chalkboard states?  CPU-only diagnostics with OpenCV; no OCR, no model.

Everything here is a **proxy** and says so.  The camera in these lectures follows the lecturer: it pans, zooms and is partly blocked by
the person, so two frames of the same board state rarely line up.  Comparing them needs **registration** first:

* a frame is reduced to a chalk-ink mask: white top-hat (thin bright strokes), low colour saturation, only where the surroundings are dark (the board);
* two frames are **registered** with a similarity transform (scale, rotation, translation) from ORB feature matches and RANSAC; a pair that does not
  register (too few matches: another board, a big zoom, a title card) is reported as **unregistered / unknown**, never as a change;
* on a registered pair, inside the region both frames show, the ink of one frame is compared with the other with a 5 px tolerance: ink only in the
  later frame is **added** (writing), ink only in the earlier one is **removed** (erasing);
* **redundancy**: the share of registered consecutive frames whose board content is the same state;
* **uncaptured change**: for each kept frame, the video frame just before the next kept frame is registered to it; writing that appeared in between
  (a large share of the later frame's ink is new) is board content no kept frame shows; unregistered intervals are counted as unknown;
* **resolution**: the height in pixels of connected ink strokes (a proxy for character size) against the model's 32 px patch, and the image-token
  cost of the frame as sent (640 x 360 = 230 tokens with special tokens) and upscaled (1024 x 576 = 586).

None of this measures whether a model can *read* the board; that needs the model (a separate request) or OCR (not installed).
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

cv2.setNumThreads(int(os.environ.get("MMR_CV_THREADS", "2")))     # the host is shared: OpenCV defaults to every core


@dataclass
class QualityConfig:
    tophat_kernel: int = 9              # larger than a chalk stroke (2 to 6 px at 640 x 360), smaller than a shirt or a hand
    tophat_threshold: int = 38
    max_saturation: int = 70
    board_blur: int = 31
    board_gray_max: int = 105           # local mean grey below this is "board"
    orb_features: int = 1500
    match_ratio: float = 0.75
    min_matches: int = 15
    min_inliers: int = 20
    ransac_px: float = 4.0
    ink_tolerance_px: int = 5
    min_ink_pixels: int = 150           # fewer ink pixels in the shared region: not enough board to compare
    change_share: float = 0.10          # share of one frame's ink that is absent from the other before it counts as writing / erasing
    uncaptured_share: float = 0.25
    min_interval_s: float = 3.0
    small_stroke_px: int = 8


@dataclass
class FrameStats:
    ink_fraction: float                 # inked pixels / board pixels
    board_fraction: float
    stroke_heights: List[int] = field(default_factory=list)


def ink_mask(bgr: np.ndarray, cfg: QualityConfig = QualityConfig()) -> Tuple[np.ndarray, np.ndarray]:
    """(ink uint8 0/1, board bool)."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (cfg.tophat_kernel, cfg.tophat_kernel))
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    board = cv2.blur(gray, (cfg.board_blur, cfg.board_blur)) < cfg.board_gray_max
    ink = ((tophat > cfg.tophat_threshold) & (hsv[:, :, 1] < cfg.max_saturation) & board).astype(np.uint8)
    return ink, board


def frame_stats(bgr: np.ndarray, cfg: QualityConfig = QualityConfig()) -> FrameStats:
    ink, board = ink_mask(bgr, cfg)
    h, w = ink.shape
    heights: List[int] = []
    if ink.any():
        closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        n, _, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
        heights = [int(stats[i, cv2.CC_STAT_HEIGHT]) for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 4]
    return FrameStats(float(ink.sum()) / max(1, int(board.sum())), float(board.sum()) / float(h * w), heights)


class Registrar:
    """ORB features per image, cached by key, so a frame is described once however many pairs use it."""

    def __init__(self, cfg: QualityConfig = QualityConfig()):
        self.cfg = cfg
        self.orb = cv2.ORB_create(cfg.orb_features, fastThreshold=10)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

    def describe(self, bgr: np.ndarray):
        return self.orb.detectAndCompute(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), None)

    def register(self, desc_a, desc_b) -> Optional[Tuple[np.ndarray, int]]:
        """(2 x 3 transform taking ``b`` into ``a``'s frame, inlier count), or None when the pair does not register."""
        (ka, da), (kb, db) = desc_a, desc_b
        if da is None or db is None or len(ka) < 20 or len(kb) < 20:
            return None
        pairs = self.matcher.knnMatch(db, da, k=2)
        good = [m for m, n in (p for p in pairs if len(p) == 2) if m.distance < self.cfg.match_ratio * n.distance]
        if len(good) < self.cfg.min_matches:
            return None
        src = np.float32([kb[m.queryIdx].pt for m in good])
        dst = np.float32([ka[m.trainIdx].pt for m in good])
        M, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=self.cfg.ransac_px)
        if M is None or int(inliers.sum()) < self.cfg.min_inliers:
            return None
        return M, int(inliers.sum())


def compare(a_bgr: np.ndarray, b_bgr: np.ndarray, reg: Registrar, desc_a=None, desc_b=None, cfg: QualityConfig = QualityConfig()) -> Dict[str, Any]:
    """What changed on the board from frame ``a`` to frame ``b``.  ``kind``: same_state | writing | erase | rewrite | no_ink | unregistered."""
    desc_a = desc_a if desc_a is not None else reg.describe(a_bgr)
    desc_b = desc_b if desc_b is not None else reg.describe(b_bgr)
    r = reg.register(desc_a, desc_b)
    if r is None:
        return {"kind": "unregistered"}
    M, inl = r
    h, w = a_bgr.shape[:2]
    ink_a, _ = ink_mask(a_bgr, cfg)
    ink_b, _ = ink_mask(b_bgr, cfg)
    warped_b = cv2.warpAffine(ink_b, M, (w, h), flags=cv2.INTER_NEAREST)
    valid = cv2.warpAffine(np.ones((h, w), np.uint8), M, (w, h), flags=cv2.INTER_NEAREST) > 0
    k = np.ones((cfg.ink_tolerance_px, cfg.ink_tolerance_px), np.uint8)
    a, b = (ink_a > 0) & valid, (warped_b > 0) & valid
    near_a, near_b = cv2.dilate(ink_a, k) > 0, cv2.dilate(warped_b, k) > 0
    n_a, n_b = int(a.sum()), int(b.sum())
    out = {"inliers": inl, "scale": round(float(np.hypot(M[0, 0], M[1, 0])), 3), "overlap": round(float(valid.mean()), 3), "ink_a": n_a, "ink_b": n_b}
    if max(n_a, n_b) < cfg.min_ink_pixels:
        return {**out, "kind": "no_ink"}
    added = int((b & ~near_a).sum())
    removed = int((a & ~near_b).sum())
    added_share, removed_share = added / max(1, n_b), removed / max(1, n_a)
    if added_share >= cfg.change_share and removed_share >= cfg.change_share:
        kind = "rewrite"
    elif added_share >= cfg.change_share:
        kind = "writing"
    elif removed_share >= cfg.change_share:
        kind = "erase"
    else:
        kind = "same_state"
    return {**out, "kind": kind, "added_share_of_later_ink": round(added_share, 3), "removed_share_of_earlier_ink": round(removed_share, 3)}


def frame_report(image_paths: Sequence[Path], cfg: QualityConfig = QualityConfig()) -> Dict[str, Any]:
    imgs = [cv2.imread(str(p)) for p in image_paths]
    if any(i is None for i in imgs):
        raise ValueError("a frame cannot be read")
    stats = [frame_stats(i, cfg) for i in imgs]
    reg = Registrar(cfg)
    descs = [reg.describe(i) for i in imgs]
    kinds: Dict[str, int] = {}
    for k in range(len(imgs) - 1):
        kind = compare(imgs[k], imgs[k + 1], reg, descs[k], descs[k + 1], cfg)["kind"]
        kinds[kind] = kinds.get(kind, 0) + 1
    pairs = max(1, len(imgs) - 1)
    registered = pairs - kinds.get("unregistered", 0)
    heights = [h for s in stats for h in s.stroke_heights]
    ink = [s.ink_fraction for s in stats]
    sizes = sorted({(i.shape[1], i.shape[0]) for i in imgs})
    return {"frames": len(imgs), "image_sizes": sizes, "pairs": len(imgs) - 1, "pair_outcomes": kinds, "registered_pairs": registered, "registered_share": round(registered / pairs, 3),
            "redundant_share_of_registered": round(kinds.get("same_state", 0) / max(1, registered), 3),
            "state_changes_confirmed": kinds.get("writing", 0) + kinds.get("erase", 0) + kinds.get("rewrite", 0),
            "low_ink_frames": sum(1 for s in stats if s.ink_fraction < 0.002), "board_fraction_median": round(float(np.median([s.board_fraction for s in stats])), 3) if stats else None,
            "ink_fraction": {"median": round(float(np.median(ink)), 4) if ink else None, "p90": round(float(np.percentile(ink, 90)), 4) if ink else None},
            "stroke_height_px": {"count": len(heights), "median": int(np.median(heights)) if heights else None, "p10": int(np.percentile(heights, 10)) if heights else None,
                                 "p90": int(np.percentile(heights, 90)) if heights else None,
                                 f"share_below_{cfg.small_stroke_px}px": round(sum(1 for h in heights if h < cfg.small_stroke_px) / len(heights), 3) if heights else None}}


def resolution_note(width: int, height: int, stroke_median_px: Optional[int]) -> Dict[str, Any]:
    """Token cost and what a stroke is worth in model patches (32 px each side)."""
    tokens = lambda w, h: round(w / 32) * round(h / 32) + 10
    out: Dict[str, Any] = {"as_sent": {"size": [width, height], "tokens": tokens(width, height)}, "upscaled_1024x576": {"size": [1024, 576], "tokens": tokens(1024, 576)}}
    if stroke_median_px:
        out["median_stroke_px_as_sent"] = stroke_median_px
        out["patches_per_stroke_height_as_sent"] = round(stroke_median_px / 32.0, 2)
        out["median_stroke_px_upscaled"] = round(stroke_median_px * 1024 / width)
        out["note"] = ("a stroke or character shorter than one 32 px patch is represented sub-patch: legibility to the embedder or the reader is not guaranteed and must be "
                       "measured with the model; upscaling adds pixels, not information")
    return out


def read_frame_at(cap: "cv2.VideoCapture", seconds: float) -> Optional[np.ndarray]:
    cap.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000.0)
    ok, frame = cap.read()
    return frame if ok else None


def uncaptured_changes(video: Path, kept: Sequence[Tuple[float, Path]], duration: float, cfg: QualityConfig = QualityConfig()) -> Dict[str, Any]:
    """Writing that appears after a kept frame and before the next one: the video frame 1 s before the next kept frame, registered to the kept frame."""
    cap = cv2.VideoCapture(str(video))
    reg = Registrar(cfg)
    flagged: List[Dict[str, Any]] = []
    counts = {"checked": 0, "unregistered": 0, "too_short": 0}
    shares: List[float] = []
    for k, (t0, path) in enumerate(kept):
        t1 = kept[k + 1][0] if k + 1 < len(kept) else duration
        if t1 - t0 < cfg.min_interval_s:
            counts["too_short"] += 1
            continue
        a = cv2.imread(str(path))
        b = read_frame_at(cap, max(t0, t1 - 1.0))
        if a is None or b is None:
            continue
        counts["checked"] += 1
        c = compare(a, b, reg, cfg=cfg)
        if c["kind"] == "unregistered":
            counts["unregistered"] += 1
            continue
        if c["kind"] == "no_ink":
            continue
        shares.append(c["added_share_of_later_ink"])
        if c["kind"] in ("writing", "rewrite") and c["added_share_of_later_ink"] >= cfg.uncaptured_share:
            flagged.append({"after_kept_frame_s": round(float(t0), 1), "next_kept_s": round(float(t1), 1), "added_share_of_later_ink": c["added_share_of_later_ink"], "kind": c["kind"]})
    cap.release()
    registered = counts["checked"] - counts["unregistered"]
    return {**counts, "registered": registered, "flagged": len(flagged), "flagged_share_of_registered": round(len(flagged) / max(1, registered), 3),
            "flagged_seconds": round(sum(f["next_kept_s"] - f["after_kept_frame_s"] for f in flagged), 1), "median_added_share": round(float(np.median(shares)), 3) if shares else None,
            "examples": flagged[:25], "caveat": "intervals that do not register are unknown, not clean; the flagged intervals are the ones to look at"}


def contact_sheet(image_paths: Sequence[Path], out: Path, columns: int = 4, thumb: Tuple[int, int] = (320, 180)) -> None:
    tiles = []
    for p in image_paths:
        img = cv2.imread(str(p))
        tiles.append(cv2.resize(img, thumb, interpolation=cv2.INTER_AREA) if img is not None else np.zeros((thumb[1], thumb[0], 3), np.uint8))
    rows = [np.hstack(tiles[i:i + columns] + [np.zeros_like(tiles[0])] * (columns - len(tiles[i:i + columns]))) for i in range(0, len(tiles), columns)]
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.vstack(rows) if rows else np.zeros((thumb[1], thumb[0], 3), np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 80])


def analyse_lecture(root: Path, lecture_id: str, cfg: QualityConfig = QualityConfig(), with_uncaptured: bool = True, sheet_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Quality report of one ingested lecture (``_derived/<lecture>/units.jsonl`` and its video)."""
    root = Path(root)
    units = [json.loads(l) for l in (root / "_derived" / lecture_id / "units.jsonl").read_text().splitlines() if l.strip()]
    frames = sorted((u for u in units if u["kind"] == "keyframe"), key=lambda u: u["start_timestamp"])
    paths = [root / u["image_path"] for u in frames]
    report: Dict[str, Any] = {"lecture_id": lecture_id, "config": asdict(cfg), "frames": frame_report(paths, cfg)}
    size = report["frames"]["image_sizes"][0] if report["frames"]["image_sizes"] else (0, 0)
    report["resolution"] = resolution_note(size[0], size[1], report["frames"]["stroke_height_px"]["median"])
    video = frames[0].get("media_path") if frames else None
    if with_uncaptured and video:
        cap = cv2.VideoCapture(str(root / video))
        duration = (cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) / (cap.get(cv2.CAP_PROP_FPS) or 30.0)
        cap.release()
        report["uncaptured"] = uncaptured_changes(root / video, [(u["start_timestamp"], p) for u, p in zip(frames, paths)], duration, cfg)
    if sheet_dir:
        step = max(1, len(paths) // 24)
        contact_sheet(paths[::step][:24], Path(sheet_dir) / f"{lecture_id}_sample_frames.jpg")
        if report.get("uncaptured", {}).get("examples"):
            by_time = {round(u["start_timestamp"], 1): p for u, p in zip(frames, paths)}
            picks = [by_time[e["after_kept_frame_s"]] for e in report["uncaptured"]["examples"][:12] if e["after_kept_frame_s"] in by_time]
            if picks:
                contact_sheet(picks, Path(sheet_dir) / f"{lecture_id}_flagged_intervals.jpg")
    return report
