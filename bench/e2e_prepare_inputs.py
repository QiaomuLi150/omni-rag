"""Offline preparation of the end-to-end validation fixtures (no service is contacted, no GPU, no model).

Writes, under ``--out`` (inside the media roots, read-only afterwards) and with a SHA-256 for each in ``fixtures.json``:

* ``board_frame_phone.jpg``    the L15 board frame at 28:19 re-encoded as a phone-sized JPEG (480 px wide, quality 70): a user's photo of that board
* ``original_diagram.png``     an original generated diagram (four boxes and an arrow): no lecture material
* ``l15_audio_880_900.wav``    20 s of L15 audio (16 kHz mono)
* ``l15_video_946_976.mp4``    30 s of L15 video with audio

The two clips are L15 intervals the owner approved as test fixtures: each lies wholly inside an approved audio-video window (875-942 s, 946-1000 s) and clear of the reviewed audience interval
(942.95-944.62 s) by more than the 0.5 s margin.  The generated files are then checked, not trusted: duration, an audio stream, the first and last frame against the source frames, the audio against
an independent decode of the source interval, and no overlap with the protected interval.  ``approved_av_windows.json`` (the windows the lecture service may cut native audio-video clips from) is
written next to the corpus from the same approved record.  The ffmpeg used is the one bundled with ``imageio_ffmpeg`` (the host has no system ffmpeg).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CORPUS = ROOT / "data/lectures/ocw_6006_s2020"
LECTURE = "ocw6006s20_l15"
APPROVED_AV_WINDOWS = {LECTURE: [[875.0, 942.0], [946.0, 1000.0]]}          # 14:35-15:42 and 15:46-16:40: lecturer-only, approved by the project owner (see bench/mit_questions_draft.json)
PROTECTED = (942.95 - 0.5, 944.62 + 0.5)                                    # the confirmed audience interval widened by the 0.5 s margin
CLIPS = {"l15_audio_880_900.wav": (880.0, 900.0, "audio"), "l15_video_946_976.mp4": (946.0, 976.0, "video")}
BOARD_FRAME = "kf_001699698.jpg"


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def inside_approved(a: float, b: float) -> bool:
    return any(w0 <= a and b <= w1 for w0, w1 in APPROVED_AV_WINDOWS[LECTURE])


def clear_of_protected(a: float, b: float) -> bool:
    return b <= PROTECTED[0] or a >= PROTECTED[1]


def ffmpeg() -> str:
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def cut(video: Path, a: float, b: float, kind: str, dest: Path) -> None:
    cmd = [ffmpeg(), "-y", "-loglevel", "error", "-ss", f"{a:.3f}", "-t", f"{b - a:.3f}", "-i", str(video)]
    if kind == "audio":
        cmd += ["-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(dest)]
    else:
        cmd += ["-vf", "scale=640:-2", "-c:v", "libx264", "-preset", "veryfast", "-crf", "28", "-pix_fmt", "yuv420p", "-c:a", "aac", "-ac", "1", "-ar", "16000", str(dest)]
    subprocess.run(cmd, check=True, timeout=300)


def probe(path: Path) -> Dict[str, Any]:
    import av

    with av.open(str(path)) as c:
        a = next((s for s in c.streams if s.type == "audio"), None)
        v = next((s for s in c.streams if s.type == "video"), None)
        return {"duration_s": round(float(c.duration) / 1_000_000, 3) if c.duration else None, "audio": a is not None, "video": v is not None}


def source_audio(video: Path, a: float, b: float) -> np.ndarray:
    """An independent decode of the source interval (PyAV seek + resample), to compare against the cut file."""
    import av

    out = []
    with av.open(str(video)) as c:
        s = next(x for x in c.streams if x.type == "audio")
        c.seek(int(max(0.0, a - 2.0) * 1_000_000), any_frame=False, backward=True)
        rs = av.AudioResampler(format="s16", layout="mono", rate=16000)
        for fr in c.decode(s):
            t = float(fr.pts * s.time_base)
            if t > b + 0.5:
                break
            for r in rs.resample(fr):
                out.append((t, r.to_ndarray().reshape(-1)))
    if not out:
        return np.zeros(0)
    t0 = out[0][0]
    x = np.concatenate([o[1] for o in out]).astype(np.float64) / 32768.0
    i0 = int(round((a - t0) * 16000))
    return x[max(0, i0): max(0, i0) + int((b - a) * 16000)]


def audio_of(path: Path) -> np.ndarray:
    import av

    out = []
    with av.open(str(path)) as c:
        s = next(x for x in c.streams if x.type == "audio")
        rs = av.AudioResampler(format="s16", layout="mono", rate=16000)
        for fr in c.decode(s):
            for r in rs.resample(fr):
                out.append(r.to_ndarray().reshape(-1))
    return np.concatenate(out).astype(np.float64) / 32768.0


def audio_match(clip: np.ndarray, ref: np.ndarray) -> float:
    n = min(len(clip), len(ref), 16000 * 15)
    if n < 16000:
        return 0.0
    a, b = clip[:n], ref[:n]
    best = 0.0
    for lag in range(-800, 801, 40):                      # +-50 ms in steps of 2.5 ms
        x, y = (a[lag:], b[:n - lag]) if lag >= 0 else (a[:n + lag], b[-lag:])
        m = min(len(x), len(y))
        d = float(np.linalg.norm(x[:m]) * np.linalg.norm(y[:m]))
        best = max(best, float(np.dot(x[:m], y[:m]) / d) if d > 0 else 0.0)
    return round(best, 4)


def frame_at(video: Path, t: float) -> np.ndarray:
    import cv2

    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
    ok, f = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"no frame at {t} s of {video.name}")
    return cv2.cvtColor(cv2.resize(f, (64, 36)), cv2.COLOR_BGR2GRAY).astype(np.float64)


def frame_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs((a - a.mean()) / (a.std() + 1e-6) - (b - b.mean()) / (b.std() + 1e-6))))


def build(out: Path, corpus: Path = CORPUS) -> Dict[str, Any]:
    import cv2

    out.mkdir(parents=True, exist_ok=True)
    video = corpus / LECTURE / "lecture.mp4"
    report: Dict[str, Any] = {"lecture": LECTURE, "approved_av_windows_s": APPROVED_AV_WINDOWS[LECTURE], "protected_interval_s": list(PROTECTED), "files": {}}
    for name in list(CLIPS) + ["board_frame_phone.jpg", "original_diagram.png"]:
        if (out / name).exists():
            (out / name).chmod(0o644)
    # images
    src = cv2.imread(str(corpus / "_derived" / LECTURE / "frames" / BOARD_FRAME))
    if src is None:
        raise SystemExit(f"missing board frame {BOARD_FRAME}")
    h, w = src.shape[:2]
    small = cv2.resize(src, (480, int(round(480 * h / w))), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out / "board_frame_phone.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 70])
    img = np.full((360, 640, 3), 245, np.uint8)
    for k, (col, x) in enumerate([((60, 200, 90), 60), ((40, 150, 255), 200), ((60, 60, 230), 340), ((230, 120, 40), 480)]):
        cv2.rectangle(img, (x, 200), (x + 100, 300), col, -1)
    cv2.arrowedLine(img, (390, 60), (390, 190), (0, 0, 0), 6, tipLength=0.35)
    cv2.imwrite(str(out / "original_diagram.png"), img)
    # clips
    for name, (a, b, kind) in CLIPS.items():
        if not (inside_approved(a, b) and clear_of_protected(a, b)):
            raise SystemExit(f"refused: {name} [{a}, {b}] s is not wholly inside an approved window and clear of the protected interval {PROTECTED}")
        cut(video, a, b, kind, out / name)
        p = probe(out / name)
        info: Dict[str, Any] = {"interval_s": [a, b], "kind": kind, "probe": p, "inside_approved_window": True, "clear_of_protected_interval": True}
        if p["duration_s"] is None or abs(p["duration_s"] - (b - a)) > 0.3:
            raise SystemExit(f"refused: {name} has duration {p['duration_s']} s, expected {b - a} s")
        if not p["audio"] or (kind == "video" and not p["video"]):
            raise SystemExit(f"refused: {name} lacks a stream")
        ref = source_audio(video, a, b)
        m = audio_match(audio_of(out / name), ref)
        info["audio_match_vs_source_decode"] = m
        if m < 0.98:
            raise SystemExit(f"refused: the audio of {name} does not match the source interval (correlation {m})")
        if kind == "video":
            d0 = frame_distance(frame_at(out / name, 0.1), frame_at(video, a + 0.1))
            d1 = frame_distance(frame_at(out / name, b - a - 0.5), frame_at(video, b - 0.5))
            info["first_frame_distance"], info["last_frame_distance"] = round(d0, 3), round(d1, 3)
            if d0 > 0.6 or d1 > 0.6:
                raise SystemExit(f"refused: the frames of {name} do not match the source at its boundaries ({d0:.2f}, {d1:.2f})")
        report["files"][name] = info
    for name in ("board_frame_phone.jpg", "original_diagram.png"):
        report["files"][name] = {"kind": "image", "bytes": (out / name).stat().st_size}
    for name, info in report["files"].items():
        info["sha256"] = sha256(out / name)
        (out / name).chmod(0o444)
    (out / "fixtures.json").write_text(json.dumps(report, indent=1))
    aw = corpus / "approved_av_windows.json"
    aw.write_text(json.dumps({"_source": "restated from the human-approved lecturer-only windows (14:35-15:42 and 15:46-16:40) recorded in bench/mit_questions_draft.json and approved by the project owner; "
                              "the audience interval 942.95-944.62 s is excluded separately (confirmed_exclusions.json)", **APPROVED_AV_WINDOWS}, indent=1))
    report["approved_av_windows_file"] = {"path": str(aw), "sha256": sha256(aw)}
    (out / "fixtures.json").chmod(0o644)
    (out / "fixtures.json").write_text(json.dumps(report, indent=1))
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=CORPUS / "_e2e_inputs")
    a = ap.parse_args(argv)
    rep = build(a.out)
    print(json.dumps({n: {"sha256": i["sha256"][:16], **{k: i[k] for k in ("interval_s", "audio_match_vs_source_decode") if k in i}} for n, i in rep["files"].items()}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
