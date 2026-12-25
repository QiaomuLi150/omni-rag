"""A short original video with **real spoken sentences** (recorded by a person) and diagrams whose changes are timed to the speech: the fixture for the native joint audio-video test.

No text-to-speech engine and no rights-clear speech corpus is available offline, and no model may be pulled, so the speech has to be **recorded by a person** (the project owner, or anyone
who agrees to release the recording): four sentences, one file each (``s1`` .. ``s4``, any audio format).  ``python -m src.lectures.synth_speech_course script`` prints what to say.
``build`` then makes the video: four segments, one per sentence, whose length is that of the recording (plus half a second either side); in each segment the same four coloured boxes A to D are
drawn and an **arrow points at one of them**, a different one per segment, with no text that names the sentence.  The answer to either question below therefore needs BOTH the speech
(which sentence, hence which segment) and the picture (where the arrow points); neither the audio alone nor the video alone nor the captions alone contains it:

* Q1: "Which box was the arrow pointing at while the speaker talked about caching, and what colour is that box?"  ->  A, green
* Q2: "What did the speaker say while the arrow pointed at the blue box?"  ->  the sentence about the queue and bursts

``timeline.json`` is the ground truth (segment times, the sentence, the target box).  Generated and recorded material is original; nothing here is MIT material.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

SENTENCES = (
    "First, the bottleneck of this pipeline is its slowest stage.",
    "Second, caching removes repeated work for the same input.",
    "Third, the queue absorbs bursts so that no request is dropped.",
    "Finally, the monitor reports the latency every second.",
)
TARGETS = ("C", "A", "D", "B")                         # the box the arrow points at, per segment
BOXES = {"A": ("green", (60, 200, 90)), "B": ("orange", (40, 150, 255)), "C": ("red", (60, 60, 230)), "D": ("blue", (230, 120, 40))}   # BGR
QUESTIONS = (
    {"id": "q1", "question": "Which box was the arrow pointing at while the speaker talked about caching, and what colour is that box?", "answer_all": ("a", "green")},
    {"id": "q2", "question": "What did the speaker say while the arrow pointed at the blue box?", "answer_all": ("queue", "burst")},
)
SR = 16000
PAD_S = 0.5
FPS = 10
SIZE = (640, 360)
LECTURE_ID = "SPK1"
COURSE_ID = "synspeech"


def load_audio(path: Path) -> np.ndarray:
    import av

    out: List[np.ndarray] = []
    with av.open(str(path)) as c:
        s = next((x for x in c.streams if x.type == "audio"), None)
        if s is None:
            raise ValueError(f"{path} has no audio")
        rs = av.AudioResampler(format="s16", layout="mono", rate=SR)
        for fr in c.decode(s):
            for r in rs.resample(fr):
                out.append(r.to_ndarray().reshape(-1))
    return np.concatenate(out).astype(np.float32) / 32768.0


def find_recordings(audio_dir: Path) -> List[Path]:
    found = []
    for k in range(1, len(SENTENCES) + 1):
        hits = sorted(p for p in Path(audio_dir).glob(f"s{k}.*") if p.suffix.lower() in (".wav", ".m4a", ".mp3", ".ogg", ".flac", ".aac", ".webm", ".mp4", ".aiff", ".aif", ".caf"))
        if not hits:
            raise FileNotFoundError(f"missing recording s{k} (sentence: {SENTENCES[k - 1]!r}) in {audio_dir}")
        found.append(hits[0])
    return found


def check_recordings(audio_dir: Path) -> Dict[str, Any]:
    """Is each of the four files usable?  Decodable, 2 to 10 s, audible, not clipped, and speech-like (its loudness varies from syllable to syllable; a steady tone does not)."""
    rows, ok = [], True
    for k in range(1, len(SENTENCES) + 1):
        row: Dict[str, Any] = {"file": f"s{k}", "sentence": SENTENCES[k - 1]}
        try:
            path = find_recordings(audio_dir)[k - 1]
            x = load_audio(path)
            d = len(x) / SR
            frames = np.array([np.sqrt(np.mean(x[i:i + 800] ** 2) + 1e-12) for i in range(0, len(x) - 800, 800)])
            level = float(20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-9))
            variation = float(np.std(frames) / (np.mean(frames) + 1e-9))
            row.update({"path": str(path), "seconds": round(d, 2), "level_dbfs": round(level, 1), "clipped_share": round(float(np.mean(np.abs(x) > 0.99)), 4), "loudness_variation": round(variation, 2)})
            problems = [m for m, bad in (("shorter than 2 s", d < 2), ("longer than 10 s", d > 10), ("too quiet (below -45 dBFS)", level < -45), ("clipped", row["clipped_share"] > 0.01),
                                         ("not speech-like (steady)", variation < 0.3)) if bad]
            row["problems"] = problems
        except Exception as exc:
            row["problems"] = [f"{type(exc).__name__}: {exc}"]
        ok &= not row["problems"]
        rows.append(row)
    return {"ok": ok, "files": rows}


def draw(target: str, t_in_seg: float, seg_len: float):
    import cv2

    img = np.full((SIZE[1], SIZE[0], 3), (46, 46, 46), np.uint8)
    cv2.putText(img, "Request pipeline", (24, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (235, 235, 225), 2)
    centres = {}
    for i, (name, (_, bgr)) in enumerate(BOXES.items()):
        x = 60 + i * 140
        cv2.rectangle(img, (x, 150), (x + 110, 250), bgr, -1)
        cv2.putText(img, name, (x + 38, 212), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3)
        centres[name] = (x + 55, 150)
    cx, cy = centres[target]
    cv2.arrowedLine(img, (cx, 80 + int(6 * np.sin(t_in_seg * 3))), (cx, cy - 6), (255, 255, 255), 4, tipLength=0.35)
    return img


def build(root: Path, audio_dir: Path, placeholder: bool = False, source: str = "recorded by a person") -> Dict[str, Any]:
    """Write ``<root>/SPK1/{lecture.mp4, captions.vtt, notes.pdf}``, the manifest and the ingestion, and ``timeline.json``; returns the timeline."""
    import av
    import pymupdf

    from src.lectures import synth_course as sc
    from src.lectures.ingest_cpu import IngestConfig, ingest

    root = Path(root)
    lec = root / LECTURE_ID
    lec.mkdir(parents=True, exist_ok=True)
    clips = [load_audio(p) for p in find_recordings(audio_dir)]
    t, segments, audio = 0.0, [], []
    for k, c in enumerate(clips):
        n = int((len(c) / SR + 2 * PAD_S) * SR)
        seg = np.zeros(n, np.float32)
        seg[int(PAD_S * SR):int(PAD_S * SR) + len(c)] = c
        audio.append(seg)
        segments.append({"sentence": SENTENCES[k], "target": TARGETS[k], "colour": BOXES[TARGETS[k]][0], "t0": round(t, 3), "t1": round(t + n / SR, 3),
                         "speech_t0": round(t + PAD_S, 3), "speech_t1": round(t + PAD_S + len(c) / SR, 3)})
        t += n / SR
    audio_all = np.concatenate(audio)
    with av.open(str(lec / "lecture.mp4"), "w") as out:
        v = out.add_stream("mpeg4", rate=FPS)
        v.width, v.height, v.pix_fmt = SIZE[0], SIZE[1], "yuv420p"
        a = out.add_stream("aac", rate=SR)
        a.layout = "mono"
        total = int(len(audio_all) / SR * FPS)
        for n in range(total):
            tt = n / FPS
            seg = next(s for s in segments if s["t0"] <= tt < s["t1"] + 1e-6) if tt < segments[-1]["t1"] else segments[-1]
            f = av.VideoFrame.from_ndarray(draw(seg["target"], tt - seg["t0"], seg["t1"] - seg["t0"]), format="bgr24")
            f.pts = n
            for p in v.encode(f):
                out.mux(p)
        for p in v.encode():
            out.mux(p)
        pcm = (np.clip(audio_all, -1, 1) * 32767).astype(np.int16)
        for s0 in range(0, len(pcm), 1024):
            af = av.AudioFrame.from_ndarray(pcm[s0:s0 + 1024].reshape(1, -1), format="s16", layout="mono")
            af.sample_rate, af.pts = SR, s0
            for p in a.encode(af):
                out.mux(p)
        for p in a.encode():
            out.mux(p)
    lines = ["WEBVTT", ""]
    ts = lambda x: f"00:{int(x) // 60:02d}:{int(x) % 60:02d}.{int((x % 1) * 1000):03d}"
    for s in segments:
        lines += [f"{ts(s['speech_t0'])} --> {ts(s['speech_t1'])}", s["sentence"], ""]
    (lec / "captions.vtt").write_text("\n".join(lines))
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 70), "Lecture", fontsize=12, fontname="helv")
    y = 110
    for size, bold, text in [(18, True, "Lecture P1: Request pipelines")] + [x for title, body in (("Pipeline", "A request pipeline has stages; the slowest stage limits throughput."), ("Caching", "A cache stores results to avoid repeated work."))
                                                                          for x in ((14, True, title), (12, False, body), (12, False, body + " Terms: stage, cache, queue, monitor."))]:
        page.insert_text((72, y), text, fontsize=size, fontname="hebo" if bold else "helv")
        y += size * 1.8
    doc.save(str(lec / "notes.pdf"))
    doc.close()
    sc.register(root, LECTURE_ID, COURSE_ID, "Synthetic speech lecture P1")
    ingest(root, cfg=IngestConfig(window_target_s=2.0, window_max_s=6.0, window_overlap_s=0.0, keyframe_interval_s=2.0, keyframe_dedupe_bits=0, keyframe_max_per_minute=60.0))     # one window per sentence, a frame every 2 s
    timeline = {"lecture_id": LECTURE_ID, "placeholder_audio": placeholder, "segments": segments, "questions": list(QUESTIONS),
                "speech_source": source, "note": "placeholder_audio=true means tones stand in for the recordings: a test of the code only, not of the model" if placeholder else f"audio: {source}"}
    (root / "timeline.json").write_text(json.dumps(timeline, indent=1))
    return timeline


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["script", "check", "build"])
    ap.add_argument("--audio-dir", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--source", default="recorded by a person", help="what the audio is, recorded in timeline.json (e.g. 'macOS say text-to-speech')")
    a = ap.parse_args(argv)
    if a.command == "script":
        print("Record each sentence as its own short file (phone voice memo is fine), clear and unhurried, one take each, and name the files s1, s2, s3, s4 (any audio format):\n")
        for k, s in enumerate(SENTENCES, 1):
            print(f"  s{k}: {s}")
        print("\nBy recording them you release the recordings for this project's tests.\nUpload: drag the four files into the folder  core_system/data/lectures/_speech_recordings/  in the VS Code explorer (create it if it is missing), then tell me. I run the check below and build the video.\n  python -m src.lectures.synth_speech_course check --audio-dir data/lectures/_speech_recordings")
        return 0
    if a.command == "check":
        rep = check_recordings(a.audio_dir)
        print(json.dumps(rep, indent=1))
        return 0 if rep["ok"] else 1
    tl = build(a.out, a.audio_dir, source=a.source)
    print(json.dumps(tl["segments"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
