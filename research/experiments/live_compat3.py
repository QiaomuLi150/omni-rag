"""Third bounded live test (12 requests, MiniCPM-o only, synthetic clips): is the model's use of contiguous audio real and correct?

Pre-registered before any request is sent.  Four 8 s clips of the synthetic lecture: RISE_10 (6-14 s, pitch 300 -> 450 Hz at 10 s), FALL_10 (the same audio with its halves swapped:
450 -> 300 at 10 s), RISE_20 (16-24 s, 450 -> 600 Hz at 20 s), FALL_20.  Frames are always the true frames of the clip.  Each clip is asked the same question in three conditions:
joint (frames + audio), video-only (frames), audio-only (audio).  12 requests, temperature 0.
Scoring (regexes on the reply, written below): ``direction`` right (up/down as the audio goes) and ``time`` right (a tag within 1 s of the change); ``picture`` right (names the diagram
before and after).  AUDIO USED if the joint condition has direction and time right on >= 3 of 4 clips and video-only on <= 1 of 4; PICTURE USED if the joint condition names both diagrams on
>= 3 of 4 clips.  Anything else is reported as not shown.  One sample per cell: a pass is evidence, not proof.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.experiments.live_compat import QUESTION_AV, post  # noqa: E402
from research.experiments.live_compat2 import contiguous_payload  # noqa: E402
from src.lectures import avsync, synth_course as sc  # noqa: E402

MAX_REQUESTS = 12
UP = re.compile(r"\b(up|rises?|rising|higher|increas\w+|goes up)\b", re.I)
DOWN = re.compile(r"\b(down|falls?|falling|lower|decreas\w+|drops?)\b", re.I)
NAMES = {0: ("tree",), 1: ("hash",), 2: ("merge", "array", "level")}
CLIPS = {"RISE_10": (6.0, 10.0, "up", 0, 1), "FALL_10": (6.0, 10.0, "down", 0, 1), "RISE_20": (16.0, 20.0, "up", 1, 2), "FALL_20": (16.0, 20.0, "down", 1, 2)}


def score(reply: str, direction: str, change_t: float, before: int, after: int) -> dict:
    up, down = bool(UP.search(reply)), bool(DOWN.search(reply))
    got = "up" if up and not down else "down" if down and not up else None
    times = [int(m.group(1)) * 60 + int(m.group(2)) for m in re.finditer(r"\[t=(\d+):(\d{2})", reply)]
    low = reply.lower()
    return {"direction_right": got == direction and "no change" not in low and "remains constant" not in low and "does not change" not in low,
            "time_right": any(abs(t - change_t) <= 1 for t in times),
            "picture_right": any(w in low for w in NAMES[before]) and any(w in low for w in NAMES[after])}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--authorized-by", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    h = requests.get("http://127.0.0.1:8004/health", timeout=5).json()
    if h.get("busy") or h.get("waiting_requests"):
        print("MiniCPM-o busy; not sending", file=sys.stderr)
        return 2
    work = Path(tempfile.mkdtemp(prefix="live3_"))
    course = sc.build(work / "course")
    full = avsync.decode_audio(course / "SYN1" / "lecture.mp4")
    ledger, used = [], 0
    for name, (t0, change, direction, before, after) in CLIPS.items():
        clip = avsync.assemble_clip(course / "SYN1" / "lecture.mp4", t0, t0 + 8.0, work / name, "SYN1")
        audio = full[int(t0 * sc.SR):int((t0 + 8.0) * sc.SR)].copy()
        if direction == "down":
            audio = np.concatenate([audio[len(audio) // 2:], audio[:len(audio) // 2]])
        wav = (work / f"{name}.wav").resolve()
        avsync.write_wav(wav, audio)
        for cond in ("joint", "video_only", "audio_only"):
            if used >= MAX_REQUESTS:
                raise SystemExit("request cap reached")
            payload = contiguous_payload(clip, wav, with_audio=cond != "video_only")
            if cond == "audio_only":
                payload["messages"][0]["content"] = [p for p in payload["messages"][0]["content"] if p["type"] != "image_url" and not (p["type"] == "text" and p["text"].startswith("[t="))]
            used += 1
            res = post("http://127.0.0.1:8004/v1/chat/completions", payload)
            reply = res["body"]["choices"][0]["message"]["content"] if res["status"] == 200 else ""
            row = {"n": used, "clip": name, "condition": cond, "truth": {"direction": direction, "change_t": change}, "status": res["status"], "seconds": res["seconds"], "reply": reply,
                   "authorized_by": a.authorized_by, "score": score(reply, direction, change, before, after) if reply else None}
            ledger.append(row)
            (a.out / "live_compat3_ledger.json").write_text(json.dumps(ledger, indent=1))
            print(used, name, cond, res["status"], res["seconds"], row["score"])
            if res["status"] != 200:
                return 1
    cell = lambda cond, key: sum(1 for r in ledger if r["condition"] == cond and r["score"] and r["score"][key])
    audio_ok = lambda cond: sum(1 for r in ledger if r["condition"] == cond and r["score"] and r["score"]["direction_right"] and r["score"]["time_right"])
    verdict = {"joint_audio_correct": audio_ok("joint"), "video_only_audio_correct": audio_ok("video_only"), "audio_only_audio_correct": audio_ok("audio_only"),
               "joint_picture_right": cell("joint", "picture_right"), "video_only_picture_right": cell("video_only", "picture_right")}
    verdict["AUDIO_USED"] = verdict["joint_audio_correct"] >= 3 and verdict["video_only_audio_correct"] <= 1
    verdict["PICTURE_USED"] = verdict["joint_picture_right"] >= 3
    (a.out / "live_compat3_verdict.json").write_text(json.dumps(verdict, indent=1))
    print(verdict)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
