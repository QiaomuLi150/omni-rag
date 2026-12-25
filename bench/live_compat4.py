"""The native joint audio-video test with real speech (prepared; NOT run without the service owner's authorization): 6 requests to the deployed MiniCPM-o.

Fixture: ``src.lectures.synth_speech_course`` (a person's recorded sentences; diagrams whose arrow target changes per sentence).  Two questions, each answerable only by combining what is
said with what is shown.  Three conditions per question: **joint** (per-message layout: tag, frame, that second's audio), **audio only**, **video only**.  Pre-registered rule, fixed now:
NATIVE JOINT INFERENCE IS SHOWN iff the joint condition answers BOTH questions correctly and the controls together answer at most 1 of their 4 cells correctly (a control that answers
shows the fixture leaks).  Anything else is "not shown", with the replies.  Scoring is by keywords from ``QUESTIONS`` (answer_all, all must appear).  Temperature 0, one request at a time.
``--dry-run`` runs the whole script against the offline mock (no network) to prove the harness; ``--authorized-by`` is required for the real endpoint.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.lectures import avsync, synth_speech_course as sp  # noqa: E402

MAX_REQUESTS = 6
ENDPOINT = "http://127.0.0.1:8004"


def correct(reply: str, answer_all) -> bool:
    low = reply.lower()
    return all((re.search(r"\b" + re.escape(w) + r"\b", low) if len(w) == 1 else (w in low)) for w in answer_all)


def conditions(clip: avsync.AVClip, question: str) -> Dict[str, Dict[str, Any]]:
    joint = avsync.build_minicpmo_payload(clip, question, max_tokens=120, layout="per_message")
    avsync.verify_payload(joint, clip)
    strip = lambda drop: {**joint, "messages": [{"role": "user", "content": [p for p in m["content"] if p["type"] != drop]} for m in joint["messages"]]}
    return {"joint": joint, "audio_only": strip("image_url"), "video_only": strip("audio_url")}


BOX_COL = {"A": 115, "B": 255, "C": 395, "D": 535}


def verify_sync(course: Path, clip: avsync.AVClip, timeline: Dict[str, Any]) -> Dict[str, Any]:
    """Before any model call: do the steps' audio, frame and tags represent the SAME intervals, whatever the sentence durations are?  Raises ``AVError`` on the first violation.

    Checks: no step was dropped and the steps tile the excerpt without gap or overlap; each audio chunk is exactly its step long and equals the source audio of that interval sample for
    sample (int16 rounding only); each frame equals the source frame at the step's middle and shows the arrow above the box of the segment that middle falls in (the sentence's segment, from
    the timeline built from the actual recording durations); the audio is silent in the half-second pads and active inside the speech of each sentence."""
    import cv2
    import numpy as np

    video = course / sp.LECTURE_ID / "lecture.mp4"
    source = avsync.decode_audio(video)
    segs = timeline["segments"]
    if clip.dropped_steps:
        raise avsync.AVError(f"steps were thinned to fit the budget: {clip.dropped_steps[:3]}")
    for a, b in zip(clip.steps, clip.steps[1:]):
        if abs(a.t1 - b.t0) > 1e-6:
            raise avsync.AVError(f"steps do not tile the excerpt: {a.t1} -> {b.t0}")
    cap = cv2.VideoCapture(str(video))
    speech_rms, pad_rms, frames_ok = [], [], 0
    try:
        for s in clip.steps:
            import wave

            with wave.open(s.audio_path) as w:
                x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
            if abs(len(x) / avsync.SR - (s.t1 - s.t0)) > 0.002:
                raise avsync.AVError(f"audio chunk at {s.t0} is {len(x) / avsync.SR:.3f} s, its step is {s.t1 - s.t0:.3f} s")
            ref = source[int(s.t0 * avsync.SR):int(s.t1 * avsync.SR)]
            n = min(len(ref), len(x))
            if np.abs(ref[:n] - x[:n]).max() > 2e-3:
                raise avsync.AVError(f"audio chunk at {s.t0} differs from the source audio of that interval")
            mid = (s.t0 + s.t1) / 2
            seg = next((g for g in segs if g["t0"] <= mid < g["t1"]), segs[-1])
            cap.set(cv2.CAP_PROP_POS_MSEC, mid * 1000)
            ok, f = cap.read()
            col = BOX_COL[seg["target"]]
            if not ok or f[100:140, col - 25:col + 25].max() < 200:
                raise avsync.AVError(f"the frame at {mid:.2f} does not show the arrow of its sentence's segment ({seg['target']})")
            frames_ok += 1
            rms = float(np.sqrt(np.mean(x ** 2)))
            inside = any(g["speech_t0"] <= s.t0 and s.t1 <= g["speech_t1"] for g in segs)
            outside = all(s.t1 <= g["speech_t0"] or s.t0 >= g["speech_t1"] for g in segs)
            (speech_rms if inside else pad_rms if outside else []).append(rms)
    finally:
        cap.release()
    if speech_rms and pad_rms and not (np.mean(speech_rms) > 5 * np.mean(pad_rms)):
        raise avsync.AVError("audio is not louder inside the speech than in the pads: audio and timeline are not aligned")
    return {"steps": len(clip.steps), "excerpt": [clip.t0, clip.t1], "frames_checked": frames_ok, "speech_steps": len(speech_rms), "pad_steps": len(pad_rms),
            "sentence_intervals": [(g["speech_t0"], g["speech_t1"]) for g in segs], "ok": True}


def run(course: Path, transport: Callable[[Dict[str, Any]], str], authorized_by: str, out: Optional[Path] = None) -> Dict[str, Any]:
    timeline = json.loads((course / "timeline.json").read_text())
    clip = avsync.assemble_clip(course / sp.LECTURE_ID / "lecture.mp4", 0.0, timeline["segments"][-1]["t1"], Path(tempfile.mkdtemp(prefix="live4_")) / "av", sp.LECTURE_ID)
    sync = verify_sync(course, clip, timeline)                       # raises before any request if audio, frames and tags do not represent the same intervals
    if out:
        (out / "live_compat4_sync_check.json").write_text(json.dumps(sync, indent=1))
    ledger: List[Dict[str, Any]] = []
    for q in sp.QUESTIONS:
        for cond, payload in conditions(clip, q["question"]).items():
            if len(ledger) >= MAX_REQUESTS:
                raise SystemExit("request cap reached")
            reply = transport(payload)
            n = lambda t: sum(1 for m in payload["messages"] for p in m["content"] if p["type"] == t)
            ledger.append({"n": len(ledger) + 1, "question": q["id"], "condition": cond, "images": n("image_url"), "audio_parts": n("audio_url"), "reply": reply,
                           "correct": correct(reply, q["answer_all"]), "authorized_by": authorized_by})
            if out:
                (out / "live_compat4_ledger.json").write_text(json.dumps(ledger, indent=1))
    joint_ok = sum(r["correct"] for r in ledger if r["condition"] == "joint")
    controls_ok = sum(r["correct"] for r in ledger if r["condition"] != "joint")
    verdict = {"joint_correct_of_2": joint_ok, "controls_correct_of_4": controls_ok, "NATIVE_JOINT_SHOWN": joint_ok == 2 and controls_ok <= 1, "placeholder_audio": timeline["placeholder_audio"]}
    if timeline["placeholder_audio"]:
        verdict["NATIVE_JOINT_SHOWN"] = False
        verdict["note"] = "placeholder audio (tones): a code check only; no conclusion about the model"
    return {"verdict": verdict, "ledger": ledger}


def main(argv=None) -> int:
    import requests

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--course", type=Path, required=True, help="a folder built by synth_speech_course.build")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--authorized-by", default="")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    if a.dry_run:
        mock = avsync.MockMiniCPMo(require_both=False)
        transport = lambda payload: mock.post(payload)["choices"][0]["message"]["content"]
        who = "dry-run"
    else:
        if not a.authorized_by.strip():
            print("refused: --authorized-by NAME is required for the real endpoint", file=sys.stderr)
            return 2
        h = requests.get(f"{ENDPOINT}/health", timeout=5).json()
        if h.get("busy") or h.get("waiting_requests"):
            print("MiniCPM-o busy; not sending", file=sys.stderr)
            return 2

        def transport(payload):
            r = requests.post(f"{ENDPOINT}/v1/chat/completions", json=payload, timeout=240)
            if r.status_code != 200:
                raise SystemExit(f"HTTP {r.status_code}: {r.text[:200]}")
            return r.json()["choices"][0]["message"]["content"]
        who = a.authorized_by
    res = run(a.course, transport, who, a.out)
    (a.out / "live_compat4_verdict.json").write_text(json.dumps(res["verdict"], indent=1))
    print(json.dumps(res["verdict"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
