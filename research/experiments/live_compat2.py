"""Second bounded live test (3 requests): MiniCPM-o with one contiguous audio clip plus the frames (joint and a video-only control), and a Qwen citation check with a real question.
Same rules as ``live_compat.py``: owner authorization, loopback, one at a time, cap 3, health first, ledger."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
import wave
from pathlib import Path

import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.experiments.live_compat import QUESTION_AV, post  # noqa: E402
from src.lectures import avsync, mvp, reader as rd, synth_course as sc  # noqa: E402
from src.lectures.packer import pack  # noqa: E402

MAX_REQUESTS = 3


def contiguous_payload(clip: avsync.AVClip, wav: Path, with_audio: bool) -> dict:
    parts = [{"type": "text", "text": "You are given frames of a lecture excerpt, each with its time, and then the sound of the whole excerpt. Use both the pictures and the sound."}]
    for s in clip.steps:
        parts += [{"type": "text", "text": f"[t={avsync.clock(s.t0)}]"}, {"type": "image_url", "image_url": {"url": avsync._data_uri(s.frame_path)}}]
    if with_audio:
        parts += [{"type": "text", "text": f"Sound of the excerpt from [t={avsync.clock(clip.t0)}] to [t={avsync.clock(clip.t1)}]:"}, {"type": "audio_url", "audio_url": {"url": str(wav)}}]
    parts.append({"type": "text", "text": QUESTION_AV})
    return {"messages": [{"role": "user", "content": parts}], "max_tokens": 120, "temperature": 0.0}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--authorized-by", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--root", type=Path, default=ROOT / "data/lectures/ocw_6006_s2020")
    a = ap.parse_args(argv)
    ledger, used = [], 0

    def go(name, url, payload, summary):
        nonlocal used
        if used >= MAX_REQUESTS:
            raise SystemExit("request cap reached")
        used += 1
        res = post(url, payload)
        ledger.append({"n": used, "name": name, "url": url, "summary": summary, "authorized_by": a.authorized_by, **res})
        (a.out / "live_compat2_ledger.json").write_text(json.dumps(ledger, indent=1, default=str))
        print(name, res["status"], res["seconds"], str(res["body"])[:250].replace("\n", " "))
        return res

    h = requests.get("http://127.0.0.1:8004/health", timeout=5).json()
    if h.get("busy") or h.get("waiting_requests"):
        print("MiniCPM-o busy; not sending", file=sys.stderr)
        return 2
    work = Path(tempfile.mkdtemp(prefix="live2_"))
    course = sc.build(work / "course")
    clip = avsync.assemble_clip(course / "SYN1" / "lecture.mp4", 6.0, 14.0, work / "av", "SYN1")
    audio = avsync.decode_audio(course / "SYN1" / "lecture.mp4")[int(6 * sc.SR):int(14 * sc.SR)]
    wav = (work / "clip_audio.wav").resolve()
    avsync.write_wav(wav, audio)
    for name, with_audio in (("minicpmo_contiguous_joint", True), ("minicpmo_contiguous_video_only", False)):
        r = go(name, "http://127.0.0.1:8004/v1/chat/completions", contiguous_payload(clip, wav, with_audio), {"images": len(clip.steps), "audio": with_audio, "audio_seconds": 8})
        if r["status"] != 200:
            return 1
    model = requests.get("http://127.0.0.1:8003/v1/models", timeout=5).json()["data"][0]["id"]
    pipe, queries, idx = mvp.build_real_text(a.root, a.root / "_e1", work / "idx")
    q = next(t for t in sorted(queries) if "hash" in t.lower())
    res = pipe.retriever.search(q, queries[q], pipe.principal)
    packed = pack(res.assembly)
    question = "What property does a universal family of hash functions have, according to the lecture?"
    r = go("qwen_text_real_question", "http://127.0.0.1:8003/v1/chat/completions",
           {"model": model, "messages": [{"role": "user", "content": [{"type": "text", "text": rd.build_prompt(question, packed)}]}], "max_tokens": 160, "temperature": 0.0},
           {"retrieval_query": q, "question": question, "moments": [m["moment_id"] for m in res.evidence]})
    if r["status"] == 200:
        g = rd.ground(r["body"]["choices"][0]["message"]["content"], res, False, "T")
        ledger[-1]["grounding"] = {"citations": [c["moment_id"] for c in g.citations], "invalid": g.invalid_citations, "grounded": g.grounded, "abstained": g.abstained, "uncited": g.uncited_sentences}
    idx.close()
    (a.out / "live_compat2_ledger.json").write_text(json.dumps(ledger, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
