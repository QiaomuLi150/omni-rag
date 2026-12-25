"""The bounded live compatibility test for the reader models (5 requests, loopback, one at a time, synthetic clip and a real-text prompt only).

Needs the machine owner's authorization (``--authorized-by``); refuses more than 5 requests; reads the target's health first and stops if it is busy; writes a ledger of every request and
reply.  MiniCPM-o (3): joint audio+video clip across the synthetic lecture's 10 s boundary (pitch of the narration tone jumps, the diagram changes), the same with the audio parts
removed, the same with the images removed.  Qwen (2): a packed REAL-TEXT moment prompt (are citations produced and valid?) and three synthetic frames with their transcript.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.lectures import avsync, mvp, reader as rd, synth_course as sc  # noqa: E402
from src.lectures.packer import pack  # noqa: E402

MAX_REQUESTS = 5
QUESTION_AV = ("The sound is a steady tone. Does its pitch go up or down during this excerpt, at which time tag does it change, and what is drawn on the board before and after that time? "
               "Answer in two short sentences and cite time tags like [t=0:10].")


def post(url: str, payload: dict, timeout: float = 240.0) -> dict:
    t0 = time.time()
    r = requests.post(url, json=payload, timeout=timeout)
    body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {"raw": r.text[:500]}
    return {"status": r.status_code, "seconds": round(time.time() - t0, 2), "body": body}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--authorized-by", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--root", type=Path, default=ROOT / "data/lectures/ocw_6006_s2020")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    ledger = []
    used = 0

    def go(name: str, url: str, payload: dict, summary: dict) -> dict:
        nonlocal used
        if used >= MAX_REQUESTS:
            raise SystemExit("request cap reached")
        used += 1
        res = post(url, payload)
        row = {"n": used, "name": name, "url": url, "summary": summary, "authorized_by": a.authorized_by, **res}
        ledger.append(row)
        (a.out / "live_compat_ledger.json").write_text(json.dumps(ledger, indent=1, default=str))
        print(name, res["status"], res["seconds"], str(res["body"])[:300].replace("\n", " "))
        return res

    h = requests.get("http://127.0.0.1:8004/health", timeout=5).json()
    if h.get("busy") or h.get("waiting_requests"):
        print("MiniCPM-o is busy; not sending", file=sys.stderr)
        return 2
    work = Path(tempfile.mkdtemp(prefix="live_"))
    course = sc.build(work / "course")
    clip = avsync.assemble_clip(course / "SYN1" / "lecture.mp4", 6.0, 14.0, work / "av", "SYN1")
    joint = avsync.build_minicpmo_payload(clip, QUESTION_AV, max_tokens=120)
    avsync.verify_payload(joint, clip)
    parts = joint["messages"][0]["content"]
    video_only = {**joint, "messages": [{"role": "user", "content": [p for p in parts if p["type"] != "audio_url"]}]}
    audio_only = {**joint, "messages": [{"role": "user", "content": [p for p in parts if p["type"] != "image_url"]}]}
    for name, payload in (("minicpmo_joint", joint), ("minicpmo_video_only", video_only), ("minicpmo_audio_only", audio_only)):
        n = lambda t: sum(1 for p in payload["messages"][0]["content"] if p["type"] == t)
        r = go(name, "http://127.0.0.1:8004/v1/chat/completions", payload, {"images": n("image_url"), "audio_parts": n("audio_url"), "steps": len(clip.steps), "clip": [clip.t0, clip.t1]})
        if r["status"] != 200:
            print("stopping after a failure", file=sys.stderr)
            return 1
    # Qwen
    models = requests.get("http://127.0.0.1:8003/v1/models", timeout=5).json()["data"][0]["id"]
    pipe, queries, idx = mvp.build_real_text(a.root, a.root / "_e1", work / "idx")
    q = next(t for t in sorted(queries) if "hash" in t.lower())
    res = pipe.retriever.search(q, queries[q], pipe.principal)
    packed = pack(res.assembly)
    prompt = rd.build_prompt(q, packed)
    r1 = go("qwen_text_real_moment", "http://127.0.0.1:8003/v1/chat/completions",
            {"model": models, "messages": [{"role": "user", "content": [{"type": "text", "text": prompt}]}], "max_tokens": 160, "temperature": 0.0},
            {"question": q, "moments": [m["moment_id"] for m in res.evidence], "packed_tokens_estimate": packed.total_tokens})
    if r1["status"] == 200:
        text = r1["body"]["choices"][0]["message"]["content"]
        g = rd.ground(text, res, False, "T")
        ledger[-1]["grounding"] = {"citations": [c["moment_id"] for c in g.citations], "invalid": g.invalid_citations, "grounded": g.grounded, "abstained": g.abstained}
    idx.close()
    fr = avsync.assemble_clip(course / "SYN1" / "lecture.mp4", 10.0, 20.0, work / "av2", "SYN1", step_s=3.0)
    tf = avsync.build_qwen_tf_request([(s.t0, s.frame_path) for s in fr.steps][:3], [(10.0, 20.0, sc.SEGMENTS[1].speech)], "How many slots does the hash table drawn on the board have, and why do the chains stay short?", 160)
    tf.pop("mode")
    tf["model"] = models
    go("qwen_frames_transcript_synthetic", "http://127.0.0.1:8003/v1/chat/completions", tf, {"images": 3})
    (a.out / "live_compat_ledger.json").write_text(json.dumps(ledger, indent=1, default=str))
    print("requests used:", used)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
