#!/usr/bin/env python3
"""A nine-request demonstration of the prototype API, with media generated on the spot.

    python scripts/demo.py assets DIR [--speech RECORDINGS]
    python scripts/demo.py run DIR [--base-url URL] [--record FILE] [--gpu UUID --min-free-gib N]

``assets`` writes five small corpora and three attachments into DIR.  Speech cannot be generated here:
--speech names a folder with your own recordings of the sentences in SPEECH, saved under those file names.
Without it the speech case is reported as not run.

``run`` uploads the corpora to a running ``api.prototype_main`` and sends the requests the page sends.  It checks
what can be checked without judging an answer: the status of the reply, what was cited, what media was sent,
and the refusals.  It does not check that an answer is right.  Keys are read from PROTOTYPE_API_KEY and, if the
gateway has its own, SEARCH_API_KEY.  With --gpu, it stops before any request that finds less than
--min-free-gib free on that card.  Every build creates a new corpus; nothing is replaced or removed.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import urllib.error
import urllib.request
import wave
from pathlib import Path

SPEECH = {"dock.wav": "The loading dock closes at six in the evening.",
          "exit.wav": "The emergency exit is behind the cafeteria.",
          "visitors.wav": "Visitors must sign in at the front desk."}
TEXT = {"maintenance.md": "# Maintenance\n\nPump P-7 is serviced every 90 days by the site team.\n\n"
                          "Pump P-9 is serviced every 30 days by the vendor.\n",
        "site.md": "# Site notes\n\nForklifts are charged in bay 4.\n\nThe first aid box is next to the north stairs.\n"}
PAGES = [["NOTICE 1", "Cold store B must be kept", "below 4 degrees Celsius."],
         ["NOTICE 2", "Visitor parking is on level 2", "of the east garage."]]
RATE = 16_000
# The demonstration video: what the sign shows and for how long, in seconds.  Red from 80 to 100 s.
SCENES = [("GATE OPEN", (0, 140, 0), 80), ("GATE CLOSED", (190, 0, 0), 20), ("GATE OPEN", (0, 140, 0), 20)]
RED = (80.0, 100.0)
CORPORA = {"handbook": "text", "notices": "pages", "sounds": "audio", "talks": "audio", "gate": "video"}

# id, question, corpus, attachments, what the reply has to show
CASES = [
    ("text", "How often is pump P-7 serviced?", "handbook", {}, {"status": ["ANSWERED"], "source": "maintenance.md"}),
    ("page", "What temperature must cold store B be kept below?", "notices", {},
     {"status": ["ANSWERED"], "source": "notices.pdf", "page": 1}),
    ("sound", "Which recording has an alarm beeping, and what is heard in it?", "sounds", {},
     {"status": ["ANSWERED"], "media": "AUDIO_SEGMENT", "source": "alarm.wav", "timed": True}),
    ("speech", "When does the loading dock close?", "talks", {},
     {"status": ["ANSWERED"], "source": "dock.wav", "timed": True}),
    ("video", "What does the sign say while the screen is red?", "gate", {},
     {"status": ["ANSWERED"], "media": "VIDEO_EXCERPT", "source": "gate.mp4", "timed": True, "overlaps": RED}),
    ("text+image", "How often is the pump named on this label serviced?", "handbook", {"image": "pump_label.png"},
     {"status": ["ANSWERED"], "source": "maintenance.md"}),
    ("no evidence", "What is on the staff restaurant menu on Friday?", "notices", {},
     {"status": ["INSUFFICIENT_EVIDENCE", "MODEL_ABSTAINED"], "uncited": True}),
    ("invalid attachment", "What is in this picture?", None, {"image": "not_an_image.png"}, {"refused": True}),
    ("unsupported: audio with video", "Do these show the same event?", None,
     {"audio": "alarm.wav", "video": "gate.mp4"}, {"status": ["REQUEST_FAILED"], "uncited": True}),
]
MIME = {".png": "image/png", ".wav": "audio/wav", ".mp4": "video/mp4"}


# ------------------------------------------------------------------ synthetic media
def _picture(lines, size, fill="white", ink="black"):
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", size, fill)
    draw, font = ImageDraw.Draw(image), ImageFont.load_default(size=size[0] // 18)
    for number, line in enumerate(lines):
        draw.text((size[0] // 12, size[1] // 5 + number * size[0] // 10), line, fill=ink, font=font)
    return image


def _wav(path: Path, samples) -> None:
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(RATE)
        out.writeframes(struct.pack(f"<{len(samples)}h", *(int(12000 * value) for value in samples)))


def _sounds(folder: Path) -> None:
    seconds = [n / RATE for n in range(6 * RATE)]
    _wav(folder / "alarm.wav", [math.sin(2 * math.pi * 880 * t) if t % 0.6 < 0.4 else 0.0 for t in seconds])
    _wav(folder / "hum.wav", [0.7 * math.sin(2 * math.pi * 120 * t) + 0.3 * math.sin(2 * math.pi * 240 * t)
                              for t in seconds])
    _wav(folder / "chime.wav", [math.sin(2 * math.pi * (660 if t % 2 < 1 else 523) * t) * math.exp(-3 * (t % 1))
                                for t in seconds])


def _video(path: Path) -> None:
    """Two minutes without sound: a green sign, red for twenty seconds in the second half (SCENES)."""
    import av

    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=4)
        stream.width, stream.height, stream.pix_fmt = 640, 360, "yuv420p"
        for words, colour, seconds in SCENES:
            picture = _picture([words], (640, 360), fill=colour, ink="white")
            for _ in range(seconds * 4):
                container.mux(stream.encode(av.VideoFrame.from_image(picture)))
        container.mux(stream.encode())


def make_assets(out: Path, speech: Path | None) -> None:
    for name in [*CORPORA, "attachments"]:
        (out / name).mkdir(parents=True, exist_ok=True)
    for name, text in TEXT.items():
        (out / "handbook" / name).write_text(text, encoding="utf-8")
    pages = [_picture(lines, (1240, 1754)) for lines in PAGES]
    pages[0].save(out / "notices" / "notices.pdf", save_all=True, append_images=pages[1:], resolution=150)
    _sounds(out / "sounds")
    _video(out / "gate" / "gate.mp4")
    _picture(["PUMP P-7"], (640, 320)).save(out / "attachments" / "pump_label.png")
    (out / "attachments" / "not_an_image.png").write_text("This is a text file, not a picture.\n", encoding="utf-8")
    shutil.copy(out / "sounds" / "alarm.wav", out / "attachments" / "alarm.wav")
    shutil.copy(out / "gate" / "gate.mp4", out / "attachments" / "gate.mp4")
    if speech:
        missing = [name for name in SPEECH if not (speech / name).is_file()]
        if missing:
            sys.exit(f"{speech}: missing recording(s) {', '.join(missing)}")
        for name in SPEECH:
            shutil.copy(speech / name, out / "talks" / name)
    print(f"assets written to {out}")
    if not speech:
        print("speech case will not run; record these and pass --speech:")
        for name, sentence in SPEECH.items():
            print(f"  {name}: {sentence}")


# ------------------------------------------------------------------ requests
def _call(url: str, body=None, timeout: float = 600.0):
    headers = {"Content-Type": "application/json", "X-Prototype-API-Key": os.environ.get("PROTOTYPE_API_KEY", "")}
    if os.environ.get("SEARCH_API_KEY"):
        headers["X-API-Key"] = os.environ["SEARCH_API_KEY"]
    request = urllib.request.Request(url, data=json.dumps(body).encode() if body else None, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as reply:
            return reply.status, json.loads(reply.read())
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        try:
            return exc.code, json.loads(raw)
        except ValueError:
            return exc.code, {"message": raw[:200].decode("utf-8", "replace")}


def _require_memory(gpu: str | None, minimum: float) -> None:
    if not gpu:
        return
    out = subprocess.run(["nvidia-smi", "-i", gpu, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout
    free = float(out.strip().splitlines()[0]) / 1024
    if free < minimum:
        sys.exit(f"STOP: {free:.1f} GiB free on {gpu}, {minimum:.1f} GiB required. No further request is sent.")


def _upload(base: str, folder: Path, label: str, kind: str):
    files = [{"filename": path.name, "content_base64": base64.b64encode(path.read_bytes()).decode()}
             for path in sorted(folder.iterdir())]
    body = {"name": label, "kind": kind, "description": "generated demonstration data", "elements": False,
            "files": files}
    if kind in ("audio", "video"):
        body["media_rights"] = {"rights_status": "cleared", "licence_key": "OWNED",
                                "basis": "generated or recorded by the person running the demonstration"}
    status, reply = _call(f"{base}/prototype/corpora", body, timeout=1800)
    if status != 200:
        sys.exit(f"upload of {label} failed: HTTP {status} {reply.get('detail') or reply.get('message')}")
    return reply


def judge(expected: dict, status: int, reply: dict) -> list[str]:
    """What the reply did not show of ``expected``; empty when it showed all of it."""
    if expected.get("refused"):
        # A bad attachment is refused either as an HTTP error or as a failed reply; no model may have been called.
        if status in (400, 413, 415, 422) and reply.get("error_code"):
            return []
        called = (reply.get("usage") or {}).get("model_calls")
        if status == 200 and reply.get("outcome_class") == "REQUEST_FAILED" and not reply.get("citations") \
                and called == 0:
            return []
        return [f"not refused: HTTP {status} {reply.get('outcome_class')}, model calls {called}"]
    if status != 200:
        return [f"HTTP {status} {reply.get('error_code') or reply.get('message')}"]
    failed = []
    if reply.get("outcome_class") not in expected["status"]:
        failed.append(f"status {reply.get('outcome_class')}, expected {' or '.join(expected['status'])}")
    citations = reply.get("citations") or []
    if expected.get("uncited") and citations:
        failed.append(f"{len(citations)} citation(s) on a reply that is not an answer")
    telemetry = reply.get("telemetry") or {}
    if expected.get("media") and telemetry.get("media_representation") != expected["media"]:
        failed.append(f"media sent: {telemetry.get('media_representation')}, expected {expected['media']}")
    if expected.get("source"):
        cited = [c for c in citations if c.get("source_name") == expected["source"]]
        if not cited:
            failed.append(f"no citation of {expected['source']}")
        elif expected.get("page") is not None and all(c.get("page") != expected["page"] for c in cited):
            failed.append(f"page {expected['page']} is not cited")
        elif expected.get("timed") and all(c.get("start_timestamp") is None for c in cited):
            failed.append("the citation has no time range")
        elif expected.get("overlaps"):
            first, last = expected["overlaps"]
            if not any(c.get("start_timestamp") is not None and c["start_timestamp"] < last
                       and c["end_timestamp"] > first for c in cited):
                failed.append(f"no cited range overlaps {first:.0f}-{last:.0f} s")
    return failed


def run(folder: Path, base: str, record: Path | None, gpu: str | None, minimum: float) -> int:
    base = base.rstrip("/")
    scopes, records = {}, []
    for label, kind in CORPORA.items():
        if not any((folder / label).iterdir()):
            continue
        _require_memory(gpu, minimum)
        built = _upload(base, folder / label, label, kind)
        scopes[label] = built["scope"]
        speech = built.get("transcripts") or {}
        print(f"built {label}: {built.get('items')} items"
              + (f", {speech.get('passages', 0)} speech passages" if kind in ("audio", "video") else ""))
    failures = 0
    for name, query, corpus, attachments, expected in CASES:
        if corpus and corpus not in scopes:
            print(f"\n[{name}] NOT RUN: no {corpus} corpus")
            records.append({"case": name, "result": "NOT_RUN"})
            continue
        options = {"include_evidence": True, "include_trace": True}
        if corpus and CORPORA[corpus] == "audio":
            options["prefer_retrieved_audio_for_reader"] = True
        body = {"query": query, "request_options": options}
        if corpus:
            body["corpus_scope"] = scopes[corpus]
        for kind, filename in attachments.items():
            path = folder / "attachments" / filename
            body[kind] = f"data:{MIME[path.suffix]};base64,{base64.b64encode(path.read_bytes()).decode()}"
        _require_memory(gpu, minimum)
        status, reply = _call(f"{base}/v1/search", body, timeout=180)
        failed = judge(expected, status, reply)
        failures += bool(failed)
        print(f"\n[{name}] {'PASS' if not failed else 'FAIL: ' + '; '.join(failed)}")
        print(f"  question: {query}")
        if status != 200:
            print(f"  refused: HTTP {status} {reply.get('error_code')}: {reply.get('message')}")
        else:
            telemetry = reply.get("telemetry") or {}
            print(f"  status:   {reply.get('outcome_class')}  route {reply.get('route')}")
            print(f"  answer:   {str(reply.get('answer'))[:200]}")
            for citation in reply.get("citations") or []:
                start, end = citation.get("start_timestamp"), citation.get("end_timestamp")
                where = f" page {citation['page']}" if citation.get("page") is not None else ""
                where += f" {start:.1f}-{end:.1f} s" if start is not None and end is not None else ""
                print(f"  cites:    {citation.get('source_name')}{where}")
            if telemetry.get("media_representation"):
                print(f"  sent:     {telemetry['media_representation']}")
            if telemetry.get("reader_speech_passage_count"):
                print(f"  speech:   {telemetry['reader_speech_passage_count']} transcript passage(s) sent as text")
            if reply.get("degradations"):
                print(f"  degraded: {', '.join(reply['degradations'])}")
        records.append({"case": name, "result": "FAIL" if failed else "PASS", "failed": failed,
                        "http_status": status, "reply": reply})
    ran = [row for row in records if row["result"] != "NOT_RUN"]
    print(f"\n{len(ran) - failures}/{len(ran)} cases showed what was expected; "
          f"{len(records) - len(ran)} not run. Answers were not judged.")
    if record:
        record.write_text(json.dumps({"base_url": base, "scopes": scopes, "cases": records}, indent=1),
                          encoding="utf-8")
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    assets = sub.add_parser("assets")
    assets.add_argument("folder", type=Path)
    assets.add_argument("--speech", type=Path)
    live = sub.add_parser("run")
    live.add_argument("folder", type=Path)
    live.add_argument("--base-url", default="http://127.0.0.1:8005")
    live.add_argument("--record", type=Path)
    live.add_argument("--gpu", help="UUID of the card the media model is on")
    live.add_argument("--min-free-gib", type=float, default=8.0)
    args = parser.parse_args()
    if args.command == "assets":
        make_assets(args.folder, args.speech)
        return 0
    return run(args.folder, args.base_url, args.record, args.gpu, args.min_free_gib)


if __name__ == "__main__":
    sys.exit(main())
