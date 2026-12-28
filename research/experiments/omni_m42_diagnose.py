"""M4.2 Part A: where did the visual fact go wrong in the M4.1 three-fact runs?  Model-free: the recorded observer text and final answers of the M4.1 real runs are compared with the arrow position read from the
PIXELS of the fixture video at the seconds the model's own tags name, and at the true seconds of the spoken sentence.

    python -m research.experiments.omni_m42_diagnose [--out FILE]
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2

from bench.omni_multi_fakes import SPEECH_COURSE, arrow_letter

ROOT = Path(__file__).resolve().parents[2]
RUNS = [("M4.1 run 1 (observer correct and correctly tagged)", "fixture"), ("M4.1 run 2 (tags sequential, not the true seconds)", "fixture2"), ("M4.1 run 3 (the A interval never observed)", "fixture3")]
TIME = re.compile(r"\[t=(\d+):(\d+)\]")


def frame_at(t: float):
    cap = cv2.VideoCapture(str(SPEECH_COURSE / "SPK1" / "lecture.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * 10 + 5))
    ok, f = cap.read()
    return f if ok else None


def claimed_box(text: str) -> Optional[str]:
    m = re.findall(r"\b(?:to|at|on|toward)\s+(?:box\s+)?([ABCD])\b", text)
    return m[-1] if m else None


def diagnose(root: Path = ROOT / "docs" / "sdd" / "omni" / "m41" / "real") -> Dict[str, Any]:
    tl = json.loads((SPEECH_COURSE / "timeline.json").read_text())
    caching = next(s for s in tl["segments"] if "caching" in s["sentence"])
    truth = arrow_letter(frame_at((caching["speech_t0"] + caching["speech_t1"]) / 2))["box"]
    out: List[Dict[str, Any]] = []
    for label, run in RUNS:
        d = json.loads((root / run / "m41_accept.json").read_text())
        t = next(x for x in d["traces"] if x["case"] == "F0_all_sources")
        n = t["response"]["native"]
        oc = next(c for c in n["reader_calls"] if c["stage"] == "observer")
        lines = []
        for raw in oc["raw_text"].splitlines():
            m = TIME.search(raw)
            kind = "heard" if "Heard" in raw else "seen" if "Seen" in raw else None
            if not m or kind != "seen":
                lines.append({"line": raw.strip(), "kind": kind})
                continue
            tag = int(m.group(1)) * 60 + int(m.group(2))
            real = arrow_letter(frame_at(tag + 0.5))
            lines.append({"line": raw.strip(), "kind": kind, "model_tag_s": tag, "claimed_box": claimed_box(raw), "pixels_at_tag": real["box"] if real else None,
                          "claim_matches_pixels_at_its_own_tag": bool(real and claimed_box(raw) == real["box"])})
        heard_tag = next((int(TIME.search(l["line"]).group(1)) * 60 + int(TIME.search(l["line"]).group(2)) for l in lines if l["kind"] == "heard" and "caching" in l["line"].lower() and TIME.search(l["line"])), None)
        ans = n["answer_raw"]
        cited = re.findall(r"arrow[^.]*?\[(obs:[^\]]+)\]", ans)
        cited_text = next((l["line"] for l in lines for c in cited if c.endswith(":" + str(lines.index(l) + 1))), None) if cited else None
        out.append({"run": label, "observer_lines": lines, "caching_sentence_model_tag_s": heard_tag, "true_caching_seconds": [caching["speech_t0"], caching["speech_t1"]], "true_arrow_box_during_caching": truth,
                    "final_answer_raw": ans, "final_answer_box": (re.findall(r"box ([A-D])", ans) or [None])[-1], "final_answer_correct": (re.findall(r"box ([A-D])", ans) or [None])[-1] == truth,
                    "cited_for_the_arrow": cited, "model_times_trusted": False})
    return {"truth": {"caching_sentence": caching["sentence"], "speech_seconds": [caching["speech_t0"], caching["speech_t1"]], "arrow_box": truth, "colour": caching["colour"]}, "runs": out,
            "note": "pixels read with bench.omni_multi_fakes.arrow_letter; the observer's [t=] tags are NOT ground truth"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = diagnose()
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
    for r in res["runs"]:
        print(r["run"], "| final box", r["final_answer_box"], "correct" if r["final_answer_correct"] else "WRONG", "| seen lines:")
        for l in r["observer_lines"]:
            if l["kind"] == "seen":
                print("    ", l["line"][:90], "| claimed", l.get("claimed_box"), "pixels@tag", l.get("pixels_at_tag"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
