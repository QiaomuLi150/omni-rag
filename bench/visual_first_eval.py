"""One bounded real-model cycle for the visual-first route on the original synthetic speech course (needs the service owner's authorization of the exact call counts).

Questions: three **visual-to-speech** questions with different visual targets and times ("What did the speaker say while the arrow pointed at the <colour> box?" for blue, orange, red;
routed visual-first) and the earlier **speech-to-visual** question Q1 (routed text-first: the regression check).  The gold speech interval of each comes from ``timeline.json`` (built from
the measured recording durations), never from the retrieval code.  Per question: the route taken, whether the delivered moment overlaps the gold interval, whether the delivered frames are the
gold segment's, Qwen's answer (text + frames: TF_FALLBACK) against the expected words, and, for two of them, the native MiniCPM-o audio-video answer.
Calls: embedding :8001 only for text-first questions (1); Qwen :8003 one verification request per visual-first question (3) plus one reading per question (4); MiniCPM-o :8004 for the first two
visual-first questions (2).  ``--dry-run`` runs the script with stubs (plumbing only).
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import real_omni_demo as rod  # noqa: E402
from src.lectures import avsync, synth_speech_course as sp  # noqa: E402
from src.lectures.visual_first import classify_query  # noqa: E402

SPEECH_QS = [("blue", 2, ("queue", "burst")), ("orange", 3, ("monitor", "latency")), ("red", 0, ("bottleneck", "slowest"))]
TEXT_Q = (sp.QUESTIONS[0]["question"], 1, ("a", "green"))
AV_FOR = ("blue", "orange")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--course", type=Path, required=True)
    ap.add_argument("--e1-out", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--authorized-by", default="")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--replay-verifier", type=Path, help="a previous visual_first_eval.json: reuse its recorded verification decisions (no verification request) and re-run reading only")
    ap.add_argument("--only-visual", action="store_true", help="run only the visual-first questions")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="vf_eval_"))
    timeline = json.loads((a.course / "timeline.json").read_text())
    if a.dry_run:
        from bench import e1_embed as e1

        sim = e1.SimulatedEmbedder()

        class Prov:
            def embed_text(self, texts, instruction=None):
                return type("E", (), {"vectors": [sim._vec(texts[0], 2048).tolist()]})()

            def generate(self, prompt, media=None, max_tokens=160, **kw):
                import re

                if "numbered images" in prompt:
                    return type("G", (), {"text": "[1]", "model": "stub", "prompt_tokens": 1})()
                tag = re.search(r"like \[([^\]]+)\]", prompt).group(1)
                return type("G", (), {"text": f"(stub) answer [{tag}]", "model": "stub", "prompt_tokens": 1})()

        provider, av_transport, who = Prov(), avsync.MockMiniCPMo(), "dry-run"
    else:
        if not a.authorized_by.strip():
            print("refused: --authorized-by NAME is required (the shared-service owner's authorization of the exact call counts)", file=sys.stderr)
            return 2
        from src.gateway.vllm_provider import VLLMProvider

        provider, av_transport, who = VLLMProvider(), avsync.HttpTransport("http://127.0.0.1:8004"), a.authorized_by.strip()
    replay = None
    if a.replay_verifier:
        from src.lectures.visual_first import ReplayVerifier

        prev = json.loads(a.replay_verifier.read_text())["rows"]
        dec = {classify_query(r["question"]).visual_condition: [int(x) for x in __import__("re").findall(r"\d+", r["verifier_reply"] or "")] for r in prev if r["route"] == "visual_first"}
        rep = {classify_query(r["question"]).visual_condition: r["verifier_reply"] for r in prev if r["route"] == "visual_first"}
        replay = ReplayVerifier(dec, rep)
    n_vis = len(SPEECH_QS)
    pipe, embed, idx, budgets = rod.build(a.course, a.e1_out, provider, av_transport, 0 if a.only_visual else 1, n_vis if replay else 7, 0 if replay else 2, work, use_verifier=True)
    if replay:
        pipe.verifier = replay
    rows = []
    try:
        cases = [(f"What did the speaker say while the arrow pointed at the {c} box?", g, words, c in AV_FOR and not replay) for c, g, words in SPEECH_QS]
        cases += [] if a.only_visual else [(TEXT_Q[0], TEXT_Q[1], TEXT_Q[2], False)]
        for question, gold_idx, words, want_av in cases:
            plan = classify_query(question)
            qvec = embed(question) if plan.route == "text_first" else None          # the visual-first route needs no question embedding: the verifier decides
            if not want_av:
                pipe.av = None
            else:
                pipe.av = avsync.MiniCPMoAVAdapter(rod.CountedTransport(av_transport, budgets[2]), simulated=False, real_endpoint=not a.dry_run, layout="per_message")
            ans = pipe.ask(question, qvec)
            seg = timeline["segments"][gold_idx]
            mom = ans.retrieval["moments"][0] if ans.retrieval["moments"] else None
            frames = [u for u in (mom["units"] if mom else []) if u["kind"] == "keyframe"]
            rows.append({"question": question, "route": plan.route, "gold_segment": gold_idx, "gold_speech": [seg["speech_t0"], seg["speech_t1"]],
                         "moment": [mom["moment_id"], mom["t0"], mom["t1"]] if mom else None, "moment_overlaps_gold_speech": bool(mom and mom["t0"] < seg["speech_t1"] and mom["t1"] > seg["speech_t0"]),
                         "delivered_frames": [(u["unit_id"], u["t0"]) for u in frames], "frames_inside_gold_segment": bool(frames) and all(seg["t0"] <= u["t0"] < seg["t1"] for u in frames),
                         "units": [u["unit_id"] for u in mom["units"]] if mom else [], "channels": ans.retrieval["channels_used"], "caveat": ans.retrieval["caveats"][0],
                         "qwen_mode": "TF_FALLBACK (text + frames)", "qwen_answer": ans.answer["text"], "qwen_has_expected": all(w in ans.answer["text"].lower() for w in words),
                         "citations_valid": not ans.answer["invalid_citations"], "native_av_answer": ans.av["text"] if ans.av else None,
                         "native_av_has_expected": (all(w in ans.av["text"].lower() for w in words) if ans.av else None), "verifier_reply": pipe.verifier.last_reply if plan.route == "visual_first" else None})
            print(json.dumps(rows[-1], indent=1, default=str))
    finally:
        idx.close()
    summary = {"authorized_by": who, "calls": {"embedding": budgets[0].log, "qwen": budgets[1].log, "minicpmo": budgets[2].log},
               "visual_first_moments_on_gold": f"{sum(r['moment_overlaps_gold_speech'] for r in rows if r['route'] == 'visual_first')}/{sum(r['route'] == 'visual_first' for r in rows)}",
               "qwen_correct": f"{sum(r['qwen_has_expected'] for r in rows)}/{len(rows)}", "native_av_correct": f"{sum(bool(r['native_av_has_expected']) for r in rows if r['native_av_answer'])}/{sum(bool(r['native_av_answer']) for r in rows)}"}
    (a.out / "visual_first_eval.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1, default=str))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
