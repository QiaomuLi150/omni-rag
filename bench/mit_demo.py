"""Real-lecture demonstration run: a few educational questions over the MIT OCW 6.006 lectures through the REAL-OMNI pipeline (provisional reader policy).

Reports, per question and separately: what was retrieved (moments, sources, timestamps), what the reader answered, how the answer grounds (citations resolved to delivered
evidence, unsupported claims), latency, model calls and every failure.  Answer CORRECTNESS is left empty for a human: a grounded citation shows the answer is attributable to the
evidence, not that it is right.

Blocked until (a) a recorded human video review clears the videos, (b) the cleared frames are embedded under the owner's separate authorization, (c) the owner authorizes the exact
model-call counts for this run (``--authorized-by NAME --max-model-calls N``).  Nothing here starts a service.

    python -m bench.mit_demo --questions bench/mit_questions_draft.json --authorized-by NAME --embed-calls 3 --qwen-calls 4 --av-calls 1 --verifier --av-endpoint http://127.0.0.1:8004 --out data/lectures/ocw_6006_s2020/_mit_demo
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from src.lectures import avsync, mvp  # noqa: E402


class CountedProvider:
    """The shared-service provider with an EXACT cap on HTTP requests per endpoint: every POST that leaves the process is counted, including a provider-internal resend, and the library's own
    retries are switched off (``max_retries=0``), so the authorized number is the number the servers see.  Built lazily so tests do not import the gateway."""

    def __new__(cls, caps):
        from src.gateway.base import ModelUnavailableError
        from src.gateway.vllm_provider import VLLMProvider

        class _P(VLLMProvider):
            def __init__(self):
                super().__init__(max_retries=0)
                self.caps, self.http = dict(caps), {}

            def _post_with_retry(self, url, payload, request_id, timeout=None):
                base = url.split("/v1/")[0]
                if self.http.get(base, 0) >= self.caps.get(base, 0):
                    raise ModelUnavailableError(f"the authorized HTTP request cap for {base} ({self.caps.get(base, 0)}) is used up")
                self.http[base] = self.http.get(base, 0) + 1
                return super()._post_with_retry(url, payload, request_id, timeout)

        return _P()


def route_of(question: str) -> str:
    from src.lectures.visual_first import classify_query

    return classify_query(question).route


def request_budget(questions: List[Dict[str, Any]], verifier: bool, av: bool) -> Dict[str, Any]:
    """Planned (the path that goes right) and maximum (every fallback taken) requests per service for these questions, from the route the classifier gives each one.
    :8001 embedding = one per question.  :8003 Qwen = the reader, plus one frame-verification request for a visual-first question when the verifier is on.  :8004 MiniCPM-o = one clip per
    visual-first question when native audio-video is on.  A visual-first question whose verification finds no frame falls back to the text-first path (a reader request), and one whose
    audio-video request fails falls back to the Qwen reader: the maximum counts both."""
    rows, tot = [], {"8001": [0, 0], "8003": [0, 0], "8004": [0, 0]}
    for q in questions:
        vf = route_of(q["question"]) == "visual_first" and verifier
        planned = {"8001": 1, "8003": (1 if not (vf and av) else 1), "8004": 1 if (vf and av) else 0}      # visual-first + AV: the verifier request only; the reader is not called
        if vf and not av:
            planned["8003"] = 2                                                                            # verifier + the Qwen reader
        maximum = {"8001": 1, "8003": 2 if vf else 1, "8004": 1 if (vf and av) else 0}
        rows.append({"id": q["id"], "route": route_of(q["question"]), "verifier": vf, "native_av": vf and av, "planned": planned, "max": maximum})
        for k in tot:
            tot[k][0] += planned[k]
            tot[k][1] += maximum[k]
    return {"questions": rows, "totals": {k: {"planned": v[0], "max": v[1]} for k, v in tot.items()}}


def format_budget(b: Dict[str, Any], frame_requests: int = 2) -> str:
    names = {"8001": "embedding (Qwen3-VL-Embedding)", "8003": "Qwen3-VL-8B reader / frame verifier", "8004": "MiniCPM-o 4.5 native audio-video"}
    lines = ["Requests per question (planned / maximum):"]
    for r in b["questions"]:
        lines.append(f"  {r['id']}: route {r['route']}, verifier {'on' if r['verifier'] else 'off'}, native AV {'on' if r['native_av'] else 'off'}   "
                     + "  ".join(f":{k} {r['planned'][k]}/{r['max'][k]}" for k in ("8001", "8003", "8004")))
    lines.append("Totals for the demo run:")
    for k in ("8001", "8003", "8004"):
        t = b["totals"][k]
        lines.append(f"  :{k} {names[k]}: planned {t['planned']}, maximum {t['max']}")
    lines.append(f"Separate, before the demo: :8001 frame embedding {frame_requests} requests (bench.embed_course, own authorization and incremental cap).")
    return "\n".join(lines)


def run_questions(pipe, embed, questions: List[Dict[str, Any]], budget=None) -> List[Dict[str, Any]]:
    rows = []
    for q in questions:
        row: Dict[str, Any] = {"id": q.get("id"), "question": q["question"], "drafted_by": q.get("drafted_by", "unknown"), "intended_evidence": q.get("intended_evidence"),
                               "failures": [], "human_verdict": None}
        before = len(budget.log) if budget else 0
        t0 = time.perf_counter()
        try:
            ans = pipe.ask(q["question"], embed(q["question"]))
        except Exception as exc:                                    # reported, never hidden; the run continues with the next question
            row["failures"].append(f"{type(exc).__name__}: {exc}"[:300])
            row["latency_s"] = round(time.perf_counter() - t0, 2)
            row["model_calls"] = (list(budget.log[before:]) if budget else None)
            rows.append(row)
            if isinstance(exc, mvp.BudgetExhausted):
                break
            continue
        row["latency_s"] = round(time.perf_counter() - t0, 2)
        row["model_calls"] = list(budget.log[before:]) if budget else None
        d = ans.to_dict()
        ev = d["retrieval"].get("evidence", d["retrieval"].get("moments", []))
        row["retrieval"] = {"route": d["retrieval"].get("route"), "n_candidates": d["retrieval"].get("n_candidates"), "evidence": ev}
        row["reader"] = d["reader"]
        row["packed"] = {"frames_sent_to_the_model": d["packed"]["frames"], "dropped": d["packed"]["dropped"], "units_sent": d["packed"].get("units_sent"), "truncated": d["packed"]["truncated"], "text_tokens": d["packed"]["text_tokens"], "image_tokens": d["packed"]["image_tokens"]}
        row["av"] = d.get("av")                                          # the exact segments delivered, frame and audio times, clip-relative mapping, citation resolution
        g = d["answer"]
        row["answer"] = {"text": g.get("text"), "abstained": g.get("abstained"), "mode": g.get("mode"), "citations": g.get("citations"),
                         "unsupported_claims": g.get("unsupported_claims"), "unverified_visual_claims": g.get("unverified_visual_claims"), "invalid_citations": g.get("invalid_citations"), "uncited_sentences": g.get("uncited_sentences"),
                         "grounded": g.get("grounded"), "truncated": g.get("truncated"), "repairs": g.get("repairs"), "raw_text": g.get("raw_text"), "claims": g.get("claims"),
                         "original_citations": g.get("original"), "repaired_citations": g.get("repaired_citations"), "unverified_av_claims": g.get("unverified_av_claims"), "dimensions": g.get("dimensions")}
        row["citation_mapping"] = [{"citation": c["moment_id"], "moment_span_s": [c["t0"], c["t1"]], "av_delivered_segments_s": c.get("av_delivered_segments"),
                                    "text_units": [(u["unit_id"], u["kind"], u["t0"], u["t1"]) for u in c["sources"]]} for c in g.get("citations", [])]
        row["raw_model_text"] = (d["av"] or {}).get("raw_text") if d.get("av") else (g.get("raw_text") or g.get("text"))
        row["failures"] += list(d["reader"].get("policy", {}).get("failures", []))
        rows.append(row)
    return rows


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    ok = [r for r in rows if "answer" in r]
    return {"questions": len(rows), "answered": sum(1 for r in ok if not r["answer"]["abstained"]), "abstained": sum(1 for r in ok if r["answer"]["abstained"]),
            "with_failures": sum(1 for r in rows if r["failures"]), "latency_s": sorted(r["latency_s"] for r in rows),
            "human_verdicts_filled": sum(1 for r in rows if r["human_verdict"] is not None),
            "note": "correctness is NOT assessed here: human_verdict is left empty for the reviewer"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", type=Path, default=ROOT / "data/lectures/ocw_6006_s2020")
    ap.add_argument("--e1-out", type=Path, default=None)
    ap.add_argument("--lectures", default="", help="comma-separated cleared lecture ids to search (default: every individually cleared lecture)")
    ap.add_argument("--verifier", action="store_true", help="visual-first questions: one Qwen request verifies candidate frames (counts against the budget)")
    ap.add_argument("--av-endpoint", default="", help="MiniCPM-o endpoint (loopback) for native audio-video on visual-event-to-speech questions; each use spends from the budget")
    ap.add_argument("--ids", default="", help="comma-separated question ids to run (default: all in the file)")
    ap.add_argument("--questions", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--authorized-by", default="")
    ap.add_argument("--embed-calls", type=int, default=0, help="authorized question-embedding requests to :8001")
    ap.add_argument("--qwen-calls", type=int, default=0, help="authorized requests to :8003 (reader and frame verifier)")
    ap.add_argument("--av-calls", type=int, default=0, help="authorized requests to :8004 (MiniCPM-o native audio-video)")
    ap.add_argument("--query-vectors", type=Path, default=None, help="use the saved question vectors (question_vectors.npz of an earlier embedding stage) instead of embedding: no :8001 request")
    ap.add_argument("--exact-http-caps", action="store_true", help="count every HTTP POST per endpoint and refuse beyond the authorized counts; library retries off")
    ap.add_argument("--plan-only", action="store_true", help="print the planned and maximum requests per service and exit")
    a = ap.parse_args(argv)
    qs = json.loads(a.questions.read_text())["questions"]
    if a.ids:
        qs = [q for q in qs if q["id"] in a.ids.split(",")]
    saved_vecs = None
    if a.query_vectors:
        Zv = np.load(a.query_vectors)
        saved_vecs = dict(zip(Zv["ids"].tolist(), Zv["vectors"]))
        missing = [q["id"] for q in qs if q["id"] not in saved_vecs]
        if missing or a.embed_calls:
            print(f"refused: with --query-vectors every question needs a saved vector (missing {missing}) and --embed-calls must be 0", file=sys.stderr)
            return 2
    b = request_budget(qs, a.verifier, bool(a.av_endpoint))
    if saved_vecs is not None:
        for r_ in b["questions"]:
            r_["planned"]["8001"] = r_["max"]["8001"] = 0
        b["totals"]["8001"] = {"planned": 0, "max": 0}
    print(format_budget(b))
    if a.plan_only:
        return 0
    if a.av_endpoint:
        from bench import demo_prep

        missing = demo_prep.supplemental_issues(a.root / "_demo_prep", need_av=True)
        if missing:
            print("refused: native audio-video needs the supplemental human check of the exact windows: " + "; ".join(missing), file=sys.stderr)
            return 2
    caps = {"embed_text": a.embed_calls, "generate": a.qwen_calls, "minicpmo": a.av_calls}
    over = [f":{p} authorized {n} < planned {b['totals'][p]['planned']}" for p, n in (("8001", a.embed_calls), ("8003", a.qwen_calls), ("8004", a.av_calls)) if n < b["totals"][p]["planned"]]
    if over:
        print("refused: the authorized counts do not cover the plan: " + "; ".join(over), file=sys.stderr)
        return 2
    a.max_model_calls = sum(caps.values())
    provider = CountedProvider({"http://127.0.0.1:8001": a.embed_calls, "http://127.0.0.1:8003": a.qwen_calls}) if a.exact_http_caps else None
    try:
        pipe, embed, idx, budget = mvp.build_real_omni(a.root, a.e1_out or a.root / "_e1", Path(tempfile.mkdtemp(prefix="mit_")) / "index", a.authorized_by, a.max_model_calls, provider=provider, lectures=[l for l in a.lectures.split(",") if l] or None,
                                                   use_verifier=a.verifier, per_kind=caps, av_transport=avsync.HttpTransport(a.av_endpoint) if a.av_endpoint else None)
    except mvp.Blocked as exc:
        print(str(exc), file=sys.stderr)
        return 2
    for q in qs:                                                       # human-approved audio-video windows (lecturer-only), per lecture
        if q.get("av_windows_s"):
            pipe.av_windows.setdefault(q["lecture"], []).extend((float(x), float(y)) for x, y in q["av_windows_s"])
    saved: Dict[str, Any] = {}

    by_question = {q["question"]: q["id"] for q in qs}

    def embed_and_keep(question: str):                                  # the question vectors are kept so retrieval can be re-analysed offline without another embedding request
        v = np.asarray(saved_vecs[by_question[question]], dtype=np.float64) if saved_vecs is not None else embed(question)
        saved[question] = np.asarray(v, dtype=np.float32)
        return v

    rows = run_questions(pipe, embed_and_keep, qs, budget)
    idx.close()
    a.out.mkdir(parents=True, exist_ok=True)
    if saved:
        ids = [q["id"] for q in qs if q["question"] in saved]
        np.savez(a.out / "question_vectors.npz", ids=np.array(ids), vectors=np.stack([saved[q["question"]] for q in qs if q["question"] in saved]))
    rep = {"policy": "provisional modality-aware (unvalidated)", "summary": summarize(rows), "model_calls": budget.log, "http_requests_per_endpoint": getattr(provider, "http", None), "rows": rows}
    (a.out / "mit_demo_report.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps(rep["summary"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
