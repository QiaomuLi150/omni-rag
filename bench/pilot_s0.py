"""Stage S0 (replay-fidelity smoke test): the live comparison, the judge on the replays, and the parity report.

    python -m bench.pilot_s0 live   --cases-file bench/results/pilot_cases.json --out s0_pilot_live
    python -m bench.pilot_s0 report --replay s0_pilot_replay --live s0_pilot_live

``live`` sends the questions one at a time to the running gateway's public ``/v1/search`` (what a user
would send) under the same ``RunGuard`` as the replay.  ``report`` applies the pass criteria of
``docs/sdd/READER_PILOT_REQUEST.md`` and judges the replayed answers; the judge is the only model call
besides the reasoner and is the one the benchmarks always used.  Correctness is reported so a broken
replay would be noticed; it is not used to compare arms.
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.reader_replay import RESULTS, RunGuard, reasoner_load  # noqa: E402

GATEWAY = "http://127.0.0.1:8000/v1/search"
SCOPE = "vidore_dev"


def live(cases: List[str], out_label: str) -> Path:
    import bench.page_qa as pq

    questions = {q["case_id"]: q for q in pq.questions()}
    out = RESULTS / out_label
    out.mkdir(parents=True, exist_ok=True)
    guard, rows = RunGuard(), []
    for cid in cases:
        load = reasoner_load()
        if not guard.before(load, cid):
            break
        body = json.dumps({"query": questions[cid]["query"], "corpus_scope": SCOPE}).encode()
        started, error, resp = time.time(), None, {}
        try:
            req = urllib.request.Request(GATEWAY, data=body, headers={"Content-Type": "application/json"})
            resp = json.load(urllib.request.urlopen(req, timeout=180))
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        tel = resp.get("telemetry") or {}
        timings = tel.get("timings") or {}
        row = {
            "case_id": cid, "error": error, "status": resp.get("status"), "answer": resp.get("answer"),
            "delivered": [str(x).replace("vidore_", "") for x in (tel.get("evidence_candidate_ids") or [])],
            "route": resp.get("route"), "fallbacks": tel.get("fallbacks"),
            "input_tokens": (tel.get("tokens") or {}).get("input_tokens"), "output_tokens": (tel.get("tokens") or {}).get("output_tokens"),
            "generation_ms": timings.get("generation_ms"), "reranking_ms": timings.get("reranking_ms"),
            "request_total_ms": timings.get("request_total_ms"), "seconds": round(time.time() - started, 3),
            "reasoner_seconds": (timings.get("generation_ms") or 0) / 1000.0,
            "load_before": load, "load_after": reasoner_load(),
        }
        guard.after(row)
        rows.append(row)
    (out / "live.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    print(f"{len(rows)} of {len(cases)} live requests -> {out}; errors {sum(1 for r in rows if r['error'])}" + (f"; STOPPED: {guard.stop}" if guard.stop else ""))
    return out


def _rows(label: str, name: str) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in open(RESULTS / label / name)]


def report(replay_label: str, live_label: str, run: str = "long_reply_1", do_judge: bool = True) -> Dict[str, Any]:
    import bench.page_qa as pq

    replays, lives = _rows(replay_label, "replay.jsonl"), {r["case_id"]: r for r in _rows(live_label, "live.jsonl")}
    stored = {r["case_id"]: r for r in map(json.loads, open(RESULTS / run / "per_query.jsonl"))}
    questions = {q["case_id"]: q for q in pq.questions()}
    cases = sorted({r["case_id"] for r in replays})
    first = {r["case_id"]: r for r in replays if r["repeat"] == 0}

    c1 = [c for c in cases if all(r["delivered"] == [str(x) for x in stored[c]["delivered"]] for r in replays if r["case_id"] == c)]
    c2 = [r for r in replays if r["route"] == "QWEN_IMAGE" and not r["error"]]
    c3 = [c for c in cases if first[c]["status"] == stored[c]["status"]]
    same = [c for c in cases if c in lives and first[c]["delivered"] == lives[c]["delivered"]]
    ratios = {c: first[c]["prompt_tokens_final"] / lives[c]["input_tokens"] for c in same if lives[c].get("input_tokens") and first[c]["prompt_tokens_final"]}
    c4_ok = [c for c, v in ratios.items() if abs(v - 1) <= 0.02]
    rs, ls = st.median(r["reasoner_seconds"] for r in replays), st.median(r["reasoner_seconds"] for r in lives.values() if r["reasoner_seconds"])
    answers = {}
    for r in replays:
        answers.setdefault(r["case_id"], {})[r["repeat"]] = r["answer"]
    identical = sum(1 for a in answers.values() if len(a) > 1 and a[0].strip() == a[1].strip())
    out: Dict[str, Any] = {
        "criterion_1_delivered_equal": f"{len(c1)}/{len(cases)}", "criterion_1_pass": len(c1) == len(cases),
        "criterion_2_route_and_no_error": f"{len(c2)}/{len(replays)}", "criterion_2_pass": len(c2) == len(replays),
        "criterion_3_status_agrees": f"{len(c3)}/{len(cases)}", "criterion_3_pass": len(c3) >= 14,
        "criterion_4_questions_comparable": len(same), "criterion_4_within_2pct": f"{len(c4_ok)}/{len(ratios)}",
        "criterion_4_pass": (len(ratios) >= 6 and len(c4_ok) == len(ratios)) if len(ratios) >= 6 else "inconclusive",
        "criterion_4_ratios": {c: round(v, 4) for c, v in ratios.items()},
        "criterion_5_median_reasoner_seconds": {"replay": round(rs, 3), "live": round(ls, 3), "ratio": round(rs / ls, 3)},
        "criterion_5_pass": 0.75 <= rs / ls <= 1.33,
        "attempts_per_request": dict(Counter(r["n_attempts"] for r in replays)),
        "live_attempts_note": "live fallbacks: " + str(dict(Counter(f for r in lives.values() for f in (r.get("fallbacks") or [])))),
        "repeat_identical_answers": f"{identical}/{len(answers)} (live runs: 39/62)",
        "load": {"loadavg1": [min(r["load_before"]["loadavg1"] for r in replays), max(r["load_before"]["loadavg1"] for r in replays)],
                 "max_reasoner_queue": max((r["load_before"]["waiting"] or 0) for r in replays + list(lives.values())),
                 "max_gpu_util_after": max((r["load_after"]["gpu_util"] or 0) for r in replays + list(lives.values()))},
    }
    if do_judge:
        verdicts = [pq.judge(questions[r["case_id"]]["query"], questions[r["case_id"]]["reference"], r["answer"]) for r in replays if r["status"] == "ANSWERED"]
        out["reported_replay_correct"] = f"{sum(verdicts)}/{len(verdicts)}"
        out["reported_stored_live_correct"] = f"{int(sum(stored[c]['correct'] for c in cases))}/{len(cases)}"
    out["gating_pass"] = bool(out["criterion_1_pass"] and out["criterion_2_pass"] and out["criterion_3_pass"] and out["criterion_5_pass"] and out["criterion_4_pass"] is not False)
    (RESULTS / replay_label / "parity_report.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    l = sub.add_parser("live"); l.add_argument("--cases-file", type=Path, required=True); l.add_argument("--out", required=True)
    r = sub.add_parser("report"); r.add_argument("--replay", required=True); r.add_argument("--live", required=True); r.add_argument("--no-judge", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "live":
        live(json.loads(a.cases_file.read_text()), a.out)
    else:
        print(json.dumps(report(a.replay, a.live, do_judge=not a.no_judge), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
