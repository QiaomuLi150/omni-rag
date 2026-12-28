"""M3: before/after of the evidence-delivery adapter on the English ViDoRe DEV questions, end to end through the isolated omni app.

    python -m research.experiments.omni_m3_ab run --authorized-by NAME [--out DIR] [--cases a,b] [--arms baseline,adapter]

Two arms, same requests, same retrieval, same model, same prompts: ``baseline`` = the app as served; ``adapter`` = the same app with ``MMR_OMNI_EVIDENCE_ADAPTER=window,pass1_image``.  Each arm has its own counting proxies
(Qdrant read-only; MiniCPM-o no upstream) and its own app process; media root = the ViDoRe page-image folder only.  Per request the record keeps the retrieved / selected / delivered evidence, how each page reached the
reader (``evidence.delivery``), the raw and returned answer, the figure-aware check against the source's reference answer, the citation-support status and the per-stage latency.  The reference answers are read only for
scoring; the figure check never replaces a reading of the answer (``semantic_correctness`` stays ``not_determined``).
"""

from __future__ import annotations

import argparse
import json
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from bench import omni_figures as of
from research.experiments import omni_m2d as m2d
from bench import omni_pilot as pl
from bench import omni_smoke as sm
from bench.omni_stage2 import load_record

ROOT = Path(__file__).resolve().parents[2]
PAGES = ROOT.parent / "data" / "vidore_cache" / "images"
CAPS_AB = {"embedding": 24, "reranker": 48, "qdrant": 80, "reasoner": 48, "minicpmo": 0}           # per arm
ADAPTER = "window,pass1_image"
ARM_MODES = {"adapter": ADAPTER, "window_only": "window", "image_only": "pass1_image", "headwindow": "headwindow", "headwindow_image": "headwindow,pass1_image"}            # ablation arms


def english_cases() -> List[Dict[str, Any]]:
    from bench import dev_bench as db

    out = []
    for c in db.load_cases(("ViDoRe",), 0):
        r = m2d.vidore_ref(c)
        if r and r["answer"] and r["language"] == "english":
            out.append(c)
    return out


def run_arm(arm: str, out: Path, cases: List[Dict[str, Any]], authorized_by: str, repeat: int = 1) -> Dict[str, Any]:
    from bench.e2e_smoke import Watch, service_gpus

    adir = out / arm
    adir.mkdir(parents=True, exist_ok=True)
    pilot = m2d.M2DPilot(adir, True, authorized_by, caps=CAPS_AB)
    env = pl.app_env(pilot.key, [PAGES], adir, record_dir=adir / "recorder")
    env.update({"MMR_OMNI_REQUIRE_MEDIA_ROOTS": "1", "MMR_OMNI_ASR_FAIL_CLOSED": "1"})
    if arm in ARM_MODES:
        env["MMR_OMNI_EVIDENCE_ADAPTER"] = ARM_MODES[arm]
    abort, reasons = threading.Event(), []
    watch = Watch(service_gpus(), abort, reasons, allow_shared=True)           # temperature / memory trip only; other users' load is not a condition
    watch.start()
    recs: List[Dict[str, Any]] = []
    try:
        pilot.start_proxies()
        pilot.start_app_only(env)
        for i, case in enumerate([c for c in cases for _ in range(repeat)], 1):
            if pilot.stop_reasons or abort.is_set():
                break
            req = m2d.request_for(case)
            rid = f"m3{arm[:1]}{i}_" + re.sub(r"\W", "_", case["case_id"])[:40]
            before, b = pilot.marks(), pilot.counts()
            status, js, ms = pilot.post(req, rid)
            delta = pilot.delta(before)
            record = load_record(adir / "recorder", rid)
            (adir / "raw").mkdir(exist_ok=True)
            (adir / "raw" / f"{i:02d}_{case['case_id']}.json").write_text(json.dumps({"case_id": case["case_id"], "request": req, "http_status": status, "response": js}, default=str))
            tr = m2d.build_trace(i, case, {"n_gold": len(case["relevant_corpus_ids"]), "found": None, "missing": []}, req, status, js, ms, delta, record)
            ref = m2d.vidore_ref(case)["answer"]
            ans = sm.strip_citation_tags(tr.get("answer_returned") or "")
            tr["figure_check"] = of.check_figures(case["query_or_question"], ref, ans) if ans else {"verdict": "no_answer"}
            tr["reference_answer"] = ref
            tr["score_record"] = of.score_record(case, case["query_or_question"], tr.get("answer_returned") or "", reference=ref) if ans else None
            tr["delivery"] = (js.get("evidence") or {}).get("delivery") if tr["ok"] else None
            tr["citation_support"] = (js.get("evidence") or {}).get("citation_support") if tr["ok"] else None
            tr["reader_output"] = js.get("reader_output") if tr["ok"] else None
            tr["calls_used"] = {k: v - b[k] for k, v in pilot.counts().items()}
            recs.append(tr)
            probs = pilot.breached()
            if probs:
                pilot.stop_reasons.append(f"after {case['case_id']}: " + "; ".join(probs))
            if any(e["kind"] == "media_dropped_outside_roots" for e in record.get("events", [])):
                pilot.stop_reasons.append(f"after {case['case_id']}: corpus media dropped outside the media root")
            fc = tr["figure_check"].get("verdict")
            ad_ev = next((e for e in (record.get("events") or []) if e.get("kind") == "evidence_adapter"), None)
            print(f"[{arm}] {i:2d} {case['case_id']:12s} HTTP {status} {fc:34s} {ms / 1000:4.1f}s adapter={'yes' if ad_ev else 'no':3s} used={','.join(f'{k}:{v}' for k, v in tr['calls_used'].items() if v)}", flush=True)
    finally:
        watch.stop_flag.set()
        snap = {k: p.snapshot() for k, p in pilot.proxies.items()}
        pilot.stop_all()
    return {"arm": arm, "env_adapter": env.get("MMR_OMNI_EVIDENCE_ADAPTER"), "caps": CAPS_AB, "totals_used": {k: sum(s["attempts"].values()) for k, s in snap.items()}, "stop_reasons": pilot.stop_reasons,
            "gpu_watch": watch.summary(), "traces": recs}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run"])
    ap.add_argument("--authorized-by", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--cases", default="")
    ap.add_argument("--arms", default="baseline,adapter")
    ap.add_argument("--repeat", type=int, default=1, help="send each request this many times (run-to-run variance)")
    a = ap.parse_args(argv)
    out = Path(a.out) if a.out else ROOT / "bench" / "results" / "wip" / f"omni_m3_ab_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    out.mkdir(parents=True, exist_ok=True)
    cases = english_cases()
    if a.cases:
        want = [c for c in a.cases.split(",") if c]
        cases = [c for c in cases if c["case_id"] in want]
    results = {}
    for arm in [x for x in a.arms.split(",") if x]:
        results[arm] = run_arm(arm, out, cases, a.authorized_by, a.repeat)
        (out / f"{arm}.json").write_text(json.dumps(results[arm], indent=1, default=str))
        print(f"[{arm}] totals used {results[arm]['totals_used']} stop {results[arm]['stop_reasons'] or 'none'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
