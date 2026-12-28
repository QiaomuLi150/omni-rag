"""M4 acceptance smoke: ONE request, document evidence from the live retrieval path + audio/video evidence from the lecture backend, one grounded answer.

    python -m research.experiments.omni_m4_smoke budget                       # print the call budget (no service is touched)
    python -m research.experiments.omni_m4_smoke ingest --qdrant-port 16335   # build the fixture corpus in a THROWAWAY Qdrant (needs the embedding service; see budget)
    python -m research.experiments.omni_m4_smoke rehearse                     # the whole harness with NO upstream: every proxy refuses; proves wiring, gating and zero escape
    python -m research.experiments.omni_m4_smoke run --authorized-by NAME --qdrant-port 16335 [--out DIR]    # the real-service smoke (needs authorisation)

The fixture pair: lecture ``ocw6006s20_l15`` (cleared; approved audio-video windows 875-942 s and 946-1000 s: the recursion tree of the Fibonacci recursion with the shared sub-problems) and the
fixture corpus ``m4_dp_fixture`` (``bench/fixtures/m4_dp``: study notes with computed call counts that the lecture window does not state).  The question needs one fact from each:

    AV fact       the lecturer writes a repeated sub-problem's result down and reuses it (said and drawn in the approved window 946-1000 s; the question does not contain these words)
    document fact 331,160,281 recursive calls for n = 40 and 39 additions with memoization -- only in the notes

Cases: C1 both channels; C2 lecture only; C3 documents only (ablations: the missing source's fact must be unavailable); C4 the document scope is not authorised on the app (must be denied, zero document calls);
C5 an unrelated question (no fabricated support); C6 a lecture that is not served (must be denied).  Reference facts are used ONLY to score; nothing is tuned on them.  Every service call goes through the
counting proxies of ``bench.omni_pilot`` (caps below); Qdrant on the proxy is read-only.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from research.experiments import omni_m2d as m2d
from bench import omni_pilot as pl

ROOT = Path(__file__).resolve().parents[2]
FIXTURE_DIR = ROOT / "bench" / "fixtures" / "m4_dp"
SCOPE = "m4_dp_fixture"
LECTURE = "ocw6006s20_l15"
LECTURE_ROOT = ROOT / "data" / "lectures" / "ocw_6006_s2020"
QUESTION = ("In the lecture, how does the simple tweak make the Fibonacci algorithm efficient: what happens once the first of two identical sub-problems has been computed? And for n = 40, how many recursive "
            "calls does the plain recursion make compared with the additions needed with memoization?")
AV_FACT = re.compile(r"reus|write (it )?down|written down", re.I)
DOC_FACTS = (re.compile(r"331,?160,?281"), re.compile(r"\b39\b"))
CAPS = {"embedding": 14, "reranker": 8, "qdrant": 30, "reasoner": 12, "minicpmo": 8}          # per run; Qdrant here is the fixture instance, read only
BUDGET_TEXT = {
    "ingest": "fixture corpus into a THROWAWAY Qdrant container (own port, own registry file): about 3 documents -> <= 10 embedding calls; the shared Qdrant is not touched",
    "C1 both channels": {"embedding": 2, "reranker": 1, "qdrant": 4, "minicpmo": 1, "reasoner": 1},
    "C2 lecture only": {"embedding": 1, "reranker": 0, "qdrant": 0, "minicpmo": 1, "reasoner": 1},
    "C3 documents only": {"embedding": 1, "reranker": 1, "qdrant": 4, "minicpmo": 0, "reasoner": 1},
    "C4 document scope not authorised": {"embedding": 1, "reranker": 0, "qdrant": 0, "minicpmo": 1, "reasoner": 1},
    "C5 unrelated question": {"embedding": 2, "reranker": 1, "qdrant": 4, "minicpmo": 1, "reasoner": 1},
    "C6 lecture not served": {"embedding": 1, "reranker": 1, "qdrant": 4, "minicpmo": 0, "reasoner": 1},
}


def case_list() -> List[Dict[str, Any]]:
    doc = {"channel": "document", "corpus_scope": SCOPE}
    lec = {"channel": "lecture", "lectures": [LECTURE]}
    return [
        {"id": "C1_both", "channels": [doc, lec], "query": QUESTION, "expect": {"outcome": "answered", "av": True, "doc": True}},
        {"id": "C2_lecture_only", "channels": [lec], "query": QUESTION, "expect": {"outcome": "answered", "av": True, "doc": False}},
        {"id": "C3_documents_only", "channels": [doc], "query": QUESTION, "expect": {"outcome": "answered", "av": False, "doc": True}},
        {"id": "C4_scope_not_authorised", "channels": [{"channel": "document", "corpus_scope": "nfcorpus_dev"}, lec], "query": QUESTION, "expect": {"outcome": "answered_partial", "av": True, "doc": False, "denied": "document"}},
        {"id": "C5_unrelated", "channels": [doc, lec], "query": "What time does the cafeteria close on Fridays, and which sorting algorithm does the lecture demonstrate at the 20 minute mark?",
         "expect": {"outcome": "any", "av": False, "doc": False, "no_fabrication": True}},
        {"id": "C6_lecture_not_served", "channels": [doc, {"channel": "lecture", "lectures": ["ocw6006s20_l04"]}], "query": QUESTION, "expect": {"outcome": "answered_partial", "av": False, "doc": True, "denied": "lecture"}},
    ]


def score(case: Dict[str, Any], status: int, js: Dict[str, Any]) -> Dict[str, Any]:
    """Structural + substantive checks against the fixture's two facts (gold-aware by design: the fixture authors them)."""
    exp = case["expect"]
    body = js if status == 200 else (js.get("details") or {})
    ans = body.get("answer") or ""
    native = body.get("native") or {}
    man = (body.get("evidence") or {}).get("manifest") or {}
    entries = {e["entry_id"]: e for e in man.get("entries", [])}
    cites = (native.get("citations") or {}).get("items", [])
    cited = {c["id"] for c in cites if c.get("valid")}
    av_in = bool(AV_FACT.search(ans))
    doc_in = all(r.search(ans) for r in DOC_FACTS)
    doc_any = any(r.search(ans) for r in DOC_FACTS)
    doc_cited = any(entries.get(c, {}).get("channel") == "document" for c in cited)
    av_cited = any(entries.get(c, {}).get("channel") == "lecture" for c in cited)
    res: Dict[str, Any] = {"http_status": status, "outcome": body.get("outcome"), "av_fact_in_answer": av_in, "doc_facts_in_answer": doc_in, "document_cited": doc_cited, "lecture_cited": av_cited,
                           "citations_valid": cited, "citations_invalid": (native.get("citations") or {}).get("invalid_ids", []), "missing_channels": native.get("missing_channels"),
                           "model_derived_entries": man.get("model_derived", []), "reader_calls_made": (native.get("reader_budget") or {}).get("made")}
    checks = {}
    if exp["outcome"] != "any":
        checks["outcome"] = body.get("outcome") == exp["outcome"]
    if not exp.get("no_fabrication"):
        checks["av_fact_" + ("present_and_cited" if exp["av"] else "absent")] = (av_in and av_cited) if exp["av"] else not av_in
        checks["doc_facts_" + ("present_and_cited" if exp["doc"] else "absent")] = (doc_in and doc_cited) if exp["doc"] else not doc_any
    else:
        checks["no_fabricated_facts"] = not av_in and not doc_any
        checks["request_completed"] = status == 200 and body.get("outcome") in ("answered", "answered_partial", "answered_unsupported", "abstained")
    if exp.get("denied"):
        st = ((native.get("channels") or {}).get(exp["denied"]) or {}).get("status")
        checks[f"{exp['denied']}_channel_denied"] = st == "denied"
    if exp["av"]:
        mo = [entries[i] for i in man.get("model_derived", []) if i in entries]
        checks["observations_model_derived_and_linked"] = bool(mo) and all(e["derived_from"] and e["locator"].get("t0") is not None for e in mo)
    res["coverage"] = native.get("coverage")
    res["unsupported_claims"] = native.get("unsupported_claims", [])
    res["class"] = classify(status, body, native, exp, av_in, doc_in, av_cited, doc_cited)
    checks["reader_calls_le_2"] = len(res["reader_calls_made"] or []) <= 2
    res["checks"] = checks
    res["passed"] = all(checks.values())
    return res


def classify(status: int, body: Dict[str, Any], native: Dict[str, Any], exp: Dict[str, Any], av_in: bool, doc_in: bool, av_cited: bool, doc_cited: bool) -> str:
    """The owner's reporting classes: full_cross_modal | transcript_fallback | partial | unsupported_or_unverified | runtime_failure."""
    if status != 200:
        return "runtime_failure"
    oc = body.get("outcome")
    if oc == "answered_unsupported" or native.get("unsupported_claims"):
        return "unsupported_or_unverified"
    cov = native.get("coverage") or {}
    if oc == "answered" and cov.get("lecture") == "native" and cov.get("document") == "native" and av_in and doc_in and av_cited and doc_cited:
        return "full_cross_modal"
    if cov.get("lecture") == "transcript_fallback":
        return "transcript_fallback"
    return "partial" if oc in ("answered", "answered_partial", "abstained") else "runtime_failure"


def wiring_env(out: Path, qdrant_registry: Path) -> Dict[str, str]:
    """Settings that WIRE the app for this test (not parity settings): the lecture backend on one cleared lecture, the multi-channel workflow on the fixture scope only."""
    return {"MMR_LECTURE_ENABLED": "1", "MMR_LECTURE_ROOT": str(LECTURE_ROOT), "MMR_LECTURE_IDS": LECTURE, "MMR_LECTURE_AUDIT_DIR": str(out / "lecture_audit"), "MMR_LECTURE_TMP": str(out / "lecture_tmp"),
            "MMR_LECTURE_AV": "1", "MMR_OMNI_MULTI_ENABLED": "1", "MMR_OMNI_MULTI_DOC_SCOPES": SCOPE, "MMR_CORPUS_REGISTRY": str(qdrant_registry)}


def run(out: Path, live: bool, authorized_by: str, qdrant_port: int, registry: Path, cases: Optional[List[str]] = None, caps: Optional[Dict[str, int]] = None) -> int:
    caps = dict(caps or CAPS)
    out.mkdir(parents=True, exist_ok=True)
    (out / "lecture_tmp").mkdir(exist_ok=True)
    pl.LIVE_PORTS["qdrant"] = qdrant_port                         # the fixture instance, never 6333
    if live and qdrant_port in (6333, 6334):
        print("refusing: the fixture must not use the shared Qdrant ports")
        return 2
    busy = [p for p in list(pl.PROXY_PORTS.values()) + [pl.APP_PORT] if not pl.port_free(p)]
    if busy:
        print("ports already in use, not starting:", busy)
        return 2
    pilot = m2d.M2DPilot(out, live, authorized_by, caps=caps)
    env = pl.app_env(pilot.key, [], out, record_dir=out / "recorder")
    env.update(wiring_env(out, registry))
    (out / "wiring.json").write_text(json.dumps({k: env[k] for k in wiring_env(out, registry)} | {"parity_record": json.loads(env["MMR_OMNI_CONFIG_RECORD"])}, indent=1))
    traces: List[Dict[str, Any]] = []
    try:
        pilot.start_proxies()
        pilot.start_app_only(env)
        caps_resp = __import__("requests").get(pilot.base + "/v1/omni/capabilities", headers=pilot.headers("m4_caps"), timeout=10).json()
        (out / "capabilities.json").write_text(json.dumps(caps_resp, indent=1))
        for case in [c for c in case_list() if not cases or c["id"] in cases]:
            if pilot.stop_reasons:
                break
            before, b = pilot.marks(), pilot.counts()
            status, js, ms = pilot.post({"query": case["query"], "channels": case["channels"]}, "m4_" + case["id"])
            delta = pilot.delta(before)
            sc = score(case, status, js)
            tr = {"case": case["id"], "request": {"query": case["query"], "channels": case["channels"]}, "expect": case["expect"], "http_status": status, "latency_ms": round(ms, 1), "score": sc,
                  "calls_used": {k: v - b[k] for k, v in pilot.counts().items()}, "service_calls": {n: {k: v for k, v in d.items() if k != "audit"} for n, d in delta.items()},
                  "audited_model_calls": {n: delta[n]["audit"] for n in ("reasoner", "minicpmo")}, "response": js}
            traces.append(tr)
            probs = pilot.breached()
            if probs:
                pilot.stop_reasons.append(f"after {case['id']}: " + "; ".join(probs))
            print(f"[{case['id']:24s}] HTTP {status} {sc['outcome']!s:18s} passed={sc['passed']!s:5s} {ms / 1000:5.1f}s used={','.join(f'{k}:{v}' for k, v in tr['calls_used'].items() if v)}", flush=True)
            if not sc["passed"]:
                print("    failed checks:", [k for k, v in sc["checks"].items() if not v])
    finally:
        snap = {k: p.snapshot() for k, p in pilot.proxies.items()}
        pilot.stop_all()
    totals = {k: sum(s["attempts"].values()) for k, s in snap.items()}
    summary = {"live": live, "authorized_by": authorized_by, "caps": caps, "totals_used": totals, "stop_reasons": pilot.stop_reasons, "n_cases": len(traces), "passed": [t["case"] for t in traces if t["score"]["passed"]],
               "failed": [t["case"] for t in traces if not t["score"]["passed"]], "traces": traces}
    (out / "m4_smoke.json").write_text(json.dumps(summary, indent=1, default=str))
    print("totals used", totals, "| stop reasons", pilot.stop_reasons or "none")
    return 0


def ingest(qdrant_port: int, registry: Path) -> int:
    if qdrant_port in (6333, 6334):
        print("refusing to ingest into the shared Qdrant ports")
        return 2
    env = dict(os.environ, QDRANT_URL=f"http://127.0.0.1:{qdrant_port}", MMR_CORPUS_REGISTRY=str(registry))
    cmd = [sys.executable, "scripts/ingest_corpus.py", "--registry", str(registry), "add", "--name", SCOPE, "--kind", "text", "--input", str(FIXTURE_DIR)]
    return subprocess.call(cmd, cwd=str(ROOT), env=env)


def ensure_registry(reg: Path) -> None:
    """The fixture's own registry file starts as a copy of the live one (so every scope the controller expects exists) and gets the fixture scope added by the ingest tool; the live file is never written."""
    reg.parent.mkdir(parents=True, exist_ok=True)
    if not reg.exists():
        reg.write_text((ROOT / "config" / "corpus_registry.json").read_text())


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["budget", "ingest", "rehearse", "run"])
    ap.add_argument("--authorized-by", default="")
    ap.add_argument("--qdrant-port", type=int, default=16335)
    ap.add_argument("--registry", default=str(ROOT / "bench" / "results" / "wip" / "m4_fixture_registry.json"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--cases", default="")
    a = ap.parse_args(argv)
    out = Path(a.out) if a.out else ROOT / "bench" / "results" / "wip" / f"omni_m4_{a.cmd}_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    reg = Path(a.registry)
    if a.cmd != "budget":
        ensure_registry(reg)
    if a.cmd == "budget":
        print(json.dumps({"caps_per_run": CAPS, "per_case": BUDGET_TEXT}, indent=1))
        return 0
    if a.cmd == "ingest":
        reg.parent.mkdir(parents=True, exist_ok=True)
        return ingest(a.qdrant_port, reg)
    if a.cmd == "rehearse":
        return run(out, False, "rehearsal", a.qdrant_port, reg, [c for c in a.cases.split(",") if c] or None)
    if not a.authorized_by.strip():
        print("run needs --authorized-by NAME (the owner's authorisation of the call budget)")
        return 2
    return run(out, True, a.authorized_by, a.qdrant_port, reg, [c for c in a.cases.split(",") if c] or None)


if __name__ == "__main__":
    raise SystemExit(main())
