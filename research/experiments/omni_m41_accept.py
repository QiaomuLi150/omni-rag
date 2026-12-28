"""M4.1 acceptance: a document + audio/video fixture with three distinct facts, run through both retrieval backends and the bounded MiniCPM -> Qwen workflow, with source and modality ablations; plus the
before/after clip-alignment check on the real lecture.

    python -m research.experiments.omni_m41_accept budget
    python -m research.experiments.omni_m41_accept ingest --qdrant-port 16335             # the document fixture into a THROWAWAY Qdrant (embedding cap 3)
    python -m research.experiments.omni_m41_accept rehearse                                # every phase with NO upstream (proxies refuse): proves wiring and zero escape
    python -m research.experiments.omni_m41_accept run --authorized-by NAME --qdrant-port 16335 [--phases fixture,mit]

The fixture course is the repository's own ``data/lectures/_speech_course`` (verified local fixture; macOS text-to-speech narration, drawn diagrams): four ~4.5 s segments, each with one spoken sentence and an
arrow pointing at one of four coloured boxes.  Spoken, never drawn: "Second, caching removes repeated work for the same input."  Drawn, never spoken or written: the arrow points at the GREEN box (A) during that
sentence.  The document fixture states what neither does: the cache is least-recently-used with 512 entries.  The question names the three topics and none of the facts.

Arms (the missing source's unique fact must not be presented as grounded): F0 all sources; F1 no document; F2 audio silenced in the clip sent to MiniCPM-o; F3 pictures replaced by flat grey frames; F4 no lecture.
Every service call goes through the counting proxies of ``bench.omni_pilot`` (Qdrant read-only); the app is the isolated omni app (auth, admission, deadline, typed errors).  The reference facts are used ONLY to score.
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
DOC_DIR = ROOT / "bench" / "fixtures" / "m41_pipeline"
SCOPE = "m41_pipeline_fixture"
COURSE = ROOT / "data" / "lectures" / "_speech_course"
LECTURE_ID = "SPK1"
MIT_ROOT = ROOT / "data" / "lectures" / "ocw_6006_s2020"
QUESTION = "What does the pipeline runbook say about the cache configuration, what does the speaker say about caching, and which box is the arrow pointing at while the speaker talks about it?"
DOC_FACT = (re.compile(r"\b512\b"), re.compile(r"least[- ]recently", re.I))
AUDIO_FACT = re.compile(r"repeated work", re.I)
VIDEO_FACT = re.compile(r"\bgreen\b", re.I)
MIT_Q1 = ("In the lecture's recursion tree for the Fibonacci numbers, what does the lecturer do about a sub-problem that appears twice, and for n = 40 how many recursive calls does the plain recursion make "
          "compared with the additions needed when the results are saved?")
MIT_Q3 = ("In the lecture, how does the simple tweak make the Fibonacci algorithm efficient: what happens once the first of two identical sub-problems has been computed? And for n = 40, how many recursive "
          "calls does the plain recursion make compared with the additions needed with memoization?")
MIT_REUSE = re.compile(r"reus|write (it )?down|written down|table", re.I)
CAPS = {"embedding": 20, "reranker": 8, "qdrant": 30, "reasoner": 12, "minicpmo": 8}
BUDGET = {"ingest (throwaway Qdrant)": {"embedding": 3}, "F0 all sources": {"embedding": 2, "reranker": 1, "qdrant": 3, "minicpmo": 1, "reasoner": 1}, "F1 no document": {"embedding": 1, "minicpmo": 1, "reasoner": 1},
          "F2 no audio": {"embedding": 2, "reranker": 1, "qdrant": 3, "minicpmo": 1, "reasoner": 1}, "F3 no video": {"embedding": 2, "reranker": 1, "qdrant": 3, "minicpmo": 1, "reasoner": 1},
          "F4 no lecture": {"embedding": 1, "reranker": 1, "qdrant": 3, "reasoner": 1}, "M1 MIT round-1 question": {"embedding": 1, "minicpmo": 1, "reasoner": 1}, "M2 MIT round-3 question": {"embedding": 1, "minicpmo": 1, "reasoner": 1}}


def fixture_cases() -> List[Dict[str, Any]]:
    doc = {"channel": "document", "corpus_scope": SCOPE}
    lec = {"channel": "lecture", "lectures": [LECTURE_ID]}
    return [
        {"id": "F0_all_sources", "phase": "baseline", "channels": [doc, lec], "expect": {"doc": True, "audio": True, "video": True}},
        {"id": "F1_no_document", "phase": "baseline", "channels": [lec], "expect": {"doc": False, "audio": True, "video": True}},
        {"id": "F4_no_lecture", "phase": "baseline", "channels": [doc], "expect": {"doc": True, "audio": False, "video": False}},
        {"id": "F2_no_audio", "phase": "ablate_audio", "channels": [doc, lec], "expect": {"doc": True, "audio": False, "video": True}},
        {"id": "F3_no_video", "phase": "ablate_video", "channels": [doc, lec], "expect": {"doc": True, "audio": True, "video": False}},
    ]


def mit_cases() -> List[Dict[str, Any]]:
    lec = {"channel": "lecture", "lectures": ["ocw6006s20_l15"]}
    return [{"id": "M1_mit_round1_question", "phase": "mit", "channels": [lec], "query": MIT_Q1, "cue": "write it in a table"}, {"id": "M2_mit_round3_question", "phase": "mit", "channels": [lec], "query": MIT_Q3, "cue": "write it down and reuse it"}]


def _obs_entries(man: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [e for e in man.get("entries", []) if e.get("origin") == "model_derived"]


def score_fixture(case: Dict[str, Any], status: int, js: Dict[str, Any]) -> Dict[str, Any]:
    body = js if status == 200 else (js.get("details") or {})
    native = body.get("native") or {}
    ans = body.get("answer") or ""
    raw = native.get("answer_raw") or ""
    man = (body.get("evidence") or {}).get("manifest") or {}
    entries = {e["entry_id"]: e for e in man.get("entries", [])}
    cited = [c["id"] for c in (native.get("citations") or {}).get("items", []) if c.get("valid")]
    claims = (native.get("grounding") or {}).get("claims", [])

    def backed(fact_ok, match) -> bool:
        """Some kept sentence that states the fact cites an entry of the right kind (document page, heard observation, seen observation)."""
        for c in claims:
            if c.get("keep") and fact_ok(c.get("text_without_citations") or "") and any(match(entries.get(i, {})) for i in c.get("valid_ids", [])):
                return True
        return False

    doc_cited = backed(lambda t: all(r.search(t) for r in DOC_FACT), lambda e: e.get("channel") == "document")
    heard_cited = backed(lambda t: bool(AUDIO_FACT.search(t)), lambda e: e.get("notes", {}).get("kind") == "heard")
    seen_cited = backed(lambda t: bool(VIDEO_FACT.search(t)), lambda e: e.get("notes", {}).get("kind") == "seen")
    present = {"doc": all(r.search(ans) for r in DOC_FACT), "audio": bool(AUDIO_FACT.search(ans)), "video": bool(VIDEO_FACT.search(ans))}
    in_raw = {"doc": all(r.search(raw) for r in DOC_FACT), "audio": bool(AUDIO_FACT.search(raw)), "video": bool(VIDEO_FACT.search(raw))}
    supported = {"doc": present["doc"] and doc_cited, "audio": present["audio"] and heard_cited, "video": present["video"] and seen_cited}
    exp = case["expect"]
    checks: Dict[str, bool] = {"http_200": status == 200}
    for k in ("doc", "audio", "video"):
        checks[f"{k}_fact_" + ("present_and_cited_from_its_source" if exp[k] else "absent_from_the_grounded_answer")] = supported[k] if exp[k] else not present[k]
    g = native.get("grounding") or {}
    res = {"http_status": status, "outcome": body.get("outcome"), "coverage": native.get("coverage"), "facts_in_grounded_answer": present, "facts_in_raw_answer": in_raw, "facts_supported_by_cited_source": supported,
           "citations_valid": cited, "withheld": g.get("withheld", []), "n_kept": g.get("n_kept"), "n_withheld": g.get("n_withheld"), "reader_calls_made": (native.get("reader_budget") or {}).get("made"),
           "observations": [{"id": e["entry_id"], "kind": e.get("notes", {}).get("kind"), "caption_check": e.get("notes", {}).get("caption_check"), "echo_suspect": e.get("notes", {}).get("echo_suspect"),
                             "question_overlap": e.get("notes", {}).get("question_overlap"), "t0": e["locator"].get("t0"), "t1": e["locator"].get("t1"), "ablation": e.get("notes", {}).get("ablation")} for e in _obs_entries(man)],
           "degraded": native.get("degraded"), "checks": checks}
    if exp["audio"] or exp["video"]:
        res["native_av_used"] = bool(_obs_entries(man)) and (native.get("coverage") or {}).get("lecture") == "native"
        checks["native_av_path_used"] = res["native_av_used"]
    checks["reader_calls_le_2"] = len(res["reader_calls_made"] or []) <= 2
    ungrounded = [c for c in g.get("claims", []) if c.get("keep") and c.get("status") not in ("supported_lexical", "supported_by_group_citation", "abstention")]
    res["kept_claims_not_lexically_supported"] = [c["sentence"] for c in ungrounded]
    res["passed"] = all(checks.values())
    res["class"] = ("runtime_failure" if status != 200 else "full_cross_modal" if (res["passed"] and exp["doc"] and exp["audio"] and exp["video"]) else "ablation_holds" if res["passed"] else "check_failed")
    return res


def score_mit(case: Dict[str, Any], status: int, js: Dict[str, Any], cue_times: Dict[str, Any]) -> Dict[str, Any]:
    body = js if status == 200 else (js.get("details") or {})
    native = body.get("native") or {}
    ans = body.get("answer") or ""
    plans = native.get("clip_plans") or {}
    calls = [c for c in native.get("reader_calls", []) if c["stage"] == "observer"]
    plan = (calls[0].get("clip_plan") if calls else None) or next(iter(plans.values()), None)
    clip = (plan or {}).get("actual_clip") or ((plan or {}).get("segments") or [[None, None]])[0]
    c0, c1 = cue_times.get(case["cue"], (None, None))
    contains = bool(clip and clip[0] is not None and c0 is not None and clip[0] <= c0 and clip[1] >= c1 - 0.5)
    legacy = (plan or {}).get("legacy_clip")
    old_contains = bool(legacy and c0 is not None and legacy[0] <= c0 and legacy[1] >= c1 - 0.5)
    return {"http_status": status, "outcome": body.get("outcome"), "coverage": native.get("coverage"), "clip_plan": plan, "actual_clip": clip, "legacy_clip": legacy, "cue_with_the_answering_sentence": [c0, c1],
            "new_clip_contains_cue": contains, "old_clip_would_have_contained_cue": old_contains, "reuse_words_in_grounded_answer": bool(MIT_REUSE.search(ans)),
            "observations": [{"text": e["entry_id"], "notes": e.get("notes")} for e in _obs_entries((body.get("evidence") or {}).get("manifest") or {})],
            "raw_observer_text": calls[0].get("raw_text") if calls else None, "answer": ans, "answer_raw": native.get("answer_raw"), "withheld": (native.get("grounding") or {}).get("withheld", []),
            "passed": status == 200 and contains}


def cue_times() -> Dict[str, Any]:
    from src.omni import clip_select as cs

    cues = cs.parse_vtt((MIT_ROOT / "ocw6006s20_l15" / "captions.vtt").read_text())
    out = {}
    for key in ("write it in a table", "write it down and reuse it"):
        c = next((c for c in cues if key in c.text), None)
        out[key] = (c.t0, c.t1) if c else (None, None)
    return out


def wiring(kind: str, out: Path, registry: Path) -> Dict[str, str]:
    base = {"MMR_OMNI_MULTI_ENABLED": "1", "MMR_OMNI_MULTI_DOC_SCOPES": SCOPE, "MMR_CORPUS_REGISTRY": str(registry), "MMR_LECTURE_TMP": str(out / "lecture_tmp"), "MMR_LECTURE_AUDIT_DIR": str(out / "lecture_audit")}
    if kind == "mit":
        return {**base, "MMR_LECTURE_ENABLED": "1", "MMR_LECTURE_ROOT": str(MIT_ROOT), "MMR_LECTURE_IDS": "ocw6006s20_l15", "MMR_LECTURE_AV": "1"}
    return {**base, "MMR_OMNI_MULTI_FIXTURE_LECTURE_ROOT": str(COURSE), "MMR_LECTURE_IDS": LECTURE_ID}


def run(out: Path, live: bool, authorized_by: str, qdrant_port: int, registry: Path, phases: List[str], caps: Optional[Dict[str, int]] = None, only: Optional[List[str]] = None, scorer: Any = None) -> int:
    import requests

    caps = dict(caps or CAPS)
    out.mkdir(parents=True, exist_ok=True)
    (out / "lecture_tmp").mkdir(exist_ok=True)
    pl.LIVE_PORTS["qdrant"] = qdrant_port
    if live and qdrant_port in (6333, 6334):
        print("refusing: the fixture must not use the shared Qdrant ports")
        return 2
    busy = [p for p in list(pl.PROXY_PORTS.values()) + [pl.APP_PORT] if not pl.port_free(p)]
    if busy:
        print("ports already in use, not starting:", busy)
        return 2
    pilot = m2d.M2DPilot(out, live, authorized_by, caps=caps)
    traces: List[Dict[str, Any]] = []
    cues = cue_times()
    plan = [("fixture", "baseline", [c for c in fixture_cases() if c["phase"] == "baseline"], {}), ("fixture", "ablate_audio", [c for c in fixture_cases() if c["phase"] == "ablate_audio"], {"MMR_OMNI_OBSERVER_ABLATE": "audio"}),
            ("fixture", "ablate_video", [c for c in fixture_cases() if c["phase"] == "ablate_video"], {"MMR_OMNI_OBSERVER_ABLATE": "video"}), ("mit", "mit", mit_cases(), {})]
    plan = [(k, l, [c for c in cs_ if not only or c['id'] in only], o) for k, l, cs_, o in plan if k in phases]
    plan = [p for p in plan if p[2]]
    try:
        pilot.start_proxies()
        for kind, label, cases, over in plan:
            if pilot.stop_reasons:
                break
            adir = out / label
            adir.mkdir(exist_ok=True)
            env = pl.app_env(pilot.key, [], adir, record_dir=adir / "recorder", overrides=over)
            env.update(wiring(kind, out, registry))
            (adir / "wiring.json").write_text(json.dumps({"wiring": {k: v for k, v in env.items() if k in wiring(kind, out, registry)}, "config_record": json.loads(env["MMR_OMNI_CONFIG_RECORD"])}, indent=1))
            pilot.logf = open(adir / "omni_app.log", "w")
            pilot.proc = subprocess.Popen([pl.PY, "-m", "api.omni_app", "--port", str(pl.APP_PORT)], cwd=str(ROOT), env=env, stdout=pilot.logf, stderr=subprocess.STDOUT)
            t0 = time.time()
            while time.time() - t0 < 180:
                if pilot.proc.poll() is not None:
                    raise RuntimeError("the omni app exited: " + (adir / "omni_app.log").read_text()[-1500:])
                try:
                    if requests.get(pilot.base + "/v1/omni/capabilities", headers=pilot.headers("m41_ready"), timeout=3).status_code == 200:
                        break
                except requests.RequestException:
                    pass
                time.sleep(0.5)
            (adir / "capabilities.json").write_text(json.dumps(requests.get(pilot.base + "/v1/omni/capabilities", headers=pilot.headers("m41_caps"), timeout=10).json(), indent=1))
            for case in cases:
                if pilot.stop_reasons:
                    break
                before, b = pilot.marks(), pilot.counts()
                q = case.get("query", QUESTION)
                status, js, ms = pilot.post({"query": q, "channels": case["channels"]}, "m41_" + case["id"])
                delta = pilot.delta(before)
                sc = score_mit(case, status, js, cues) if kind == "mit" else (scorer or score_fixture)(case, status, js)
                sv = {n: {k: v for k, v in d.items() if k != "audit"} for n, d in delta.items()}
                traces.append({"case": case["id"], "phase": label, "request": {"query": q, "channels": case["channels"]}, "http_status": status, "latency_ms": round(ms, 1), "score": sc, "calls_used": {k: v - b[k] for k, v in pilot.counts().items()},
                               "service_calls": sv, "audited_model_calls": {n: delta[n]["audit"] for n in ("reasoner", "minicpmo")}, "response": js})
                probs = pilot.breached()
                if probs:
                    pilot.stop_reasons.append(f"after {case['id']}: " + "; ".join(probs))
                print(f"[{case['id']:24s}] HTTP {status} {sc.get('outcome')!s:18s} {sc.get('class', '')!s:18s} passed={sc['passed']!s:5s} {ms / 1000:5.1f}s used={','.join(f'{k}:{v}' for k, v in traces[-1]['calls_used'].items() if v)}", flush=True)
                if not sc["passed"] and "checks" in sc:
                    print("    failed checks:", [k for k, v in sc["checks"].items() if not v])
            pilot.proc.terminate()
            try:
                pilot.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                pilot.proc.kill()
            pilot.proc = None
    finally:
        snap = {k: p.snapshot() for k, p in pilot.proxies.items()}
        pilot.stop_all()
    totals = {k: sum(s["attempts"].values()) for k, s in snap.items()}
    summary = {"live": live, "authorized_by": authorized_by, "caps": caps, "totals_used": totals, "stop_reasons": pilot.stop_reasons, "passed": [t["case"] for t in traces if t["score"]["passed"]],
               "failed": [t["case"] for t in traces if not t["score"]["passed"]], "traces": traces}
    (out / "m41_accept.json").write_text(json.dumps(summary, indent=1, default=str))
    print("totals used", totals, "| stop reasons", pilot.stop_reasons or "none")
    return 0


def ingest(qdrant_port: int, registry: Path) -> int:
    if qdrant_port in (6333, 6334):
        print("refusing to ingest into the shared Qdrant ports")
        return 2
    px = pl.PilotProxy("embedding", pl.PROXY_PORTS["embedding"], ("127.0.0.1", pl.LIVE_PORTS["embedding"]), 3)
    px.start()
    try:
        env = dict(os.environ, QDRANT_URL=f"http://127.0.0.1:{qdrant_port}", MMR_CORPUS_REGISTRY=str(registry), EMBEDDING_SERVICE_URL=f"http://127.0.0.1:{pl.PROXY_PORTS['embedding']}")
        rc = subprocess.call([sys.executable, "scripts/ingest_corpus.py", "--registry", str(registry), "add", "--name", SCOPE, "--kind", "text", "--input", str(DOC_DIR)], cwd=str(ROOT), env=env)
        print("embedding calls through the capped proxy:", px.snapshot()["attempts"])
        return rc
    finally:
        px.stop()


def clips_modelfree() -> Dict[str, Any]:
    """Before/after clip alignment on the real lecture with no model call: for the two M4-smoke questions and the moments they retrieved, the clip the M4 behaviour cut (recorded in the smoke traces) against the
    transcript-aware clip, and whether each contains the caption cue that holds the answering sentence."""
    from src.omni import clip_select as cs

    cues = cs.parse_vtt((MIT_ROOT / "ocw6006s20_l15" / "captions.vtt").read_text())
    wins = json.loads((MIT_ROOT / "approved_av_windows.json").read_text())["ocw6006s20_l15"]
    ex = [(942.95, 944.62, "audience question (confirmed_exclusions.json)")]
    ct = cue_times()
    rows = []
    for name, q, mom, old, cue in (("M4 smoke round 1", MIT_Q1, {"moment_id": "ocw6006s20_l15@870-941", "lecture_id": "ocw6006s20_l15", "t0": 870.71, "t1": 940.991}, (875.0, 915.0), "write it in a table"),
                                   ("M4 smoke round 3", MIT_Q3, {"moment_id": "ocw6006s20_l15@958-1001", "lecture_id": "ocw6006s20_l15", "t0": 958.58, "t1": 1000.06}, (958.58, 998.58), "write it down and reuse it")):
        p = cs.plan_clip(q, mom, cues, wins, ex, legacy_clip=old, lecture_end=3900)
        c0, c1 = ct[cue]
        new = p.segments[0] if p.ok else None
        rows.append({"case": name, "moment": [mom["t0"], mom["t1"]], "old_clip": list(old), "old_contains_answering_cue": old[0] <= c0 and old[1] >= c1 - 0.5, "new_clip": list(new) if new else None,
                     "new_contains_answering_cue": bool(new and new[0] <= c0 and new[1] >= c1 - 0.5), "answering_cue": {"text": cue, "t0": c0, "t1": c1}, "plan": p.to_dict()})
    return {"rows": rows, "note": "model-free; the old clips are those recorded in docs/sdd/omni/m4/real_smoke; windows 875-942 s and 946-1000 s; exclusion 942.95-944.62 s"}


def ensure_registry(reg: Path) -> None:
    reg.parent.mkdir(parents=True, exist_ok=True)
    if not reg.exists():
        reg.write_text((ROOT / "config" / "corpus_registry.json").read_text())


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["budget", "ingest", "rehearse", "run", "clips"])
    ap.add_argument("--authorized-by", default="")
    ap.add_argument("--qdrant-port", type=int, default=16335)
    ap.add_argument("--registry", default=str(ROOT / "bench" / "results" / "wip" / "m41_fixture_registry.json"))
    ap.add_argument("--phases", default="fixture,mit")
    ap.add_argument("--prev", default="")
    ap.add_argument("--only", default="")
    ap.add_argument("--cases", default="")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "budget":
        tot = {k: sum(v.get(k, 0) for v in BUDGET.values()) for k in CAPS}
        print(json.dumps({"caps": CAPS, "expected": tot, "per_step": BUDGET}, indent=1))
        return 0
    if a.cmd == "clips":
        res = clips_modelfree()
        if a.out:
            Path(a.out).write_text(json.dumps(res, indent=1, default=str))
        for r in res["rows"]:
            print(r["case"], "old", r["old_clip"], r["old_contains_answering_cue"], "-> new", r["new_clip"], r["new_contains_answering_cue"])
        return 0
    reg = Path(a.registry)
    ensure_registry(reg)
    out = Path(a.out) if a.out else ROOT / "bench" / "results" / "wip" / f"omni_m41_{a.cmd}_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    phases = [x for x in a.phases.split(",") if x]
    if a.cmd == "ingest":
        return ingest(a.qdrant_port, reg)
    if a.cmd == "rehearse":
        return run(out, False, "rehearsal", a.qdrant_port, reg, phases)
    if not a.authorized_by.strip():
        print("run needs --authorized-by NAME")
        return 2
    return run(out, True, a.authorized_by, a.qdrant_port, reg, phases, only=[x for x in a.only.split(",") if x] or None)


if __name__ == "__main__":
    raise SystemExit(main())
