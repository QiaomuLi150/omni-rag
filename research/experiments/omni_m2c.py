"""M2-C: the 43 end-to-end DEV requests (Stage 3: 18 text/image QA; Stage 4: 25 audio/video) through the isolated omni app, recorder on, behind hard-capped counting proxies.

    python -m research.experiments.omni_m2c preflight [--out DIR]                       # offline, CPU only: cases, staged media, coverage, scorer self-check, predicted service use vs the caps
    python -m research.experiments.omni_m2c rehearse  [--out DIR]                       # the whole harness with NO upstream (every proxy refuses everything)
    python -m research.experiments.omni_m2c run --authorized-by NAME [--out DIR]         # LIVE: the owner's M2-C authorization; caps are constants
    python -m research.experiments.omni_m2c rescore DIR                                 # offline: derive the scores again from the saved raw predictions

Stack and safeguards are those of ``bench.omni_pilot`` / ``bench.omni_stage2`` (own process on a loopback port, API key, outbound guard limited to the proxy ports, CUDA hidden, HF offline, Qdrant read-only)
PLUS the M2-C Part A safeguards:
* media: the 43 assets are COPIED (sha256 verified against the DEV manifest) into a private staging folder and ``MMR_MEDIA_ROOTS`` is exactly that folder -- nothing else on the filesystem is opened.  Before
  every request the harness re-checks that its attachments exist and are covered (``src.omni.media``); a case that fails the check is recorded as a typed validation failure and is NOT sent.  The omni app
  runs the same gate (``MMR_OMNI_REQUIRE_MEDIA_ROOTS=1``).
* ASR: ``MMR_OMNI_ASR_FAIL_CLOSED=1`` -- if the MiniCPM-o transcription fails, the Whisper fallback raises instead of loading a model.
* The recorder is on (``MMR_OMNI_RECORD_DIR``): reader endpoint, modalities delivered, raw output, rerank passes, relevance-floor decision, observed upstream errors.
Caps (new for M2-C, combined for both stages): embedding 48, reranker 80, Qdrant 120 reads (0 writes), Qwen 40, MiniCPM-o 60.  Concurrency 1; one attempt per case; no retry; no change between cases.
Predictions (raw model output and the returned answer) are saved before and apart from any score.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import statistics
import sys
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import dev_bench as db  # noqa: E402
from bench import omni_pilot as pl  # noqa: E402
from bench import omni_smoke as sm  # noqa: E402
from bench.omni_stage2 import load_record, pct  # noqa: E402
from src.omni import media as md  # noqa: E402

CAPS_M2C = {"embedding": 48, "reranker": 80, "qdrant": 120, "reasoner": 40, "minicpmo": 60}
STAGE_ROWS = {3: ("TXT-QA-FIN", "TXT-QA-TAT", "IMG-QA-DOC", "IMG-QA-CHT"), 4: ("AUD-QA-CLO", "AUD-ASR-CV", "VID-FUN-MSR")}
EXPECTED_N = {3: 18, 4: 25}
# What each profile is expected to do, from the M2 pilot's observations (route, reason).  A deviation is reported as a routing observation, not as a failure by itself.
EXPECTED_ROUTE = {"TXT-QA-FIN": ("QWEN_TEXT", "REQUEST_SOURCE_CONTEXT"), "TXT-QA-TAT": ("QWEN_TEXT", "REQUEST_SOURCE_CONTEXT"), "IMG-QA-DOC": ("QWEN_IMAGE", "ATTACHED_IMAGE"),
                  "IMG-QA-CHT": ("QWEN_IMAGE", "ATTACHED_IMAGE"), "AUD-QA-CLO": ("MINICPM_AUDIO", "ATTACHED_AUDIO"), "AUD-ASR-CV": ("ASR_QWEN", "ATTACHED_AUDIO_TRANSCRIPTION"),
                  "VID-FUN-MSR": ("MINICPM_AV", "ATTACHED_VIDEO")}
ATTACH_KIND = {"IMG-QA-DOC": "image", "IMG-QA-CHT": "image", "AUD-QA-CLO": "audio", "AUD-ASR-CV": "audio", "VID-FUN-MSR": "video"}
# Per-request service use. MEASURED = the M2 pilot (Qwen QA 1 call; one MiniCPM-o call per ASR window; video = ASR windows + 1). CEILING = measured + the slack used to decide whether a stage may start.
QWEN_PER_REQUEST = {"TXT-QA-FIN": (1, 2), "TXT-QA-TAT": (1, 2), "IMG-QA-DOC": (1, 2), "IMG-QA-CHT": (1, 2), "AUD-QA-CLO": (0, 1), "AUD-ASR-CV": (0, 0), "VID-FUN-MSR": (0, 1)}
SERVICE_OF = {"embedding": "embedding", "reranker": "reranker", "qdrant": "qdrant", "reasoner": "reasoner", "minicpmo": "minicpmo"}


# ------------------------------------------------------------------------------------------------- cases and staging
def m2c_cases(stage: Optional[int] = None) -> List[Tuple[int, sm.Row, Dict[str, Any], Dict[str, Any]]]:
    rows = {r.id: r for r in sm.MATRIX}
    out = []
    for st in ((stage,) if stage else (3, 4)):
        for rid in STAGE_ROWS[st]:
            r = rows[rid]
            for c in sm.select(r.dataset, r.offset, r.n):
                out.append((st, r, c, sm.build_request(r, c, "production")))
    return out


def original_paths(req: Dict[str, Any]) -> Dict[str, str]:
    return {k: req[k] for k in ("image", "audio", "video") if req.get(k)}


def stage_media(cases, dest: Path) -> Dict[str, Dict[str, Any]]:
    """Copy every required asset into ``dest`` (private, 0700; files 0600) and verify its sha256 against the DEV manifest.  Returns ``{case_id: {kind, original, staged, sha256, bytes}}``."""
    dest.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(dest, 0o700)
    out: Dict[str, Dict[str, Any]] = {}
    for n, (st, row, case, req) in enumerate(cases, 1):
        for kind, src in original_paths(req).items():
            p = Path(src)
            name = f"{n:02d}_{re.sub(r'[^A-Za-z0-9]', '', case['case_id'])[:20]}{p.suffix.lower()}"
            tgt = dest / name
            shutil.copyfile(p, tgt)
            os.chmod(tgt, 0o600)
            h = sm.sha256_file(tgt)
            out[case["case_id"]] = {"kind": kind, "original_name": p.name, "staged": str(tgt), "staged_name": name, "sha256": h, "sha256_16": h[:16], "bytes": tgt.stat().st_size,
                                    "matches_dev_manifest_hash": h == case.get("source_asset_hash")}
    return out


def staged_request(req: Dict[str, Any], staged: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not staged:
        return dict(req)
    q = dict(req)
    q[staged["kind"]] = staged["staged"]
    return q


# ------------------------------------------------------------------------------------------------- CPU prediction of the MiniCPM-o windows (same functions the controller uses)
def predict_audio_use(path: str, kind: str, transcription_request: bool) -> Dict[str, Any]:
    """What the controller will do with an attached recording, decided by the SAME code it runs (CPU only, no service): speech seconds, whether ASR runs, and the number of MiniCPM-o transcription windows."""
    from src import audio as au
    from src.gateway.request_media import speech_dominates

    st = au.AsrSettings.from_env()
    samples = au._decode_audio(path)
    total = int(len(samples))
    spans = au._speech_spans(samples, st.window_seconds, st.merge_gap_seconds) if total else []
    speech_s = sum(e - s for s, e in spans) / au.SAMPLE_RATE
    duration = total / au.SAMPLE_RATE
    dominant = speech_dominates(duration, speech_s)
    long_rec = duration > 30.0
    asr_runs = bool(transcription_request or (dominant and (long_rec or kind == "video")))
    use_spans = spans or (au._fixed_spans(total, int(st.window_seconds * au.SAMPLE_RATE)) if (transcription_request and total) else [])
    windows = sum(1 for s, e in use_spans if e - s >= int(0.3 * au.SAMPLE_RATE)) if asr_runs else 0
    return {"duration_s": round(duration, 2), "speech_s": round(speech_s, 2), "speech_dominant": dominant, "long_recording": long_rec, "asr_runs": asr_runs, "asr_windows": windows}


def planned_use(row: sm.Row, audio_pred: Optional[Dict[str, Any]]) -> Tuple[Dict[str, int], Dict[str, int]]:
    """(measured-basis, ceiling) calls per service for one request."""
    q_exp, q_ceil = QWEN_PER_REQUEST[row.id]
    exp = {"embedding": 0, "reranker": 0, "qdrant": 0, "reasoner": q_exp, "minicpmo": 0}
    ceil = dict(exp, reasoner=q_ceil)
    if audio_pred is not None:
        w = audio_pred["asr_windows"]
        if row.id == "AUD-ASR-CV":
            exp["minicpmo"], ceil["minicpmo"] = w, w + 1
        elif row.id == "AUD-QA-CLO":
            exp["minicpmo"], ceil["minicpmo"] = w + (0 if audio_pred["asr_runs"] and audio_pred["long_recording"] else 1), w + 2          # + the one generate_audio call
        elif row.id == "VID-FUN-MSR":
            exp["minicpmo"], ceil["minicpmo"] = w + 1, w + 2                                                                              # + the one generate_video call
    return exp, ceil


# ------------------------------------------------------------------------------------------------- preflight
def scorer_selfcheck(cases) -> Dict[str, Any]:
    """The real 43 labels through the scorers: the gold itself must score as correct, a corrupted answer must not.  Catches a label the scorer cannot parse BEFORE any model is called."""
    problems, rows = [], []
    for st, row, case, req in cases:
        if row.kind == "video_functional":
            continue
        golds = db._aliases(case)
        good = golds[0] if golds else str(case.get("ground_truth"))
        bad = {"Clotho": "no" if str(good).lower() == "yes" else "yes", "Common Voice": "completely different words here"}.get(row.dataset, "zzz 987654321")
        g, b = sm.score_answer(case, good), sm.score_answer(case, bad)
        primary = {"FinQA": "numeric_match", "TAT-QA": "tatqa_correct", "DocVQA": "anls", "ChartQA": "relaxed_accuracy", "Clotho": "word_match", "Common Voice": "wer"}[row.dataset]
        ok_g = g[primary] == 0.0 if primary == "wer" else g[primary] == 1.0
        ok_b = b[primary] >= 0.5 if primary == "wer" else b[primary] == 0.0
        rows.append({"case_id": case["case_id"], "dataset": row.dataset, "primary": primary, "gold_scores": g[primary], "wrong_scores": b[primary]})
        if not (ok_g and ok_b):
            problems.append({"case_id": case["case_id"], "primary": primary, "gold_answer_scored": g, "wrong_answer_scored": b})
    return {"ok": not problems, "checked": len(rows), "problems": problems, "rows": rows}


def preflight(out: Path, caps: Optional[Dict[str, int]] = None, keep_staged: bool = False) -> Dict[str, Any]:
    caps = caps or CAPS_M2C
    checks: List[Dict[str, Any]] = []

    def add(name: str, ok: bool, detail: Any = "") -> None:
        checks.append({"check": name, "ok": bool(ok), "detail": detail})

    cases = m2c_cases()
    plan = json.loads((ROOT / "docs" / "sdd" / "omni" / "smoke_plan.json").read_text())
    planned = {r["id"]: r for r in plan["rows"]}
    reservation = json.loads((db.BENCH_DIR / "final_eval_reservation_manifest.json").read_text())
    for st in (3, 4):
        add(f"stage {st}: {EXPECTED_N[st]} cases", sum(1 for c in cases if c[0] == st) == EXPECTED_N[st], sum(1 for c in cases if c[0] == st))
    by_row: Dict[str, List[Tuple[Dict[str, Any], Dict[str, Any]]]] = defaultdict(list)
    for st, r, c, q in cases:
        by_row[r.id].append((c, q))
    for rid, lst in by_row.items():
        p = planned[rid]
        ids = [c["case_id"] for c, _ in lst]
        add(f"{rid}: case ids equal the predetermined plan", ids == p["case_ids"][:len(ids)] and len(ids) == p["n"], ids[:2])
        add(f"{rid}: requests (original paths) equal the planned requests (sha256)", [sm.req_hash(q) for _, q in lst] == p["request_sha256"])
    for st, r, c, q in cases:
        lk = sm.leak_check(c, q)
        add(f"{c['case_id'][:34]}: label present, no gold in the request, not a reserved FINAL case",
            sm.scorable(c) and not lk["errors"] and c["case_id"] not in reservation.get("reserved_case_ids", []) and c["original_source_id"] not in reservation.get("reserved_source_ids", []), lk["errors"][:2])
    stage_dir = out / "staged_media"
    staged = stage_media(cases, stage_dir)
    add("every staged asset equals its recorded DEV sha256", all(s["matches_dev_manifest_hash"] for s in staged.values()), f"{len(staged)} assets")
    roots = [stage_dir.resolve()]
    assets = [s["staged"] for s in staged.values()]
    mr = md.roots_are_minimal(roots, assets)
    add("MMR_MEDIA_ROOTS = exactly the private staging folder; every required asset is covered and readable", mr["ok"], {"roots": 1, "assets": len(assets)})
    add("the staging folder holds nothing but the required assets", sorted(p.name for p in stage_dir.iterdir()) == sorted(s["staged_name"] for s in staged.values()))
    cov = []
    for st, r, c, q in cases:
        try:
            cov.append({"case_id": c["case_id"], "covered": md.check_request_media({k: v for k, v in staged_request(q, staged.get(c["case_id"])).items() if k in md.KINDS}, roots)})
        except md.MediaCoverageError as e:
            cov.append({"case_id": c["case_id"], "error": e.code})
    add("fail-closed gate: every request's attachments pass the coverage check", all("error" not in x for x in cov), [x for x in cov if "error" in x][:3])
    try:
        md.check_asset("image", str(Path(__file__).resolve()), roots)
        add("fail-closed gate refuses a file outside the staging folder", False)
    except md.MediaCoverageError as e:
        add("fail-closed gate refuses a file outside the staging folder", e.code == md.NOT_COVERED, e.code)
    sc = scorer_selfcheck(cases)
    add("scorer self-check: each of the 38 labelled gold answers scores correct and a corrupted answer does not", sc["ok"], sc["problems"][:2])
    # predicted use
    pred_rows, use = [], {3: {"expected": Counter(), "ceiling": Counter()}, 4: {"expected": Counter(), "ceiling": Counter()}}
    for st, r, c, q in cases:
        ap = None
        if r.id in ("AUD-QA-CLO", "AUD-ASR-CV", "VID-FUN-MSR"):
            s = staged[c["case_id"]]
            try:
                ap = predict_audio_use(s["staged"], "video" if r.id == "VID-FUN-MSR" else "audio", transcription_request=sm.build_request(r, c, "production")["query"].lower().startswith("transcribe") or r.id == "AUD-ASR-CV")
            except Exception as exc:                                            # an unreadable asset: the coverage check above already failed; the planner must not crash
                add(f"{c['case_id'][:34]}: the CPU prediction of the audio use could run", False, f"{type(exc).__name__}: {str(exc)[:120]}")
                ap = {"duration_s": 0.0, "speech_s": 0.0, "speech_dominant": False, "long_recording": False, "asr_runs": False, "asr_windows": 0}
        exp, ceil = planned_use(r, ap)
        use[st]["expected"].update(exp)
        use[st]["ceiling"].update(ceil)
        pred_rows.append({"stage": st, "row": r.id, "case_id": c["case_id"], "audio": ap, "expected": exp, "ceiling": ceil})
    for st in (3, 4):
        for k in caps:
            add(f"stage {st}: ceiling for {k} ({use[st]['ceiling'][k]}) fits the cap ({caps[k]})", use[st]["ceiling"][k] <= caps[k])
    for k in caps:
        add(f"both stages, EXPECTED use of {k} ({use[3]['expected'][k] + use[4]['expected'][k]}) fits the cap ({caps[k]})", use[3]["expected"][k] + use[4]["expected"][k] <= caps[k])
    add("Stage 4 may start after Stage 3 if Stage 3 used no more than the cap minus Stage 4's ceiling (checked at run time)", True,
        {k: caps[k] - use[4]["ceiling"][k] for k in caps})
    if not keep_staged:
        shutil.rmtree(stage_dir, ignore_errors=True)
    return {"checks": checks, "ok": all(c["ok"] for c in checks), "caps": caps, "n_cases": len(cases), "predicted_use": pred_rows,
            "stage_totals": {str(st): {"expected": dict(use[st]["expected"]), "ceiling": dict(use[st]["ceiling"])} for st in (3, 4)}, "scorer_selfcheck": sc,
            "coverage": cov, "staging_dir_removed": not keep_staged,
            "basis": "expected = M2 pilot measurements (one Qwen call per QA request, one MiniCPM-o call per ASR window, video = windows + 1); ceiling adds slack (a second Qwen call, one extra window/call). Windows come from the controller's own VAD code run on CPU."}


# ------------------------------------------------------------------------------------------------- per-case analysis
def delivery_check(row: sm.Row, staged: Optional[Dict[str, Any]], calls: List[Dict[str, Any]], selected_ids: List[str]) -> Dict[str, Any]:
    """Did the expected input reach a model, and which one?  Native media to the answering model vs audio-derived text (ASR).  Verified by file name or hash prefix when the recorded call carries it."""
    kind = ATTACH_KIND.get(row.id)
    reader = [c for c in calls if c["role"] in ("reader", "minicpm_text")]
    asr = [c for c in calls if c["role"] == "asr"]

    def media_of(cs, kinds=(kind,)):
        return [m for c in cs for m in ((c.get("args") or {}).get("media") or []) if m and m.get("kind") in kinds]

    if kind is None:
        text_in = [c for c in reader if (c.get("args") or {}).get("prompt_chars")]
        named = sorted({i for c in text_in for i in (c.get("evidence_ids") or [])})
        return {"expected_input": "supplied source_context (text)", "reader_calls": len(reader), "evidence_ids_in_reader_prompt": named, "selected_ids": selected_ids,
                "intended_input_delivered": bool(text_in and set(selected_ids) & set(named)) if selected_ids else (False if not text_in else None)}
    rm, am = media_of(reader), media_of(asr, (kind, "audio"))                  # a video's soundtrack is transcribed as audio
    ident = lambda ms: any((m.get("name") == staged["staged_name"] or m.get("sha256_16") == staged["sha256_16"]) for m in ms) if staged else None
    if rm:
        state = "native_media_to_answering_model"
        verified = ident(rm)
    elif am:
        state = "asr_text_only" if reader or row.id == "AUD-ASR-CV" else "asr_only_no_reader"
        verified = None
    else:
        state, verified = "not_delivered", False
    return {"expected_input": kind, "state": state, "native_media_items_to_reader": len(rm), "media_items_to_asr": len(am), "identity_verified_by_name_or_hash": verified,
            "identity_note": "None = the recorded call does not identify the file (bytes re-encoded or re-windowed); the kind was delivered", "asr_derived_text_also_used": bool(am and rm),
            "intended_input_delivered": state in ("native_media_to_answering_model",) or (state == "asr_text_only" and row.id == "AUD-ASR-CV")}


def grounding(body: Dict[str, Any], ok: bool) -> Dict[str, Any]:
    if not ok:
        return {"available": False}
    cites = body.get("citations") or []
    delivered_ids = (body.get("evidence") or {}).get("delivered_ids")
    return {"available": True, "n_citations": len(cites), "all_cited_ids_were_delivered": (all(c.get("delivered") is True for c in cites) if cites else None),
            "all_citations_valid_per_backend": (all(c.get("valid") is True for c in cites) if cites else None), "verifier_status": (body.get("citation_issues") or {}).get("verifier_status"),
            "answer_text_cites_an_id": bool(re.search(r"\[[^\]\s]{3,}\]", str(body.get("answer") or ""))), "delivered_ids_reported": delivered_ids,
            "note": "structural only: a valid citation means the cited id was delivered to the reader, not that the answer is true"}


def classify_answer(row: sm.Row, rec: Dict[str, Any]) -> Dict[str, Any]:
    """One label per case: what, if anything, went wrong.  Retrieval does not apply (no corpus search in these requests): evidence is supplied or attached."""
    if rec.get("validation_failure"):
        return {"label": "validation_failure_not_sent", "layer": "preflight/media gate"}
    if not rec["ok"]:
        code = (rec.get("error") or {}).get("error_code")
        return {"label": "runtime_failure", "layer": "runtime/service", "error_code": code}
    exp = EXPECTED_ROUTE.get(row.id)
    route = (rec.get("route") or {}).get("backend_route"), (rec.get("route") or {}).get("backend_route_reason")
    if rec["outcome_class"] == "abstained":
        return {"label": "abstained", "layer": "backend abstention", "cause": ((rec.get("evidence_record") or {}).get("abstention") or {}).get("cause")}
    if exp and route != exp:
        deviation = {"routing_deviation": {"expected": list(exp), "got": list(route)}}
    else:
        deviation = {}
    d = rec.get("delivery") or {}
    if d.get("intended_input_delivered") is False:
        return {"label": "evidence_delivery_failure", "layer": "evidence delivery", **deviation}
    if row.kind == "video_functional":
        return {"label": "functional_completed" if rec["outcome_class"] in ("answered", "answered_unsupported") else "functional_incomplete", "layer": "functional only (no labels)", **deviation}
    a = (rec.get("scoring") or {}).get("answer") or {}
    primary = {"FinQA": "numeric_match", "TAT-QA": "tatqa_correct", "DocVQA": "anls", "ChartQA": "relaxed_accuracy", "Clotho": "word_match", "Common Voice": "wer"}[row.dataset]
    v = a.get(primary)
    correct = (v is not None and v <= 0.2) if primary == "wer" else (v is not None and v >= 0.5 if primary == "anls" else v == 1.0)
    if correct:
        return {"label": "correct", "layer": None, **deviation}
    secondary = [k for k in ("numeric_any", "contains_gold", "relaxed_accuracy_whole_answer") if a.get(k) == 1.0]
    if primary == "word_match" and a.get("yes_no_parsed") == 0.0:
        return {"label": "unparseable_answer", "layer": "reader output format (no yes/no in the answer)", **deviation}
    if secondary:
        return {"label": "wrong_by_primary_but_gold_present_in_answer", "layer": "scoring/verbosity (see secondary metrics)", "secondary_hits": secondary, **deviation}
    return {"label": "reader_error", "layer": "reader (input delivered, answer wrong)", **deviation}


def build_trace(stage: int, row: sm.Row, case: Dict[str, Any], req: Dict[str, Any], staged: Optional[Dict[str, Any]], status: int, js: Dict[str, Any], ms: float, delta: Dict[str, Any],
                record: Dict[str, Any]) -> Dict[str, Any]:
    tr = pl.trace_record(row, case, req, status, js, ms, delta)
    calls = record.get("calls", [])
    tr["stage"] = stage
    tr["matrix_id"] = row.id
    # the request as the model saw it: the file NAME only (never the server path)
    tr["attached_file"] = staged["original_name"] if staged else None
    reader_calls = [c for c in calls if c["role"] in ("reader", "minicpm_text")]
    asr_calls = [c for c in calls if c["role"] == "asr"]
    last_reader = (reader_calls or asr_calls or [None])[-1]
    tr["raw_model_output"] = (last_reader or {}).get("result", {}).get("text") if last_reader else None
    tr["raw_model_output_source"] = (f"recorder: {last_reader['client']}.{last_reader['method']} @ {last_reader['endpoint']}" if last_reader else None)
    tr["answer_scored_text"] = sm.strip_citation_tags(tr.get("answer_returned")) if tr.get("answer_returned") is not None else None
    ev = js.get("evidence") or {}
    tr["evidence_record"] = {"relevance_floor": ev.get("relevance_floor"), "abstention": ev.get("abstention"), "final_ranking": ev.get("final_ranking"), "evidence_forms": ev.get("evidence_forms"),
                             "upstream_errors_observed": ev.get("upstream_errors_observed"), "events": ev.get("events"), "rerank_passes_n": len(ev.get("rerank_passes") or [])} if tr["ok"] else None
    tr["recorder"] = {"found": bool(record), "n_calls": len(calls), "reader_endpoints": [{k: e.get(k) for k in ("role", "client", "method", "endpoint", "model", "calls")}
                                                                                         for e in (js.get("model_calls") or {}).get("reader_endpoints", [])] if tr["ok"] else None,
                      "modalities": js.get("modalities") if tr["ok"] else None, "calls": [{"seq": c["seq"], "role": c["role"], "call": f"{c['client']}.{c['method']}", "endpoint": c["endpoint"], "wall_ms": c["wall_ms"],
                                                                                         "error": c.get("error"), "delivered": c.get("delivered"), "output_chars": (c.get("result") or {}).get("text_chars")} for c in calls],
                      "events": record.get("events", []), "upstream_errors": record.get("upstream_errors", []), "unattributed_calls": record.get("unattributed_calls")}
    tr["delivery"] = delivery_check(row, staged, calls, tr.get("selected_ids") or [])
    tr["grounding"] = grounding(js, tr["ok"])
    tr["gold_answer"] = case.get("ground_truth") if row.kind != "video_functional" else None
    tr["proxy_error_statuses"] = {n: [p for p in d["paths"] if re.search(r"-> (?!2)\d{3}", p)] for n, d in delta.items()}
    tr["unexpected_service_use"] = {n: d["calls"] for n, d in delta.items() if n in ("embedding", "reranker", "qdrant") and d["calls"]}
    tr["classification"] = classify_answer(row, tr)
    return tr


# ------------------------------------------------------------------------------------------------- the run
def stage_order(items: List[Tuple[int, sm.Row, Dict[str, Any], Dict[str, Any]]]) -> List[int]:
    first, seen = [], set()
    for i, (st, r, c, q) in enumerate(items):
        if r.id not in seen:
            seen.add(r.id)
            first.append(i)
    return first + [i for i in range(len(items)) if i not in first]


def run(out: Path, live: bool, authorized_by: str, caps: Optional[Dict[str, int]] = None) -> int:
    caps = caps or CAPS_M2C
    out.mkdir(parents=True, exist_ok=True)
    pre = preflight(out, caps, keep_staged=True)
    (out / "preflight.json").write_text(json.dumps(pre, indent=1, default=str))
    if not pre["ok"]:
        print("PREFLIGHT FAILED:", [c for c in pre["checks"] if not c["ok"]][:5])
        shutil.rmtree(out / "staged_media", ignore_errors=True)
        return 2
    busy = [p for p in list(pl.PROXY_PORTS.values()) + [pl.APP_PORT] if not pl.port_free(p)]
    if busy:
        print("ports already in use, not starting:", busy)
        shutil.rmtree(out / "staged_media", ignore_errors=True)
        return 2
    cases = m2c_cases()
    stage_dir = out / "staged_media"
    roots = [stage_dir.resolve()]
    # bind this run to the files on disk: the staging folder the preflight just built (names are deterministic), hashes recomputed
    staged = {}
    for n, (st, row, case, req) in enumerate(cases, 1):
        for kind, src in original_paths(req).items():
            name = f"{n:02d}_{re.sub(r'[^A-Za-z0-9]', '', case['case_id'])[:20]}{Path(src).suffix.lower()}"
            p = stage_dir / name
            if not p.is_file():                                             # a missing staged copy: the request keeps its ORIGINAL path, which is outside the roots, so the gate refuses it
                continue
            h = sm.sha256_file(p)
            staged[case["case_id"]] = {"kind": kind, "original_name": Path(src).name, "staged": str(p), "staged_name": name, "sha256": h, "sha256_16": h[:16], "bytes": p.stat().st_size}
    pilot = pl.Pilot(out, live, authorized_by, caps=caps)
    rec_dir = out / "recorder"
    env = pl.app_env(pilot.key, roots, out, record_dir=rec_dir)
    env.update({"MMR_OMNI_REQUIRE_MEDIA_ROOTS": "1", "MMR_OMNI_ASR_FAIL_CLOSED": "1"})
    audit = pl.bypass_audit(env)
    (out / "bypass_audit.json").write_text(json.dumps(audit, indent=1))
    if not audit["ok"]:
        print("BYPASS AUDIT FAILED:", audit)
        shutil.rmtree(stage_dir, ignore_errors=True)
        return 2
    watch, gpu_pre, abort, reasons = None, None, threading.Event(), []
    version_before = code_version()
    (out / "code_version_before.json").write_text(json.dumps(version_before, indent=1))
    if live and ("no drift" not in version_before["eval_freeze"]):
        print("EVAL FREEZE CHECK FAILED:", version_before["eval_freeze"])
        shutil.rmtree(stage_dir, ignore_errors=True)
        return 2
    if live:
        from bench.e2e_smoke import Watch, preflight as gpu_preflight, service_gpus

        gpus = service_gpus()
        gpu_pre = gpu_preflight(gpus, allow_shared=True)
        (out / "gpu_preflight.json").write_text(json.dumps(gpu_pre, indent=1))
        if not gpu_pre["ok"]:
            print("GPU PREFLIGHT FAILED:", gpu_pre["problems"])
            shutil.rmtree(stage_dir, ignore_errors=True)
            return 2
        watch = Watch(gpus, abort, reasons, allow_shared=True)
        watch.start()
    traces: List[Dict[str, Any]] = []
    stage_notes: Dict[str, Any] = {}
    started = time.time()
    raw_dir = out / "raw"
    raw_dir.mkdir(exist_ok=True)
    n_done = 0
    try:
        pilot.start_app(env)
        cap_state = lambda: {k: caps[k] - v for k, v in pilot.counts().items()}
        for st in (3, 4):
            items = [c for c in cases if c[0] == st]
            if pilot.stop_reasons or abort.is_set():
                stage_notes[str(st)] = {"started": False, "reason": "stopped before this stage: " + "; ".join(pilot.stop_reasons or reasons)}
                break
            # the stage may start only if its CEILING fits what is left of the combined caps
            ceil = pre["stage_totals"][str(st)]["ceiling"]
            left = cap_state()
            short = {k: (ceil.get(k, 0), left[k]) for k in left if ceil.get(k, 0) > left[k]}
            if short:
                stage_notes[str(st)] = {"started": False, "reason": f"budget mismatch: stage ceiling exceeds what is left of the caps {short}"}
                pilot.stop_reasons.append(f"stage {st} not started: budget mismatch {short}")
                break
            stage_notes[str(st)] = {"started": True, "calls_before": pilot.counts(), "ceiling": ceil, "left_before": left}
            order = stage_order(items)
            n_rows = len({r.id for _, r, _, _ in items})
            for pos, i in enumerate(order):
                s, row, case, req0 = items[i]
                if pilot.stop_reasons or abort.is_set():
                    break
                if pos == n_rows:                                           # round 1 done: project this stage's use over all its cases (observed / expected, scaled)
                    used = {k: v - stage_notes[str(st)]["calls_before"][k] for k, v in pilot.counts().items()}
                    r1 = {items[x][2]["case_id"] for x in order[:n_rows]}
                    exp_r1 = {k: sum(p["expected"][k] for p in pre["predicted_use"] if p["case_id"] in r1) for k in used}
                    exp_all = {k: ceil_expected(pre, st, k) for k in used}
                    proj = {k: (round(used[k] / exp_r1[k] * exp_all[k], 1) if exp_r1[k] else float(used[k] + (exp_all[k] - exp_r1[k]))) for k in used}
                    over = {k: (proj[k], stage_notes[str(st)]["left_before"][k]) for k in used if proj[k] > stage_notes[str(st)]["left_before"][k]}
                    (out / f"projection_after_round1_stage{st}.json").write_text(json.dumps({"used_in_stage": used, "expected_round1": exp_r1, "expected_stage": exp_all, "projected_stage": proj,
                                                                                            "left_before_stage": stage_notes[str(st)]["left_before"], "over": over}, indent=1))
                    if over:
                        pilot.stop_reasons.append(f"stage {st}: projected usage over what is left of the caps after round 1: {over}")
                        break
                stg = staged.get(case["case_id"])
                req = staged_request(req0, stg)
                rid = f"m2c_s{st}_" + re.sub(r"\W", "_", case["case_id"])[:48]
                # fail-closed media gate, harness side, before anything is sent
                try:
                    md.check_request_media({k: v for k, v in req.items() if k in md.KINDS}, roots)
                except md.MediaCoverageError as exc:
                    n_done += 1
                    tr = {"stage": st, "matrix_id": row.id, "dataset": row.dataset, "case_id": case["case_id"], "query": req0["query"], "ok": False, "validation_failure": {"code": exc.code, "message": exc.message, "details": exc.details},
                          "http_status": None, "classification": {"label": "validation_failure_not_sent", "layer": "preflight/media gate"}, "timings_ms": {"client_total": 0.0}, "service_calls": {}, "scoring": {"answer": None}}
                    traces.append(tr)
                    print(f"{n_done:2d} {row.id:12s} NOT SENT {exc.code}", flush=True)
                    continue
                before = pilot.marks()
                status, js, ms = pilot.post(req, rid)
                delta = pilot.delta(before)
                record = load_record(rec_dir, rid)
                tr = build_trace(st, row, case, req0, stg, status, js, ms, delta, record)
                n_done += 1
                traces.append(tr)
                # predictions first, apart from the scores
                (raw_dir / f"{n_done:02d}_{row.id}.json").write_text(json.dumps({"case_id": case["case_id"], "request": {k: (stg["original_name"] if k in md.KINDS else v) for k, v in req0.items()}, "http_status": status, "response": js,
                                                                              "raw_model_output": tr["raw_model_output"]}, default=str))
                problems = pilot.breached()
                if problems:
                    pilot.stop_reasons.append(f"after {case['case_id']}: " + "; ".join(problems))
                if tr["unexpected_service_use"]:
                    stage_notes[str(st)].setdefault("unexpected_service_use", []).append({"case_id": case["case_id"], "calls": tr["unexpected_service_use"]})
                if (record.get("unattributed_calls") or 0) > 0:
                    pilot.stop_reasons.append(f"after {case['case_id']}: a model call could not be attributed to a request")
                if abort.is_set():
                    pilot.stop_reasons.append("GPU guard: " + "; ".join(reasons))
                if pilot.proc.poll() is not None:
                    pilot.stop_reasons.append("the omni app process exited")
                print(f"{n_done:2d} S{st} {row.id:12s} HTTP {status} {tr['classification']['label']:34s} {ms / 1000:6.1f}s calls=" + ",".join(f"{n}:{d['calls']}" for n, d in delta.items() if d["calls"]), flush=True)
            stage_notes[str(st)]["calls_after"] = pilot.counts()
            (out / f"stage{st}_traces.json").write_text(json.dumps({"stage": st, "traces": [t for t in traces if t["stage"] == st], "notes": stage_notes[str(st)]}, indent=1, default=str))
    finally:
        if watch is not None:
            watch.stop_flag.set()
        snap = {k: p.snapshot() for k, p in pilot.proxies.items()}
        pilot.stop_all()
        shutil.rmtree(stage_dir, ignore_errors=True)                       # the staged copies are removed; their hashes are in the traces / preflight
    log = (out / "omni_app.log").read_text()
    summary = {"authorized_by": authorized_by, "live": live, "caps": caps, "media_roots": [str(r) for r in roots], "staged_media_removed": not stage_dir.exists(),
               "totals_used": {k: sum(s["attempts"].values()) for k, s in snap.items()}, "proxy_snapshots": snap, "stop_reasons": pilot.stop_reasons, "wall_s": round(time.time() - started, 1),
               "stage_notes": stage_notes, "code_version_before": version_before, "code_version_after": code_version(), "bypass_audit": audit, "gpu_preflight": gpu_pre, "gpu_watch": watch.summary() if watch else None,
               "app_log_guard_refusals": log.count("refused by MMR_OUTBOUND_ALLOW_PORTS"), "app_log_tracebacks": log.count("Traceback"), "app_log_media_outside_roots": log.count("outside MMR_MEDIA_ROOTS"),
               "app_log_whisper_loaded": len(re.findall(r"Loading faster-whisper|WhisperModel|Whisper is running", log)), "recorder_dir_mode": oct((rec_dir.stat().st_mode & 0o777)) if rec_dir.exists() else None,
               "traces": traces}
    (out / "m2c_traces.json").write_text(json.dumps(summary, indent=1, default=str))
    rescore(out)
    print("totals used:", summary["totals_used"], "caps:", caps, "stop:", pilot.stop_reasons or "none")
    return 1 if pilot.stop_reasons else 0


def code_version() -> Dict[str, Any]:
    """The commit the run was made from (read-only git) and whether the tree had uncommitted changes; the evaluation-freeze check before and after."""
    import subprocess

    def sh(*a: str) -> str:
        return subprocess.run(list(a), cwd=str(ROOT), capture_output=True, text=True, timeout=60).stdout.strip()

    return {"commit": sh("git", "rev-parse", "HEAD"), "tags_at_head": sh("git", "tag", "--points-at", "HEAD").split(), "dirty_files": [l for l in sh("git", "status", "--porcelain").splitlines() if not l.startswith("??")],
            "eval_freeze": sh(sys.executable, "-m", "bench.eval_freeze", "check")}


def ceil_expected(pre: Dict[str, Any], st: int, key: str) -> float:
    return float(pre["stage_totals"][str(st)]["expected"].get(key, 0))


# ------------------------------------------------------------------------------------------------- scores derived offline from the saved raw predictions
def rescore(directory: Path) -> Dict[str, Any]:
    """Derive the scores again from ``raw/*.json`` (predictions saved by the run) and the DEV labels; no service is contacted.  The result is written to ``scores_derived.json`` and compared with the in-run scores."""
    t = json.loads((directory / "m2c_traces.json").read_text())
    rows = {r.id: r for r in sm.MATRIX}
    cases = {c["case_id"]: (st, r, c) for st, r, c, q in m2c_cases()}
    out, mismatches = [], []
    for f in sorted((directory / "raw").glob("*.json")):
        raw = json.loads(f.read_text())
        st, row, case = cases[raw["case_id"]]
        ev = sm.evaluate(row, case, raw["http_status"], raw["response"], 0.0)
        out.append({"case_id": case["case_id"], "matrix_id": row.id, "answer": ev["answer"], "functional": ev["functional"]})
        tr = next((x for x in t["traces"] if x["case_id"] == case["case_id"]), None)
        if tr and tr.get("scoring", {}).get("answer") != ev["answer"]:
            mismatches.append(case["case_id"])
    res = {"note": "derived offline from raw/ (predictions saved before scoring) and the DEV labels", "n": len(out), "differs_from_in_run_scores": mismatches, "scores": out}
    (directory / "scores_derived.json").write_text(json.dumps(res, indent=1, default=str))
    return res


# ------------------------------------------------------------------------------------------------- CLI
def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("preflight", "rehearse", "run"):
        p = sub.add_parser(name)
        p.add_argument("--out", default=None)
        if name == "run":
            p.add_argument("--authorized-by", required=True)
    p = sub.add_parser("rescore")
    p.add_argument("dir")
    a = ap.parse_args(argv)
    os.chdir(ROOT)
    if a.cmd == "rescore":
        r = rescore(Path(a.dir))
        print(json.dumps({"n": r["n"], "differs": r["differs_from_in_run_scores"]}))
        return 0
    out = Path(a.out) if a.out else ROOT / "bench" / "results" / "wip" / f"omni_m2c_{a.cmd}_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "preflight":
        pre = preflight(out)
        (out / "preflight.json").write_text(json.dumps(pre, indent=1, default=str))
        bad = [c for c in pre["checks"] if not c["ok"]]
        print(f"{len(pre['checks']) - len(bad)}/{len(pre['checks'])} checks ok; caps {pre['caps']}")
        print("stage totals:", json.dumps(pre["stage_totals"]))
        for c in bad:
            print("FAIL", c["check"], c["detail"])
        return 0 if pre["ok"] else 2
    if a.cmd == "rehearse":
        return run(out, live=False, authorized_by="rehearsal (no upstream)")
    if not a.authorized_by.strip():
        ap.error("--authorized-by must name the authorizing person")
    return run(out, live=True, authorized_by=a.authorized_by)


if __name__ == "__main__":
    raise SystemExit(main())
