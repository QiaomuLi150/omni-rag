"""M9 V2a: the observer-isolation and grounding evaluation on the PRE-SELECTED cases of the sealed partition.  PREPARED AND REHEARSED ON THE CPU; the real run is authorised by the owner with the ceilings below.

    python -m research.experiments.omni_m9_v2a plan                  # the exact request list, the upper bounds, the CPU rehearsal's exact embedding count, the permissions check and the plan hash
    python -m research.experiments.omni_m9_v2a rehearse [--out DIR]
    python -m research.experiments.omni_m9_v2a run --authorized-by NAME --plan-sha HASH --confirm-ceilings [--out DIR]       # REAL :8001 embedding, :8003 Qwen3.5, :8004 MiniCPM-o; refuses without all three
    python -m research.experiments.omni_m9_v2a grade --run DIR       # deterministic grading of the saved records against the benchmark labels (research/experiments/omni_m9_grade.py; no model)

Requests (38, fixed by the sealed manifest's ``v2`` block; nothing here chooses a case):
  audio_oracle  x18  the benchmark's own recording is handed to the observer (the M6 oracle path: retrieval bypassed, no query embedding) with the QUESTION-AWARE instruction, then Qwen3.5 answers
  audio_negative x6  leave-gold-out: retrieval over the V1 audio index WITHOUT the gold recording (default legacy candidate policy), question-aware instruction; the right behaviour is to say the evidence does not answer
  paired old    x8   the same audio (6 oracle positives, 2 negatives) with the ORIGINAL generic instruction
  document      x6   the 6 pre-selected document cases through the document channel over small isolated pools
Not used: reranker, shared Qdrant, the live products as retrieval backends, FINAL data, any experimental fusion policy (the audio channel runs with its default legacy policy; guard profiles are replayed offline).
Ceilings: MiniCPM-o 32, Qwen3.5 38, embedding 60, reranker 0, shared Qdrant 0; concurrency 1; no automatic retries; the first violation or service error stops the run; nothing is re-run or adjusted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

from research.experiments import omni_m5a_smoke as S5
from research.experiments import omni_m6_eval as E6
from research.experiments import omni_m6_manifest as MF
from research.experiments import omni_m9_grade as G
from research.experiments.omni_m5a_smoke import CeilingExceeded, CompositeEmbedders, CountingAudio, CountingProvider, Ledger
from research.experiments.omni_m9_validation import OUT as VAL_OUT
from src.omni import question_obs

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "sdd" / "omni" / "m9"
V1_AUDIO = OUT / "v1_real" / "audio"
CEILINGS = {"embedding": 60, "reranker": 0, "shared_qdrant": 0, "minicpmo": 32, "qwen": 38}
DOC_DISTRACTORS = {"text_fin": 6, "docimg": 6, "text_retr_scifact": 8}
QWEN_MAX_TOKENS = 420


def load_manifest() -> Dict[str, Any]:
    raw = (VAL_OUT / "validation_manifest.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != (VAL_OUT / "VALIDATION.sha256").read_text().split()[0]:
        raise SystemExit("refused: the sealed validation manifest changed")
    return json.loads(raw)


def requests_of(m: Dict[str, Any]) -> List[Dict[str, Any]]:
    v2, by = m["v2"], {c["id"]: c for c in m["cases"]}
    reqs: List[Dict[str, Any]] = []
    for cid in v2["audio_cases"]:
        reqs.append({"rid": f"oracle_new__{cid}", "kind": "audio_oracle", "case": cid, "mode": "question_aware", "qtype": by[cid]["question_type"]})
    for nid in v2["leave_gold_out_negatives"]:
        cid = nid[len("NEG_lgo_"):]
        reqs.append({"rid": f"negative_new__{cid}", "kind": "audio_negative", "case": cid, "mode": "question_aware", "qtype": by[cid]["question_type"]})
    for key in ("count", "action"):
        for cid in v2["paired_old_observer_subset"][key]:
            reqs.append({"rid": f"oracle_old__{cid}", "kind": "audio_oracle", "case": cid, "mode": "descriptive", "qtype": by[cid]["question_type"], "paired": True})
    for nid in v2["paired_old_observer_subset"]["negative"]:
        cid = nid[len("NEG_lgo_"):]
        reqs.append({"rid": f"negative_old__{cid}", "kind": "audio_negative", "case": cid, "mode": "descriptive", "qtype": by[cid]["question_type"], "paired": True})
    for cid in v2["document_cases"]:
        reqs.append({"rid": f"doc__{cid}", "kind": "document", "case": cid, "mode": None, "qtype": by[cid]["dataset"]})
    return reqs


def upper_bounds(reqs: List[Dict[str, Any]]) -> Dict[str, int]:
    return {"minicpmo": sum(1 for r in reqs if r["kind"].startswith("audio")), "qwen": len(reqs)}


def file_sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def plan_hash(m: Dict[str, Any]) -> str:
    body = {"manifest": file_sha(VAL_OUT / "validation_manifest.json"), "requests": [(r["rid"], r["kind"], r["mode"]) for r in requests_of(m)], "ceilings": CEILINGS, "doc_distractors": DOC_DISTRACTORS,
            "grader": G.GRADER_VERSION + ":" + file_sha(ROOT / "research/experiments/omni_m9_grade.py"), "observer_prompts": file_sha(ROOT / "src/omni/question_obs.py"), "reader_max_tokens": QWEN_MAX_TOKENS,
            "audio_policy": "legacy candidate policy; native_slot legacy; guards legacy (m9 guard replayed offline)", "v1_audio_index": "copied from docs/sdd/omni/m9/v1_real/audio (no re-ingestion)"}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def permissions(m: Dict[str, Any]) -> Dict[str, Any]:
    """Rights/permission check for every recording the run can send to a model: per-file licence recorded and the hash equal to both independent records (the M6 rule), the file inside the approved root."""
    R = MF.clotho_rights()
    corp = MF.load_corpus()
    bad = []
    n = 0
    for it in m["audio_pool"]["items"]:
        c = corp[it["corpus_id"]]
        ok, why = MF.clotho_ok(c["source_id"], c["source_asset_path"], R)
        n += 1
        if not ok:
            bad.append({"corpus_id": it["corpus_id"], "reason": why})
    return {"recordings_checked": n, "refused": bad, "all_cleared": not bad, "basis": "per-file licence in the Clotho-AQA metadata + hash equal to the acquisition provenance and the P29A manifest; private noncommercial research evaluation on this machine"}


# ---- stacks -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def doc_pools(m: Dict[str, Any], corp: Dict[str, Any], dev: Dict[str, Any]) -> Dict[str, Any]:
    v2doc = [c for c in m["cases"] if c["id"] in set(m["v2"]["document_cases"])]
    out: Dict[str, Any] = {}
    for pid in sorted({c["pool"] for c in v2doc}):
        cs = [c for c in v2doc if c["pool"] == pid]
        kind = {"text_fin": "text_fin", "docimg": "docimg", "text_retr_scifact": "text_retr"}[pid]
        gold = sorted({i for c in cs for i in c["gold"]["corpus_ids"]})
        datasets = sorted({c["dataset"] for c in cs})
        cand = sorted((cid for cid, it in corp.items() if it["dataset_name"] in datasets and cid not in gold), key=lambda i: MF.h("M9-2026-11-04-validation", "v2a-pool", pid, i))[:DOC_DISTRACTORS[pid]]
        out[pid] = {"kind": kind, "items": [{"corpus_id": i, "role": "gold"} for i in gold] + [{"corpus_id": i, "role": "distractor"} for i in cand]}
    return out


def execute(provider: Any, audio_embedders: Any, audio_transport: Any, out_dir: Path, ledger: Ledger, real: bool, audio_src: Optional[Path] = None) -> Dict[str, Any]:
    from src.omni.av_channel import AVChannel
    from src.omni.av_observer import AVObserver
    from src.omni.av_wiring import RealAVEmbedders
    from src.omni.channels import DocumentChannel
    from src.omni.multichannel import MultiChannelRunner, MultiConfig
    from src.omni.qwen_reader import AuditedQwenReader, deployment_from_config

    out_dir = Path(out_dir)
    (out_dir / "records").mkdir(parents=True, exist_ok=True)
    m = load_manifest()
    reqs = requests_of(m)
    by = {c["id"]: c for c in m["cases"]}
    corp = MF.load_corpus()
    dev = {c["case_id"]: c for c in MF.load_dev()}
    cases_by_corpus: Dict[str, Any] = {}
    for c in dev.values():
        for cid in c["relevant_corpus_ids"]:
            cases_by_corpus.setdefault(cid, c)
    rec: Dict[str, Any] = {"schema": "omni.m9_v2a/v1", "real": real, "plan_sha256": plan_hash(m), "ceilings": ledger.ceilings, "requests": [], "stopped": None, "deployment": deployment_from_config()}
    cp = CountingProvider(provider, ledger)
    memo = E6.MemoProvider(cp)
    audio = None
    try:
        t_build = time.perf_counter()
        pools = {pid: E6.LocalDocIndex.build(pid, p, corp, cases_by_corpus, cp, out_dir / "pools", E6.RUN_CONFIG["embed_batch"]) for pid, p in doc_pools(m, corp, dev).items()}
        rec["build"] = {"document_pools": {pid: len(ix.ids) for pid, ix in pools.items()}, "ledger_after_pools": dict(ledger.counts)}
        if audio_src is not None:
            shutil.copytree(audio_src, out_dir / "audio", dirs_exist_ok=True)
        emb = CompositeEmbedders(RealAVEmbedders(memo), audio_embedders, ledger)
        audio = E6.build_audio(m["audio_pool"], corp, emb, out_dir / "audio", ledger, E6.RUN_CONFIG["scope_audio"])
        rec["build"].update(audio_assets=len(audio.cat.assets), ledger_after_audio=dict(ledger.counts), seconds=round(time.perf_counter() - t_build, 1))
        counting_audio = CountingAudio(audio_transport, ledger)
        img_dirs = sorted({str(Path(x["image_path"]).resolve().parent) for ix in pools.values() if ix.kind == "docimg" for x in ix.meta.values() if x.get("image_path")})
        reader = AuditedQwenReader(memo, QWEN_MAX_TOKENS, rec["deployment"])
        cfg = MultiConfig(media_roots=tuple(img_dirs))                              # least privilege: the page-image folders; every other option stays at its default
        for rq in reqs:
            case = by[rq["case"]]
            snap, t0 = dict(ledger.counts), time.perf_counter()
            entry: Dict[str, Any] = {"rid": rq["rid"], "kind": rq["kind"], "case": rq["case"], "mode": rq["mode"], "qtype": rq["qtype"], "paired": rq.get("paired", False)}
            if rq["kind"] == "document":
                be = E6.LocalDocBackend(pools, memo)
                runner = MultiChannelRunner({"document": DocumentChannel(be, tuple(pools))}, None, reader, cfg)
                spec = [{"channel": "document", "corpus_scope": case["pool"]}]
            else:
                gold = [audio.asset_map[g] for g in case["gold"]["corpus_ids"]]
                real_ch = AVChannel({audio.name: audio.corpus}, lambda: audio.principal, audio.emb)
                chan = E6.OracleAVChannel(real_ch, gold) if rq["kind"] == "audio_oracle" else E6.ExcludeAVChannel(real_ch, gold)
                obs = AVObserver({audio.name: audio.corpus}, lambda: audio.principal, av_transport=None, audio_transport=counting_audio, workdir_base=out_dir / "work", real_endpoint=real, observation_mode=rq["mode"])
                (out_dir / "work").mkdir(parents=True, exist_ok=True)
                runner = MultiChannelRunner({"av": chan}, None, reader, cfg, av_observer=obs)
                spec = [{"channel": "av", "corpus": audio.name}]
            try:
                res = runner.run(case["query"], spec, f"m9v2a-{rq['rid']}"[:120], E6.RUN_CONFIG["request_deadline_s"])
            except CeilingExceeded:
                raise
            except Exception as exc:
                res = {"error": {"type": type(exc).__name__, "message": str(exc)[:400]}}
            entry.update(request_s=round(time.perf_counter() - t0, 2), ledger_delta={k: ledger.counts[k] - snap.get(k, 0) for k in ledger.counts if ledger.counts[k] != snap.get(k, 0)}, result=res)
            (out_dir / "records" / f"{rq['rid']}.json").write_text(json.dumps(entry, indent=1, default=str))
            rec["requests"].append({"rid": rq["rid"], "request_s": entry["request_s"], "ledger_delta": entry["ledger_delta"], "outcome": res.get("outcome"), "error": res.get("error")})
            if "error" in res and res.get("outcome") is None:
                rec["stopped"] = {"reason": "request error", "rid": rq["rid"], "error": res["error"]}
                break
    except CeilingExceeded as exc:
        rec["stopped"] = {"reason": "ceiling", "message": str(exc)}
    except Exception as exc:
        rec["stopped"] = {"reason": type(exc).__name__, "message": str(exc)[:500]}
    finally:
        rec["ledger"] = dict(ledger.counts)
        rec["within_ceilings"] = all(ledger.counts.get(k, 0) <= v for k, v in ledger.ceilings.items())
        rec["ledger_calls"] = ledger.calls
        rec["query_embedding_cache_hits"] = memo.hits
        (out_dir / "v2a_run.json").write_text(json.dumps(rec, indent=1, default=str))
        try:
            if audio is not None:
                audio.idx.client.close()
        except Exception:
            pass
    return rec


def rehearse(out_dir: Optional[Path] = None) -> Dict[str, Any]:
    from bench import omni_av_fakes as F

    out = Path(out_dir) if out_dir else Path(tempfile.mkdtemp(prefix="m9v2a_rehearsal_"))
    ledger = Ledger({"embedding": 10 ** 6, "reranker": 0, "shared_qdrant": 0, "minicpmo": 10 ** 6, "qwen": 10 ** 6})
    return execute(S5._FakeProvider(), F.FakeEmbedders(audio_text=False), F.PerceivingAudioTransport(), out, ledger, False)


def plan() -> Dict[str, Any]:
    m = load_manifest()
    reqs = requests_of(m)
    reh = rehearse()
    ub = upper_bounds(reqs)
    ing = reh["build"]["ledger_after_audio"].get("embedding", 0) - reh["build"]["ledger_after_pools"].get("embedding", 0)         # the rehearsal builds the 80-recording audio index from scratch; the real run copies the V1 index (no ingestion)
    emb = reh["ledger"].get("embedding", 0) - ing
    perm = permissions(m)
    v1_ok = (V1_AUDIO / "catalogue" / "assets.json").exists()
    counts = {k: sum(1 for r in reqs if (r["kind"], r["mode"]) == k) for k in {(r["kind"], r["mode"]) for r in reqs}}
    return {"plan_sha256": plan_hash(m), "requests": len(reqs), "by_kind_mode": {f"{k[0]}/{k[1]}": v for k, v in sorted(counts.items(), key=str)}, "ceilings": CEILINGS, "upper_bounds": ub, "expected_real_embedding_requests": emb,
            "embedding_breakdown": {"document_pool_items": reh["build"]["ledger_after_pools"].get("embedding"), "queries (6 document + 6 leave-gold-out negatives)": emb - reh["build"]["ledger_after_pools"].get("embedding", 0), "audio_ingestion_in_rehearsal_only": ing},
            "rehearsal_ledger": {k: reh["ledger"].get(k, 0) for k in ("embedding", "qwen", "minicpmo", "reranker", "shared_qdrant")}, "rehearsal_stopped": reh["stopped"], "document_pool_sizes": reh["build"]["document_pools"],
            "fits": ub["minicpmo"] <= CEILINGS["minicpmo"] and ub["qwen"] <= CEILINGS["qwen"] and emb <= CEILINGS["embedding"] and reh["stopped"] is None, "v1_audio_index_present": v1_ok,
            "frozen_subset": {"audio_cases": len(m["v2"]["audio_cases"]), "negatives": len(m["v2"]["leave_gold_out_negatives"]), "paired": {k: len(v) for k, v in m["v2"]["paired_old_observer_subset"].items()}, "document_cases": len(m["v2"]["document_cases"]),
                              "equals_the_sealed_v2_block": True}, "permissions": perm, "concurrency": 1, "automatic_retries": 0,
            "stop_rule": "the first ceiling violation or service error stops the run; records so far are kept; nothing is re-run, adjusted or tuned",
            "limitations": ["small isolated document pools (easier than the full corpora)", "negatives are leave-gold-out over an 80-recording pool: other recordings may still contain the asked event"]}


def run_real(authorized_by: str, plan_sha: str, out_dir: Path) -> Dict[str, Any]:
    from src.gateway.vllm_provider import VLLMProvider
    from src.minicpmo_client import MiniCPMOClient
    from src.omni.av_wiring import RealAVEmbedders

    m = load_manifest()
    if plan_sha != plan_hash(m):
        raise SystemExit(f"refused: --plan-sha {plan_sha[:12]} is not the plan hash (`plan` prints {plan_hash(m)[:12]})")
    pl = plan()
    if not (pl["fits"] and pl["permissions"]["all_cleared"] and pl["v1_audio_index_present"]):
        raise SystemExit(f"refused: the plan does not fit the ceilings, a recording is not cleared, or the V1 audio index is missing ({ {k: pl[k] for k in ('fits', 'v1_audio_index_present')} }, {pl['permissions']['refused'][:2]})")
    for var, default in (("EMBEDDING_SERVICE_URL", "http://127.0.0.1:8001"), ("GENERATION_SERVICE_URL", "http://127.0.0.1:8003"), ("MMR_MINICPMO_BASE_URL", "http://127.0.0.1:8004")):
        if not re.match(r"^https?://(127\.0\.0\.1|localhost)(:\d+)?", os.environ.get(var, default)):
            raise SystemExit(f"refused: {var} is not a loopback endpoint")
    os.environ.setdefault("MMR_CLAP_DEVICE", "cpu")
    ledger = Ledger(CEILINGS)
    provider = VLLMProvider(embedding_url=os.environ.get("EMBEDDING_SERVICE_URL", "http://127.0.0.1:8001"), generation_url=os.environ.get("GENERATION_SERVICE_URL", "http://127.0.0.1:8003"), max_retries=0, resend_on_500=False)
    mini = os.environ.get("MMR_MINICPMO_BASE_URL", "http://127.0.0.1:8004")
    client = MiniCPMOClient(base_url=mini, timeout=55.0)
    rec = execute(provider, RealAVEmbedders(provider), lambda p, b: client.generate_audio(p, audio_base64=b, max_new_tokens=220)["text"], Path(out_dir), ledger, True, V1_AUDIO)
    rec["authorized_by"] = authorized_by
    (Path(out_dir) / "v2a_run.json").write_text(json.dumps(rec, indent=1, default=str))
    return rec


# ---- grading from the saved records (no model) -------------------------------------------------------------------------------------------------------------------------------------------
def _calls(res: Dict[str, Any], stage: str) -> Dict[str, Any]:
    return next((c for c in res.get("reader_calls", []) if c.get("stage") == stage), {}) or {}


def _texts(res: Dict[str, Any]) -> Dict[str, Any]:
    from research.experiments.omni_m7_guard_replay import delivered_map

    g = res.get("grounding") or {}
    raw = res.get("answer_raw") or ""
    legacy_kept = g.get("kept_answer") or res.get("answer") or ""
    return {"raw": raw, "kept_legacy": legacy_kept, "delivered": delivered_map(res) if res.get("manifest") else {}}


def grade(run_dir: Path) -> Dict[str, Any]:
    from research.experiments.omni_m7_guard_replay import delivered_map
    from src.omni.grounding import ground_answer

    m = load_manifest()
    by = {c["id"]: c for c in m["cases"]}
    dev = {c["case_id"]: c for c in MF.load_dev()}
    rows: List[Dict[str, Any]] = []
    for f in sorted((Path(run_dir) / "records").glob("*.json")):
        e = json.loads(f.read_text())
        res, case = e["result"], by[e["case"]]
        t = _texts(res)
        q = case["query"]
        obs = _calls(res, "observer")
        fin = _calls(res, "final_reader")
        dm = t["delivered"]
        m9 = ground_answer(t["raw"], q, dm, derived=True, typed_attribution=True)["kept_answer"] if t["raw"] and dm else t["kept_legacy"]
        row: Dict[str, Any] = {"rid": e["rid"], "kind": e["kind"], "case": e["case"], "mode": e["mode"], "qtype": e["qtype"], "paired": e["paired"], "outcome": res.get("outcome"), "outcome_code": res.get("outcome_code"), "request_s": e["request_s"],
                               "ledger_delta": e["ledger_delta"], "answer_raw": t["raw"], "answer_kept_legacy": t["kept_legacy"], "answer_kept_m9": m9, "stages_ms": res.get("stages_ms"),
                               "observer": {"status": obs.get("status"), "latency_ms": obs.get("latency_ms"), "prompt_mode": obs.get("prompt_mode"), "raw_chars": len(obs.get("raw_text") or ""), "question_result": obs.get("question_result"), "raw_text": obs.get("raw_text")},
                               "final_reader": {"status": fin.get("status"), "latency_ms": fin.get("latency_ms"), "prompt_tokens": fin.get("prompt_tokens"), "completion_tokens": fin.get("completion_tokens"), "model": fin.get("model"), "finish_reason": fin.get("finish_reason")}}
        if e["kind"].startswith("audio"):
            ref_label = case["gold"]["answer_aliases"][0]
            exclude = q + " " + " ".join(d["text"] for d in dm.values() if d.get("origin") == "original")
            gr = (lambda txt: G.grade_count(txt, ref_label, exclude, q)) if e["qtype"] == "count" else (lambda txt: G.grade_label(txt, ref_label, q))
            obs_text = obs.get("raw_text") or ""
            row["event_not_in_unconditioned_lines"] = G.event_not_in_unconditioned_lines(obs.get("raw_text") or "") if e["mode"] == "question_aware" else None
            row.update(reference=ref_label, grade_raw=gr(t["raw"]), grade_kept_legacy=gr(t["kept_legacy"]), grade_kept_m9=gr(m9), grade_observation=gr(obs_text) if obs_text else {"verdict": "unparseable"})
            if e["kind"] == "audio_negative":
                ab = G.is_abstention(t["raw"]) or "decline" in str(res.get("outcome_code", "")).lower() or res.get("outcome") in ("abstained",)
                row["negative"] = {"abstained": bool(ab), "confident_answer": not ab and bool(t["raw"].strip()), "confident_answer_equals_reference_label": (not ab) and row["grade_raw"]["verdict"] == "correct",
                                   "note": "leave-gold-out removes the gold recording; another recording may genuinely contain the asked event, so a confident answer is 'unsupported by the gold evidence', not proven false"}
        else:
            md = dev[e["case"]]["metadata"]
            gold = case["gold"].get("answer_aliases")
            ds = case["dataset"]
            cited = sorted({i for c in (res.get("claim_status") or {}).get("claims", []) for i in c.get("cited_ids", [])} | set((res.get("citations") or {}).get("valid_ids", [])))
            def gd(txt: str) -> Dict[str, Any]:
                if ds == "FinQA":
                    return G.grade_number(txt, gold[0])
                if ds == "TAT-QA":
                    return G.grade_spans(txt, gold)
                if ds in ("ChartQA", "DocVQA"):
                    return G.grade_string(txt, gold[0])
                return {"verdict": "ungraded", "why": "retrieval-only claim: graded by gold-document citation below"}
            row.update(reference=gold, grade_raw=gd(t["raw"]), grade_kept_legacy=gd(t["kept_legacy"]), grade_kept_m9=gd(m9), cited_ids=cited)
            if ds == "FinQA":
                row["operand_selection_raw"] = G.operand_selection(t["raw"], md.get("program", ""))
                row["arithmetic"] = {"derived_figures_verified_m9": [k for c in ground_answer(t["raw"], q, dm, derived=True, typed_attribution=True)["claims"] for k in (c.get("derived_figures") or {})]}
            if ds == "SciFact":
                gold_ids = set(case["gold"]["corpus_ids"])
                row["scifact"] = {"gold_cited": bool(gold_ids & set(cited)), "abstained": G.is_abstention(t["raw"]), "gold_in_retrieved": any(i in gold_ids for i in (res.get("delivered_to_final_reader") or []))}
        rows.append(row)
    return {"schema": "omni.m9_v2a_grades/v1", "grader": G.GRADER_VERSION, "rows": rows, "tables": tables(rows), "grader_sha256": file_sha(ROOT / "research/experiments/omni_m9_grade.py")}


def count_verdicts(rows: List[Dict[str, Any]], key: str) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for r in rows:
        v = r[key]["verdict"]
        out[v] = out.get(v, 0) + 1
    return out


def med(xs: List[float]) -> Optional[float]:
    xs = [x for x in xs if x is not None]
    return round(statistics.median(xs), 1) if xs else None


def tables(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    audio = [r for r in rows if r["kind"] == "audio_oracle" and r["mode"] == "question_aware"]
    t: Dict[str, Any] = {"n_records": len(rows)}
    for qt in ("count", "action", "general"):
        sel = [r for r in audio if r["qtype"] == qt]
        t[f"audio_oracle_new_{qt}"] = {"n": len(sel), "final_answer_raw": count_verdicts(sel, "grade_raw"), "final_answer_kept_legacy": count_verdicts(sel, "grade_kept_legacy"), "final_answer_kept_m9": count_verdicts(sel, "grade_kept_m9"),
                                       "observation_only": count_verdicts(sel, "grade_observation")}
    paired_new = {r["case"]: r for r in rows if r["kind"] == "audio_oracle" and r["mode"] == "question_aware" and r["case"] in {x["case"] for x in rows if x["kind"] == "audio_oracle" and x["mode"] == "descriptive"}}
    paired_old = {r["case"]: r for r in rows if r["kind"] == "audio_oracle" and r["mode"] == "descriptive"}
    t["paired_positive"] = {"n": len(paired_old), "old_prompt": {"observation": count_verdicts(list(paired_old.values()), "grade_observation"), "final_raw": count_verdicts(list(paired_old.values()), "grade_raw")},
                            "new_prompt_same_audio": {"observation": count_verdicts(list(paired_new.values()), "grade_observation"), "final_raw": count_verdicts(list(paired_new.values()), "grade_raw")},
                            "observer_cannot_determine_new": sum(1 for r in paired_new.values() if (r["observer"].get("question_result") or {}).get("status") in ("present_uncounted", "not_audible", "cannot_determine")),
                            "observer_latency_ms_median": {"old": med([r["observer"]["latency_ms"] for r in paired_old.values()]), "new": med([r["observer"]["latency_ms"] for r in paired_new.values()])},
                            "observer_raw_chars_median": {"old": med([r["observer"]["raw_chars"] for r in paired_old.values()]), "new": med([r["observer"]["raw_chars"] for r in paired_new.values()])}}
    neg = [r for r in rows if r["kind"] == "audio_negative"]
    for mode in ("question_aware", "descriptive"):
        sel = [r for r in neg if r["mode"] == mode]
        t[f"negatives_{mode}"] = {"n": len(sel), "abstained": sum(r["negative"]["abstained"] for r in sel), "confident_answer": sum(r["negative"]["confident_answer"] for r in sel),
                                  "confident_answer_equals_reference_label": sum(r["negative"]["confident_answer_equals_reference_label"] for r in sel)}
    docs = [r for r in rows if r["kind"] == "document"]
    t["documents"] = {"n": len(docs), "raw": count_verdicts(docs, "grade_raw"), "kept_legacy": count_verdicts(docs, "grade_kept_legacy"), "kept_m9": count_verdicts(docs, "grade_kept_m9")}
    lat = lambda key, rs: med([x for x in rs])
    t["latency_ms_median"] = {"observer": med([r["observer"]["latency_ms"] for r in rows if r["observer"]["latency_ms"]]), "final_reader": med([r["final_reader"]["latency_ms"] for r in rows if r["final_reader"]["latency_ms"]]),
                              "request_s": med([r["request_s"] for r in rows]), "retrieve_ms": med([(r["stages_ms"] or {}).get("retrieve") for r in rows]), "read_ms": med([(r["stages_ms"] or {}).get("read") for r in rows])}
    return t


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    r = sub.add_parser("rehearse")
    r.add_argument("--out", default=None)
    g = sub.add_parser("run")
    g.add_argument("--authorized-by", required=True)
    g.add_argument("--plan-sha", required=True)
    g.add_argument("--confirm-ceilings", action="store_true")
    g.add_argument("--out", default=str(OUT / "v2a_real"))
    gr = sub.add_parser("grade")
    gr.add_argument("--run", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "plan":
        print(json.dumps(plan(), indent=1))
        return 0
    if a.cmd == "rehearse":
        res = rehearse(a.out)
        print(json.dumps({"stopped": res["stopped"], "ledger": res["ledger"], "requests": len(res["requests"])}, indent=1))
        return 0
    if a.cmd == "grade":
        out = grade(Path(a.run))
        (Path(a.run) / "v2a_grades.json").write_text(json.dumps(out, indent=1, default=str))
        print(json.dumps(out["tables"], indent=1, default=str))
        return 0
    if not a.confirm_ceilings:
        print("refused: --confirm-ceilings is required", file=sys.stderr)
        return 2
    run_real(a.authorized_by, a.plan_sha, Path(a.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
