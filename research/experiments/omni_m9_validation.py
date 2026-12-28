"""M9: the SEALED validation partition for the audio-retrieval, observation and grounding fixes - drawn by hash from cases no Omni artifact has touched, frozen before any fix is evaluated.

    python -m research.experiments.omni_m9_validation build      # writes docs/sdd/omni/m9/validation_manifest.json + VALIDATION.sha256 (deterministic: same inputs -> same bytes)
    python -m research.experiments.omni_m9_validation check      # recomputes everything from the sources; non-zero exit on any drift
    python -m research.experiments.omni_m9_validation show

Rules (all fixed here, none look at a model output or at a case's content):
  * candidates = DEV-UNIFIED-v2 cases that (a) no Omni/lecture milestone artifact mentions, (b) are not one of the M6 manifest cases or their bases (the exposed regression set; the 14 Qwen3.5 smoke inputs are a subset of them),
    (c) pass the same eligibility filters as the M6 manifest (rights recorded and hash-equal for Clotho, non-yes/no answers, renderable pages, gold in the corpus);
  * order = sha256(seed : stratum : case id); the first n of each stratum are taken;
  * Clotho strata = the question's request type from ``src.omni.question_obs.request_type`` (count / action / other); at most ``MAX_PER_ASSET`` questions per recording so a few recordings cannot dominate;
  * the V2 subset and its paired old-observer subset are chosen HERE, from this frozen set by the same hash rule, before any V1 result exists;
  * the audio pool = the gold recordings + hash-ordered distractor recordings of the same dataset (rights checked), sized so that ingestion + query embeddings fit the V1 embedding ceiling;
  * no reserved FINAL data is read (the reservation manifest names no case; asserted).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from research.experiments import omni_m6_manifest as M6
from src.omni import question_obs

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "sdd" / "omni" / "m9"
SCHEMA = "omni.m9_validation/v1"
SEED = "M9-2026-11-04-validation"
CLOTHO_QUOTA = {"count": 20, "action": 20, "general": 30}
MAX_PER_ASSET = 2
DOC_QUOTA = [("FinQA", 3), ("TAT-QA", 3), ("ChartQA", 2), ("DocVQA", 2), ("SciFact", 2)]
V2_CLOTHO = {"count": 8, "action": 5, "general": 5}
V2_DOC = [("FinQA", 2), ("TAT-QA", 1), ("ChartQA", 1), ("DocVQA", 1), ("SciFact", 1)]
V2_NEGATIVES = {"count": 3, "action": 3}                      # leave-gold-out negatives built from V2 count/action cases (question-induced-hallucination check)
V2_PAIRED = {"count": 4, "action": 2, "negative": 2}          # the small fixed subset on which the OLD observer prompt is also run
POOL_TOTAL_ASSETS = 80                                        # gold recordings + distractors; ingestion = 1 embedding request per recording
V1_EMBEDDING_CEILING = 150


def h(*parts: str) -> str:
    return hashlib.sha256(":".join(parts).encode()).hexdigest()


def exposed_ids(dev_ids: set) -> Dict[str, str]:
    """case id -> why it is exposed."""
    out: Dict[str, str] = {}
    for cid, e in M6.exposure_ledger(dev_ids).items():
        if e["omni"]:
            out[cid] = "mentioned in an Omni/lecture milestone artifact: " + e["omni"][0]
    m6 = json.loads((M6.OUT / "manifest.json").read_text())
    for c in m6["cases"]:
        out.setdefault(c["id"], "M6 manifest case (exposed regression set)")
        if c.get("derived_from"):
            out.setdefault(c["derived_from"], "base of an M6 negative")
    return out


def build() -> Dict[str, Any]:
    dev = M6.load_dev()
    by_id = {c["case_id"]: c for c in dev}
    corp = M6.load_corpus()
    R = M6.clotho_rights()
    final_res = json.load(open(M6.BENCH / "final_eval_reservation_manifest.json"))
    assert final_res["reserved_case_ids"] == [] and final_res["reserved_source_ids"] == [], "the FINAL reservation names data: stop and ask the owner"
    exp = exposed_ids(set(by_id))
    audit = json.load(open(M6.BENCH / "dataset_license_audit.json"))
    led = M6.exposure_ledger(set(by_id))

    def doc_ok(c: Dict[str, Any]) -> bool:
        gt = c["ground_truth"]
        if c["dataset_name"] in ("FinQA", "TAT-QA"):
            if not gt or (isinstance(gt, str) and not gt.strip()):
                return False
            page = M6.render_page(c)
            return bool(page) and 200 <= len(page) <= 9000
        if c["dataset_name"] in ("DocVQA", "ChartQA"):
            return Path(c["source_asset_path"]).is_file()
        if c["dataset_name"] == "SciFact":
            return len(c["relevant_corpus_ids"]) >= 1 and all(i in corp for i in c["relevant_corpus_ids"])
        return False

    def clotho_case_ok(c: Dict[str, Any]) -> bool:
        gt = c["ground_truth"]
        if not gt or (gt[0].lower() in ("yes", "no")):
            return False
        return M6.clotho_ok(c["original_source_id"], c["source_asset_path"], R)[0]

    # ---- Clotho: strata by request type, at most MAX_PER_ASSET per recording -------------------------------------------------------------------------------------------------------------
    clo = sorted((c for c in dev if c["dataset_name"] == "Clotho" and c["case_id"] not in exp), key=lambda c: h(SEED, "clotho", c["case_id"]))
    taken: List[Dict[str, Any]] = []
    per_asset: Dict[str, int] = {}
    counts = {k: 0 for k in CLOTHO_QUOTA}
    avail = {k: 0 for k in CLOTHO_QUOTA}
    for c in clo:
        t = question_obs.request_type(c["query_or_question"])
        if not clotho_case_ok(c):
            continue
        avail[t] += 1
        if counts[t] >= CLOTHO_QUOTA[t] or per_asset.get(c["original_source_id"], 0) >= MAX_PER_ASSET:
            continue
        counts[t] += 1
        per_asset[c["original_source_id"]] = per_asset.get(c["original_source_id"], 0) + 1
        taken.append(c)
    cases: List[Dict[str, Any]] = [M6.case_record(c, "validation_sealed", "answer_labeled", corp, led, audit, R) | {"question_type": question_obs.request_type(c["query_or_question"])} for c in taken]
    # ---- document cases ----------------------------------------------------------------------------------------------------------------------------------------------------------------------
    for ds, n in DOC_QUOTA:
        pool = sorted((c for c in dev if c["dataset_name"] == ds and c["case_id"] not in exp), key=lambda c: h(SEED, "doc", ds, c["case_id"]))
        take = [c for c in pool if doc_ok(c)][:n]
        for c in take:
            kind = "retrieval_only" if ds == "SciFact" else "answer_labeled"
            cases.append(M6.case_record(c, "validation_sealed", kind, corp, led, audit, R))
    cases.sort(key=lambda c: c["id"])
    # ---- the audio pool (isolated, fixed): gold recordings + distractors ------------------------------------------------------------------------------------------------------------------
    gold_assets = sorted({a for c in cases if c["dataset"] == "Clotho" for a in c["gold"]["corpus_ids"]})
    gold_set = set(gold_assets)
    cand = sorted((cid for cid, it in corp.items() if it["dataset_name"] == "Clotho" and cid not in gold_set and f"Clotho:{it['source_id']}" not in gold_set), key=lambda i: h(SEED, "pool", i))
    distract: List[str] = []
    for cid in cand:
        if len(gold_assets) + len(distract) >= POOL_TOTAL_ASSETS:
            break
        it = corp[cid]
        if M6.clotho_ok(it["source_id"], it["source_asset_path"], R)[0]:
            distract.append(cid)
    pool_items = [{"corpus_id": i, "role": "gold"} for i in gold_assets] + [{"corpus_id": i, "role": "distractor"} for i in distract]
    n_q = len({c["query"] for c in cases if c["dataset"] == "Clotho"})
    # ---- V2 subset and the paired subset, chosen now ---------------------------------------------------------------------------------------------------------------------------------------
    clo_cases = [c for c in cases if c["dataset"] == "Clotho"]
    v2_audio: List[str] = []
    by_type: Dict[str, List[str]] = {}
    for t, n in V2_CLOTHO.items():
        ids = sorted((c["id"] for c in clo_cases if c["question_type"] == t), key=lambda i: h(SEED, "v2", t, i))[:n]
        by_type[t] = ids
        v2_audio += ids
    v2_doc: List[str] = []
    for ds, n in V2_DOC:
        v2_doc += sorted((c["id"] for c in cases if c["dataset"] == ds), key=lambda i: h(SEED, "v2", ds, i))[:n]
    v2_neg = {t: sorted(by_type[t], key=lambda i: h(SEED, "v2neg", t, i))[:n] for t, n in V2_NEGATIVES.items()}
    neg_ids = [f"NEG_lgo_{i}" for t in v2_neg for i in v2_neg[t]]
    paired = {"count": sorted(by_type["count"], key=lambda i: h(SEED, "pair", i))[:V2_PAIRED["count"]], "action": sorted(by_type["action"], key=lambda i: h(SEED, "pair", i))[:V2_PAIRED["action"]],
              "negative": sorted(neg_ids, key=lambda i: h(SEED, "pairneg", i))[:V2_PAIRED["negative"]]}
    for ids in paired.values():
        pass
    planned = len(pool_items) + n_q
    return {"schema": SCHEMA, "seed": SEED, "sealed_before_any_fix_was_evaluated": True,
            "selection_rule": "order by sha256(seed:stratum:case id); first n per stratum that pass the M6 eligibility filters; Clotho: at most %d questions per recording; strata of Clotho = question_obs.request_type" % MAX_PER_ASSET,
            "exclusions": {"exposed_cases_excluded": len(exp), "rule": "Omni/lecture milestone artifacts that mention the case, the 25 M6 manifest cases and the bases of M6 negatives (the 14 Qwen3.5 smoke inputs are among them)"},
            "final_data": {"reservation_manifest": str((M6.BENCH / "final_eval_reservation_manifest.json").relative_to(M6.RAG)), "reserved_case_ids": 0, "accessed": False},
            "availability": {"clotho_eligible_unexposed_by_type": avail, "taken_by_type": counts, "cases_per_recording_max": MAX_PER_ASSET, "distinct_gold_recordings": len(gold_assets)},
            "cases": cases,
            "audio_pool": {"items": pool_items, "n_gold": len(gold_assets), "n_distractors": len(distract), "title_policy": "neutral title 'audio recording <hash8>' (as in M6); no file name or description reaches the index",
                           "limitation": "an isolated pool of %d recordings: retrieval here is easier than over the full corpus; hit rates are optimistic" % len(pool_items)},
            "v1_plan": {"queries": n_q, "recordings_to_ingest": len(pool_items), "planned_embedding_requests": planned, "ceiling": V1_EMBEDDING_CEILING, "fits": planned <= V1_EMBEDDING_CEILING,
                        "note": "ingestion = 1 embedding request per recording (neutral title); each distinct query = 1 embedding request (query cache); the CLAP audio-space towers are local and not counted"},
            "v2": {"audio_cases": v2_audio, "audio_by_type": by_type, "document_cases": v2_doc, "leave_gold_out_negatives": neg_ids, "paired_old_observer_subset": paired,
                   "chosen": "by the same hash rule, from this frozen set, before any V1 result; not changed by V1"},
            "regression_set": {"meaning": "exposed: M6 manifest cases, the 4 exposed Clotho cases, the 14 Qwen3.5 smoke inputs, the 60 M6 outputs; used to diagnose and for regression tests, never to validate",
                               "manifest": "docs/sdd/omni/m6/manifest.json"}}


def canon(m: Dict[str, Any]) -> str:
    return json.dumps(m, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def write(m: Dict[str, Any]) -> str:
    OUT.mkdir(parents=True, exist_ok=True)
    text = canon(m)
    (OUT / "validation_manifest.json").write_text(text)
    d = hashlib.sha256(text.encode()).hexdigest()
    (OUT / "VALIDATION.sha256").write_text(f"{d}  validation_manifest.json\n")
    return d


def check() -> Any:
    cur = (OUT / "VALIDATION.sha256").read_text().split()[0]
    if hashlib.sha256((OUT / "validation_manifest.json").read_bytes()).hexdigest() != cur:
        return False, "validation_manifest.json changed after it was sealed"
    fresh = hashlib.sha256(canon(build()).encode()).hexdigest()
    return fresh == cur, "recomputed from the sources equals the sealed manifest" if fresh == cur else "the sources or the rule changed: the recomputed manifest differs from the sealed one"


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "check", "show"])
    a = ap.parse_args(argv)
    if a.cmd == "build":
        m = build()
        print("sealed validation manifest sha256:", write(m))
        print(json.dumps({"availability": m["availability"], "v1_plan": m["v1_plan"], "n_cases": len(m["cases"]), "v2_audio": len(m["v2"]["audio_cases"]), "v2_docs": len(m["v2"]["document_cases"])}, indent=1))
        return 0
    if a.cmd == "check":
        ok, msg = check()
        print(("OK: " if ok else "DRIFT: ") + msg)
        return 0 if ok else 1
    m = json.loads((OUT / "validation_manifest.json").read_text())
    for c in m["cases"]:
        print(f"{c['id'][:48]:48} {c['dataset']:8} {c.get('question_type', ''):8}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
