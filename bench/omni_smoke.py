"""Smoke tests for the Federated MVP v0 on small deterministic samples of the existing DEV-UNIFIED-v2 benchmark.

It reuses ``bench.dev_bench`` (case loading, request construction without gold labels, retrieval metrics, WER/CER, answer matching) and adds only what is missing: validation of the benchmark files, a
fixed selection plan with call ceilings, task-appropriate answer scoring, and a runner that posts to ``/v1/omni/ask``.  Three things are reported separately for every request: functional completion,
retrieval quality, answer correctness.  Levels: ``C`` = component (``retrieval_only``: routing, embedding, first-stage retrieval, fusion and rerank; no reader), ``E`` = end to end (reader and citation check).

    python -m bench.omni_smoke validate            # benchmark files, assets, labels, collection mappings, leak and access checks (reads files only)
    python -m bench.omni_smoke plan --out docs/sdd/omni/smoke_plan.json
    python -m bench.omni_smoke dryrun              # the whole plan through the REAL omni app against CPU fakes: wiring only, quality numbers are meaningless
    python -m bench.omni_smoke run --gateway URL --budget-file F   # real models: refused without an explicit per-service budget; NOT part of milestone M1

Nothing here starts a service, calls a model or reads a FINAL set.  Prior exposure: every DEV case is marked known_prior_artifact_or_cached_source, so results are functional evidence, not held-out accuracy.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import unicodedata
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from bench import dev_bench as db

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "omni.smoke_plan/v0"
FUNCTIONAL_PROMPT = "Describe what happens in this video."            # generic: never the dataset's caption
FORBIDDEN_PORTS = (8000, 8001, 8002, 8003, 8004, 6333, 6334)
SERVICES = ("qdrant_reads", "embedding_8001", "reranker_8002", "generation_8003", "minicpmo_8004")


@dataclass(frozen=True)
class Row:
    id: str
    modality: str
    dataset: str
    kind: str                       # retrieval | qa | asr | video_functional
    level: str                      # C | E
    n: int
    offset: int
    task: str
    metrics: Tuple[str, ...]
    profile: str                    # key of CEILINGS


MATRIX: Tuple[Row, ...] = (
    Row("TXT-RET-NFC", "text", "NFCorpus", "retrieval", "C", 4, 0, "BEIR text retrieval: query -> ranked corpus ids (collection nfcorpus_dev_p30c); graded qrels", ("ndcg@10_graded", "recall@10", "hit@5", "mrr@10"), "retrieval"),
    Row("TXT-RET-SCI", "text", "SciFact", "retrieval", "C", 4, 0, "BEIR text retrieval (scifact_dev); qrels", ("ndcg@10_graded", "recall@10", "hit@5", "mrr@10"), "retrieval"),
    Row("TXT-RET-FIQ", "text", "FiQA", "retrieval", "C", 4, 0, "BEIR text retrieval (fiqa_dev); qrels", ("ndcg@10_graded", "recall@10", "hit@5", "mrr@10"), "retrieval"),
    Row("TXT-QA-FIN", "text", "FinQA", "qa", "E", 4, 0, "table+text QA from request-supplied source_context (no corpus); gold = final numeric/text answer", ("numeric_match", "strict_correct"), "qa_source_context"),
    Row("TXT-QA-TAT", "text", "TAT-QA", "qa", "E", 4, 0, "table+paragraph QA from source_context; gold by answer_type (numeric match, or span items + token F1)", ("tatqa_correct", "token_f1", "strict_correct"), "qa_source_context"),
    Row("IMG-RET-COCO", "image", "COCO", "retrieval", "C", 6, 0, "caption -> image retrieval (coco_dev); one relevant image per caption", ("ndcg@10_graded", "recall@10", "hit@5", "mrr@10"), "retrieval"),
    Row("IMG-RET-VID", "image", "ViDoRe", "retrieval", "C", 4, 0, "text question -> document-page retrieval (vidore_dev); only the 194 text-query cases carry retrieval labels", ("ndcg@10_graded", "recall@10", "hit@5", "mrr@10"), "retrieval"),
    Row("IMG-QA-DOC", "image", "DocVQA", "qa", "E", 5, 0, "document VQA: page image attached + question; gold = answer aliases; ANLS", ("anls", "strict_correct"), "qa_image"),
    Row("IMG-QA-CHT", "image", "ChartQA", "qa", "E", 5, 0, "chart QA: chart image attached + question; relaxed accuracy (5% numeric tolerance)", ("relaxed_accuracy", "strict_correct"), "qa_image"),
    Row("AUD-QA-CLO", "audio", "Clotho", "qa", "E", 10, 0, "Clotho-AQA: audio clip attached + question; short answers from annotator consensus (~78% yes/no). NOT caption retrieval: the DEV set has no caption labels", ("word_match", "yes_no_correct", "open_correct"), "qa_audio"),
    Row("AUD-ASR-CV", "audio", "Common Voice", "asr", "E", 10, 0, "speech transcription: clip attached, fixed prompt; reference transcript; WER/CER", ("wer", "cer", "wer_le_0.2"), "asr"),
    Row("VID-RET-MSR", "video", "MSR-VTT", "retrieval", "C", 10, 0, "caption -> video retrieval (msrvtt_dev); segment ids collapse to their video", ("ndcg@10_graded", "recall@10", "hit@5", "mrr@10"), "retrieval"),
    Row("VID-FUN-MSR", "video", "MSR-VTT", "video_functional", "E", 5, 10, "video attached + generic prompt: FUNCTIONAL ONLY (completes, cites, frames delivered); the dataset has no answer labels", (), "video_functional"),
)

# Per-request ceilings used to size a budget request.  PLANNING ASSUMPTIONS from reading the routing code, not measurements: a one-request pilot behind counting proxies (bench/e2e_proxy.py) replaces them.
CEILINGS: Dict[str, Dict[str, int]] = {
    "retrieval": {"qdrant_reads": 4, "embedding_8001": 2, "reranker_8002": 1, "generation_8003": 0, "minicpmo_8004": 0},
    "qa_source_context": {"qdrant_reads": 0, "embedding_8001": 0, "reranker_8002": 0, "generation_8003": 2, "minicpmo_8004": 0},
    "qa_image": {"qdrant_reads": 0, "embedding_8001": 0, "reranker_8002": 0, "generation_8003": 2, "minicpmo_8004": 0},
    "qa_audio": {"qdrant_reads": 0, "embedding_8001": 0, "reranker_8002": 0, "generation_8003": 1, "minicpmo_8004": 3},
    "asr": {"qdrant_reads": 0, "embedding_8001": 0, "reranker_8002": 0, "generation_8003": 0, "minicpmo_8004": 2},
    "video_functional": {"qdrant_reads": 0, "embedding_8001": 0, "reranker_8002": 0, "generation_8003": 1, "minicpmo_8004": 2},
    "contract": {s: 0 for s in SERVICES},
    "mixed_probe": {"qdrant_reads": 0, "embedding_8001": 0, "reranker_8002": 0, "generation_8003": 2, "minicpmo_8004": 3},
}

# Contract probes: mixed or unsupported inputs. The first five are rejected before any backend runs (zero model calls); the last two are the experimental_mixed PROBE (what the live controller does is unknown).
PROBES: Tuple[Dict[str, Any], ...] = (
    {"id": "MIX-01", "attach": ["image", "audio"], "extra": {}, "expect": {"status": 422, "error_code": "UNSUPPORTED_INPUT_COMBINATION"}},
    {"id": "MIX-02", "attach": ["image", "video"], "extra": {}, "expect": {"status": 422, "error_code": "UNSUPPORTED_INPUT_COMBINATION"}},
    {"id": "MIX-03", "attach": ["audio", "video"], "extra": {}, "expect": {"status": 422, "error_code": "UNSUPPORTED_INPUT_COMBINATION"}},
    {"id": "MIX-04", "attach": ["image", "audio", "video"], "extra": {}, "expect": {"status": 422, "error_code": "UNSUPPORTED_INPUT_COMBINATION"}},
    {"id": "MIX-05", "attach": ["video"], "extra": {"answer_mode": "av"}, "expect": {"status": 503, "error_code": "AV_JOINT_UNAVAILABLE"}},
    {"id": "MIX-06", "attach": ["image", "audio"], "extra": {"experimental_mixed": True}, "expect": {"status": 200, "input_handling": "mixed_forwarded_unverified"}, "real_calls": True},
    {"id": "MIX-07", "attach": ["image", "video"], "extra": {"experimental_mixed": True}, "expect": {"status": 200, "input_handling": "mixed_forwarded_unverified"}, "real_calls": True},
)


# ------------------------------------------------------------------------------------------------- helpers
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canon(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def req_hash(request: Dict[str, Any]) -> str:
    return hashlib.sha256(canon(request).encode()).hexdigest()


def media_roots() -> List[Path]:
    """The folders a request may name server-side files in (``MMR_MEDIA_ROOTS``, else config/runtime.env)."""
    raw = os.environ.get("MMR_MEDIA_ROOTS")
    if raw is None:
        from src.runtime_config import DEFAULT_PATH, parse_env_text

        try:
            raw = parse_env_text(DEFAULT_PATH.read_text(encoding="utf-8")).get("MMR_MEDIA_ROOTS", "")
        except OSError:
            raw = ""
    return [Path(p).resolve() for p in raw.split(":") if p.strip()]


def under(path: Path, roots: Sequence[Path]) -> bool:
    rp = path.resolve()
    return any(rp == r or r in rp.parents for r in roots)


def scorable(case: Dict[str, Any]) -> bool:
    return case.get("ground_truth") not in (None, "", [], {})


def select(dataset: str, offset: int, n: int) -> List[Dict[str, Any]]:
    """Deterministic: the dataset's valid, scorable cases ordered by sha1(case_id), slice [offset, offset+n).  A case with an empty label (3 FinQA cases in DEV) cannot be scored and is skipped."""
    return [c for c in db.load_cases((dataset,), 0) if scorable(c)][offset:offset + n]


def build_request(row: Row, case: Dict[str, Any], protocol: str) -> Dict[str, Any]:
    if row.kind == "video_functional":
        return {"query": FUNCTIONAL_PROMPT, "video": case["source_asset_path"], "request_options": {}}
    return db.build_request(case, protocol)


# ------------------------------------------------------------------------------------------------- leak and access checks
GOLD_KEYS = ("ground_truth", "relevant_corpus_ids", "gold_inds", "program", "derivation", "answer", "answers", "qrels", "transcript")
ALLOWED_TOP = {"query", "retrieval_only", "request_options", "filters", "corpus_scope", "source_context", "image", "audio", "video"}
CONTEXT_KEYS = {"table", "pre_text", "post_text", "paragraphs"}


def _walk_keys(obj: Any):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield str(k)
            yield from _walk_keys(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk_keys(v)


def leak_check(case: Dict[str, Any], request: Dict[str, Any]) -> Dict[str, Any]:
    """Nothing the scorer holds may be in the request.  ``errors`` fail the plan; ``info`` records overlaps that are legitimate (an answer that is also in the supplied evidence)."""
    errors: List[str] = []
    info: List[str] = []
    extra = set(request) - ALLOWED_TOP
    if extra:
        errors.append(f"unexpected request fields {sorted(extra)}")
    keys = set(_walk_keys({k: v for k, v in request.items() if k != "source_context"})) | set(request.get("source_context") or {})
    for k in keys & set(GOLD_KEYS):
        errors.append(f"gold-like key {k!r} in the request")
    sc = request.get("source_context") or {}
    if set(sc) - CONTEXT_KEYS:
        errors.append(f"source_context keys {sorted(set(sc) - CONTEXT_KEYS)} are not evidence fields")
    meta = case.get("metadata") or {}
    text = canon(request)
    for secret_name in ("program", "derivation"):
        secret = meta.get(secret_name)
        if secret and len(str(secret)) >= 6 and canon(secret)[1:-1] in text:
            errors.append(f"the case's {secret_name} text is in the request")
    if "gold_inds" in meta and "gold_inds" in text:
        errors.append("gold_inds in the request")
    gold = case.get("ground_truth")
    ref = db.clean_text(gold) if case["dataset_name"] == "Common Voice" and isinstance(gold, str) else None
    if ref and ref in db.clean_text(request["query"]):
        errors.append("the reference transcript is the query")
    if case["dataset_name"] != "Common Voice":
        for alias in db._aliases(case):
            a = db.clean_text(alias)
            if len(a) >= 5 and f" {a} " in f" {db.clean_text(request['query'])} ":
                info.append(f"answer text {alias!r} appears in the question itself")
            if len(a) >= 5 and sc and a in db.clean_text(canon(sc)):
                info.append("the answer text also appears in the supplied evidence (open-book: expected)")
                break
    if request.get("retrieval_only"):
        for rid in case.get("relevant_corpus_ids", []):
            if str(rid) in text:
                errors.append(f"relevant id {rid} in a retrieval request")
    return {"errors": errors, "info": info}


# ------------------------------------------------------------------------------------------------- validation
def validate(sel_rows: Optional[List[Tuple[Row, List[Dict[str, Any]]]]] = None, protocol: str = "production") -> Dict[str, Any]:
    checks: List[Dict[str, Any]] = []

    def add(name: str, ok: bool, detail: str = "", severity: str = "error") -> None:
        checks.append({"check": name, "ok": bool(ok), "severity": severity if not ok else "ok", "detail": detail})

    B = db.BENCH_DIR
    cases = [json.loads(l) for l in (B / "dev_cases.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    counts = json.loads((B / "dataset_counts.json").read_text())
    by_ds = Counter(c["dataset_name"] for c in cases)
    add("dev_cases count equals dataset_counts for every dataset", all(by_ds[d] == v["actual"] for d, v in counts.items()) and sum(by_ds.values()) == 5000, f"{sum(by_ds.values())} cases, {len(by_ds)} datasets")
    ids = [c["case_id"] for c in cases]
    add("case ids are unique", len(ids) == len(set(ids)))
    gold = {}
    for line in (B / "gold_manifest.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            g = json.loads(line)
            gold[g["case_id"]] = g
    add("gold_manifest covers exactly the dev cases", set(gold) == set(ids))
    diff = [c["case_id"] for c in cases if c["case_id"] in gold and (gold[c["case_id"]]["ground_truth"] != c["ground_truth"] or gold[c["case_id"]]["relevant_corpus_ids"] != c["relevant_corpus_ids"])]
    add("gold_manifest labels equal the dev case labels", not diff, f"{len(diff)} differ")
    corpus = {c["corpus_id"]: c for c in json.loads((B / "corpus_manifest.json").read_text())}
    missing = [(c["case_id"], r) for c in cases for r in c["relevant_corpus_ids"] if r not in corpus]
    add("every relevant id is in corpus_manifest", not missing, f"{len(missing)} missing of {sum(len(c['relevant_corpus_ids']) for c in cases)}")
    wrong_ds = [(c["case_id"], r) for c in cases for r in c["relevant_corpus_ids"] if r in corpus and corpus[r]["dataset_name"] != c["dataset_name"]]
    add("relevant ids belong to their own dataset", not wrong_ds, f"{len(wrong_ds)} cross-dataset")
    bad_keys = [c["case_id"] for c in cases if isinstance(c["ground_truth"], dict) and c["task_type"].endswith("retrieval")
                and {db.scored_identity(k, c["dataset_name"]) for k in c["ground_truth"]} != {db.scored_identity(r, c["dataset_name"]) for r in c["relevant_corpus_ids"]}]
    add("retrieval qrels keys equal relevant_corpus_ids", not bad_keys, f"{len(bad_keys)} differ")
    empty_gold = [c["case_id"] for c in cases if not scorable(c) and not (c["dataset_name"] == "ViDoRe" and c["modality"] == "image")]
    add("cases with an empty label (excluded from selection; dev_bench scores them as wrong)", not empty_gold, f"{len(empty_gold)} FinQA cases have an empty answer: {empty_gold}", "warn")
    missing_assets = [c["case_id"] for c in cases if not c.get("source_asset_path") or not Path(c["source_asset_path"]).is_file()]
    add("every case's input asset exists", not missing_assets, f"{len(missing_assets)} missing of {len(cases)}")
    reservation = json.loads((B / "final_eval_reservation_manifest.json").read_text())
    add("FINAL reservation lists no case or source in dev_cases", not (set(reservation.get("reserved_case_ids", [])) & set(ids)) and not (set(reservation.get("reserved_source_ids", [])) & {c["original_source_id"] for c in cases}),
        "overlap with the reservation manifest")
    add("selection is provably disjoint from the FINAL sets", False, f"CANNOT BE PROVEN: reserved_case_ids={len(reservation.get('reserved_case_ids', []))}, reserved_source_ids={len(reservation.get('reserved_source_ids', []))}, "
        f"final_eval_executed={reservation.get('final_eval_executed')}; only DEV files are read and no FINAL file is opened", "warn")
    exposure = Counter(c["prior_exposure"] for c in cases)
    add("prior exposure is recorded for every case", sum(exposure.values()) == 5000, "not every case has a prior_exposure value")
    add("DEV results are held-out accuracy", False, f"NO: {dict(exposure)}; smoke results are functional DEV evidence only", "warn")

    # collection mapping the requests will use, against config/corpus_registry.json
    reg = json.loads((ROOT / "config" / "corpus_registry.json").read_text())["scopes"]
    want_modality = {"text": {"text"}, "image": {"image"}, "video": {"video"}, "visual_document": {"visual_document_page", "text_and_visual_documents"}}
    ds_kind = {"NFCorpus": "text", "SciFact": "text", "FiQA": "text", "COCO": "image", "MSR-VTT": "video", "ViDoRe": "visual_document"}
    mapping: Dict[str, Any] = {}
    for ds, kind in ds_kind.items():
        probe = next(c for c in cases if c["dataset_name"] == ds and (ds != "ViDoRe" or c["modality"] == "text"))
        scope = db.build_request(probe, protocol).get("corpus_scope")
        entry = reg.get(scope or "")
        ok = bool(entry) and entry["request_selectable"] and entry["modality"] in want_modality[kind] and entry["authorization_mode"] == "explicit_scope_only"
        src_ds = (entry or {}).get("required_payload", {}).get("source_dataset")
        mapping[ds] = {"scope": scope, "collection": (entry or {}).get("collection_name"), "registry_modality": (entry or {}).get("modality"), "payload_source_dataset": src_ds, "case_scope_field": probe.get("corpus_scope")}
        add(f"{ds}: scope {scope!r} is selectable, explicit-only and modality-compatible", ok, canon(mapping[ds]))
    nf = mapping["NFCorpus"]
    add("NFCorpus: the request scope equals the case's own corpus_scope field", nf["scope"] == nf["case_scope_field"],
        f"request uses {nf['scope']!r} (collection {nf['collection']}), the dev case names {nf['case_scope_field']!r}; both exist in the registry, bench/dev_bench.py uses the former as the parent runner did; which collection holds the gold ids is NOT verified offline", "warn")
    qa_scopes = {"DocVQA": "docvqa_cert", "Clotho": "p29a_native_audio"}
    for ds, s in qa_scopes.items():
        c = next(c for c in cases if c["dataset_name"] == ds)
        add(f"{ds}: the request sends no corpus_scope (the attachment is the evidence); case scope {s!r} exists in the registry", "corpus_scope" not in db.build_request(c, protocol) and s in reg,
            f"registry: {reg.get(s, {}).get('serving_role')}, request_selectable={reg.get(s, {}).get('request_selectable')}", "warn")
    add("live Qdrant collections exist and hold the gold ids", False, "NOT VERIFIED: validation is offline and never contacts the shared Qdrant; the first authorized run must check (a retrieval_only request per scope)", "warn")

    # the selected cases
    selected = sel_rows if sel_rows is not None else [(r, select(r.dataset, r.offset, r.n)) for r in MATRIX]
    roots = media_roots()
    leaks, outside, short, hash_bad = [], [], [], []
    for row, cs in selected:
        if len(cs) != row.n:
            short.append((row.id, len(cs)))
        for c in cs:
            lk = leak_check(c, build_request(row, c, protocol))
            if lk["errors"]:
                leaks.append((c["case_id"], lk["errors"]))
            p = Path(c["source_asset_path"])
            if (c.get("runtime_media_role") or row.kind == "video_functional") and not under(p, roots):
                outside.append(str(p))
            if c.get("source_asset_hash") and p.is_file() and sha256_file(p) != c["source_asset_hash"]:
                hash_bad.append(c["case_id"])
    add("every smoke row has its full sample", not short, str(short))
    add("every selected case has a label", all(scorable(c) for _, cs in selected for c in cs))
    add("no gold label, program, derivation or transcript is in any selected request", not leaks, str(leaks[:3]))
    add("every attached asset is under MMR_MEDIA_ROOTS (the gateway's own access control)", not outside, f"roots={[str(r) for r in roots]}; outside={outside[:3]}")
    add("selected assets match their recorded sha256", not hash_bad, f"{len(hash_bad)} differ")
    fails = [c for c in checks if c["severity"] == "error"]
    return {"benchmark_dir": str(B), "checks": checks, "errors": len(fails), "warnings": sum(c["severity"] == "warn" for c in checks), "collection_mapping": mapping}


# ------------------------------------------------------------------------------------------------- plan
def mixed_assets(protocol: str) -> Dict[str, str]:
    """One real asset per kind for the probes: the first selected COCO image, Clotho clip and MSR-VTT video (paths only)."""
    return {"image": select("COCO", 0, 1)[0]["source_asset_path"], "audio": select("Clotho", 0, 1)[0]["source_asset_path"], "video": select("MSR-VTT", 0, 1)[0]["source_asset_path"]}


def build_plan(protocol: str = "production") -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    selected: List[Tuple[Row, List[Dict[str, Any]]]] = []
    totals = {s: 0 for s in SERVICES}
    for r in MATRIX:
        cs = select(r.dataset, r.offset, r.n)
        selected.append((r, cs))
        reqs = [build_request(r, c, protocol) for c in cs]
        cap = CEILINGS[r.profile]
        for s in SERVICES:
            totals[s] += cap[s] * len(cs)
        rows.append({"id": r.id, "modality": r.modality, "dataset": r.dataset, "kind": r.kind, "level": r.level, "task": r.task, "metrics": list(r.metrics), "n": len(cs), "slice": [r.offset, r.offset + r.n],
                     "profile": r.profile, "ceilings_per_request": cap, "case_ids": [c["case_id"] for c in cs], "request_sha256": [req_hash(q) for q in reqs]})
    assets = mixed_assets(protocol)
    probes = []
    for p in PROBES:
        body = {"query": "Compare what you see and hear." if len(p["attach"]) > 1 else "Describe it.", **{k: assets[k] for k in p["attach"]}, **p["extra"]}
        probes.append({"id": p["id"], "attach": p["attach"], "extra": p["extra"], "expect": p["expect"], "needs_real_calls": bool(p.get("real_calls")), "request_sha256": req_hash(body)})
        cap = CEILINGS["mixed_probe" if p.get("real_calls") else "contract"]
        for s in SERVICES:
            totals[s] += cap[s]
    rep = validate(selected, protocol)
    dev_sha = sha256_file(db.BENCH_DIR / "dev_cases.jsonl")
    core = {"schema": SCHEMA, "protocol": protocol, "selection": "per dataset: valid cases ordered by sha1(case_id); slice [offset, offset+n); bench.dev_bench.load_cases", "dev_cases_sha256": dev_sha,
            "prior_exposure": "every case is known_prior_artifact_or_cached_source: functional DEV evidence, not held-out accuracy", "rows": rows, "probes": probes}
    return {**core, "plan_sha256": hashlib.sha256(canon(core).encode()).hexdigest(), "request_totals": sum(r["n"] for r in rows) + len(probes), "call_ceilings_total": totals,
            "ceilings_basis": "planning assumptions from reading the routing code, not measurements; confirm with a one-request pilot behind counting proxies", "validation": {"errors": rep["errors"], "warnings": rep["warnings"],
            "warn_checks": [c["check"] for c in rep["checks"] if c["severity"] == "warn"]}}


# ------------------------------------------------------------------------------------------------- scoring (task-appropriate; gold used only here)
def _lev(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def anls(golds: Sequence[str], pred: str, tau: float = 0.5) -> float:
    """DocVQA's metric: 1 - normalised edit distance to the nearest gold, 0 below tau."""
    p = " ".join(str(pred).lower().split())
    best = 0.0
    for g in golds:
        g = " ".join(str(g).lower().split())
        if not g and not p:
            return 1.0
        s = 1.0 - _lev(g, p) / max(len(g), len(p), 1)
        best = max(best, s if s >= tau else 0.0)
    return best


_NUM = re.compile(r"\(?[-+]?\$?\d[\d,]*\.?\d*\)?")
_MINUS_SIGN = re.compile(r"\u2212")                                                    # U+2212 is unambiguously a minus sign
_DASHES = re.compile(r"(?<![\w)])[\u2012\u2013\u2014\ufe63\uff0d](?=\s?[$\d(])")             # an en/em dash that opens a number ('of \u2013435'), not one inside a range ('2019\u20132020')


def ascii_minus(text: Any) -> str:
    """Typographic minus signs as '-' so that '\u2212435' parses as -435; a dash between two numbers (a range) is left alone."""
    return _DASHES.sub("-", _MINUS_SIGN.sub("-", str(text)))


def to_float(text: Any) -> Optional[float]:
    """A gold or answer string as a number; accounting parentheses mean negative."""
    t = ascii_minus(text).strip().replace("$", "").replace("%", "").replace(",", "")
    neg = t.startswith("(") and t.endswith(")")
    t = t.strip("()")
    try:
        v = float(t)
    except ValueError:
        return None
    return -v if neg else v


def numbers(text: str) -> List[Tuple[float, bool]]:
    """(magnitude-with-written-sign, was it in parentheses) for every number in the text."""
    out = []
    for tok in _NUM.findall(ascii_minus(text)):
        bare = tok.replace("$", "").replace("%", "").replace(",", "").strip("()")
        try:
            out.append((float(bare), tok.startswith("(") and tok.endswith(")")))
        except ValueError:
            pass
    return out


def _decimals(text: Any) -> int:
    m = re.search(r"\.(\d+)", str(text))
    return len(m.group(1)) if m else 0


def numeric_match(gold: Any, pred: str) -> bool:
    """The answer's LAST number equals the gold within 1% or the gold's own rounding (4.6 accepts 4.55-4.65).  A parenthesised number may be an accounting negative or prose: either reading may match."""
    g = float(gold) if isinstance(gold, (int, float)) else to_float(gold)
    nums = numbers(pred)
    if g is None or not nums:
        return False
    p, paren = nums[-1]
    tol = max(abs(g) * 0.01, 0.5 * 10 ** -_decimals(gold))
    return any(abs(c - g) <= tol for c in ((p, -p) if paren else (p,)))


def relaxed_accuracy(golds: Sequence[str], pred: str) -> bool:
    """ChartQA: numeric answers within 5% of the gold, anything else an exact match after lower-casing; judged on the whole answer."""
    p = str(pred).strip().rstrip(".").strip()
    for g in golds:
        gv, pv = to_float(g), to_float(p)
        if gv is not None and pv is not None:
            if (abs(pv - gv) <= 0.05 * abs(gv)) if gv != 0 else (pv == 0):
                return True
        elif str(g).strip().lower() == p.lower():
            return True
    return False


def token_f1(golds: Sequence[str], pred: str) -> float:
    g, p = db.clean_text(" ".join(map(str, golds))).split(), db.clean_text(pred).split()
    if not g or not p:
        return float(g == p)
    common = sum((Counter(g) & Counter(p)).values())
    if not common:
        return 0.0
    pr, rc = common / len(p), common / len(g)
    return 2 * pr * rc / (pr + rc)


def _words(text: Any) -> List[str]:
    return re.findall(r"[a-z0-9]+", str(text).lower())


def word_match(golds: Sequence[str], answer: str) -> bool:
    """Some gold appears in the answer as a whole-word phrase ('no' is not in 'know'; 'No.' contains 'no')."""
    a = _words(answer)
    for g in golds:
        w = _words(g)
        if w and any(a[i:i + len(w)] == w for i in range(len(a) - len(w) + 1)):
            return True
    return False


def yes_no_correct(gold: str, answer: str) -> bool:
    """The first yes/no word of the answer is the answer."""
    first = next((w for w in _words(answer) if w in ("yes", "no")), None)
    return first == gold.strip().lower()


def asr_norm(text: Any) -> str:
    """Text normalisation for WER / CER: Unicode NFKC, lower case, curly quotes to ', hyphens to spaces, every other punctuation mark removed (letters of any script and digits are kept).  The legacy
    ``dev_bench.clean_text`` keeps '.', '-' and '%' inside tokens, so 'deed.' and 'deed' count as a word error there; this normalisation does not."""
    t = unicodedata.normalize("NFKC", str(text or "")).lower().replace("\u2019", "'").replace("\u2018", "'")
    t = re.sub(r"[-\u2010-\u2015_]", " ", t)
    t = re.sub(r"[^\w\s']", " ", t)
    t = re.sub(r"(?<![\w])'|'(?![\w])", " ", t)                      # quote marks that are not apostrophes inside a word
    return " ".join(t.split())


def asr_wer(ref: str, hyp: str) -> float:
    r, h = asr_norm(ref).split(), asr_norm(hyp).split()
    return (0.0 if not h else 1.0) if not r else db._levenshtein(r, h) / len(r)


def asr_cer(ref: str, hyp: str) -> float:
    r, h = list(asr_norm(ref).replace(" ", "")), list(asr_norm(hyp).replace(" ", ""))
    return db._levenshtein(r, h) / max(1, len(r))


def numeric_any(gold: Any, pred: str) -> bool:
    """SECONDARY: some number in the answer equals the gold (same tolerance as ``numeric_match``).  Shows whether the LAST-number rule cost a correct answer that was written as a sentence."""
    g = float(gold) if isinstance(gold, (int, float)) else to_float(gold)
    if g is None:
        return False
    tol = max(abs(g) * 0.01, 0.5 * 10 ** -_decimals(gold))
    return any(abs(c - g) <= tol for p, paren in numbers(pred) for c in ((p, -p) if paren else (p,)))


def _identifier_like(g: str) -> bool:
    """A gold that is an integer below 10,000 (a year, a count, a small chart value): off by 5 % is a different answer ('2012' for '2009', '30' for '29'), so it must match exactly."""
    t = str(g).strip().replace(",", "")
    return bool(re.fullmatch(r"[-+]?\d{1,4}", t))


def chartqa_last_number(golds: Sequence[str], pred: str, official: bool = False) -> bool:
    """ChartQA primary: for a numeric gold, the answer's LAST number; exact when the gold is identifier-like (``_identifier_like``: a year or a small integer), within 5 % otherwise (decimals, large values);
    ``official=True`` applies the published 5 % relaxed accuracy to every numeric gold (kept as a secondary for comparability).  A text gold: the whole answer equals the gold after lower-casing and punctuation
    removal (so 'dangerous.' equals 'Dangerous')."""
    for g in golds:
        gv = to_float(g)
        if gv is not None:
            nums = numbers(pred)
            if not nums:
                continue
            last = nums[-1][0]
            if _identifier_like(g) and not official:
                if last == gv:
                    return True
            elif (abs(last - gv) <= 0.05 * abs(gv)) if gv != 0 else last == 0:
                return True
        elif _words(g) == _words(pred):
            return True
    return False


def docvqa_strict(golds: Sequence[str], pred: str) -> bool:
    """DocVQA reliability check beside ANLS: ANLS >= 0.8 AND, when the gold contains digits, the answer carries the same digit sequence (ANLS gives '11' for '10' 0.5, '614-774-7447' for '...7446' 0.92)."""
    if anls(golds, pred) < 0.8:
        return False
    digits = lambda t: re.sub(r"\D", "", str(t))
    return any(not digits(g) or digits(g) == digits(pred) or digits(g) in digits(pred) for g in golds)


_CITE = re.compile(r"\s*\[[^\]\n]{1,200}\]")


def strip_citation_tags(answer: Any) -> str:
    """The answer without its [citation_id] tags.  Found by the M2 pilot: an id such as [request_context_c75ed...] ends in digits that the numeric scorers took for the answer's last number, and a tag lowers ANLS."""
    return _CITE.sub("", str(answer or "")).strip()


def score_answer(case: Dict[str, Any], answer: str) -> Dict[str, float]:
    answer = strip_citation_tags(answer)
    ds = case["dataset_name"]
    gold = case.get("ground_truth")
    golds = db._aliases(case)
    out: Dict[str, float] = {}
    if ds == "Common Voice":
        ref = str(gold)
        w = asr_wer(ref, answer)
        return {"wer": w, "cer": asr_cer(ref, answer), "wer_le_0.2": float(w <= 0.2), "wer_dev_bench_clean_text": db.wer(ref, answer), "cer_dev_bench_clean_text": db.cer(ref, answer)}
    out["strict_correct"] = float(bool(db.answer_correct_strict(case, answer)))
    if ds == "DocVQA":
        out["anls"] = anls(golds, answer)
        out["correct_strict"] = float(docvqa_strict(golds, answer))
        out["contains_gold"] = float(any(db.clean_text(g) and db.clean_text(g) in db.clean_text(answer) for g in golds))          # secondary: separates a verbose-but-right answer from a wrong one
    elif ds == "ChartQA":
        out["relaxed_accuracy"] = float(chartqa_last_number(golds, answer))
        out["relaxed_accuracy_official_5pct"] = float(chartqa_last_number(golds, answer, official=True))                           # secondary: the published rule (5 % for every numeric gold)
        out["relaxed_accuracy_whole_answer"] = float(relaxed_accuracy(golds, answer))                                              # secondary: the answer must be the bare value
        out["numeric_any"] = float(any(numeric_any(g, answer) for g in golds))                                                     # secondary: some number in the answer matches
    elif ds == "FinQA":
        out["numeric_match"] = float(numeric_match(golds[0], answer)) if golds and to_float(golds[0]) is not None else out["strict_correct"]
        out["numeric_any"] = float(numeric_any(golds[0], answer)) if golds and to_float(golds[0]) is not None else out["strict_correct"]               # secondary
    elif ds == "TAT-QA":
        kind = (case.get("metadata") or {}).get("answer_type")
        if kind in ("arithmetic", "count") or isinstance(gold, (int, float)):
            out["tatqa_correct"] = float(numeric_match(golds[0], answer)) if golds else 0.0
            out["numeric_any"] = float(numeric_any(golds[0], answer)) if golds else 0.0                                                                # secondary
        else:
            ca = db.clean_text(answer)
            out["tatqa_correct"] = float(bool(golds) and all(db.clean_text(g) in ca for g in golds))
        out["token_f1"] = token_f1(golds, answer)
    elif ds == "Clotho":
        yn = bool(golds) and golds[0].strip().lower() in ("yes", "no")
        out["word_match"] = float(yes_no_correct(golds[0], answer) if yn else word_match(golds, answer))
        out["yes_no_parsed"] = float(any(w in ("yes", "no") for w in _words(answer)))                                                              # 0 = the answer contains neither word (unparseable, not "wrong yes/no")
        out["yes_no_correct" if yn else "open_correct"] = out["word_match"]
    return out


NORMALIZED_TASK = {"DocVQA": "document_qa", "ChartQA": "chart_qa"}


def score_answer_both(case: Dict[str, Any], question: str, answer: str) -> Dict[str, Any]:
    """RAW and NORMALISED evaluation side by side (kept apart; neither replaces the other).  Only document and chart QA have a normaliser; for every other dataset ``normalized`` is None.  The normaliser sees the
    question and the answer only (``src.omni.answer_norm``), never the label."""
    from src.omni.answer_norm import normalize_answer

    raw = score_answer(case, answer)
    task = NORMALIZED_TASK.get(case["dataset_name"])
    if task is None:
        return {"raw": raw, "normalized": None, "normalization": None}
    n = normalize_answer(task, question, strip_citation_tags(answer))
    return {"raw": raw, "normalized": score_answer(case, n["text"]), "normalization": {k: n[k] for k in ("text", "rule", "changed")}}


def _grades(case: Dict[str, Any]) -> Dict[str, float]:
    ds = case["dataset_name"]
    gt = case.get("ground_truth")
    if isinstance(gt, dict):
        return {db.scored_identity(k, ds): float(v) for k, v in gt.items()}
    return {db.scored_identity(r, ds): 1.0 for r in case.get("relevant_corpus_ids", [])}


def retrieval_scores(case: Dict[str, Any], ranked: List[str]) -> Dict[str, float]:
    m = db.retrieval_metrics(case, ranked)
    ds = case["dataset_name"]
    grades = _grades(case)
    seen: set = set()
    dcg = 0.0
    hits = 0
    for i, cid in enumerate(ranked[:10]):
        ident = db.scored_identity(cid, ds)
        if ident in grades and ident not in seen:
            seen.add(ident)
            dcg += grades[ident] / math.log2(i + 2)
            hits += 1
    ideal = sum(g / math.log2(i + 2) for i, g in enumerate(sorted(grades.values(), reverse=True)[:10]))
    return {"hit@1": m["hit@1"], "hit@5": m["hit@5"], "hit@10": m["hit@10"], "hit@20": m["hit@20"], "mrr@10": m["mrr@10"], "ndcg@10_binary": m["ndcg@10"], "ndcg@10_graded": dcg / ideal if ideal else 0.0, "recall@10": hits / max(1, len(grades))}


# ------------------------------------------------------------------------------------------------- running
Post = Callable[[str, Dict[str, Any], Dict[str, str]], Tuple[int, Dict[str, Any], float]]


def evaluate(row: Row, case: Dict[str, Any], status: int, body: Dict[str, Any], latency_ms: float) -> Dict[str, Any]:
    ok = status == 200 and body.get("ok") is True
    err = {} if status == 200 else body
    details = err.get("details") if isinstance(err.get("details"), dict) else {}
    fn = {"http_status": status, "completed": ok, "error_code": err.get("error_code"), "backend": body.get("backend") if ok else details.get("backend"),
          "outcome_class": body.get("outcome_class") if ok else None, "route": (body.get("route") or {}).get("backend_route") if ok else None, "has_answer": bool((body.get("answer") or "").strip()) if ok else False,
          "abstained": bool(body.get("abstained")) if ok else False, "supported": bool(body.get("supported")) if ok else False, "n_citations": len(body.get("citations") or []) if ok else 0,
          "citations_all_valid": (all(c.get("valid") is True for c in body["citations"]) if body.get("citations") else None) if ok else None, "n_fallbacks": len(body.get("fallbacks") or []) if ok else 0,
          "n_failures": len(body.get("failures") or []) if ok else 0, "input_handling": (body.get("dispatch") or {}).get("input_handling") if ok else None, "latency_ms": round(latency_ms, 1)}
    res: Dict[str, Any] = {"matrix_id": row.id, "case_id": case["case_id"], "dataset": row.dataset, "kind": row.kind, "level": row.level, "functional": fn, "retrieval": None, "answer": None}
    if row.kind == "retrieval":
        if ok and body.get("outcome_class") == "retrieved":
            ev = body["evidence"]
            ranked = ev["candidate_ids"] if ev.get("candidate_ids") is not None else ev["selected_ids"]
            res["retrieval"] = {**retrieval_scores(case, ranked), "n_ranked": len(ranked), "ranked_source": "candidate_ids" if ev.get("candidate_ids") is not None else "selected_ids"}
    elif row.kind in ("qa", "asr"):
        if ok:
            res["answer"] = score_answer(case, body.get("answer") or "")
    return res


def run_plan(post: Post, protocol: str = "production", deadline: float = 60.0, only: Optional[Sequence[str]] = None, with_probes: bool = True) -> Dict[str, Any]:
    results: List[Dict[str, Any]] = []
    sent: List[Tuple[Row, Dict[str, Any], Dict[str, Any]]] = []
    for row in MATRIX:
        if only and row.id not in only:
            continue
        for case in select(row.dataset, row.offset, row.n):
            req = build_request(row, case, protocol)
            rid = "smoke_" + hashlib.sha1(case["case_id"].encode()).hexdigest()[:14]
            t0 = time.perf_counter()
            status, body, _ = post("/v1/omni/ask", req, {"X-Request-ID": rid, "X-Request-Timeout": str(deadline)})
            results.append(evaluate(row, case, status, body, (time.perf_counter() - t0) * 1000.0))
            sent.append((row, case, req))
    probe_results: List[Dict[str, Any]] = []
    if with_probes and not only:
        assets = mixed_assets(protocol)
        for p in PROBES:
            body_in = {"query": "Compare what you see and hear." if len(p["attach"]) > 1 else "Describe it.", **{k: assets[k] for k in p["attach"]}, **p["extra"]}
            t0 = time.perf_counter()
            status, body, _ = post("/v1/omni/ask", body_in, {"X-Request-ID": "smoke_" + p["id"], "X-Request-Timeout": str(deadline)})
            exp = p["expect"]
            got = {"status": status, "error_code": body.get("error_code"), "input_handling": (body.get("dispatch") or {}).get("input_handling")}
            met = all(got.get(k) == v for k, v in exp.items())
            details = body.get("details") if isinstance(body.get("details"), dict) else {}
            names_all = (sorted(details.get("attached", [])) == sorted(p["attach"])) if status >= 400 else True
            probe_results.append({"id": p["id"], "expected": exp, "got": got, "matches_contract": met, "error_names_every_attachment": names_all, "needs_real_calls": bool(p.get("real_calls")),
                                  "latency_ms": round((time.perf_counter() - t0) * 1000, 1)})
    return {"results": results, "probes": probe_results, "sent": sent}


def _mean(xs: List[float]) -> Optional[float]:
    return round(sum(xs) / len(xs), 4) if xs else None


def summarize(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in results:
        groups[r["matrix_id"]].append(r)
    for mid, rs in groups.items():
        fn = [r["functional"] for r in rs]
        entry: Dict[str, Any] = {"dataset": rs[0]["dataset"], "level": rs[0]["level"], "n": len(rs),
                                 "functional": {"completed": sum(f["completed"] for f in fn), "errors": dict(Counter(f["error_code"] for f in fn if f["error_code"])), "outcome_classes": dict(Counter(f["outcome_class"] for f in fn if f["outcome_class"])),
                                                "mean_latency_ms": _mean([f["latency_ms"] for f in fn])}}
        for part in ("retrieval", "answer"):
            scored = [r[part] for r in rs if r[part]]
            if scored:
                names = sorted({k for s in scored for k, v in s.items() if isinstance(v, float)})
                entry[part] = {"n_scored": len(scored), "mean_over_completed": {k: _mean([s[k] for s in scored if k in s]) for k in names},
                               "mean_all_requests_failures_as_zero": {k: _mean([(s[k] if s and k in s else 0.0) for s in (r[part] for r in rs)]) for k in names if k not in ("wer", "cer")}}
        out[mid] = entry
    return out


def check_budget(plan: Dict[str, Any], budget: Dict[str, Any], only: Optional[Sequence[str]] = None) -> List[str]:
    """Problems that stop a real run: no named authoriser, a missing service cap, or a cap below the plan's ceilings."""
    problems: List[str] = []
    if not str(budget.get("authorized_by", "")).strip():
        problems.append("budget file has no authorized_by")
    caps = budget.get("max_calls") or {}
    need = {s: 0 for s in SERVICES}
    for r in plan["rows"]:
        if only and r["id"] not in only:
            continue
        for s in SERVICES:
            need[s] += r["ceilings_per_request"][s] * r["n"]
    for s in SERVICES:
        if s not in caps:
            problems.append(f"no cap for {s}")
        elif caps[s] < need[s]:
            problems.append(f"cap for {s} ({caps[s]}) is below the plan's ceiling ({need[s]})")
    return problems


# ------------------------------------------------------------------------------------------------- offline dry run through the real omni app
def verify_wiring(request: Dict[str, Any], call: Dict[str, Any]) -> List[str]:
    """What the (fake) controller received against what was sent: every field must have arrived unchanged."""
    bad = []
    opts = request.get("request_options") or {}
    expect = {"query": request["query"], "corpus_scope": request.get("corpus_scope"), "filters": request.get("filters"), "source_context": request.get("source_context"),
              "retrieval_only": bool(request.get("retrieval_only")), "image": request.get("image"), "audio": request.get("audio"), "video": request.get("video"), "retrieval_k": opts.get("retrieval_k")}
    for k, v in expect.items():
        if call.get(k) != v:
            bad.append(k)
    return bad


def dryrun(protocol: str = "production") -> Dict[str, Any]:
    from fastapi.testclient import TestClient

    from api.admission import global_admission_controller
    from api.omni_app import create_app
    from api.routes.omni import LectureExecutor, LiveExecutor
    from bench.omni_fakes import FakeController, FakeLectureService

    global_admission_controller.reset()
    ctrl, svc = FakeController(), FakeLectureService()
    app = create_app(executors={"live": LiveExecutor(lambda: ctrl), "lecture": LectureExecutor(lambda: svc)}, load_env=False)
    client = TestClient(app, raise_server_exceptions=False)

    def post(path: str, body: Dict[str, Any], headers: Dict[str, str]) -> Tuple[int, Dict[str, Any], float]:
        t0 = time.perf_counter()
        r = client.post(path, json=body, headers=headers)
        return r.status_code, r.json(), (time.perf_counter() - t0) * 1000.0

    run = run_plan(post, protocol)
    # one controller call per request that reached the live backend, in order
    live_sent = [(row, case, req) for (row, case, req) in run["sent"]]
    mismatches = []
    for (row, case, req), call in zip(live_sent, ctrl.calls):
        bad = verify_wiring(req, call)
        if bad:
            mismatches.append({"case_id": case["case_id"], "fields": bad})
    leaks = [(case["case_id"], leak_check(case, req)["errors"]) for (row, case, req) in live_sent if leak_check(case, req)["errors"]]
    summ = summarize(run["results"])
    forwarded = sum(1 for p in run["probes"] if p["expected"].get("status") == 200)                       # the experimental_mixed probes also reach the controller
    return {"simulated": True, "note": "FAKE executors: the numbers below prove wiring only. No quality metric from this run may be quoted.", "requests_sent": len(live_sent), "probes_forwarded": forwarded,
            "controller_calls": len(ctrl.calls), "lecture_calls": len(svc.calls), "every_request_reached_the_controller_unchanged": not mismatches and len(ctrl.calls) == len(live_sent) + forwarded,
            "wiring_mismatches": mismatches, "gold_leaks": leaks,
            "completed": sum(r["functional"]["completed"] for r in run["results"]), "probes": run["probes"], "probes_match_contract": all(p["matches_contract"] for p in run["probes"]),
            "probes_name_every_attachment": all(p["error_names_every_attachment"] for p in run["probes"]), "scorer_exercised_only": summ}


# ------------------------------------------------------------------------------------------------- cli
def _print_validation(rep: Dict[str, Any]) -> None:
    for c in rep["checks"]:
        mark = {"ok": "ok  ", "warn": "WARN", "error": "FAIL"}[c["severity"]]
        print(f"[{mark}] {c['check']}" + (f"\n         {c['detail']}" if c["detail"] and c["severity"] != "ok" else ""))
    print(f"\n{rep['errors']} error(s), {rep['warnings']} warning(s)")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("validate", "plan", "dryrun", "run"):
        p = sub.add_parser(name)
        p.add_argument("--protocol", choices=("production", "benchmark"), default="production")
        p.add_argument("--out", default=None)
        if name == "run":
            p.add_argument("--gateway", required=True)
            p.add_argument("--budget-file", required=True)
            p.add_argument("--only", default="")
            p.add_argument("--deadline", type=float, default=60.0)
    a = ap.parse_args(argv)
    os.chdir(ROOT)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    if a.cmd == "validate":
        rep = validate(None, a.protocol)
        _print_validation(rep)
        if a.out:
            Path(a.out).write_text(json.dumps(rep, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        return 1 if rep["errors"] else 0
    if a.cmd == "plan":
        plan = build_plan(a.protocol)
        text = json.dumps(plan, indent=1, ensure_ascii=False) + "\n"
        if a.out:
            Path(a.out).write_text(text, encoding="utf-8")
        print(f"plan {plan['plan_sha256'][:16]}: {plan['request_totals']} requests, validation errors={plan['validation']['errors']} warnings={plan['validation']['warnings']}")
        print("call ceilings (assumptions):", plan["call_ceilings_total"])
        return 1 if plan["validation"]["errors"] else 0
    if a.cmd == "dryrun":
        rep = dryrun(a.protocol)
        if a.out:
            Path(a.out).write_text(json.dumps(rep, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
        view = {k: v for k, v in rep.items() if k not in ("scorer_exercised_only", "probes")}
        print(json.dumps(view, indent=1, default=str))
        for p in rep["probes"]:
            print(f"  {p['id']}: expected {p['expected']} got {p['got']} -> {'ok' if p['matches_contract'] else 'MISMATCH'}")
        return 0 if rep["every_request_reached_the_controller_unchanged"] and rep["probes_match_contract"] and not rep["gold_leaks"] else 1
    # run: refused unless a named person has authorised explicit per-service caps that cover the plan
    port = re.search(r":(\d+)", a.gateway)
    if port and int(port.group(1)) in FORBIDDEN_PORTS:
        ap.error(f"{a.gateway}: the live gateway, shared services and Qdrant are not an omni app; start `python -m api.omni_app --port N` on a free port")
    plan = build_plan(a.protocol)
    only = [x for x in a.only.split(",") if x]
    problems = check_budget(plan, json.loads(Path(a.budget_file).read_text()), only or None)
    if problems or plan["validation"]["errors"]:
        print("refusing to run:", problems, "validation errors:", plan["validation"]["errors"])
        return 2
    import requests

    def post(path: str, body: Dict[str, Any], headers: Dict[str, str]) -> Tuple[int, Dict[str, Any], float]:
        t0 = time.perf_counter()
        r = requests.post(a.gateway.rstrip("/") + path, json=body, headers=headers, timeout=(10, a.deadline + 10))
        try:
            js = r.json()
        except ValueError:
            js = {}
        return r.status_code, js, (time.perf_counter() - t0) * 1000.0

    run = run_plan(post, a.protocol, a.deadline, only or None)
    out = {"plan_sha256": plan["plan_sha256"], "summary": summarize(run["results"]), "probes": run["probes"], "results": run["results"]}
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    print(json.dumps(out["summary"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
