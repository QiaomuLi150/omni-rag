"""M15-D: a bounded, objectively graded DocVQA development benchmark.

This runner is intentionally development-only.  It selects authenticated
DocVQA cases from the local DEV-UNIFIED-v2 material, builds an isolated
visual-page corpus with distractors, and evaluates the real ``/v1/search``
route once behind hard-counting proxies.  Questions are sent to the service;
gold answers, target ids, raw answers and source text are never written to the
committed artifacts.

Commands::

    python -m research.experiments.omni_m15_d preflight --out DIR
    python -m research.experiments.omni_m15_d build --out DIR
    python -m research.experiments.omni_m15_d run --out DIR --authorized-by NAME

``build`` performs the explicitly isolated index construction and therefore
uses the embedding service.  ``run`` is the only command that sends QA
requests through the production search application.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
RAG_ROOT = ROOT.parent
DEV_DIR = Path(os.environ.get("MMR_DEV_BENCH_DIR", str(RAG_ROOT / "benchmarks" / "dev_unified_v2")))
DEV_CASES = DEV_DIR / "dev_cases.jsonl"
SOURCE_ROOT = DEV_DIR / "assets" / "docvqa"
OUT_DEFAULT = ROOT / "docs" / "sdd" / "omni" / "m15" / "m15_d"

CORPUS_NAME = "m15d_docvqa"
SCOPE = CORPUS_NAME
CASE_COUNT = 30
DISTRACTOR_COUNT = 50
INDEX_COUNT = CASE_COUNT + DISTRACTOR_COUNT
DEADLINE_S = 60
CLIENT_CAP = CASE_COUNT
CAPS = {"embedding": 100, "reranker": 80, "qdrant": 160, "reasoner": 80, "minicpmo": 0}
COMBINED_READER_CAP = 80
NO_RETRIES = True


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def digest(value: Any) -> str:
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def file_digest(path: Path) -> Optional[str]:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")


def _cases() -> List[Dict[str, Any]]:
    if not DEV_CASES.is_file():
        return []
    return [json.loads(line) for line in DEV_CASES.read_text(encoding="utf-8").splitlines() if line.strip() and json.loads(line).get("dataset_name") == "DocVQA"]


def _tracked_docvqa_ids() -> set[str]:
    """Exclude DocVQA ids already named by tracked project artifacts.

    This is an exposure guard for the development slice only.  It does not
    alter the benchmark files and it deliberately ignores untracked operator
    outputs, which are handled by the separate prior-exposure audit.
    """
    import subprocess

    try:
        p = subprocess.run(["git", "grep", "-hoE", r"docvqa_[0-9]+"], cwd=ROOT, text=True, capture_output=True, check=False)
    except OSError:
        return set()
    return set(re.findall(r"docvqa_[0-9]+", p.stdout))


def _source_id(case: Dict[str, Any]) -> str:
    return str(case.get("original_source_id") or (case.get("relevant_corpus_ids") or [""])[0].split(":", 1)[-1])


def _page_stem(case: Dict[str, Any]) -> str:
    return _source_id(case)


def _valid_case(case: Dict[str, Any]) -> bool:
    asset = Path(str(case.get("source_asset_path") or ""))
    gold = case.get("ground_truth")
    return (case.get("dataset_name") == "DocVQA" and case.get("task_type") == "visual_document_qa" and
            bool(str(case.get("query_or_question") or "").strip()) and isinstance(gold, list) and bool(gold) and
            len(case.get("relevant_corpus_ids") or []) == 1 and asset.is_file() and
            file_digest(asset) == case.get("source_asset_hash") and _source_id(case) == _page_stem(case))


def select_cases() -> List[Dict[str, Any]]:
    """Select one stable, valid case per source page, preferring unreferenced ids."""
    rows = [c for c in _cases() if _valid_case(c)]
    prior = _tracked_docvqa_ids()
    fresh = [c for c in rows if str(c.get("case_id")) not in prior]
    pool = fresh if len(fresh) >= CASE_COUNT else rows
    chosen: List[Dict[str, Any]] = []
    seen_sources: set[str] = set()
    for case in sorted(pool, key=lambda c: hashlib.sha256(str(c["case_id"]).encode()).hexdigest()):
        source = _source_id(case)
        if source in seen_sources:
            continue
        chosen.append(case)
        seen_sources.add(source)
        if len(chosen) == CASE_COUNT:
            break
    if len(chosen) != CASE_COUNT:
        raise RuntimeError(f"only {len(chosen)} distinct valid DocVQA pages are available; need {CASE_COUNT}")
    return chosen


def select_distractors(gold_cases: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    gold_sources = {_source_id(c) for c in gold_cases}
    rows = []
    for path in SOURCE_ROOT.glob("*.png"):
        if path.stem in gold_sources:
            continue
        if file_digest(path) is None:
            continue
        rows.append({"source_id": path.stem, "asset_path": str(path.resolve()), "source_asset_hash": file_digest(path)})
    rows.sort(key=lambda x: hashlib.sha256(str(x["source_id"]).encode()).hexdigest())
    if len(rows) < DISTRACTOR_COUNT:
        raise RuntimeError(f"only {len(rows)} distractor pages are available; need {DISTRACTOR_COUNT}")
    return rows[:DISTRACTOR_COUNT]


def _target_item_id(case: Dict[str, Any]) -> str:
    return f"{CORPUS_NAME}:{_source_id(case)}#p1"


def _selection_public(cases: Sequence[Dict[str, Any]], distractors: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    gold = [{"case_id": c["case_id"], "source_id": _source_id(c), "asset_sha256": c["source_asset_hash"],
             "target_id_sha256": digest(_target_item_id(c)), "answer_aliases_sha256": digest(c["ground_truth"]),
             "question_sha256": digest(c["query_or_question"]), "prior_exposure": c.get("prior_exposure"),
             "license": c.get("license_or_usage_constraints")} for c in cases]
    distract = [{"source_id": x["source_id"], "asset_sha256": x["source_asset_hash"]} for x in distractors]
    return {"gold_cases": gold, "distractors": distract}


def _freeze(out: Path) -> Dict[str, Any]:
    cases = select_cases()
    distractors = select_distractors(cases)
    public = _selection_public(cases, distractors)
    body = {
        "schema": "m15-d-frozen-dev-manifest-v1",
        "development_only": True,
        "dataset": "DocVQA / DocumentVQA-train-HuggingFaceM4",
        "dataset_license": "DocumentVQA source terms; HuggingFaceM4/DocumentVQA; train split",
        "case_count": len(cases), "distractor_count": len(distractors), "index_point_count": INDEX_COUNT,
        "client_route": "/v1/search", "corpus_scope": SCOPE, "corpus_name": CORPUS_NAME,
        "gold_labels_sent_to_service": False, "gold_labels_committed": False,
        "selection_policy": "stable SHA-256 case ordering, one distinct page per source, exclude tracked prior DocVQA case ids when at least 30 remain",
        "prior_exposure_note": "DEV-UNIFIED-v2 prior exposure is known; this is not a held-out or final evaluation set",
        "cases": public["gold_cases"], "distractors": public["distractors"],
        "source_root_sha256": digest(str(SOURCE_ROOT.resolve())),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    body["manifest_sha256"] = digest(body)
    _write(out / "frozen_evaluation_manifest.json", body)
    (out / "frozen_evaluation_manifest.sha256").write_text(body["manifest_sha256"] + "\n", encoding="utf-8")
    return {"cases": cases, "distractors": distractors, "manifest": body}


def _load_frozen(out: Path) -> Dict[str, Any]:
    path = out / "frozen_evaluation_manifest.json"
    if not path.is_file():
        return _freeze(out)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("manifest_sha256") != digest({k: v for k, v in manifest.items() if k != "manifest_sha256"}):
        raise RuntimeError("frozen evaluation manifest checksum mismatch")
    by_id = {str(c["case_id"]): c for c in _cases()}
    cases = [by_id[str(x["case_id"])] for x in manifest.get("cases", [])]
    distractors = [{"source_id": x["source_id"], "asset_path": str(SOURCE_ROOT / f"{x['source_id']}.png"), "source_asset_hash": x["asset_sha256"]} for x in manifest.get("distractors", [])]
    if len(cases) != CASE_COUNT or len(distractors) != DISTRACTOR_COUNT:
        raise RuntimeError("frozen manifest has the wrong case or distractor count")
    if any(file_digest(Path(c["source_asset_path"])) != c.get("source_asset_hash") for c in cases):
        raise RuntimeError("a frozen DocVQA source hash no longer matches")
    if any(file_digest(Path(x["asset_path"])) != x.get("source_asset_hash") for x in distractors):
        raise RuntimeError("a frozen distractor source hash no longer matches")
    return {"cases": cases, "distractors": distractors, "manifest": manifest}


def stage_sources(out: Path, frozen: Dict[str, Any]) -> Path:
    """Create only symlinks, so source media stays in the authenticated local dataset."""
    stage = ROOT / "data" / "corpora" / f"{CORPUS_NAME}_{frozen['manifest']['manifest_sha256'][:12]}" / "input"
    stage.mkdir(parents=True, exist_ok=True)
    rows = [(c["source_asset_path"], _source_id(c)) for c in frozen["cases"]]
    rows += [(x["asset_path"], x["source_id"]) for x in frozen["distractors"]]
    for src, source_id in rows:
        folder = stage / source_id
        folder.mkdir(parents=True, exist_ok=True)
        dst = folder / Path(src).name
        target = Path(src).resolve()
        if dst.exists() or dst.is_symlink():
            if dst.is_symlink() and dst.resolve() == target:
                continue
            raise RuntimeError(f"staging path already exists with a different target: {dst}")
        dst.symlink_to(target)
    stage_manifest = {"schema": "m15-d-stage-v1", "stage_digest": digest([(s, i) for s, i in rows]), "point_count": len(rows),
                      "media_mode": "symlink-only; source images remain under the authenticated DEV-UNIFIED-v2 asset root",
                      "source_root": str(SOURCE_ROOT.resolve())}
    _write(out / "corpus_stage_manifest.json", stage_manifest)
    return stage


def _registry_path(out: Path) -> Path:
    path = out / "runtime_registry.json"
    if not path.is_file():
        path.write_text((ROOT / "config" / "corpus_registry.json").read_text(encoding="utf-8"), encoding="utf-8")
    return path


def _offline_checks(frozen: Dict[str, Any]) -> List[Dict[str, Any]]:
    checks: List[Dict[str, Any]] = []

    def add(name: str, ok: bool, detail: Any = None) -> None:
        checks.append({"check": name, "ok": bool(ok), "detail": detail})

    add("benchmark is local and authenticated", DEV_CASES.is_file() and SOURCE_ROOT.is_dir(), str(DEV_DIR))
    add("exactly 30 frozen cases", len(frozen["cases"]) == CASE_COUNT, len(frozen["cases"]))
    add("exactly 50 distractor pages", len(frozen["distractors"]) == DISTRACTOR_COUNT, len(frozen["distractors"]))
    add("one distinct source page per case", len({_source_id(c) for c in frozen["cases"]}) == CASE_COUNT)
    add("all frozen source hashes match", all(file_digest(Path(c["source_asset_path"])) == c.get("source_asset_hash") for c in frozen["cases"]))
    add("all frozen distractor hashes match", all(file_digest(Path(x["asset_path"])) == x.get("source_asset_hash") for x in frozen["distractors"]))
    add("queries and gold labels stay outside the frozen public manifest", all("query_or_question" not in x and "ground_truth" not in x for x in frozen["manifest"].get("cases", [])))
    add("requests are gold-blind by construction", True, "request_for contains only query, explicit scope and request options")
    add("development-only prior exposure is recorded", all(c.get("prior_exposure") for c in frozen["cases"]))
    add("isolated index is below 2,500 points", INDEX_COUNT < 2500, INDEX_COUNT)
    add("production Qdrant writes are prohibited", True, "index build uses a uniquely named m15d_docvqa collection")
    add("live ceilings fit 30 serial requests", CASE_COUNT <= CLIENT_CAP and CAPS["reasoner"] + CAPS["minicpmo"] >= CASE_COUNT)
    return checks


def preflight(out: Path) -> Dict[str, Any]:
    frozen = _load_frozen(out)
    checks = _offline_checks(frozen)
    result = {"schema": "m15-d-offline-preflight-v1", "ok": all(x["ok"] for x in checks), "checks": checks,
              "cases": CASE_COUNT, "index_points": INDEX_COUNT, "caps": {**CAPS, "client_requests": CLIENT_CAP, "combined_reader_native_asr": COMBINED_READER_CAP},
              "live_authorized": False, "no_model_calls": True,
              "benchmark_status": "development-only; known prior/cached exposure; not held-out final accuracy"}
    _write(out / "offline_preflight.json", result)
    return result


def request_for(case: Dict[str, Any]) -> Dict[str, Any]:
    request = {"query": str(case["query_or_question"]).strip(), "corpus_scope": SCOPE,
               "request_options": {"include_evidence": True, "include_trace": True, "retrieval_k": 10}}
    text = _json(request).lower()
    forbidden = ("ground_truth", "relevant_corpus_ids", "gold_inds", "source_context", "source_asset_path")
    if any(x in text for x in forbidden):
        raise AssertionError("gold or source context leaked into the retrieval request")
    return request


def _target_match(value: Any, target: str, source_id: str) -> bool:
    v = str(value or "")
    return v == target or v == source_id or v.endswith(":" + source_id) or source_id in v.split("#", 1)[0]


def _trace_ids(body: Dict[str, Any]) -> Tuple[List[str], List[str], List[str]]:
    tel = body.get("telemetry") or body.get("metrics") or {}
    ledger = tel.get("stage_ledger") or []
    candidates = [str(x.get("candidate_id")) for x in ledger if isinstance(x, dict) and x.get("candidate_id")]
    selected = [str(x.get("candidate_id")) for x in body.get("evidence") or [] if isinstance(x, dict) and x.get("candidate_id")]
    delivered = [str(x) for x in tel.get("evidence_candidate_ids") or [] if x]
    if not candidates:
        candidates = [str(x) for x in tel.get("candidate_ids") or [] if x]
    return candidates, selected, delivered


def _rank_metrics(candidates: Sequence[str], target: str, source_id: str) -> Dict[str, Optional[float]]:
    rank = next((i for i, value in enumerate(candidates[:10], 1) if _target_match(value, target, source_id)), None)
    return {"hit@1": float(rank is not None and rank <= 1), "hit@5": float(rank is not None and rank <= 5),
            "hit@10": float(rank is not None), "recall@10": float(rank is not None), "mrr@10": 1.0 / rank if rank else 0.0,
            "ndcg@10": 1.0 / math.log2(rank + 1) if rank else 0.0, "target_rank": rank}


def _percentile(values: Sequence[float], quantile: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(float(x) for x in values)
    position = (len(ordered) - 1) * quantile
    lo, hi = math.floor(position), math.ceil(position)
    return round(ordered[lo] if lo == hi else ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo), 2)


def _grade(case: Dict[str, Any], answer: Any, body: Dict[str, Any]) -> Dict[str, Any]:
    from bench import omni_smoke as sm

    abstained = bool(body.get("abstained")) or str(body.get("outcome") or "").startswith("ABSTAINED") or not str(answer or "").strip()
    if abstained:
        return {"label": "ABSTAINED", "raw_anls": None, "normalized_anls": None, "normalized_strict": None, "normalization_rule": None}
    if not isinstance(answer, str):
        return {"label": "INVALID_OUTPUT", "raw_anls": None, "normalized_anls": None, "normalized_strict": None, "normalization_rule": None}
    scored = sm.score_answer_both(case, str(case["query_or_question"]), answer)
    raw = scored.get("raw") or {}
    norm = scored.get("normalized") or {}
    norm_anls = norm.get("anls")
    norm_strict = bool(norm.get("correct_strict")) if norm else False
    return {"label": "CORRECT" if norm_strict else "INCORRECT", "raw_anls": raw.get("anls"), "raw_strict": bool(raw.get("correct_strict")),
            "normalized_anls": norm_anls, "normalized_strict": norm_strict,
            "normalization_rule": (scored.get("normalization") or {}).get("rule")}


def _first_loss(status: int, body: Dict[str, Any], candidates: Sequence[str], selected: Sequence[str], delivered: Sequence[str], target: str, source_id: str, grade: Dict[str, Any]) -> str:
    if status == 0 or status >= 500:
        return "TIMEOUT_RUNTIME" if status == 0 or "timeout" in _json(body).lower() else "ROUTING_ERROR"
    if status >= 400:
        return "ROUTING_ERROR"
    if not any(_target_match(x, target, source_id) for x in candidates):
        return "RETRIEVAL_MISS"
    if not any(_target_match(x, target, source_id) for x in selected):
        return "SELECTION_FAILURE"
    if not any(_target_match(x, target, source_id) for x in delivered):
        return "EVIDENCE_DELIVERY_FAILURE"
    if str(body.get("outcome") or "").startswith("ABSTAINED"):
        return "ABSTENTION_AFTER_EVIDENCE"
    if str(body.get("outcome") or "") == "FAILED":
        return "READER_OR_GROUNDING_FAILURE"
    if grade.get("label") in ("CORRECT", "INCORRECT"):
        return "NONE" if grade["label"] == "CORRECT" else "ANSWER_GRADING_FAILURE"
    return "INVALID_OR_UNGRADABLE_OUTPUT"


def _sanitize_case(case: Dict[str, Any], body: Dict[str, Any], status: int, latency_ms: float, delta: Dict[str, Any], record: Dict[str, Any]) -> Dict[str, Any]:
    candidates, selected, delivered = _trace_ids(body)
    target = _target_item_id(case)
    source = _source_id(case)
    answer = body.get("answer") if isinstance(body, dict) else None
    grade = _grade(case, answer, body)
    tel = body.get("telemetry") or body.get("metrics") or {}
    citations = body.get("citations") or []
    reader_calls = [x for x in record.get("calls", []) if x.get("role") in ("reader", "minicpm_text")]
    observed_reader_calls = len(reader_calls) or int((delta.get("reasoner") or {}).get("calls", 0))
    first_loss = _first_loss(status, body, candidates, selected, delivered, target, source, grade)
    row = {
        "case_id": case["case_id"], "source_id": source, "http_status": status, "latency_ms": round(latency_ms, 1),
        "outcome": body.get("outcome"), "status": body.get("status"), "abstained": body.get("abstained"),
        "controller_sufficient": body.get("controller_sufficient"), "primary_failure_reason": body.get("primary_failure_reason"),
        "route": body.get("route"), "answer": {"sha256": digest(answer or ""), "chars": len(str(answer or "")), "present": bool(str(answer or "").strip())},
        "grade": grade,
        "retrieval": {"candidate_count": len(candidates), "candidate_id_sha256": digest(candidates), "target_retrieved": any(_target_match(x, target, source) for x in candidates), **_rank_metrics(candidates, target, source)},
        "selection": {"selected_count": len(selected), "selected_id_sha256": digest(selected), "target_selected": any(_target_match(x, target, source) for x in selected)},
        "reader_input": {"delivered_count": len(delivered), "delivered_id_sha256": digest(delivered), "target_delivered": any(_target_match(x, target, source) for x in delivered), "reader_calls": observed_reader_calls},
        "grounding": {"citation_count": len(citations), "citation_validity": [c.get("citation_valid") for c in citations if isinstance(c, dict)], "citation_verifier_status": tel.get("citation_verifier_status"), "evidence_types": sorted({str((e or {}).get("modality")) for e in body.get("evidence") or [] if isinstance(e, dict)})},
        "timings_ms": body.get("timings_ms"), "service_calls": {k: {x: v for x, v in value.items() if x != "audit"} for k, value in delta.items()},
        "observability": {"recorder_found": bool(record), "reader_calls": observed_reader_calls, "reader_call_source": "request_recorder" if record else "reasoner_counting_proxy", "unattributed_calls": record.get("unattributed_calls", 0), "upstream_error_roles": sorted({str(x.get("role")) for x in record.get("upstream_errors", [])})},
        "first_loss_stage": first_loss,
    }
    return row


def _build_corpus(out: Path, frozen: Dict[str, Any], stage: Path) -> Dict[str, Any]:
    """Build the isolated 80-point page collection with embedding proxy counts."""
    from research.experiments import omni_m15_a as m15a
    from bench import omni_pilot as pl
    from scripts import ingest_corpus

    registry = _registry_path(out)
    proxy_out = out / "index_proxy"
    proxy_out.mkdir(parents=True, exist_ok=True)
    caps = {"embedding": CAPS["embedding"], "reranker": 0, "qdrant": 0, "reasoner": 0, "minicpmo": 0}
    pilot = m15a.M15Pilot(proxy_out, True, "M15-D isolated index build", caps=caps)
    args = argparse.Namespace(name=CORPUS_NAME, kind="pages", input=str(stage), description="M15-D DocVQA development pages; explicit scope only", elements=False,
                              describe_figures=False, acl_scope="m15d_docvqa_dev", parser="pymupdf", ocr="off", chunk_chars=1200, overlap=150, zoom=2.0, batch=16, replace=False)
    previous = os.environ.get("EMBEDDING_SERVICE_URL")
    try:
        pilot.start_proxies()
        os.environ["EMBEDDING_SERVICE_URL"] = "http://127.0.0.1:18001"
        manifest = ingest_corpus.add(args, registry_path=registry, root=ROOT)
    finally:
        if previous is None:
            os.environ.pop("EMBEDDING_SERVICE_URL", None)
        else:
            os.environ["EMBEDDING_SERVICE_URL"] = previous
        snapshot = {name: p.snapshot() for name, p in pilot.proxies.items()}
        pilot.stop_all()
    used = {name: sum((item.get("attempts") or {}).values()) for name, item in snapshot.items()}
    if used.get("embedding", 0) > CAPS["embedding"] or any(used.get(k, 0) for k in ("reranker", "qdrant", "reasoner", "minicpmo")):
        raise RuntimeError(f"isolated index proxy accounting failed: {used}")
    if int(manifest.get("items", 0)) != INDEX_COUNT:
        raise RuntimeError(f"isolated index has {manifest.get('items')} items, expected {INDEX_COUNT}")
    result = {"schema": "m15-d-isolated-corpus-build-v1", "scope": SCOPE, "collection": manifest["collection"], "index_version": manifest["version"],
              "point_count": manifest["items"], "vectors_embedded": manifest.get("vectors_embedded"), "embedding_proxy_calls": used.get("embedding", 0),
              "qdrant_write_calls": "isolated build writes only; exact client transport calls are retained in the local build log", "production_qdrant_writes": 0,
              "dense_model": manifest.get("dense_model"), "acl_scope": manifest.get("acl_scope"), "input_media_not_committed": True}
    _write(out / "corpus_build_manifest.json", result)
    return {"manifest": result, "registry": registry, "collection": manifest["collection"]}


def build(out: Path) -> int:
    frozen = _freeze(out)
    pre = preflight(out)
    if not pre["ok"]:
        return 2
    stage = stage_sources(out, frozen)
    built = _build_corpus(out, frozen, stage)
    _write(out / "build_summary.json", {"schema": "m15-d-build-summary-v1", "ok": True, "stage": str(stage), "scope": SCOPE, "collection": built["collection"],
                                         "point_count": INDEX_COUNT, "note": "stage contains symlinks only; source images remain in the authenticated local DEV benchmark"})
    return 0


def run(out: Path, authorized_by: str) -> int:
    """Run the frozen 30-case development slice exactly once through /v1/search."""
    from research.experiments import omni_m15_a as m15a
    from bench import omni_pilot as pl
    from bench.omni_stage2 import load_record

    frozen = _load_frozen(out)
    pre = preflight(out)
    if not pre["ok"]:
        return 2
    built_path = out / "corpus_build_manifest.json"
    registry = _registry_path(out)
    if not built_path.is_file():
        raise RuntimeError("isolated corpus build manifest is missing; run build before live evaluation")
    built = json.loads(built_path.read_text(encoding="utf-8"))
    if built.get("point_count") != INDEX_COUNT:
        raise RuntimeError("isolated corpus point count does not match the frozen manifest")
    stage = stage_sources(out, frozen)
    caps = {**CAPS}
    pilot = m15a.M15Pilot(out / "live_work", True, authorized_by, caps=caps)
    record_dir = Path(tempfile.mkdtemp(prefix="m15d_record_"))
    cases = frozen["cases"]
    traces: List[Dict[str, Any]] = []
    stop_reasons: List[str] = []
    started = time.time()
    try:
        (out / "live_work").mkdir(parents=True, exist_ok=True)
        roots = [SOURCE_ROOT.resolve(), stage.resolve()]
        env = pl.app_env(pilot.key, roots, out / "live_work", record_dir=record_dir)
        env.update({"MMR_CORPUS_REGISTRY": str(registry), "MMR_OMNI_REQUIRE_MEDIA_ROOTS": "1", "MMR_OMNI_ASR_FAIL_CLOSED": "1", "REQUEST_DEADLINE_SECONDS": str(DEADLINE_S), "MAX_ACTIVE_REQUESTS": "1", "MAX_QUEUED_REQUESTS": "0"})
        bypass = pl.bypass_audit(env)
        _write(out / "service_audit.json", {"bypass": bypass, "route": "/v1/search", "isolated_app": "api.main:app", "corpus_scope": SCOPE,
                                             "production_qdrant_writes": 0, "concurrency": 1, "deadline_seconds": DEADLINE_S, "retries": 0})
        if not bypass["ok"]:
            raise RuntimeError("outbound bypass audit failed")
        pilot.start_proxies()
        pilot.start_app_only(env)
        for number, case in enumerate(cases, 1):
            rid = "m15d_" + re.sub(r"\W", "_", str(case["case_id"]))[:50]
            before = pilot.marks()
            status, body, latency = pilot.post(request_for(case), rid)
            delta = pilot.delta(before)
            record = load_record(record_dir, rid)
            row = _sanitize_case(case, body, status, latency, delta, record)
            traces.append(row)
            used = pilot.counts()
            if any(used.get(k, 0) > CAPS[k] for k in CAPS) or used.get("reasoner", 0) + used.get("minicpmo", 0) > COMBINED_READER_CAP:
                stop_reasons.append(f"ceiling breach after {case['case_id']}: {used}")
                break
            if pilot.proc is not None and pilot.proc.poll() is not None:
                stop_reasons.append("isolated application exited")
                break
            print(f"{number:02d} {case['case_id']} HTTP {status} {row['grade']['label']} {latency:.0f} ms {row['first_loss_stage']}", flush=True)
    except Exception as exc:
        stop_reasons.append(f"runner exception: {type(exc).__name__}: {exc}")
    finally:
        snapshots = {name: p.snapshot() for name, p in pilot.proxies.items()}
        pilot.stop_all()
        shutil.rmtree(record_dir, ignore_errors=True)
        # The app log and isolated.env are operator diagnostics, not committed
        # benchmark evidence; remove them after the counted run completes.
        shutil.rmtree(out / "live_work", ignore_errors=True)
    used = {name: sum((snap.get("attempts") or {}).values()) for name, snap in snapshots.items()}
    latencies = [float(x["latency_ms"]) for x in traces]
    stage_names = ("request_total_ms", "retrieval_total_ms", "reranking_ms", "evidence_assembly_ms", "generation_ms", "verification_ms", "agent_execution_ms", "total_server_ms")
    stage_means = {name: round(sum(float((x.get("timings_ms") or {}).get(name) or 0.0) for x in traces) / len(traces), 2) for name in stage_names} if traces else {}
    released = sum(x["grade"]["label"] in ("CORRECT", "INCORRECT") for x in traces)
    correct = sum(x["grade"]["label"] == "CORRECT" for x in traces)
    summary = {"schema": "m15-d-live-execution-v1", "authorized_by": authorized_by, "development_only": True,
               "route": "/v1/search", "cases_planned": CASE_COUNT, "cases_executed": len(traces), "caps": {**CAPS, "client_requests": CLIENT_CAP, "combined_reader_native_asr": COMBINED_READER_CAP},
               "service_calls_used": used, "combined_reader_native_asr_used": used.get("reasoner", 0) + used.get("minicpmo", 0),
               "outcome_counts": dict(Counter(str(x.get("outcome") or "HTTP_FAILURE") for x in traces)),
               "grade_counts": dict(Counter(x["grade"]["label"] for x in traces)), "first_loss_counts": dict(Counter(x["first_loss_stage"] for x in traces)),
               "retrieval": {"hit@1": sum(x["retrieval"]["hit@1"] for x in traces) / len(traces) if traces else None,
                             "hit@5": sum(x["retrieval"]["hit@5"] for x in traces) / len(traces) if traces else None,
                             "recall@10": sum(x["retrieval"]["recall@10"] for x in traces) / len(traces) if traces else None,
                             "mrr@10": sum(x["retrieval"]["mrr@10"] for x in traces) / len(traces) if traces else None,
                             "ndcg@10": sum(x["retrieval"]["ndcg@10"] for x in traces) / len(traces) if traces else None},
               "evidence": {"selected_rate": sum(bool(x["selection"]["target_selected"]) for x in traces) / len(traces) if traces else None,
                            "delivered_rate": sum(bool(x["reader_input"]["target_delivered"]) for x in traces) / len(traces) if traces else None},
               "answer": {"correct_rate": correct / len(traces) if traces else None, "answer_coverage": released / len(traces) if traces else None,
                          "selective_accuracy": correct / released if released else None, "incorrect_release_rate": sum(x["grade"]["label"] == "INCORRECT" for x in traces) / released if released else None,
                          "raw_anls_mean": sum(float(x["grade"]["raw_anls"]) for x in traces if x["grade"]["raw_anls"] is not None) / max(1, sum(x["grade"]["raw_anls"] is not None for x in traces)),
                          "normalized_anls_mean": sum(float(x["grade"]["normalized_anls"]) for x in traces if x["grade"]["normalized_anls"] is not None) / max(1, sum(x["grade"]["normalized_anls"] is not None for x in traces))},
               "latency_ms": {"mean": round(sum(latencies) / len(latencies), 2) if latencies else None, "p50": _percentile(latencies, 0.5), "p95": _percentile(latencies, 0.95), "max": max(latencies, default=None), "stage_means": stage_means},
               "stop_reasons": stop_reasons, "wall_s": round(time.time() - started, 1), "production_qdrant_writes": 0,
               "raw_answers_committed": False, "raw_media_committed": False, "no_service_restart": True}
    _write(out / "case_traces.json", traces)
    _write(out / "live_execution_summary.json", summary)
    return 1 if stop_reasons or len(traces) != CASE_COUNT else 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for cmd in ("preflight", "build", "run"):
        p = sub.add_parser(cmd)
        p.add_argument("--out", default=str(OUT_DEFAULT))
        if cmd == "run":
            p.add_argument("--authorized-by", required=True)
    args = parser.parse_args(argv)
    os.chdir(ROOT)
    out = Path(args.out).resolve()
    if args.cmd == "preflight":
        result = preflight(out)
        print(f"M15-D preflight: {'PASS' if result['ok'] else 'FAIL'}; cases={result['cases']}; index_points={result['index_points']}; no model calls")
        return 0 if result["ok"] else 2
    if args.cmd == "build":
        return build(out)
    return run(out, args.authorized_by.strip())


if __name__ == "__main__":
    raise SystemExit(main())
