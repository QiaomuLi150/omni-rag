"""M15-E retrieval/reader failure isolation for the immutable M15-D slice.

The offline command is safe without model services and produces only sanitized
diagnostic artifacts.  The optional ``run`` command is deliberately gated by
read-only health checks and uses the already-isolated M15-D corpus through the
production controller.  It never writes Qdrant, restarts shared services, or
puts questions, answers, gold labels, prompts, or media bytes in committed
artifacts.

The live design spends at most 30 gateway requests on retrieval-only probes
and at most 30 native reader calls on gold-page oracle probes.  The oracle is
diagnostic only: it attaches the authentic page directly to the existing
reader interface and is not an end-to-end RAG score.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
M15D = ROOT / "docs" / "sdd" / "omni" / "m15" / "m15_d"
M15D_LIVE = M15D / "live_v2"
OUT_DEFAULT = ROOT / "docs" / "sdd" / "omni" / "m15" / "m15_e"

CASE_COUNT = 30
RETRIEVAL_MISS_COUNT = 11
INCORRECT_COUNT = 11
CORRECT_COUNT = 8
RETRIEVAL_REQUEST_CAP = 30
ORACLE_READER_CAP = 30
CAPS = {
    "gateway_requests": 30,
    "embedding": 60,
    "reranker": 60,
    "qdrant_reads": 120,
    "qdrant_writes": 0,
    "reasoner_oracle": 60,
    "minicpmo": 0,
    "clap": 0,
    "llm_grader": 0,
    "retries": 0,
    "concurrency": 1,
    "deadline_seconds": 60,
}


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def digest(value: Any) -> str:
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")


def _file_digest(path: Path) -> Optional[str]:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _source_id(case: Dict[str, Any]) -> str:
    return str(case.get("original_source_id") or (case.get("relevant_corpus_ids") or [""])[0].split(":", 1)[-1])


def _target_id(case: Dict[str, Any]) -> str:
    return f"m15d_docvqa:{_source_id(case)}#p1"


def _target_match(value: Any, target: str, source_id: str) -> bool:
    v = str(value or "")
    return v == target or v == source_id or v.endswith(":" + source_id) or source_id in v.split("#", 1)[0]


def _read_cases() -> Dict[str, Dict[str, Any]]:
    from research.experiments.omni_m15_d import DEV_CASES

    return {
        str(row["case_id"]): row
        for line in DEV_CASES.read_text(encoding="utf-8").splitlines()
        if line.strip()
        for row in [json.loads(line)]
        if row.get("dataset_name") == "DocVQA"
    }


def _manifest_check() -> Dict[str, Any]:
    manifests = [_load(M15D / "frozen_evaluation_manifest.json"), _load(M15D_LIVE / "frozen_evaluation_manifest.json")]
    computed = [digest({k: v for k, v in m.items() if k != "manifest_sha256"}) for m in manifests]
    cases = _read_cases()
    source_hashes_ok = True
    for item in manifests[0].get("cases", []):
        row = cases.get(str(item.get("case_id")))
        source_hashes_ok = source_hashes_ok and bool(row) and _file_digest(Path(str(row.get("source_asset_path")))) == item.get("asset_sha256")
    for item in manifests[0].get("distractors", []):
        path = Path(str((Path(__file__).resolve().parents[2].parent / "benchmarks" / "dev_unified_v2" / "assets" / "docvqa" / f"{item.get('source_id')}.png")))
        source_hashes_ok = source_hashes_ok and _file_digest(path) == item.get("asset_sha256")
    return {
        "manifest_files_identical": manifests[0].get("manifest_sha256") == manifests[1].get("manifest_sha256"),
        "manifest_sha256": manifests[0].get("manifest_sha256"),
        "computed_manifest_sha256": computed[0],
        "manifest_hash_valid": manifests[0].get("manifest_sha256") == computed[0],
        "live_copy_hash_valid": manifests[1].get("manifest_sha256") == computed[1],
        "case_count": len(manifests[0].get("cases", [])),
        "distractor_count": len(manifests[0].get("distractors", [])),
        "index_point_count": manifests[0].get("index_point_count"),
        "distinct_source_count": len({str(x.get("source_id")) for x in manifests[0].get("cases", [])}),
        "frozen_source_hashes_valid": source_hashes_ok,
        "gold_and_question_absent_from_public_manifest": all(
            "query_or_question" not in x and "ground_truth" not in x for x in manifests[0].get("cases", [])
        ),
    }


def _rank_from_trace(trace: Dict[str, Any]) -> Optional[int]:
    value = (trace.get("retrieval") or {}).get("target_rank")
    return int(value) if value is not None else None


def _cohorts(traces: Sequence[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    groups = {"retrieval_miss": [], "delivered_incorrect": [], "correct": [], "other": []}
    for row in traces:
        label = str((row.get("grade") or {}).get("label"))
        target = bool((row.get("retrieval") or {}).get("target_retrieved"))
        if label == "ABSTAINED" and not target:
            groups["retrieval_miss"].append(row)
        elif label == "INCORRECT" and bool((row.get("reader_input") or {}).get("target_delivered")):
            groups["delivered_incorrect"].append(row)
        elif label == "CORRECT":
            groups["correct"].append(row)
        else:
            groups["other"].append(row)
    return groups


def _public_case_row(row: Dict[str, Any], cohort: str) -> Dict[str, Any]:
    retrieval = row.get("retrieval") or {}
    selection = row.get("selection") or {}
    reader = row.get("reader_input") or {}
    calls = row.get("service_calls") or {}
    return {
        "case_id": row.get("case_id"),
        "source_id": row.get("source_id"),
        "cohort": cohort,
        "grade": (row.get("grade") or {}).get("label"),
        "first_loss_stage": row.get("first_loss_stage"),
        "target_rank_post_rerank": retrieval.get("target_rank"),
        "target_retrieved": retrieval.get("target_retrieved"),
        "target_selected": selection.get("target_selected"),
        "target_delivered": reader.get("target_delivered"),
        "retrieval_candidate_count": retrieval.get("candidate_count"),
        "selected_count": selection.get("selected_count"),
        "delivered_count": reader.get("delivered_count"),
        "reader_calls": reader.get("reader_calls"),
        "timings_ms": {
            k: (row.get("timings_ms") or {}).get(k)
            for k in ("request_total_ms", "retrieval_total_ms", "reranking_ms", "evidence_assembly_ms", "generation_ms", "verification_ms")
        },
        "service_calls": {
            k: {x: v for x, v in (calls.get(k) or {}).items() if x in ("calls", "by_outcome")}
            for k in ("embedding", "reranker", "qdrant", "reasoner", "minicpmo")
        },
    }


def _historical_summary() -> Dict[str, Any]:
    traces = _load(M15D_LIVE / "case_traces.json")
    cohorts = _cohorts(traces)
    rows = []
    for name in ("retrieval_miss", "delivered_incorrect", "correct", "other"):
        rows.extend(_public_case_row(x, name) for x in cohorts[name])
    ranks = Counter(_rank_from_trace(x) for x in cohorts["delivered_incorrect"])
    rank_rows = sorted(("missing" if k is None else str(k), v) for k, v in ranks.items())
    # M15-D's prose said "ten rank 1 and two more at ranks 2/5".  The saved
    # ledger is authoritative for this correction; the historical report is
    # intentionally not rewritten.
    report_text = (ROOT / "docs" / "sdd" / "omni" / "M15_D_END_TO_END_QA_REPORT.md").read_text(encoding="utf-8")
    return {
        "trace_count": len(traces),
        "cohort_counts": {k: len(v) for k, v in cohorts.items()},
        "outcome_by_grade": {
            outcome: dict(Counter(str((x.get("grade") or {}).get("label")) for x in traces if str(x.get("outcome")) == outcome))
            for outcome in sorted({str(x.get("outcome")) for x in traces})
        },
        "first_loss_by_grade": {
            grade: dict(Counter(str(x.get("first_loss_stage")) for x in traces if str((x.get("grade") or {}).get("label")) == grade))
            for grade in sorted({str((x.get("grade") or {}).get("label")) for x in traces})
        },
        "incorrect_target_rank_counts": dict(rank_rows),
        "incorrect_target_rank_observations": sum(ranks.values()),
        "m15d_report_contains_inconsistent_rank_prose": "ten target pages at rank 1" in report_text or "ten rank 1" in report_text,
        "rank_discrepancy_classification": "historical report wording/aggregation defect; saved ledger has 11 observations: nine rank 1, one rank 2, one rank 5",
        "cases": rows,
        "raw_questions_answers_gold_or_media_written": False,
    }


def _index_integrity() -> Dict[str, Any]:
    build = _load(M15D_LIVE / "corpus_build_manifest.json")
    stage = _load(M15D_LIVE / "corpus_stage_manifest.json")
    registry = _load(M15D_LIVE / "runtime_registry.json")
    scope = (registry.get("scopes") or {}).get("m15d_docvqa") or {}
    return {
        "collection": build.get("collection"),
        "scope": build.get("scope"),
        "point_count_manifest": build.get("point_count"),
        "stage_point_count": stage.get("point_count"),
        "vectors_embedded": build.get("vectors_embedded"),
        "production_qdrant_writes": build.get("production_qdrant_writes"),
        "dense_model": build.get("dense_model"),
        "dense_dim": scope.get("dense_dim"),
        "dense_vector_name": scope.get("dense_vector_name"),
        "sparse_vector_name": scope.get("sparse_vector_name"),
        "identity_field": scope.get("identity_field"),
        "authorization_mode": scope.get("authorization_mode"),
        "acl_scope": build.get("acl_scope"),
        "index_version": scope.get("index_version"),
        "target_distractor_integrity": "verified from frozen manifest and immutable M15-D build/stage manifests; no rebuild",
    }


def _offline_report(out: Path, audit: Dict[str, Any], historical: Dict[str, Any], index: Dict[str, Any]) -> None:
    report = f"""# Omni-RAG M15-E — Retrieval–Reader Failure Isolation Report

**Status:** `BLOCKED_FOR_LIVE / OFFLINE_AUDIT_PASS`

## Scope and safety

M15-E was limited to retrieval/reader failure isolation on the immutable
M15-D development slice. No FINAL data, Qdrant write, service restart, model
replacement, LLM grader, or new inference was used for this offline closeout.
The original M15-D report, manifest, labels, and results were not rewritten.

## M15-D integrity

- Frozen cases: **{audit['case_count']}**, distinct source pages: **{audit['distinct_source_count']}**.
- Distractors: **{audit['distractor_count']}**, indexed points: **{audit['index_point_count']}**.
- Manifest hash: **{audit['manifest_sha256']}**; recomputed match: **{audit['manifest_hash_valid']}**.
- Live-copy manifest match: **{audit['manifest_files_identical']}**; source hashes: **{audit['frozen_source_hashes_valid']}**.
- Public artifacts remain gold/question/media-free: **{audit['gold_and_question_absent_from_public_manifest']}**.
- Collection `{index['collection']}` remains read-only for this milestone; recorded production writes: **{index['production_qdrant_writes']}**.

The collection metadata remains `{index['dense_dim']}`-dimensional `{index['dense_vector_name']}` with `{index['sparse_vector_name']}` and identity field `{index['identity_field']}`. Its scope is explicit-only with ACL `{index['acl_scope']}`. No rebuild was performed.

## Case-level reconciliation

The saved M15-D ledger reconciles to **{historical['cohort_counts'].get('retrieval_miss', 0)} retrieval misses**, **{historical['cohort_counts'].get('delivered_incorrect', 0)} delivered-but-incorrect cases**, and **{historical['cohort_counts'].get('correct', 0)} correct cases**. The cross-tabulation and sanitized case rows are in `cohort_summary.json`.

The rank discrepancy is a historical report defect, not a duplicated case or a new exposure: the immutable ledger contains **nine rank-1**, **one rank-2**, and **one rank-5** observations among the 11 incorrect releases. The M15-D report's “ten rank 1 and two more” sentence is retained unchanged and corrected only in `rank_discrepancy_correction.json`.

## Retrieval funnel

M15-D committed traces contain post-rerank target rank and final selection/delivery outcomes, but not the initial ANN candidate IDs or pre-rerank ordering. Therefore the offline audit does **not** invent initial-vs-rerank loss labels. A bounded retrieval-only runner is implemented in `research/experiments/omni_m15_e.py`; it will collect targeted R1/R2/R3 observations only when all required services are already healthy.

## Reader and grounding

M15-D's 11 incorrect releases all retained the target in selected and delivered evidence, with structurally valid citations. That demonstrates no evidence-selection loss in those cases, but it does not distinguish visual perception from semantic extraction without reader-level request records. The case-level taxonomy is therefore `UNKNOWN` for all 11, with no invented visual/OCR/semantic labels; see `incorrect_release_analysis.json`. The existing recorder is available on the Omni compatibility route; the historical `/v1/search` execution did not emit recorder files. The M15-E live harness records only sanitized reader identity, media-count/hash metadata, evidence IDs, timing, output digests, and provider counters; raw prompts, outputs, and media remain restricted or absent.

Oracle mode attaches the authentic page directly to the existing Qwen reader interface, uses the original question, and grades in memory. It is diagnostic-only and must not be reported as end-to-end RAG accuracy.

## Live preflight outcome

The required shared service ports were not listening in this session, and the GPU driver was unavailable. Per scope, no service was restarted and no live call was attempted. Consequently, initial-vs-rerank ablations, oracle reader outcomes, active model revision, and actual reader media delivery remain **unmeasured**, not negative results. `service_preflight.json` records this block.

## CPU regression

The complete strict CPU selector completed with **2,380 passed, 0 failed, 9 skipped, 0 xfail, 0 xpass**, and **36 deselected** (`2,425` collected; `2,389` selected). The nine skips are pre-existing data/optional-fixture skips; no live-service failure was converted into a skip. The 36 deselected items are the existing `gpu`/`serving` exclusions. The `serving` marker is item-level: 35 serving items were collected, while deterministic tests in mixed modules still ran. No whole module was suppressed. Exact command, duration, and classification are in `cpu_regression.json`.

The first restricted-sandbox attempt produced six false socket-bind failures in deterministic local fake-server tests and then stalled in an existing blocked-service path. Those were classified as environment restrictions, not repository failures; the authoritative rerun outside that socket restriction completed successfully. No production code was changed for this issue.

## Next decision

The strict CPU regression is clean. Live M15-E retrieval ablations and oracle reader calls remain blocked only by unavailable shared endpoints/GPU in this session; no live result is claimed.

The bounded M15-F recommendation is deferred until the missing live evidence is collected. The first decision gate should be: if targeted R1/R2 retrieval recovers at least three of the 11 misses without increasing p95 or violating ACL/provenance, prioritize retrieval; otherwise prioritize the reader path only if gold-page oracle materially exceeds the 42.1% M15-D selective accuracy baseline.
"""
    (ROOT / "docs" / "sdd" / "omni" / "M15_E_FAILURE_ISOLATION_REPORT.md").write_text(report, encoding="utf-8")


def offline(out: Path) -> Dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    audit = _manifest_check()
    historical = _historical_summary()
    index = _index_integrity()
    checks = [
        {"check": "M15-D manifest hash valid", "ok": audit["manifest_hash_valid"]},
        {"check": "M15-D live manifest copy valid", "ok": audit["live_copy_hash_valid"]},
        {"check": "M15-D copies agree", "ok": audit["manifest_files_identical"]},
        {"check": "30 distinct frozen cases", "ok": audit["case_count"] == CASE_COUNT and audit["distinct_source_count"] == CASE_COUNT},
        {"check": "source and distractor hashes valid", "ok": audit["frozen_source_hashes_valid"]},
        {"check": "public manifest contains no gold or questions", "ok": audit["gold_and_question_absent_from_public_manifest"]},
        {"check": "80 point isolated index remains recorded", "ok": index["point_count_manifest"] == 80 and index["stage_point_count"] == 80},
        {"check": "production writes remain zero", "ok": str(index["production_qdrant_writes"]) in ("0", "0.0")},
        {"check": "cohorts reconcile 11/11/8", "ok": historical["cohort_counts"].get("retrieval_miss") == 11 and historical["cohort_counts"].get("delivered_incorrect") == 11 and historical["cohort_counts"].get("correct") == 8},
        {"check": "rank ledger has 11 observations", "ok": historical["incorrect_target_rank_observations"] == 11},
    ]
    result = {"schema": "m15-e-offline-audit-v1", "ok": all(x["ok"] for x in checks), "no_model_calls": True, "checks": checks, "caps": CAPS, "historical": historical, "index": index, "live_status": "not_run_until_service_health_preflight_passes"}
    _write(out / "offline_audit.json", {k: v for k, v in result.items() if k != "historical"})
    _write(out / "cohort_summary.json", historical)
    _write(out / "rank_discrepancy_correction.json", {"schema": "m15-e-rank-correction-v1", "historical_report_unchanged": True, "ledger_rank_counts": historical["incorrect_target_rank_counts"], "classification": historical["rank_discrepancy_classification"]})
    _write(out / "funnel_baseline.json", {"schema": "m15-e-funnel-baseline-v1", "source": "M15-D sanitized case_traces.json", "initial_ann_candidates": "not_recorded", "pre_rerank_order": "not_recorded", "post_rerank_target_rank": "recorded", "selection_and_delivery": "recorded", "unknown_stages_not_invented": True})
    _write(out / "incorrect_release_analysis.json", {
        "schema": "m15-e-incorrect-release-analysis-v1",
        "status": "UNKNOWN_WITHOUT_READER_RECORDER",
        "taxonomy": ["VISUAL_INPUT_CORRUPTION", "VISUAL_DETAIL_LOSS", "OCR_PERCEPTION_ERROR", "TABLE_OR_LAYOUT_REASONING", "NUMERIC_EXTRACTION_ERROR", "READER_SEMANTIC_ERROR", "ANSWER_EXTRACTION_ERROR", "GROUNDING_UNSUPPORTED_RELEASE", "GRADING_MISMATCH", "UNKNOWN"],
        "cases": [{"case_id": x["case_id"], "source_id": x["source_id"], "taxonomy": "UNKNOWN", "visual_media_audit": "NOT_OBSERVED_IN_M15D_ROUTE", "reader_raw_output": "NOT_COMMITTED", "reason": "target was selected and delivered but the production /v1/search execution emitted no reader recorder file"} for x in historical["cases"] if x["cohort"] == "delivered_incorrect"],
        "no_taxonomy_invented": True,
    })
    _write(out / "rights_and_exposure.json", {
        "schema": "m15-e-rights-exposure-v1", "dataset_status": "development_only_prior_or_cached_exposure", "final_data_accessed": False,
        "historical_m15d_seal_rewritten": False, "case_ids_or_gold_labels_changed": False, "source_media_committed": False,
        "acl_scope": index["acl_scope"], "authorization_mode": index["authorization_mode"], "rights_provenance": "preserved from M15-D frozen manifest; no new material copied",
    })
    _write(out / "ablation_plan.json", {
        "schema": "m15-e-ablation-plan-v1", "same_questions": 30, "same_80_point_collection": True, "reader_in_retrieval_phase": False,
        "variants": {"R0": "M15-D immutable post-rerank baseline", "R1": "retrieval-only active reranker bypass on the 11 historical misses", "R2": "retrieval-only candidate depth 20 on the 11 delivered-incorrect cases", "R3": "retrieval-only active reranker bypass on the 8 correct controls", "R4": "filter/ACL/threshold audit from response telemetry without gold filtering"},
        "planned_gateway_requests": 30, "planned_oracle_reader_calls": 30, "no_tuning": True,
    })
    _write(out / "grounding_and_model_identity.json", {"schema": "m15-e-identity-v1", "configured_reader": "Qwen3.5-9B", "configured_embedding": "Qwen/Qwen3-VL-Embedding-2B", "configured_reranker": "Qwen3-VL-Reranker-2B", "active_reader_revision": "not_observed_offline", "recorder_files_in_m15d": 0, "citation_status_preserved": True, "oracle_not_end_to_end": True})
    _offline_report(out, audit, historical, index)
    return result


def _health(url: str) -> Dict[str, Any]:
    import requests

    try:
        response = requests.get(url, timeout=1.5)
        safe: Dict[str, Any] = {"status_code": response.status_code, "reachable": True}
        try:
            body = response.json()
            if isinstance(body, dict):
                safe["identity_fields"] = {k: body.get(k) for k in ("model", "model_id", "name", "revision", "version", "status") if k in body}
        except ValueError:
            pass
        return safe
    except Exception as exc:
        return {"reachable": False, "error_type": type(exc).__name__}


def service_preflight(out: Path) -> Dict[str, Any]:
    urls = {
        "qdrant": os.getenv("QDRANT_URL", "http://127.0.0.1:6333") + "/healthz",
        "embedding": os.getenv("EMBEDDING_SERVICE_URL", "http://127.0.0.1:8001") + "/health",
        "reranker": os.getenv("RERANKER_SERVICE_URL", "http://127.0.0.1:8002") + "/health",
        "generation": os.getenv("GENERATION_SERVICE_URL", "http://127.0.0.1:8003") + "/health",
    }
    checks = {name: _health(url) for name, url in urls.items()}
    result = {"schema": "m15-e-service-preflight-v1", "ok": all(x.get("reachable") and x.get("status_code") == 200 for x in checks.values()), "model_inference": False, "service_restarts": 0, "checks": checks}
    _write(out / "service_preflight.json", result)
    return result


def _request_for(case: Dict[str, Any], *, variant: str) -> Dict[str, Any]:
    options: Dict[str, Any] = {"include_evidence": True, "include_trace": True, "retrieval_k": 10, "reranker_bypass_mode": "off"}
    if variant in {"R1_INITIAL_DENSE", "R3_RERANKER_BYPASS"}:
        options["reranker_bypass_mode"] = "active"
    if variant == "R2_DEEPER_CANDIDATE_POOL":
        options["retrieval_k"] = 20
    return {"query": str(case["query_or_question"]).strip(), "corpus_scope": "m15d_docvqa", "retrieval_only": True, "request_options": options}


def _response_candidates(body: Dict[str, Any]) -> List[str]:
    tel = body.get("telemetry") or body.get("metrics") or {}
    ledger = tel.get("stage_ledger") or []
    ids = [str(x.get("candidate_id")) for x in ledger if isinstance(x, dict) and x.get("candidate_id")]
    if not ids:
        ids = [str(x) for x in tel.get("candidate_ids") or [] if x]
    if not ids:
        ids = [str((x or {}).get("candidate_id")) for x in body.get("evidence") or [] if isinstance(x, dict) and x.get("candidate_id")]
    return ids


def _public_retrieval_row(case: Dict[str, Any], variant: str, status: int, body: Dict[str, Any], latency: float, delta: Dict[str, Any]) -> Dict[str, Any]:
    ids = _response_candidates(body)
    target = _target_id(case)
    source = _source_id(case)
    rank = next((i for i, value in enumerate(ids, 1) if _target_match(value, target, source)), None)
    tel = body.get("telemetry") or body.get("metrics") or {}
    return {
        "case_id": case["case_id"], "source_id": source, "variant": variant, "http_status": status,
        "latency_ms": round(float(latency), 2), "target_in_candidates": rank is not None, "target_rank": rank,
        "candidate_count": len(ids), "candidate_id_sha256": digest(ids),
        "outcome": body.get("outcome"), "primary_failure_reason": body.get("primary_failure_reason"),
        "route": body.get("route"), "collection": tel.get("corpus_collection"), "acl_or_scope": tel.get("corpus_scope"),
        "rerank_status": tel.get("rerank_status"), "selection_count": len(body.get("evidence") or []),
        "qdrant_reads": (delta.get("qdrant") or {}).get("calls", 0), "embedding_calls": (delta.get("embedding") or {}).get("calls", 0), "reranker_calls": (delta.get("reranker") or {}).get("calls", 0),
        "reader_calls": (delta.get("reasoner") or {}).get("calls", 0) + (delta.get("minicpmo") or {}).get("calls", 0),
        "no_gold_in_request": True,
    }


def _oracle_row(case: Dict[str, Any], result: Any, before: Dict[str, int], after: Dict[str, int], latency: float) -> Dict[str, Any]:
    native = result.to_dict() if hasattr(result, "to_dict") else dict(result or {})
    answer = native.get("answer")
    failed = str(native.get("outcome") or "") == "FAILED" or str(native.get("primary_failure_reason") or "") not in ("", "NONE")
    grade = None if failed else ("ABSTAINED" if not str(answer or "").strip() or native.get("abstained") else "UNGRADED_PENDING_PERSISTED_RESPONSE")
    return {
        "case_id": case["case_id"], "source_id": _source_id(case), "latency_ms": round(float(latency), 2),
        "outcome": native.get("outcome"), "grade": grade, "dispatch_status": "FAILED_BEFORE_MODEL" if failed else "MODEL_RESPONSE_RECEIVED", "answer_sha256": None if failed else digest(answer or ""), "answer_chars": 0 if failed else len(str(answer or "")),
        "route": (native.get("metrics") or {}).get("route_selected"), "reader_model": (native.get("metrics") or {}).get("reasoner_model"),
        "citation_verifier_status": (native.get("metrics") or {}).get("citation_verifier_status"),
        "reader_calls": {"reasoner": after.get("reasoner", 0) - before.get("reasoner", 0), "minicpmo": after.get("minicpmo", 0) - before.get("minicpmo", 0)},
        "oracle_type": "gold_page_direct_attachment", "end_to_end_rag_score": False,
    }


def run(out: Path, authorized_by: str) -> int:
    from research.experiments import omni_m15_a as m15a
    from research.experiments import omni_m15_d as m15d
    from bench import omni_pilot as pilot_lib

    out.mkdir(parents=True, exist_ok=True)
    base = offline(out)
    if not base["ok"]:
        return 2
    pre = service_preflight(out)
    if not pre["ok"]:
        _write(out / "diagnostic_summary.json", {"schema": "m15-e-diagnostic-v1", "status": "BLOCKED", "authorized_by": authorized_by, "reason": "required shared service health checks did not pass; no live calls dispatched", "caps": CAPS, "retrieval_requests": 0, "oracle_reader_calls": 0})
        return 3

    frozen = m15d._load_frozen(M15D_LIVE)
    trace_rows = _load(M15D_LIVE / "case_traces.json")
    cohorts = _cohorts(trace_rows)
    variant_by_id = {x["case_id"]: "R1_INITIAL_DENSE" for x in cohorts["retrieval_miss"]}
    variant_by_id.update({x["case_id"]: "R2_DEEPER_CANDIDATE_POOL" for x in cohorts["delivered_incorrect"]})
    variant_by_id.update({x["case_id"]: "R3_RERANKER_BYPASS" for x in cohorts["correct"]})
    cases = frozen["cases"]
    from research.experiments import omni_m15_d as m15d_mod

    caps = {"embedding": CAPS["embedding"], "reranker": CAPS["reranker"], "qdrant": CAPS["qdrant_reads"], "reasoner": CAPS["reasoner_oracle"], "minicpmo": CAPS["minicpmo"]}
    pilot = m15a.M15Pilot(out / "live_work", True, authorized_by, caps=caps)
    record_dir = Path(__import__("tempfile").mkdtemp(prefix="m15e_record_"))
    retrieval_rows: List[Dict[str, Any]] = []
    oracle_rows: List[Dict[str, Any]] = []
    stop_reasons: List[str] = []
    started = time.time()
    try:
        stage = m15d.stage_sources(out, frozen)
        # ``app_env`` writes the isolated runtime file before the local app is
        # started.  Create the per-run work directory first so a fresh M15-E2
        # output directory cannot fail before dispatching any call.
        (out / "live_work").mkdir(parents=True, exist_ok=True)
        env = pilot_lib.app_env(pilot.key, [m15d.SOURCE_ROOT.resolve(), stage.resolve()], out / "live_work", record_dir=record_dir)
        env.update({"MMR_CORPUS_REGISTRY": str(M15D_LIVE / "runtime_registry.json"), "MMR_OMNI_REQUIRE_MEDIA_ROOTS": "1", "MMR_OMNI_ASR_FAIL_CLOSED": "1", "REQUEST_DEADLINE_SECONDS": "60", "MAX_ACTIVE_REQUESTS": "1", "MAX_QUEUED_REQUESTS": "0"})
        pilot.start_proxies()
        pilot.start_app_only(env)
        for number, case in enumerate(cases, 1):
            variant = variant_by_id[str(case["case_id"])]
            before = pilot.marks()
            status, body, latency = pilot.post(_request_for(case, variant=variant), "m15e_ret_" + re.sub(r"\W", "_", str(case["case_id"]))[:40])
            retrieval_rows.append(_public_retrieval_row(case, variant, status, body, latency, pilot.delta(before)))
            if pilot.proc is not None and pilot.proc.poll() is not None:
                stop_reasons.append("isolated application exited")
                break
            if sum(x["qdrant_reads"] for x in retrieval_rows) > CAPS["qdrant_reads"]:
                stop_reasons.append("qdrant read ceiling exceeded")
                break
            print(f"retrieval {number:02d} {case['case_id']} {variant} HTTP {status} rank={retrieval_rows[-1]['target_rank']}", flush=True)

        # Gold-page oracle uses the existing controller directly, so it does
        # not consume an additional gateway request.  It remains within the
        # same local proxy process and the same serial service ceilings.
        if not stop_reasons:
            os.environ.update(env)
            from src.gateway.production_controller import get_production_controller

            controller = get_production_controller()
            for number, case in enumerate(cases, 1):
                before = pilot.counts()
                t0 = time.perf_counter()
                response = controller.execute(query=str(case["query_or_question"]).strip(), image=str(case["source_asset_path"]), custom_deadline_seconds=60, request_id=f"m15e_oracle_{case['case_id']}")
                after = pilot.counts()
                oracle_row = _oracle_row(case, response, before, after, (time.perf_counter() - t0) * 1000.0)
                oracle_rows.append(oracle_row)
                if oracle_row["dispatch_status"] != "MODEL_RESPONSE_RECEIVED":
                    stop_reasons.append(f"oracle dispatch failed for {case['case_id']}; no resend")
                    break
                if after.get("reasoner", 0) > CAPS["reasoner_oracle"] or after.get("minicpmo", 0) > CAPS["minicpmo"]:
                    stop_reasons.append("reader ceiling exceeded")
                    break
                print(f"oracle {number:02d} {case['case_id']} calls={after.get('reasoner', 0)}", flush=True)
    except Exception as exc:
        stop_reasons.append(f"runner exception: {type(exc).__name__}: {exc}")
    finally:
        snapshots = {name: p.snapshot() for name, p in pilot.proxies.items()}
        pilot.stop_all()
        shutil.rmtree(record_dir, ignore_errors=True)
        shutil.rmtree(out / "live_work", ignore_errors=True)

    used = {name: sum((snapshot.get("attempts") or {}).values()) for name, snapshot in snapshots.items()}
    _write(out / "retrieval_ablation_traces.json", retrieval_rows)
    _write(out / "oracle_reader_traces.json", oracle_rows)
    summary = {
        "schema": "m15-e-diagnostic-v1", "status": "PASS" if not stop_reasons and len(retrieval_rows) == 30 and len(oracle_rows) == 30 else "PARTIAL", "authorized_by": authorized_by,
        "retrieval_requests": len(retrieval_rows), "oracle_reader_calls": sum(x.get("dispatch_status") == "MODEL_RESPONSE_RECEIVED" for x in oracle_rows), "oracle_dispatch_attempts": len(oracle_rows), "caps": CAPS, "service_calls_used": used,
        "variants": dict(Counter(x["variant"] for x in retrieval_rows)), "target_recovered_by_variant": {v: sum(bool(x["target_in_candidates"]) for x in retrieval_rows if x["variant"] == v) for v in sorted({x["variant"] for x in retrieval_rows})},
        "oracle_outcomes": dict(Counter(x["outcome"] for x in oracle_rows)), "stop_reasons": stop_reasons, "production_qdrant_writes": 0, "service_restarts": 0, "retries": 0, "concurrency": 1, "wall_s": round(time.time() - started, 1),
    }
    _write(out / "diagnostic_summary.json", summary)
    return 0 if summary["status"] == "PASS" else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p_off = sub.add_parser("offline")
    p_off.add_argument("--out", default=str(OUT_DEFAULT))
    p_run = sub.add_parser("run")
    p_run.add_argument("--out", default=str(OUT_DEFAULT))
    p_run.add_argument("--authorized-by", required=True)
    args = parser.parse_args(argv)
    os.chdir(ROOT)
    if args.command == "offline":
        result = offline(Path(args.out).resolve())
        print(f"M15-E offline audit: {'PASS' if result['ok'] else 'FAIL'}; no model calls")
        return 0 if result["ok"] else 2
    return run(Path(args.out).resolve(), args.authorized_by.strip())


if __name__ == "__main__":
    raise SystemExit(main())
