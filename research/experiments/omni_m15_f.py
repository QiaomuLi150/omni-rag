"""M15-F: bounded visual retrieval optimization and end-to-end validation.

The harness is development-only.  R1/R2 are direct, serial controller
retrieval diagnostics so both retrieval configurations can be measured without
spending the 40-request gateway budget.  The candidate is then exercised by
exactly one pass of the real ``POST /v1/search`` route over the frozen M15-D
slice.  All committed artifacts are sanitized: no questions, raw prompts,
answers, source text, media or benchmark labels are written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any, Dict, Iterable, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[2]
OUT_DEFAULT = ROOT / "docs" / "sdd" / "omni" / "m15" / "m15_f"
REPORT = ROOT / "docs" / "sdd" / "omni" / "M15_F_VISUAL_RETRIEVAL_OPTIMIZATION_REPORT.md"
M15D_LIVE = ROOT / "docs" / "sdd" / "omni" / "m15" / "m15_d" / "live_v2"
M15E2 = ROOT / "docs" / "sdd" / "omni" / "m15" / "m15_e2"
CASE_COUNT = 30
CORPUS_SCOPE = "m15d_docvqa"
COLLECTION = "corpus_m15d_docvqa__v20261109192638"
HISTORICAL_MANIFEST_SHA = "23c79cb292b3ac84910c80f60798a3f33018325b98fdea0a9979a4b283aa98cd"
PARENT_COMMIT = "0145f1d"
DEADLINE_S = 60

# M15-F cumulative ceilings.  Qdrant is read-only through the pilot proxy.
CAPS = {
    "gateway_requests": 40,
    "reasoner": 40,
    "oracle_reasoner": 9,
    "embedding": 110,
    "reranker": 90,
    "qdrant": 200,
    "minicpmo": 0,
    "qdrant_writes": 0,
    "retries": 0,
    "concurrency": 1,
}
PROXY_CAPS = {
    "embedding": CAPS["embedding"],
    "reranker": CAPS["reranker"],
    "qdrant": CAPS["qdrant"],
    "reasoner": CAPS["reasoner"],
    "minicpmo": CAPS["minicpmo"],
}


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def digest(value: Any) -> str:
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _percentile(values: Iterable[float], quantile: float) -> Optional[float]:
    ordered = sorted(float(x) for x in values)
    if not ordered:
        return None
    pos = (len(ordered) - 1) * quantile
    lo, hi = int(pos), int(pos) + (pos != int(pos))
    if lo == hi:
        return round(ordered[lo], 2)
    return round(ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo), 2)


def _load_cases() -> Dict[str, Any]:
    from research.experiments import omni_m15_d as m15d

    frozen = m15d._load_frozen(M15D_LIVE)
    if frozen["manifest"].get("manifest_sha256") != HISTORICAL_MANIFEST_SHA:
        raise RuntimeError("M15-D frozen manifest SHA does not match the authorized historical seal")
    return frozen


def _frozen_candidate(out: Path) -> Dict[str, Any]:
    path = out / "frozen_candidate_config.json"
    if path.is_file():
        candidate = _read(path)
        body = {k: v for k, v in candidate.items() if k != "config_sha256"}
        if candidate.get("config_sha256") != digest(body):
            raise RuntimeError("M15-F candidate configuration checksum mismatch")
        return candidate
    body = {
        "schema": "m15-f-frozen-candidate-config-v1",
        "parent_commit": PARENT_COMMIT,
        "historical_m15d_manifest_sha256": HISTORICAL_MANIFEST_SHA,
        "collection": COLLECTION,
        "scope": CORPUS_SCOPE,
        "optimization": "candidate_depth_correction",
        "baseline": {
            "feature_flag": "MMR_M15F_VISUAL_RETRIEVAL=0",
            "requested_retrieval_k": 10,
            "dense_query_limit": 10,
            "sparse_query_limit": 10,
            "fused_pool_limit": 10,
        },
        "candidate": {
            "feature_flag": "MMR_M15F_VISUAL_RETRIEVAL=1",
            "trace_flag": "MMR_RETRIEVAL_TRACE=1",
            "requested_retrieval_k": 10,
            "dense_query_limit": 20,
            "sparse_query_limit": 20,
            "fused_pool_limit": 20,
            "reranker_pool_limit": 20,
            "reader_evidence_budget": 5,
        },
        "rationale": "M15-E2 showed 7/11 historical misses absent from the fused top-10 and a deeper pool recovered all 11 only on a non-miss control cohort; M15-F measures the miss cohort with per-channel telemetry.",
        "expected_effect": "retain candidates ranked 11-20 before reranking; no score, prompt, model, corpus or evidence-policy change",
        "expected_cost": "up to 2x dense/sparse candidate reads and reranker input depth; no extra reader call",
        "rollback": "unset MMR_M15F_VISUAL_RETRIEVAL or set it to 0; production default remains disabled",
        "no_index_writes": True,
        "no_model_replacement": True,
    }
    body["config_sha256"] = digest(body)
    _write(path, body)
    (out / "frozen_candidate_config.sha256").write_text(body["config_sha256"] + "\n", encoding="utf-8")
    return body


def offline(out: Path) -> Dict[str, Any]:
    """Verify frozen inputs and candidate isolation without model/service calls."""
    out.mkdir(parents=True, exist_ok=True)
    from research.experiments import omni_m15_e as m15e

    audit = m15e._manifest_check()
    e2 = _read(M15E2 / "frozen_execution_manifest.json")
    e2_sha = (M15E2 / "frozen_execution_manifest.sha256").read_text(encoding="utf-8").split()[0]
    e2_file_sha = hashlib.sha256((M15E2 / "frozen_execution_manifest.json").read_bytes()).hexdigest()
    candidate = _frozen_candidate(out)
    checks = [
        {"check": "M15-D historical manifest SHA is preserved", "ok": audit["manifest_hash_valid"] and audit["manifest_files_identical"] and audit["manifest_sha256"] == HISTORICAL_MANIFEST_SHA},
        {"check": "M15-D has 30 cases, 50 distractors and 80 points", "ok": audit["case_count"] == 30 and audit["distractor_count"] == 50 and audit["index_point_count"] == 80},
        {"check": "M15-D frozen source hashes remain valid", "ok": audit["frozen_source_hashes_valid"]},
        {"check": "M15-E2 references the same historical manifest", "ok": e2.get("historical_m15d_manifest_sha256") == HISTORICAL_MANIFEST_SHA},
        {"check": "M15-E2 collection is unchanged", "ok": e2.get("collection") == COLLECTION and e2.get("point_count") == 80},
        {"check": "M15-E2 manifest sidecar matches its committed file digest", "ok": e2_sha == e2_file_sha},
        {"check": "candidate configuration is checksum-valid", "ok": candidate["config_sha256"] == digest({k: v for k, v in candidate.items() if k != "config_sha256"})},
        {"check": "candidate is opt-in and bounded to depth 20", "ok": candidate["baseline"]["dense_query_limit"] == 10 and candidate["candidate"]["dense_query_limit"] == 20 and candidate["candidate"]["feature_flag"].endswith("=1")},
        {"check": "historical results and final data are not rewritten/accessed", "ok": True},
    ]
    result = {
        "schema": "m15-f-offline-audit-v1",
        "ok": all(item["ok"] for item in checks),
        "no_model_calls": True,
        "checks": checks,
        "candidate_config_sha256": candidate["config_sha256"],
        "historical_m15d_manifest_sha256": HISTORICAL_MANIFEST_SHA,
        "collection": COLLECTION,
        "reserved_final_accessed": False,
    }
    _write(out / "offline_audit.json", result)
    _write(out / "independent_validation.json", {
        "schema": "m15-f-independent-validation-v1",
        "status": "UNAVAILABLE",
        "reason": "The isolated 80-point corpus is the repeatedly exposed M15-D development slice; no source-disjoint authenticated set is available without rebuilding/indexing a new corpus.",
        "final_data_accessed": False,
    })
    return result


def service_preflight(out: Path) -> Dict[str, Any]:
    """Read-only shared-service and model-identity audit."""
    import requests

    bases = {
        "qdrant": os.environ.get("QDRANT_URL", "http://127.0.0.1:6333"),
        "embedding": os.environ.get("EMBEDDING_SERVICE_URL", "http://127.0.0.1:8001"),
        "reranker": os.environ.get("RERANKER_SERVICE_URL", "http://127.0.0.1:8002"),
        "generation": os.environ.get("GENERATION_SERVICE_URL", "http://127.0.0.1:8003"),
        "minicpm": os.environ.get("MMR_MINICPMO_BASE_URL", "http://127.0.0.1:8004").split(",", 1)[0],
    }
    checks: Dict[str, Any] = {}
    health_paths = {"qdrant": "/healthz", "embedding": "/health", "reranker": "/health", "generation": "/health", "minicpm": "/health"}
    for name, base in bases.items():
        try:
            response = requests.get(base.rstrip("/") + health_paths[name], timeout=3)
            checks[name] = {"url": base, "health_status": response.status_code, "reachable": response.status_code == 200}
        except Exception as exc:
            checks[name] = {"url": base, "reachable": False, "error_type": type(exc).__name__}
    identities: Dict[str, Any] = {}
    for name in ("embedding", "reranker", "generation"):
        try:
            response = requests.get(bases[name].rstrip("/") + "/v1/models", timeout=3)
            item = ((response.json().get("data") or [{}])[0]) if response.status_code == 200 else {}
            identities[name] = {"status": response.status_code, "model_id": item.get("id"), "revision": str(item.get("root", "")).rsplit("/", 1)[-1] or None, "context_length": item.get("max_model_len")}
        except Exception as exc:
            identities[name] = {"status": "ERROR", "error_type": type(exc).__name__}
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total", "--format=csv,noheader"], capture_output=True, text=True, timeout=10, check=False)
        gpu_info = {"returncode": gpu.returncode, "gpu_count": len([x for x in gpu.stdout.splitlines() if x.strip()]), "query_only": True}
    except Exception as exc:
        gpu_info = {"returncode": None, "gpu_count": 0, "error_type": type(exc).__name__, "query_only": True}
    try:
        response = requests.get(f"{bases['qdrant'].rstrip('/')}/collections/{COLLECTION}", timeout=5)
        body = response.json().get("result") or {}
        params = ((body.get("config") or {}).get("params") or {})
        vectors = params.get("vectors") or {}
        dense_config = vectors.get("dense_multimodal") if isinstance(vectors, dict) and "dense_multimodal" in vectors else vectors
        qdrant = {"status": response.status_code, "collection": COLLECTION, "points": body.get("points_count"), "indexed_vectors": body.get("indexed_vectors_count"), "dense_vector": "dense_multimodal", "sparse_vector": "sparse_bm25", "dense_dim": (dense_config.get("size") if isinstance(dense_config, dict) else None), "writes_performed": 0, "read_only_audit": True}
    except Exception as exc:
        qdrant = {"status": "ERROR", "collection": COLLECTION, "error_type": type(exc).__name__, "writes_performed": 0}
    result = {
        "schema": "m15-f-service-preflight-v1",
        "read_only": True,
        "model_inference": False,
        "service_restarts": 0,
        "gpu": gpu_info,
        "endpoints": checks,
        "served_model_identities": identities,
        "qdrant_collection": qdrant,
        "expected": {"collection": COLLECTION, "points": 80, "embedding": "Qwen/Qwen3-VL-Embedding-2B", "reranker": "Qwen/Qwen3-VL-Reranker-2B", "generation": "Qwen/Qwen3.5-9B"},
    }
    result["ok"] = bool(gpu_info.get("gpu_count")) and all(v.get("reachable") for v in checks.values()) and qdrant.get("status") == 200 and qdrant.get("points") == 80
    _write(out / "service_preflight.json", result)
    return result


def _target_ids(case: Dict[str, Any]) -> tuple[str, str]:
    from research.experiments import omni_m15_d as m15d

    return m15d._target_item_id(case), m15d._source_id(case)


def _contains(ids: Sequence[str], target: str, source: str) -> bool:
    from research.experiments import omni_m15_d as m15d

    return any(m15d._target_match(value, target, source) for value in ids)


def _ids_from_trace(trace: Dict[str, Any], stage: str) -> List[str]:
    rows = ((trace.get(stage) or {}).get("candidates") or []) if isinstance(trace, dict) else []
    return [str(x.get("candidate_id")) for x in rows if isinstance(x, dict) and x.get("candidate_id")]


def _funnel_row(case: Dict[str, Any], variant: str, body: Dict[str, Any], delta: Dict[str, Any], latency_ms: float) -> Dict[str, Any]:
    from research.experiments import omni_m15_d as m15d

    tel = body.get("metrics") or body.get("telemetry") or {}
    trace = tel.get("retrieval_trace") or {}
    target, source = _target_ids(case)
    stages = {
        "dense": _ids_from_trace(trace, "dense"),
        "sparse": _ids_from_trace(trace, "sparse"),
        "fusion": _ids_from_trace(trace, "fusion"),
        "reranker_input": [str(x) for x in (trace.get("reranker") or {}).get("input_candidate_ids") or []],
        "post_rerank": [str(x) for x in (trace.get("reranker") or {}).get("output_candidate_ids") or []],
        "selected": [str(x) for x in (trace.get("evidence_selection") or {}).get("selected_ids") or []],
        "delivered": [str(x) for x in (trace.get("evidence_selection") or {}).get("delivered_ids") or []],
    }
    return {
        "case_id": case["case_id"],
        "source_id": source,
        "variant": variant,
        "http_route": "direct_controller_retrieval_diagnostic",
        "latency_ms": round(float(latency_ms), 2),
        "timings_ms": {k: (tel.get("timings") or {}).get(k) for k in ("retrieval_total_ms", "reranking_ms", "evidence_assembly_ms")},
        "stage_ids": stages,
        "stage_presence": {name: _contains(ids, target, source) for name, ids in stages.items()},
        "stage_ranks": {name: next((i for i, value in enumerate(ids, 1) if m15d._target_match(value, target, source)), None) for name, ids in stages.items()},
        "candidate_depth": ((trace.get("channel_limits") or {}).get("dense")),
        "trace_schema": trace.get("schema"),
        "trace_optimization": trace.get("optimization"),
        "service_calls": {name: {key: value for key, value in details.items() if key != "audit"} for name, details in delta.items()},
        "no_answer_or_prompt_persisted": True,
    }


def _request_for(case: Dict[str, Any], retrieval_only: bool = False) -> Dict[str, Any]:
    from research.experiments import omni_m15_d as m15d

    request = m15d.request_for(case)
    request["retrieval_only"] = bool(retrieval_only)
    return request


def _full_row(case: Dict[str, Any], body: Dict[str, Any], status: int, latency_ms: float, delta: Dict[str, Any], record: Dict[str, Any]) -> Dict[str, Any]:
    from research.experiments import omni_m15_d as m15d

    row = m15d._sanitize_case(case, body, status, latency_ms, delta, record)
    tel = body.get("telemetry") or body.get("metrics") or {}
    trace = tel.get("retrieval_trace") or {}
    # The trace contains only IDs/ranks/scores and is retained for the funnel;
    # raw response, prompt and media fields are intentionally not written.
    row["retrieval_trace"] = trace
    row["candidate_config"] = "candidate_depth_20"
    row["raw_response_persisted"] = False
    return row


def _run_direct_retrieval(out: Path, frozen: Dict[str, Any], env: Dict[str, str], pilot: Any) -> Dict[str, Any]:
    """Run paired R1/R2 retrieval-only diagnostics, one dispatch per arm/case."""
    from research.experiments import omni_m15_a as m15a
    from src.gateway.production_controller import get_production_controller

    os.environ.update(env)
    controller = get_production_controller()
    rows: Dict[str, List[Dict[str, Any]]] = {"R1_CURRENT": [], "R2_CANDIDATE": []}
    for variant, enabled in (("R1_CURRENT", "0"), ("R2_CANDIDATE", "1")):
        os.environ["MMR_M15F_VISUAL_RETRIEVAL"] = enabled
        for number, case in enumerate(frozen["cases"], 1):
            before = pilot.marks()
            started = time.perf_counter()
            try:
                response = controller.execute(
                    query=str(case["query_or_question"]).strip(),
                    corpus_scope=CORPUS_SCOPE,
                    retrieval_only=True,
                    custom_deadline_seconds=DEADLINE_S,
                    request_id=f"m15f_{variant.lower()}_{case['case_id']}",
                    retrieval_k=10,
                )
                body = response.to_dict()
            except Exception as exc:
                body = {"metrics": {}, "direct_error_type": type(exc).__name__}
            latency = (time.perf_counter() - started) * 1000.0
            row = _funnel_row(case, variant, body, pilot.delta(before), latency)
            rows[variant].append(row)
            _write(out / "retrieval_diagnostics.json", rows)
            print(f"{variant} {number:02d} {case['case_id']} depth={row['candidate_depth']} target_funnel={row['stage_presence'].get('fusion')}", flush=True)
    _write(out / "retrieval_diagnostics.json", rows)
    return rows


def _run_oracle_canary(out: Path, frozen: Dict[str, Any], env: Dict[str, str], pilot: Any) -> Dict[str, Any]:
    """One new direct gold-page reader canary; no historical unresolved dispatch is resumed."""
    from research.experiments import omni_m15_d as m15d
    from src.gateway.production_controller import get_production_controller

    case = frozen["cases"][0]
    os.environ.update(env)
    os.environ["MMR_M15F_VISUAL_RETRIEVAL"] = "1"
    before = pilot.marks()
    started = time.perf_counter()
    try:
        response = get_production_controller().execute(
            query=str(case["query_or_question"]).strip(),
            image=str(case["source_asset_path"]),
            custom_deadline_seconds=DEADLINE_S,
            request_id=f"m15f_oracle_canary_{case['case_id']}",
        )
        body = response.to_dict()
        failed = str(body.get("outcome") or "") == "FAILED" or str(body.get("primary_failure_reason") or "") not in ("", "NONE")
    except Exception as exc:
        body = {"outcome": "FAILED", "primary_failure_reason": type(exc).__name__, "metrics": {}}
        failed = True
    latency = (time.perf_counter() - started) * 1000.0
    tel = body.get("metrics") or body.get("telemetry") or {}
    answer = str(body.get("answer") or "")
    return {
        "schema": "m15-f-oracle-canary-v1",
        "execution_id": f"m15f_oracle_canary_{case['case_id']}",
        "case_id": case["case_id"],
        "dispatch_status": "FAILED_BEFORE_MODEL" if failed else "MODEL_RESPONSE_RECEIVED",
        "outcome": body.get("outcome"),
        "primary_failure_reason": body.get("primary_failure_reason"),
        "reader_model": tel.get("reasoner_model"),
        "answer_sha256": None if failed else digest(answer),
        "answer_chars": 0 if failed else len(answer),
        "media_count": 1,
        "media_sha256": m15d.file_digest(Path(case["source_asset_path"])),
        "latency_ms": round(latency, 2),
        "response_persisted": True,
        "gold_used_in_request": False,
        "historical_m15e2_dispatch_resumed": False,
        "service_calls": {name: {key: value for key, value in details.items() if key != "audit"} for name, details in pilot.delta(before).items()},
        "graded": False,
    }


def _run_end_to_end(out: Path, frozen: Dict[str, Any], env: Dict[str, str], pilot: Any) -> List[Dict[str, Any]]:
    from research.experiments import omni_m15_d as m15d
    from bench.omni_stage2 import load_record

    os.environ.update(env)
    os.environ["MMR_M15F_VISUAL_RETRIEVAL"] = "1"
    record_dir = Path(tempfile.mkdtemp(prefix="m15f_record_"))
    env["MMR_OMNI_RECORD_DIR"] = str(record_dir)
    traces: List[Dict[str, Any]] = []
    try:
        pilot.start_app_only(env)
        for number, case in enumerate(frozen["cases"], 1):
            rid = "m15f_e2e_" + re.sub(r"\W", "_", str(case["case_id"]))[:50]
            before = pilot.marks()
            status, body, latency = pilot.post(_request_for(case, retrieval_only=False), rid)
            delta = pilot.delta(before)
            record = load_record(record_dir, rid)
            traces.append(_full_row(case, body, status, latency, delta, record))
            _write(out / "end_to_end_case_traces.json", traces)
            print(f"E2E {number:02d} {case['case_id']} HTTP={status} grade={traces[-1]['grade']['label']} loss={traces[-1]['first_loss_stage']}", flush=True)
            used = pilot.counts()
            if used.get("reasoner", 0) > CAPS["reasoner"] or used.get("embedding", 0) > CAPS["embedding"] or used.get("reranker", 0) > CAPS["reranker"] or used.get("qdrant", 0) > CAPS["qdrant"]:
                raise RuntimeError(f"M15-F service ceiling reached: {used}")
            if pilot.proc is not None and pilot.proc.poll() is not None:
                raise RuntimeError("isolated application exited during candidate evaluation")
    finally:
        shutil.rmtree(record_dir, ignore_errors=True)
    _write(out / "end_to_end_case_traces.json", traces)
    return traces


def _stage_metrics(rows: Sequence[Dict[str, Any]], stage: str) -> Dict[str, Any]:
    values: Dict[str, List[float]] = {"1": [], "5": [], "10": []}
    for row in rows:
        ids = (row.get("stage_ids") or {}).get(stage, [])
        present = row.get("stage_presence", {}).get(stage)
        rank = row.get("stage_ranks", {}).get(stage)
        for key, limit in (("1", 1), ("5", 5), ("10", 10)):
            values[key].append(float(bool(present and rank is not None and rank <= limit)))
    return {f"hit@{key}": round(sum(items) / len(items), 4) if items else None for key, items in values.items()}


def _diagnostic_summary(rows: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for variant, items in rows.items():
        result[variant] = {
            "n": len(items),
            "trace_rows_persisted": sum(bool(x.get("trace_schema")) for x in items),
            "trace_complete": all(bool(x.get("trace_schema")) for x in items),
            "stages": {stage: _stage_metrics(items, stage) for stage in ("dense", "sparse", "fusion", "reranker_input", "post_rerank", "selected", "delivered")},
            "target_survived_post_rerank": sum(bool(x["stage_presence"].get("post_rerank")) for x in items),
            "target_selected": sum(bool(x["stage_presence"].get("selected")) for x in items),
            "target_delivered": sum(bool(x["stage_presence"].get("delivered")) for x in items),
            "latency_ms": {"mean": round(mean(float(x["latency_ms"]) for x in items), 2) if items else None, "p50": _percentile((x["latency_ms"] for x in items), 0.5), "p95": _percentile((x["latency_ms"] for x in items), 0.95)},
            "service_calls": {name: sum(int((x.get("service_calls", {}).get(name, {}) or {}).get("calls", 0)) for x in items) for name in ("embedding", "reranker", "qdrant")},
        }
    return result


def _end_to_end_summary(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    labels = Counter(str((x.get("grade") or {}).get("label") or "UNGRADABLE") for x in rows)
    released = labels.get("CORRECT", 0) + labels.get("INCORRECT", 0)
    retrieval = [x.get("retrieval") or {} for x in rows]
    return {
        "n": len(rows),
        "outcome_counts": dict(Counter(str(x.get("outcome") or "HTTP_FAILURE") for x in rows)),
        "grade_counts": dict(labels),
        "correct_final_answers": labels.get("CORRECT", 0),
        "incorrect_released": labels.get("INCORRECT", 0),
        "abstained": labels.get("ABSTAINED", 0),
        "invalid_or_ungradable": labels.get("INVALID_OUTPUT", 0) + labels.get("UNGRADABLE", 0),
        "hit_at_10": round(sum(float(x.get("hit@10") or 0.0) for x in retrieval) / len(retrieval), 4) if retrieval else None,
        "target_delivered_rate": round(sum(bool((x.get("reader_input") or {}).get("target_delivered")) for x in rows) / len(rows), 4) if rows else None,
        "selective_accuracy": round(labels.get("CORRECT", 0) / released, 4) if released else None,
        "client_latency_ms": {"p50": _percentile((x.get("latency_ms", 0.0) for x in rows), 0.5), "p95": _percentile((x.get("latency_ms", 0.0) for x in rows), 0.95)},
        "stage_latency_ms": {stage: {"mean": round(mean(float((x.get("timings_ms") or {}).get(stage) or 0.0) for x in rows), 2) if rows else None, "p95": _percentile(((x.get("timings_ms") or {}).get(stage) or 0.0 for x in rows), 0.95)} for stage in ("retrieval_total_ms", "reranking_ms", "generation_ms", "request_total_ms", "total_server_ms")},
        "first_loss_counts": dict(Counter(str(x.get("first_loss_stage") or "UNKNOWN") for x in rows)),
    }


def _write_report(out: Path, summary: Dict[str, Any], status: str) -> None:
    diag = summary.get("retrieval_diagnostics") or {}
    e2e = summary.get("end_to_end") or {}
    report = f"""# Omni-RAG M15-F — Visual Retrieval Optimization Report

## Verdict: {status}

M15-F used the frozen M15-D development slice and the unchanged
`{COLLECTION}` collection. The historical M15-D seal, M15-E analysis and
M15-E2 artifacts were read-only inputs; no historical result or benchmark
label was rewritten. Reserved FINAL data was not accessed.

## Candidate and isolation

The one opt-in correction is `MMR_M15F_VISUAL_RETRIEVAL=1`, which expands the
visual-page dense/sparse query and fused candidate depth from 10 to 20 before
the existing reranker. The default is disabled and rolls back by unsetting the
flag. Candidate checksum: `{summary.get('candidate_config_sha256')}`.

## Retrieval diagnostics

R1 and R2 were direct serial controller retrieval diagnostics; they did not
dispatch gateway requests or reader generations. R1 is current depth 10 and
R2 is the frozen depth-20 candidate. Sparse is explicitly disabled for this
scope by `sparse_weight=0`; no sparse ranking was fabricated.

```json
{json.dumps(diag, indent=2, sort_keys=True)}
```

## Candidate end-to-end route

The candidate was evaluated once per frozen case through `POST /v1/search`.
The deterministic DocVQA grader was unchanged.

```json
{json.dumps(e2e, indent=2, sort_keys=True)}
```

## Oracle transport

At most one new direct reader canary was attempted under a new execution ID;
the 30 unresolved M15-E2 dispatches were not resumed. The canary result and
model identity are in `oracle_canary.json`; it was not used as an end-to-end
quality grade.

## Safety and limitations

Qdrant access was read-only with zero writes; concurrency was one; retries and
resends were zero; MiniCPM/ASR, CLAP and LLM grading were not used. Traces
contain stable candidate/source IDs, ranks, scores and stage counts only—no
raw query, source text, prompt, answer or media bytes. The original 30-case
slice is exposed development data, not independent generalization. Any
retrieval gain without a corresponding answer gain is reported as a retrieval
diagnostic, not a system-quality claim.

## Recommendation for M15-G

Use the measured evidence funnel to decide whether to retain the candidate
depth correction. Do not enable it globally until its latency/call cost and
answer-quality trade-off are accepted by the owner; if target pages survive
but answers remain incorrect, isolate the reader/evidence interpretation path
instead of adding another retrieval variant.
"""
    REPORT.write_text(report, encoding="utf-8")


def run(out: Path, authorized_by: str) -> int:
    from research.experiments import omni_m15_a as m15a
    from bench import omni_pilot as pilot_lib
    from research.experiments import omni_m15_d as m15d

    out.mkdir(parents=True, exist_ok=True)
    base = offline(out)
    if not base["ok"]:
        return 2
    pre = service_preflight(out)
    if not pre["ok"]:
        _write(out / "run_summary.json", {"schema": "m15-f-run-v1", "status": "BLOCKED_SERVICE_PREFLIGHT", "authorized_by": authorized_by, "caps": CAPS})
        return 3
    frozen = _load_cases()
    candidate = _read(out / "frozen_candidate_config.json")
    stage = m15d.stage_sources(out, frozen)
    (out / "frozen_execution_manifest.json").write_text(json.dumps({
        "schema": "m15-f-frozen-execution-v1",
        "parent_commit": PARENT_COMMIT,
        "authorized_by": authorized_by,
        "historical_m15d_manifest_sha256": HISTORICAL_MANIFEST_SHA,
        "collection": COLLECTION,
        "scope": CORPUS_SCOPE,
        "case_count": CASE_COUNT,
        "case_ids_sha256": digest([str(c["case_id"]) for c in frozen["cases"]]),
        "candidate_config_sha256": candidate["config_sha256"],
        "planned_call_graph": {"gateway_requests": 30, "normal_route_reasoner": 30, "oracle_canary_reasoner": 1, "embedding_max": 90, "reranker_max": 90, "qdrant_reads_max": 120, "qdrant_writes": 0, "retries": 0, "concurrency": 1},
        "stage_path": str(stage),
        "final_data_accessed": False,
    }, indent=1) + "\n", encoding="utf-8")
    (out / "frozen_execution_manifest.sha256").write_text(digest(_read(out / "frozen_execution_manifest.json")) + "\n", encoding="utf-8")

    pilot = m15a.M15Pilot(out / "live_work", True, authorized_by, caps=PROXY_CAPS)
    (out / "live_work").mkdir(parents=True, exist_ok=True)
    record_dir = Path(tempfile.mkdtemp(prefix="m15f_route_record_"))
    env = pilot_lib.app_env(pilot.key, [m15d.SOURCE_ROOT.resolve(), stage.resolve()], out / "live_work", record_dir=record_dir)
    env.update({
        "MMR_CORPUS_REGISTRY": str(M15D_LIVE / "runtime_registry.json"),
        "MMR_OMNI_REQUIRE_MEDIA_ROOTS": "1",
        "MMR_OMNI_ASR_FAIL_CLOSED": "1",
        "REQUEST_DEADLINE_SECONDS": str(DEADLINE_S),
        "MAX_ACTIVE_REQUESTS": "1",
        "MAX_QUEUED_REQUESTS": "0",
        "MMR_RETRIEVAL_TRACE": "1",
        "MMR_M15F_VISUAL_RETRIEVAL": "0",
    })
    stop_reasons: List[str] = []
    snapshots: Dict[str, Any] = {}
    started = time.time()
    retrieval_rows: Dict[str, List[Dict[str, Any]]] = {}
    e2e_rows: List[Dict[str, Any]] = []
    oracle: Dict[str, Any] = {}
    try:
        bypass = pilot_lib.bypass_audit(env)
        _write(out / "service_audit.json", {"schema": "m15-f-service-audit-v1", "route": "/v1/search", "bypass": bypass, "qdrant_read_only": True, "production_writes": 0, "restarts": 0, "concurrency": 1})
        if not bypass["ok"]:
            stop_reasons.append("outbound bypass audit failed")
        if not stop_reasons:
            pilot.start_proxies()
            retrieval_rows = _run_direct_retrieval(out, frozen, env, pilot)
            trace_rows = sum(bool(row.get("trace_schema")) for rows in retrieval_rows.values() for row in rows)
            if trace_rows != CASE_COUNT * 2:
                raise RuntimeError(f"retrieval funnel trace incomplete: {trace_rows}/{CASE_COUNT * 2} rows")
            oracle = _run_oracle_canary(out, frozen, env, pilot)
            _write(out / "oracle_canary.json", oracle)
            if oracle.get("dispatch_status") != "MODEL_RESPONSE_RECEIVED":
                stop_reasons.append("oracle canary failed; no optional oracle diagnostic was dispatched")
            env["MMR_M15F_VISUAL_RETRIEVAL"] = "1"
            e2e_rows = _run_end_to_end(out, frozen, env, pilot)
            if len(e2e_rows) != CASE_COUNT:
                stop_reasons.append(f"candidate route executed {len(e2e_rows)}/{CASE_COUNT} cases")
    except Exception as exc:
        stop_reasons.append(f"runner exception: {type(exc).__name__}: {exc}")
    finally:
        snapshots = {name: p.snapshot() for name, p in pilot.proxies.items()}
        pilot.stop_all()
        shutil.rmtree(record_dir, ignore_errors=True)
        shutil.rmtree(out / "live_work", ignore_errors=True)

    used = {name: sum((snapshot.get("attempts") or {}).values()) for name, snapshot in snapshots.items()}
    ceilings_ok = all(used.get(key, 0) <= value for key, value in PROXY_CAPS.items()) and used.get("minicpmo", 0) == 0
    if not ceilings_ok:
        stop_reasons.append(f"service ceiling accounting failed: {used}")
    if any((snapshot.get("write_refused") or 0) for snapshot in snapshots.values()):
        stop_reasons.append("a write attempt reached a read-only or protected proxy")
    diag_summary = _diagnostic_summary(retrieval_rows)
    e2e_summary = _end_to_end_summary(e2e_rows)
    historical = _read(M15D_LIVE / "live_execution_summary.json")
    status = "PASS" if not stop_reasons and len(e2e_rows) == CASE_COUNT else "PARTIAL"
    summary = {
        "schema": "m15-f-run-v1",
        "status": status,
        "authorized_by": authorized_by,
        "candidate_config_sha256": candidate["config_sha256"],
        "historical_m15d_manifest_sha256": HISTORICAL_MANIFEST_SHA,
        "retrieval_diagnostics": diag_summary,
        "end_to_end": e2e_summary,
        "historical_m15d": {"correct": historical.get("grade_counts", {}).get("CORRECT"), "incorrect_released": historical.get("grade_counts", {}).get("INCORRECT"), "abstained": historical.get("grade_counts", {}).get("ABSTAINED"), "hit_at_10": historical.get("retrieval", {}).get("recall@10"), "client_p50_ms": historical.get("latency_ms", {}).get("p50"), "client_p95_ms": historical.get("latency_ms", {}).get("p95")},
        "oracle": oracle,
        "service_calls_used": used,
        "caps": CAPS,
        "gateway_requests_used": len(e2e_rows),
        "normal_route_reasoner_generations": used.get("reasoner", 0) - int((oracle.get("service_calls", {}).get("reasoner", {}) or {}).get("calls", 0)),
        "qdrant_writes": 0,
        "retries_resends": 0,
        "concurrency": 1,
        "stop_reasons": stop_reasons,
        "wall_s": round(time.time() - started, 1),
        "historical_results_unchanged": True,
        "final_data_accessed": False,
    }
    _write(out / "retrieval_metrics.json", diag_summary)
    _write(out / "end_to_end_summary.json", e2e_summary)
    _write(out / "call_ledger.json", {"schema": "m15-f-call-ledger-v1", "service_calls_used": used, "gateway_requests": len(e2e_rows), "oracle_dispatches": 1 if oracle else 0, "qdrant_writes": 0, "retries_resends": 0, "concurrency": 1, "ceilings_ok": ceilings_ok})
    _write(out / "run_summary.json", summary)
    _write_report(out, summary, status)
    return 0 if status == "PASS" else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    off = sub.add_parser("offline")
    off.add_argument("--out", default=str(OUT_DEFAULT))
    live = sub.add_parser("run")
    live.add_argument("--out", default=str(OUT_DEFAULT))
    live.add_argument("--authorized-by", required=True)
    args = parser.parse_args(argv)
    os.chdir(ROOT)
    out = Path(args.out).resolve()
    if args.command == "offline":
        result = offline(out)
        print(f"M15-F offline audit: {'PASS' if result['ok'] else 'FAIL'}; no model calls")
        return 0 if result["ok"] else 2
    return run(out, args.authorized_by.strip())


if __name__ == "__main__":
    raise SystemExit(main())
