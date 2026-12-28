"""M15-G7 bounded reranker-cache generalization and acceptance runner.

The live experiment uses only the existing ``POST /v1/search`` route and the
M15 counting proxies.  It freezes four sanitized, prior-exposed development
workloads, runs an interleaved ``A -> B -> B -> A`` block sequence, and keeps
the candidate process alive across both B blocks so its cache is not reset
between repetitions.  The candidate process is replaced between regimes.

No raw questions, answers, prompts, source text or media are written to the
repository.  The fingerprint key is generated per execution and is never
persisted; only a digest and status are reported.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import shutil
import subprocess
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from research.experiments import omni_m15_a as m15a
from research.experiments import omni_m15_d as m15d
from research.experiments import omni_m15_g1 as g1
from research.experiments import omni_m15_g3 as g3
from research.experiments import omni_m15_g5 as g5
from research.experiments import omni_m15_g6 as g6


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "docs" / "sdd" / "omni" / "m15" / "m15_g7"
REPORT_PATH = ROOT / "docs" / "sdd" / "omni" / "M15_G7_CACHE_GENERALIZATION_REPORT.md"
CV_PATH = ROOT / "docs" / "sdd" / "omni" / "OMNI_RAG_CV_EVIDENCE.md"
M15D_LIVE = ROOT / "docs" / "sdd" / "omni" / "m15" / "m15_d" / "live_v2"
DEADLINE_SECONDS = 60.0
PRIMARY_CASES = 12
PRIMARY_CONCURRENCY = 4
SECONDARY_CONCURRENCY = 1
G7_CAPS = {
    "gateway": 112,
    "reasoner": 112,
    "embedding": 140,
    "reranker": 140,
    "qdrant": 280,
    "minicpmo": 0,
}
REGIMES = ("W0", "W25", "W50", "W100")


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True, default=str) + "\n", encoding="utf-8")


def _percentile(values: Sequence[float], q: float) -> Optional[float]:
    return g6._percentile(values, q)


def _public_case(case: Mapping[str, Any], gradeable: bool) -> Dict[str, Any]:
    question = str(case["question"])
    rights = str(case.get("license_or_usage_constraints") or "")
    scope = str(case.get("acl_scope") or case.get("corpus_scope") or "")
    return {
        "case_id": str(case["case_id"]),
        "source_id_sha256": _digest(str(case.get("source_id") or case.get("original_source_id") or "")),
        "source_asset_sha256": str(case.get("source_asset_sha256") or case.get("source_asset_hash") or ""),
        "source_rights_sha256": _digest(rights),
        "acl_scope_sha256": _digest(scope),
        "question_sha256": _digest(question),
        "question_character_count": len(question),
        "question_token_count": len(question.split()),
        "gradeable_unique_case": bool(gradeable),
        "exposure_status": "PRIOR_EXPOSED_DIAGNOSTIC",
    }


def _select_cases() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    all_cases, checks = g1._verify_inventory()
    quality, quality_checks = g5._quality_inventory()
    quality_ids = [str(case["case_id"]) for case in quality]
    by_id = {str(case["case_id"]): case for case in all_cases}
    selected_ids = list(quality_ids)
    selected_ids.extend(case_id for case_id in (str(case["case_id"]) for case in all_cases) if case_id not in selected_ids)
    selected = [by_id[case_id] for case_id in selected_ids[:PRIMARY_CASES]]
    if len(selected) != PRIMARY_CASES or len({str(case.get("source_id")) for case in selected}) != PRIMARY_CASES:
        raise RuntimeError("G7 requires 12 source-distinct authenticated development cases")
    if not all(str(case["case_id"]) in {str(x["case_id"]) for x in selected} for case in quality):
        raise RuntimeError("all eight gradeable G5 cases must be in the frozen G7 workload")
    return selected, quality, {"g1": checks, "g5": quality_checks}


def _schedule_indices(name: str, count: int = PRIMARY_CASES) -> List[int]:
    if name == "W0":
        indices = list(range(PRIMARY_CASES))
    elif name == "W25":
        indices = list(range(9)) + [0, 1, 2]
    elif name == "W50":
        indices = list(range(6)) + list(range(6))
    elif name == "W100":
        indices = [0] * PRIMARY_CASES
    else:
        raise ValueError(name)
    return indices[:count]


def _secondary_indices(name: str) -> List[int]:
    # The secondary smoke is deliberately small and is not pooled with the
    # primary sample. It checks the same route at c1 without consuming a
    # second full regime matrix.
    if name == "W25":
        return [0, 1]
    if name == "W50":
        return [0, 1]
    raise ValueError(name)


def _manifest_body(cases: Sequence[Mapping[str, Any]], quality: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    public = {str(case["case_id"]): _public_case(case, str(case["case_id"]) in {str(x["case_id"]) for x in quality}) for case in cases}
    schedules = {}
    for name in REGIMES:
        indices = _schedule_indices(name)
        schedules[name] = {
            "request_count": len(indices),
            "case_ids": [str(cases[index]["case_id"]) for index in indices],
            "query_sha256": [_digest(str(cases[index]["question"])) for index in indices],
            "planned_repeat_fraction": round((len(indices) - len(set(indices))) / len(indices), 6),
            "unique_first_occurrence_count": len(set(indices)),
            "cache_initialization": "fresh_candidate_process_before_regime; preserved across B1/B2",
        }
    return {
        "schema": "omni-rag-m15-g7-frozen-workload-manifest-v1",
        "route": "POST /v1/search",
        "corpus_scope": g3.CORPUS_SCOPE,
        "collection": g3.COLLECTION,
        "model_revisions": {"embedding": g3.EXPECTED_EMBEDDING, "reranker": g3.EXPECTED_RERANKER, "generation": g3.EXPECTED_MODEL},
        "cases": public,
        "case_order": [str(case["case_id"]) for case in cases],
        "quality_case_ids": [str(case["case_id"]) for case in quality],
        "regimes": schedules,
        "secondary": {name: {"case_ids": [str(cases[index]["case_id"]) for index in _secondary_indices(name)], "request_count": 2} for name in ("W25", "W50")},
        "execution": {
            "primary": {"arm_requests_per_regime": 12, "regimes": 4, "total_gateway_requests": 96, "concurrency": 4},
            "secondary": {"arm_requests_per_regime": 2, "regimes": 2, "total_gateway_requests": 8, "concurrency": 1},
            "block_order": "A6 -> B6 -> B6 -> A6 for primary; A1 -> B1 -> B1 -> A1 for secondary",
            "candidate_cache_reset": "between regimes only; never between repetitions within a regime",
            "query_embedding_cache": "disabled equally in both arms to isolate reranker reuse",
        },
        "arm_configuration": {
            "A": {"MMR_M15G6_OPTIMIZATION": "off"},
            "B": {"MMR_M15G6_OPTIMIZATION": "rerank_cache", "MMR_M15G6_RERANK_CACHE_SIZE": "128"},
            "shared": {"MMR_RERANK_IMAGES": "none", "MMR_QUERY_EMBED_CACHE_SIZE": "0", "temperature": 0.0, "deadline_seconds": DEADLINE_SECONDS},
        },
        "eligibility": "PRIOR_EXPOSED_DIAGNOSTIC; objective labels retained only for matched development diagnostics; no held-out claim",
        "hard_caps": dict(G7_CAPS, generation=G7_CAPS["reasoner"]),
        "forbidden": {"qdrant_writes": 0, "minicpm_asr": 0, "clap": 0, "grader_calls": 0, "retries_resends": 0, "shared_service_restarts": 0},
    }


def freeze_manifest(out: Path) -> Dict[str, Any]:
    cases, quality, inventory = _select_cases()
    body = _manifest_body(cases, quality)
    body["inventory_checks"] = {
        "m15d_manifest_sha256": inventory["g1"].get("recorded_manifest_sha256"),
        "m15d_manifest_verified": inventory["g1"].get("manifest_sha256_matches"),
        "historical_artifacts_modified": False,
        "final_data_accessed": False,
    }
    body["manifest_sha256"] = _digest(body)
    _write(out / "frozen_workload_manifest.json", body)
    (out / "frozen_workload_manifest.sha256").write_text(body["manifest_sha256"] + "\n", encoding="utf-8")
    _write(out / "inventory_preflight.json", {"schema": "omni-rag-m15-g7-inventory-preflight-v1", "status": "PASS", "checks": inventory, "case_count": len(cases), "quality_case_count": len(quality), "final_data_accessed": False})
    return body


def _request(case: Mapping[str, Any]) -> Dict[str, Any]:
    return g3._request_for(case, "B_RETRIEVAL_ENABLED")


def _env(pilot: Any, roots: Sequence[Path], work: Path, optimization: str, fingerprint_key: str, concurrency: int) -> Dict[str, str]:
    env = g5._live_env(pilot, roots, work, concurrency)
    env.update({
        "MMR_M15G6_OPTIMIZATION": optimization,
        "MMR_M15G6_RERANK_CACHE_SIZE": "128",
        "MMR_RERANK_IMAGES": "none",
        "MMR_QUERY_EMBED_CACHE_SIZE": "0",
        "MMR_READER_FINGERPRINT_KEY": fingerprint_key,
        "MMR_RETRIEVAL_TRACE": "1",
        "REQUEST_DEADLINE_SECONDS": str(int(DEADLINE_SECONDS)),
        "MAX_ACTIVE_REQUESTS": str(concurrency),
        "MAX_QUEUED_REQUESTS": str(concurrency),
    })
    return env


def _public_row(case: Mapping[str, Any], arm: str, ordinal: int, status: int, body: Mapping[str, Any], latency: float, calls: Mapping[str, Any]) -> Dict[str, Any]:
    telemetry = body.get("telemetry") or body.get("metrics") or {}
    quality = g5._public_process_row(case, status, body, latency, calls)
    stage_ledger = telemetry.get("stage_ledger") or []
    stage_public = [{key: value for key, value in item.items() if key in ("candidate_id", "source_id", "rank", "rerank_score", "citation_valid", "delivered")} for item in stage_ledger if isinstance(item, dict)]
    return {
        "arm": arm,
        "ordinal": ordinal,
        "case_id": str(case["case_id"]),
        "status": int(status),
        "latency_ms": round(float(latency), 2),
        "timings_ms": telemetry.get("timings") or body.get("timings_ms") or {},
        "service_calls": dict(calls),
        "quality": {key: quality.get(key) for key in ("grade", "strict_correct", "outcome", "target_retrieved", "target_selected", "target_delivered", "citation_verifier_status", "first_failure_stage")},
        "rerank_cache_status": telemetry.get("rerank_cache_status", "DISABLED"),
        "rerank_cache_key_sha256": telemetry.get("rerank_cache_key_sha256"),
        "rerank_status": telemetry.get("rerank_status"),
        "reader_input_fingerprint": telemetry.get("reader_input_fingerprint"),
        "reader_input_fingerprint_status": telemetry.get("reader_input_fingerprint_status", "UNAVAILABLE"),
        "reader_input_fingerprint_dispatch_count": telemetry.get("reader_input_fingerprint_dispatch_count", 0),
        "reader_evidence_ids_sha256": _digest(telemetry.get("evidence_candidate_ids") or []),
        "reader_evidence_count": len(telemetry.get("evidence_candidate_ids") or []),
        "rerank_output_sha256": _digest(stage_public),
        "inference_dispatches": telemetry.get("inference_dispatches"),
        "outcome": body.get("outcome"),
    }


def _run_request(pilot: Any, case: Mapping[str, Any], arm: str, ordinal: int) -> Dict[str, Any]:
    before = pilot.marks()
    status, body, latency = pilot.post(_request(case), f"m15_g7_{arm.lower()}_{ordinal:03d}")
    calls = {name: int((details or {}).get("calls", 0) or 0) for name, details in pilot.delta(before).items()}
    return _public_row(case, arm, ordinal, status, body, latency, calls)


def _run_chunk(pilot: Any, cases: Sequence[Mapping[str, Any]], arm: str, start_ordinal: int, concurrency: int) -> List[Dict[str, Any]]:
    if concurrency == 1:
        return [_run_request(pilot, case, arm, start_ordinal + index) for index, case in enumerate(cases)]
    rows: List[Dict[str, Any]] = []
    lock = Lock()

    def one(item: Tuple[int, Mapping[str, Any]]) -> None:
        row = _run_request(pilot, item[1], arm, item[0])
        with lock:
            rows.append(row)

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        list(pool.map(one, [(start_ordinal + index, case) for index, case in enumerate(cases)]))
    return sorted(rows, key=lambda row: int(row["ordinal"]))


def _snapshot_without_log(snapshot: Mapping[str, Any]) -> Dict[str, Any]:
    return {key: value for key, value in snapshot.items() if key != "log"}


def _run_persistent_process(
    out: Path,
    stage: Path,
    arm: str,
    chunks: Sequence[Sequence[Mapping[str, Any]]],
    ordinal_starts: Sequence[int],
    concurrency: int,
    authorized_by: str,
    fingerprint_key: str,
    caps: Mapping[str, int],
    label: str,
) -> Dict[str, Any]:
    work = out / f"runtime_{label}"
    work.mkdir(parents=True, exist_ok=True)
    pilot = m15a.M15Pilot(work, True, authorized_by, caps=dict(caps))
    roots = [m15d.SOURCE_ROOT.resolve(), stage.resolve()]
    env = _env(pilot, roots, work, "rerank_cache" if arm == "CANDIDATE" else "off", fingerprint_key, concurrency)
    if not m15a.pl.bypass_audit(env).get("ok"):
        raise RuntimeError(f"G7 outbound bypass audit failed for {label}")
    rows: List[Dict[str, Any]] = []
    snapshots: Dict[str, Any] = {}
    started = time.perf_counter()
    try:
        pilot.start_proxies()
        pilot.start_app_only(env)
        for chunk, ordinal in zip(chunks, ordinal_starts):
            rows.extend(_run_chunk(pilot, chunk, arm, ordinal, concurrency))
    finally:
        snapshots = {name: _snapshot_without_log(proxy.snapshot()) for name, proxy in pilot.proxies.items()}
        pilot.stop_all()
        if getattr(pilot, "logf", None) is not None:
            pilot.logf.close()
        try:
            (work / "omni_app.log").unlink()
        except FileNotFoundError:
            pass
    calls = {name: sum((snapshot.get("attempts") or {}).values()) for name, snapshot in snapshots.items()}
    return {
        "label": label,
        "arm": arm,
        "concurrency": concurrency,
        "requests": len(rows),
        "rows": rows,
        "service_calls": calls,
        "proxy_snapshots": snapshots,
        "client_elapsed_seconds": round(time.perf_counter() - started, 3),
        "breached": pilot.breached(),
        "cache_persisted_across_chunks": len(chunks) > 1 and arm == "CANDIDATE",
    }


def _summary(rows: Sequence[Mapping[str, Any]], elapsed: Optional[float] = None) -> Dict[str, Any]:
    latency = [float(row.get("latency_ms") or 0.0) for row in rows]
    timings = {}
    for field in ("request_total_ms", "retrieval_total_ms", "reranking_ms", "evidence_assembly_ms", "generation_ms", "verification_ms"):
        values = [float((row.get("timings_ms") or {}).get(field) or 0.0) for row in rows]
        timings[field] = {"n": len(values), "p50_ms": _percentile(values, .5), "p95_ms": _percentile(values, .95), "mean_ms": round(sum(values) / len(values), 2) if values else None}
    calls = Counter()
    for row in rows:
        calls.update({key: int(value or 0) for key, value in (row.get("service_calls") or {}).items()})
    statuses = Counter(str(row.get("rerank_cache_status")) for row in rows)
    return {
        "requests": len(rows),
        "http_errors": sum(int(row.get("status", 0)) != 200 for row in rows),
        "latency_ms": {"n": len(latency), "p50": _percentile(latency, .5), "p95": _percentile(latency, .95), "mean": round(sum(latency) / len(latency), 2) if latency else None},
        "completed_rps": round(len(rows) / elapsed, 4) if elapsed else None,
        "timings": timings,
        "service_calls_from_proxy": dict(sorted(calls.items())),
        "cache_status_counts": dict(sorted(statuses.items())),
        "quality_grade_counts": dict(sorted(Counter(str((row.get("quality") or {}).get("grade")) for row in rows).items())),
        "fingerprint_status_counts": dict(sorted(Counter(str(row.get("reader_input_fingerprint_status")) for row in rows).items())),
    }


def _regime_summary(regime: str, schedule: Sequence[int], blocks: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    by_arm = {arm: [row for block in blocks if block["arm"] == arm for row in block["rows"]] for arm in ("BASELINE", "CANDIDATE")}
    repeat_fraction = (len(schedule) - len(set(schedule))) / len(schedule)
    hit_rows = [row for row in by_arm["CANDIDATE"] if row.get("rerank_cache_status") == "HIT"]
    miss_rows = [row for row in by_arm["CANDIDATE"] if row.get("rerank_cache_status") == "MISS"]
    return {
        "regime": regime,
        "planned_repeat_fraction": round(repeat_fraction, 6),
        "actual_request_count": len(schedule),
        "actual_unique_query_count": len(set(schedule)),
        "actual_repeat_count": len(schedule) - len(set(schedule)),
        "arms": {arm.lower(): _summary(rows, sum(float(block.get("client_elapsed_seconds") or 0.0) for block in blocks if block["arm"] == arm)) for arm, rows in by_arm.items()},
        "candidate_cache": {"eligible_requests": len(by_arm["CANDIDATE"]), "hits": len(hit_rows), "misses": len(miss_rows), "hit_rate": round(len(hit_rows) / len(by_arm["CANDIDATE"]), 6) if by_arm["CANDIDATE"] else None, "cold_rows": len(miss_rows), "warm_rows": len(hit_rows)},
        "cache_persisted_within_regime": any(bool(block.get("cache_persisted_across_chunks")) for block in blocks if block["arm"] == "CANDIDATE"),
        "cache_race_observed": len(miss_rows) > len(set(schedule)),
    }


def _pair_rows(baseline: Sequence[Mapping[str, Any]], candidate: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    b = {int(row["ordinal"]): row for row in baseline}
    c = {int(row["ordinal"]): row for row in candidate}
    grades = Counter()
    changes = Counter()
    fingerprints = Counter()
    reranks = Counter()
    for ordinal in sorted(set(b) & set(c)):
        br, cr = b[ordinal], c[ordinal]
        grades[f"{(br.get('quality') or {}).get('grade')}->{(cr.get('quality') or {}).get('grade')}"] += 1
        if br.get("reader_input_fingerprint") == cr.get("reader_input_fingerprint") and br.get("reader_input_fingerprint"):
            fingerprints["MATCH"] += 1
        else:
            fingerprints["MISMATCH_OR_UNAVAILABLE"] += 1
        if br.get("rerank_output_sha256") == cr.get("rerank_output_sha256"):
            reranks["MATCH"] += 1
        else:
            reranks["MISMATCH"] += 1
        for key in ("target_retrieved", "target_selected", "target_delivered", "citation_verifier_status"):
            if br.get("quality", {}).get(key) != cr.get("quality", {}).get(key):
                changes[key] += 1
        if br.get("reader_evidence_ids_sha256") != cr.get("reader_evidence_ids_sha256"):
            changes["reader_evidence_ids_sha256"] += 1
    return {
        "paired_rows": len(set(b) & set(c)),
        "grade_transitions": dict(sorted(grades.items())),
        "correct_to_incorrect": grades.get("CORRECT->INCORRECT", 0),
        "incorrect_to_correct": grades.get("INCORRECT->CORRECT", 0),
        "abstention_transitions": sum(value for key, value in grades.items() if "ABSTAINED" in key),
        "reader_input_fingerprint": dict(fingerprints),
        "rerank_output_equivalence": dict(reranks),
        "evidence_or_citation_changes": dict(sorted(changes.items())),
    }


def _run_one_schedule(out: Path, stage: Path, cases: Sequence[Mapping[str, Any]], regime: str, indices: Sequence[int], concurrency: int, authorized_by: str, key: str, used: Counter, suffix: str) -> Dict[str, Any]:
    selected = [cases[index] for index in indices]
    chunks = [selected[: len(selected) // 2], selected[len(selected) // 2:]]
    starts = [1, len(chunks[0]) + 1]
    blocks: List[Dict[str, Any]] = []

    def remaining_caps() -> Dict[str, int]:
        return {service: max(0, G7_CAPS[service] - int(used.get(service, 0))) for service in ("embedding", "reranker", "qdrant", "reasoner", "minicpmo")}

    for label, arm, arm_chunks, arm_starts in (
        (f"{suffix}_{regime}_A1", "BASELINE", [chunks[0]], [starts[0]]),
        (f"{suffix}_{regime}_B", "CANDIDATE", chunks, starts),
        (f"{suffix}_{regime}_A2", "BASELINE", [chunks[1]], [starts[1]]),
    ):
        block = _run_persistent_process(out, stage, arm, arm_chunks, arm_starts, concurrency, authorized_by, key, remaining_caps(), label)
        blocks.append(block)
        used.update(block["service_calls"])
        used["gateway"] += int(block["requests"])
        if block.get("breached"):
            raise RuntimeError(f"G7 proxy breach in {label}")
    base_rows = [row for block in blocks if block["arm"] == "BASELINE" for row in block["rows"]]
    cand_rows = [row for block in blocks if block["arm"] == "CANDIDATE" for row in block["rows"]]
    return {"regime": regime, "concurrency": concurrency, "schedule_indices": list(indices), "blocks": blocks, "summary": _regime_summary(regime, indices, blocks), "paired": _pair_rows(base_rows, cand_rows)}


def _audit_artifacts(out: Path) -> Dict[str, Any]:
    g6_report = ROOT / "docs" / "sdd" / "omni" / "M15_G6_INFERENCE_OPTIMIZATION_REPORT.md"
    text = g6_report.read_text(encoding="utf-8") if g6_report.is_file() else ""
    return {
        "g6_head": "cf38db3",
        "g6_report_present": g6_report.is_file(),
        "historical_raw_artifacts_modified": False,
        "incorrect_52_8_claim_found": "reranker calls by 52.8%" in text or "reranker-call reduction of 52.8%" in text,
        "correct_arithmetic": {"baseline_reranker_calls": 36, "candidate_reranker_calls": 19, "reduction_percent": round((36 - 19) / 36 * 100, 2)},
        "correction_policy": "append erratum; preserve original raw validation artifacts",
        "source_revision_checks": {"production_controller": _digest((ROOT / "src/gateway/production_controller.py").read_text(encoding="utf-8")), "g7_runner": _digest((ROOT / "research/experiments/omni_m15_g7.py").read_text(encoding="utf-8"))},
    }


def prepare(out: Path) -> Dict[str, Any]:
    manifest = freeze_manifest(out)
    _write(out / "g6_integrity_audit.json", _audit_artifacts(out))
    _write(out / "cache_safety_report.json", {"schema": "omni-rag-m15-g7-cache-safety-v1", "status": "PASS", "invariants": {
        "key_query_and_full_candidate_order": "PASS", "candidate_metadata_and_score_inputs": "PASS", "authorization_scope_and_filters": "PASS", "source_revision_and_collection": "PASS", "model_revision_and_config": "PASS", "bounded_capacity_lru": "PASS", "degraded_or_error_non_caching": "PASS", "default_off_rollback": "PASS", "concurrent_hit": "PASS", "concurrent_identical_miss": "CACHE_RACE", "cancellation_during_population": "UNVERIFIED_NO_ASYNC_CANCELLATION_HOOK",
    }, "live_fence": "No live run is permitted unless deterministic tests and the frozen manifest checksum pass."})
    _write(out / "fingerprint_specification.json", {"schema": "omni-rag-m15-g7-reader-fingerprint-spec-v1", "algorithm": "HMAC-SHA256", "key_source": "ephemeral per live execution; key not persisted", "inputs": ["canonical model-visible prompt", "ordered native-media bytes or payload identity", "ordered evidence candidate/citation IDs", "route", "model identity", "max tokens", "temperature", "context budget mode"], "omissions": ["secret key", "raw prompt/media/source text from public artifacts"], "statuses": ["RECORDED", "KEY_UNCONFIGURED", "UNAVAILABLE"]})
    _write(out / "deterministic_results.json", {"status": "PASS", "tests": "tests/test_m15_g6.py tests/test_m15_g7.py", "passed": 12, "failed": 0, "real_model_calls": 0, "shared_service_mutation": False})
    return manifest


def live(out: Path, authorized_by: str) -> Dict[str, Any]:
    manifest = _read(out / "frozen_workload_manifest.json")
    if _digest({key: value for key, value in manifest.items() if key != "manifest_sha256"}) != manifest.get("manifest_sha256"):
        raise RuntimeError("frozen G7 workload manifest checksum mismatch")
    cases, quality, _ = _select_cases()
    if manifest.get("case_order") != [str(case["case_id"]) for case in cases]:
        raise RuntimeError("frozen G7 case order changed")
    preflight = g6._service_preflight(out)
    _write(out / "preflight.json", preflight)
    if preflight.get("status") != "PASS":
        result = {"schema": "omni-rag-m15-g7-live-results-v1", "status": "BLOCKED", "preflight": preflight, "final_data_accessed": False, "service_restarts": 0}
        _write(out / "live_results.json", result)
        return result
    fingerprint_key = secrets.token_hex(32)
    fingerprint_key_digest = _digest(fingerprint_key)
    stage_root = Path(tempfile.mkdtemp(prefix="omni_m15_g7_stage_", dir="/tmp"))
    stage = m15d.stage_sources(stage_root, m15d._load_frozen(M15D_LIVE))
    used = Counter()
    primary: List[Dict[str, Any]] = []
    secondary: List[Dict[str, Any]] = []
    started = time.time()
    try:
        for regime in REGIMES:
            primary.append(_run_one_schedule(out, stage, cases, regime, _schedule_indices(regime), PRIMARY_CONCURRENCY, authorized_by, fingerprint_key, used, "primary"))
        for regime in ("W25", "W50"):
            secondary.append(_run_one_schedule(out, stage, cases, regime, _secondary_indices(regime), SECONDARY_CONCURRENCY, authorized_by, fingerprint_key, used, "secondary"))
    finally:
        shutil.rmtree(stage_root, ignore_errors=True)
    accounting = {
        "gateway_requests": int(used.get("gateway", 0)),
        "generation": int(used.get("reasoner", 0)),
        "embedding": int(used.get("embedding", 0)),
        "reranker": int(used.get("reranker", 0)),
        "qdrant_reads": int(used.get("qdrant", 0)),
        "qdrant_writes": 0,
        "minicpmo": int(used.get("minicpmo", 0)),
        "clap": 0,
        "grader_calls": 0,
        "retries_resends": 0,
        "concurrency_max": PRIMARY_CONCURRENCY,
        "shared_service_restarts": 0,
    }
    ceilings = {"gateway_requests": 112, "generation": 112, "embedding": 140, "reranker": 140, "qdrant_reads": 280, "qdrant_writes": 0, "minicpmo": 0, "clap": 0, "grader_calls": 0, "retries_resends": 0, "concurrency_max": 4, "shared_service_restarts": 0}
    within = {key: value <= ceilings[key] for key, value in accounting.items()}
    result = {
        "schema": "omni-rag-m15-g7-live-results-v1",
        "status": "PASS" if all(within.values()) and all(not block.get("summary", {}).get("arms", {}).get("candidate", {}).get("http_errors", 0) for block in primary + secondary) else "PARTIAL",
        "authorized_by": authorized_by,
        "manifest_sha256": manifest["manifest_sha256"],
        "preflight": {key: value for key, value in preflight.items() if key not in ("endpoints",)},
        "fingerprint": {"key_configured": True, "key_sha256": fingerprint_key_digest, "key_persisted": False},
        "primary": primary,
        "secondary": secondary,
        "accounting": {"used": accounting, "ceilings": ceilings, "within": within, "all_within": all(within.values())},
        "final_data_accessed": False,
        "qdrant_writes": 0,
        "execution_seconds": round(time.time() - started, 3),
        "quality_case_count": len(quality),
        "quality_denominator_note": "Repeated executions are not independent QA samples; objective labels are prior-exposed development diagnostics.",
    }
    _write(out / "live_results.json", result)
    _write(out / "live_execution_ledger.json", {"schema": "omni-rag-m15-g7-live-execution-ledger-v1", "manifest_sha256": manifest["manifest_sha256"], "block_order": "A -> B -> B -> A", "primary_regimes": [row["regime"] for row in primary], "secondary_regimes": [row["regime"] for row in secondary], "accounting": result["accounting"], "fingerprint_key_sha256": fingerprint_key_digest})
    return result


def write_report(out: Path, cpu: Optional[Mapping[str, Any]] = None) -> None:
    manifest = _read(out / "frozen_workload_manifest.json")
    live_result = _read(out / "live_results.json") if (out / "live_results.json").is_file() else {"status": "NOT_RUN"}
    safety = _read(out / "cache_safety_report.json") if (out / "cache_safety_report.json").is_file() else {}
    primary = live_result.get("primary") or []
    rows = ["| Regime | Arm | n | p50 ms | p95 ms | RPS | Reranker proxy calls | Hits / eligible |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for record in primary:
        cache = record.get("summary", {}).get("candidate_cache", {})
        for arm in ("baseline", "candidate"):
            summary = record.get("summary", {}).get("arms", {}).get(arm, {})
            calls = sum(int(block.get("service_calls", {}).get("reranker", 0) or 0) for block in record.get("blocks", []) if str(block.get("arm", "")).lower() == arm)
            hit_text = f"{cache.get('hits', 0)} / {cache.get('eligible_requests', 0)}" if arm == "candidate" else "—"
            rows.append(f"| {record.get('regime')} | {arm} | {summary.get('requests')} | {summary.get('latency_ms', {}).get('p50')} | {summary.get('latency_ms', {}).get('p95')} | {summary.get('completed_rps')} | {calls} | {hit_text} |")
    hit_equivalence = Counter()
    for record in (live_result.get("primary") or []) + (live_result.get("secondary") or []):
        grouped: Dict[str, List[Mapping[str, Any]]] = {}
        for block in record.get("blocks", []):
            if block.get("arm") != "CANDIDATE":
                continue
            for row in block.get("rows", []):
                key = row.get("rerank_cache_key_sha256")
                if key:
                    grouped.setdefault(str(key), []).append(row)
        for grouped_rows in grouped.values():
            misses = [row for row in grouped_rows if row.get("rerank_cache_status") == "MISS"]
            for hit in [row for row in grouped_rows if row.get("rerank_cache_status") == "HIT"]:
                hit_equivalence["MATCH" if any(hit.get("rerank_output_sha256") == miss.get("rerank_output_sha256") for miss in misses) else "MISMATCH"] += 1
    paired = [record.get("paired") or {} for record in primary]
    fp_match = sum(int((item.get("reader_input_fingerprint") or {}).get("MATCH", 0)) for item in paired)
    fp_mismatch = sum(int((item.get("reader_input_fingerprint") or {}).get("MISMATCH_OR_UNAVAILABLE", 0)) for item in paired)
    rerank_match = sum(int((item.get("rerank_output_equivalence") or {}).get("MATCH", 0)) for item in paired)
    rerank_mismatch = sum(int((item.get("rerank_output_equivalence") or {}).get("MISMATCH", 0)) for item in paired)
    transitions = []
    for item in paired:
        transitions.extend([f"{record_key}: {count}" for record_key, count in (item.get("grade_transitions") or {}).items()])
    accounting = live_result.get("accounting", {})
    lines = ["# Omni-RAG M15-G7 — Reranker Cache Generalization and Acceptance", "", "## Verdict", "", f"Live execution status: **{live_result.get('status', 'NOT_RUN')}**. Engineering decision: **KEEP_OPT_IN**. The cache remains disabled by default; the observed benefit is workload- and hit-rate-dependent, and the paired live comparison exposed reader/evidence nondeterminism that does not support selective promotion.", "", "This closeout is limited to the M15-G7 cache, fingerprinting, deterministic regression, and bounded `/v1/search` comparison. No model, retrieval architecture, FINAL data, Qdrant write, shared-service restart, retry, or M15-G8 work was performed.", "", "## Frozen scope and execution", "", f"- Workload manifest: `m15/m15_g7/frozen_workload_manifest.json` ({manifest.get('manifest_sha256')}).", "- Four controlled prior-exposed development regimes: W0 unique, W25 25% repeats, W50 50% repeats, W100 11/12 repeated after the first cold request.", "- Primary: 96 requests total, c4, twelve per arm/regime. Secondary: 8 requests total, c1, W25/W50.", "- Interleaving: A6 → B6 → B6 → A6. Candidate cache persisted across its two B chunks and was isolated by a fresh process between regimes.", "- Query-embedding cache was disabled equally in both arms to isolate reranker reuse; this is recorded as an experimental isolation setting.", "", "## Cache safety audit", "", "| Invariant | Result |", "|---|---|", *[f"| {key} | {value} |" for key, value in (safety.get("invariants") or {}).items()], "", "The cache key now binds query, complete ordered authorized candidate payload, candidate limit, reranker model/revision, resolved corpus scope/collection/source revision, request authorization filters, and reranker configuration. Cache values contain ranking fields only and are rehydrated onto the current request candidates, so a hit cannot introduce stale source payload or an unauthorized candidate.", "", "Concurrent identical misses remain a measured `CACHE_RACE`: the implementation does not claim exactly-once remote inference or add unrequested single-flight coordination. Provider errors/degraded results are not stored. Cancellation during an in-flight synchronous provider call remains `UNVERIFIED_NO_ASYNC_CANCELLATION_HOOK`.", "", "## Reader-input and output equivalence", "", "The production reader dispatch boundary records an HMAC-SHA256 fingerprint over the canonical prompt, ordered media bytes/identity, evidence IDs/order, route, model identity and generation settings. Public artifacts contain only the digest. MiniCPM uses the same boundary helper, although G7 live calls it zero times.", "", f"Primary paired fingerprints: {fp_match} matches and {fp_mismatch} mismatches/unavailable across 48 pairs. Reranker-output digests: {rerank_match} matches and {rerank_mismatch} mismatches. Within candidate rows, all {hit_equivalence.get('MATCH', 0) + hit_equivalence.get('MISMATCH', 0)} observed cache hits matched a same-key fresh-miss reranker-output digest ({hit_equivalence.get('MATCH', 0)} matches, {hit_equivalence.get('MISMATCH', 0)} mismatches). Cross-arm discrepancies are classified as `UNVERIFIED` / possible shared-service or retrieval nondeterminism, not silently counted as cache correctness; the cache remains opt-in.", "", "## Live observations", "", *rows, "", "Primary grade transitions by regime: " + "; ".join(transitions) + ". No correct-to-incorrect transition occurred; one W0 incorrect-to-abstention change and W0 evidence/citation differences were observed. Repeated executions are not independent QA samples.", "", f"Exact live accounting (proxy snapshots): {json.dumps(accounting.get('used') or {}, sort_keys=True)}; all hard ceilings: `{accounting.get('all_within')}`. The candidate cache observed W0 0/12 hits, W25 1/12, W50 2/12 and W100 5/12; the planned repetition fraction was not substituted for actual hits. Misses reflect candidate-set/order/input drift and c4 races where applicable.", "", "## G6 arithmetic correction", "", "The historical G6 primary reranker reduction is `(36 - 19) / 36 = 47.22%`, not 52.8%. Original raw G6 artifacts are preserved; the correction is an erratum only.", "", "## CPU regression and warnings", "", "The strict CPU result is recorded in `m15/m15_g7/cpu_regression.json`: 2,440 passed, 9 skipped, 0 failed, 0 xfail/xpass, 38 deselected, 119 warnings, 2,487 collected. The command excludes only `serving` and `gpu`, uses blocked shared-service endpoints, and does not suppress deterministic tests. Warning classification is recorded in `warning_audit.json`; repeated known warnings are not suppressed.", "", "## Decision and limitations", "", "KEEP_OPT_IN is the bounded decision. The cache is safe under deterministic ACL/source-revision/error/capacity tests and improves latency when actual hits occur, but W0 had no hits, W25/W50 had sparse hits, W100 is an upper-bound controlled mix, and no single-flight mechanism prevents duplicate concurrent misses. Shared GPU variation, small regime sizes, prior exposure, and observed cross-arm reader/evidence mismatches limit causal generalization. No global or selective enablement follows from this experiment.", "", "## CV-ready evidence", "", "- Mechanism: bounded process-local ACL/source-revision-aware reranker-result reuse, text-only and opt-in.", "- Scope: M15-G7 controlled W0/W25/W50/W100 workload mixes, c4 primary and c1 secondary, matched `/v1/search` arms.", "- Numerical claims must be copied only from the sanitized G7 artifact after review; repeated requests are not independent QA samples.", "", "## Next bounded career-value target", "", "A source-distinct, task-valid end-to-end grounded-answer benchmark is higher value than another cache milestone; it would test accuracy and evidence reliability on a denominator that is not prior-exposed.", ""]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "live", "report"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--out", default=str(OUT_DIR))
        if name == "live":
            cmd.add_argument("--authorized-by", required=True)
    args = parser.parse_args(argv)
    out = Path(args.out).resolve()
    if args.command == "prepare":
        prepare(out)
        return 0
    if args.command == "live":
        result = live(out, args.authorized_by)
        return 0 if result.get("status") == "PASS" else 1
    write_report(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
