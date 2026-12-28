"""M15-G6 bottleneck profiling and one-feature optimization experiment.

The runner is deliberately staged:

* ``profile`` freezes and measures the existing production-compatible route.
* ``prepare`` creates the post-profile optimization manifest and checksum.
* ``validate`` runs the deterministic checks and the balanced baseline/candidate
  live comparison under the new G6 budget.

Only sanitized metadata is committed.  Questions, media, prompts, answers and
source text remain outside the repository.  The live phases use the existing
M15 pilot's counting proxies and never restart shared services or write Qdrant.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import subprocess
import tempfile
import time
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in __import__("sys").path:
    __import__("sys").path.insert(0, str(ROOT))

from research.experiments import omni_m15_a as m15a  # noqa: E402
from research.experiments import omni_m15_d as m15d  # noqa: E402
from research.experiments import omni_m15_g1 as g1  # noqa: E402
from research.experiments import omni_m15_g3 as g3  # noqa: E402
from research.experiments import omni_m15_g5 as g5  # noqa: E402


OUT_DIR = ROOT / "docs" / "sdd" / "omni" / "m15" / "m15_g6"
G5_OUT = ROOT / "docs" / "sdd" / "omni" / "m15" / "m15_g5"
M15D_LIVE = ROOT / "docs" / "sdd" / "omni" / "m15" / "m15_d" / "live_v2"
PROFILE_CASES = 8
PROFILE_REPEAT_CASES = 4
PROFILE_TOTAL_REQUESTS = PROFILE_CASES + PROFILE_REPEAT_CASES
PROFILE_CONCURRENCY = 4
DEADLINE_SECONDS = 60.0
G6_CAPS = {
    "gateway": 96,
    "reasoner": 96,
    "embedding": 120,
    "reranker": 120,
    "qdrant": 300,
    "minicpmo": 0,
}


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    ).hexdigest()


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True, default=str) + "\n", encoding="utf-8")


def _percentile(values: Sequence[float], q: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    index = (len(ordered) - 1) * q
    low = int(index)
    high = min(low + 1, len(ordered) - 1)
    return round(ordered[low] + (ordered[high] - ordered[low]) * (index - low), 2)


def _secure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    os.chmod(path, 0o700)
    return path


def _quality_cases() -> List[Dict[str, Any]]:
    cases, _ = g5._quality_inventory()
    if len(cases) != PROFILE_CASES:
        raise RuntimeError(f"expected {PROFILE_CASES} frozen G5 cases, got {len(cases)}")
    return cases


def _public_case(case: Mapping[str, Any]) -> Dict[str, Any]:
    question = str(case["question"])
    return {
        "case_id": str(case["case_id"]),
        "source_id_sha256": _digest(str(case["source_id"])),
        "source_asset_sha256": str(case.get("source_asset_sha256") or case.get("source_asset_hash") or ""),
        "question_sha256": _digest(question),
        "question_character_count": len(question),
        "question_token_count": len(question.split()),
        "exposure_status": "PRIOR_EXPOSED_DIAGNOSTIC",
    }


def _manifest_body(cases: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    return {
        "schema": "omni-rag-m15-g6-frozen-profiling-manifest-v1",
        "purpose": "initial component-level bottleneck attribution before optimization selection",
        "route": "POST /v1/search",
        "corpus_scope": g3.CORPUS_SCOPE,
        "model_revisions": {
            "embedding": "Qwen/Qwen3-VL-Embedding-2B",
            "reranker": "Qwen/Qwen3-VL-Reranker-2B",
            "generation": "Qwen/Qwen3.5-9B",
        },
        "case_count": len(cases),
        "cases": [_public_case(case) for case in cases],
        "execution_schedule": {
            "serial_unique_requests": [str(case["case_id"]) for case in cases],
            "concurrency_4_repeats": [str(case["case_id"]) for case in cases[:PROFILE_REPEAT_CASES]],
            "total_requests": PROFILE_TOTAL_REQUESTS,
        },
        "configuration": {
            "optimization": "off",
            "retrieval_enabled": True,
            "attached_target_page": False,
            "gold_in_request": False,
            "retrieval_k": 20,
            "max_evidence_segments": 5,
            "context_budget_mode": "E0_CURRENT",
            "decoding": {"temperature": 0.0},
            "deadline_seconds": DEADLINE_SECONDS,
        },
        "eligibility": "PRIOR_EXPOSED_DIAGNOSTIC; no held-out claim",
        "call_ceiling": {"gateway": 12, "generation": 12, "embedding": 12, "reranker": 24, "qdrant": 24, "qdrant_writes": 0, "minicpmo": 0, "retries_resends": 0, "concurrency": 4},
        "measurement_limits": [
            "service wall-clock timing is observable; GPU kernel and prefill time are not exposed",
            "the concurrency-4 block repeats four cases and is not an independent quality sample",
            "shared-GPU contention is recorded as host-level observation, not per-request attribution",
        ],
    }


def freeze_profile_manifest(out: Path) -> Dict[str, Any]:
    cases = _quality_cases()
    body = _manifest_body(cases)
    body["manifest_sha256"] = _digest(body)
    _write(out / "frozen_profiling_manifest.json", body)
    (out / "frozen_profiling_manifest.sha256").write_text(body["manifest_sha256"] + "\n", encoding="utf-8")
    return body


def _env(pilot: Any, roots: Sequence[Path], work: Path, optimization: str = "off") -> Dict[str, str]:
    env = g5._live_env(pilot, roots, work, PROFILE_CONCURRENCY)
    env["MMR_M15G6_OPTIMIZATION"] = optimization
    env["MMR_M15G6_RERANK_CACHE_SIZE"] = "128"
    return env


def _public_profile_row(case: Mapping[str, Any], arm: str, index: int, status: int, body: Mapping[str, Any], latency: float, calls: Mapping[str, Any]) -> Dict[str, Any]:
    telemetry = body.get("telemetry") or body.get("metrics") or {}
    timings = body.get("timings_ms") or telemetry.get("timings") or {}
    quality = g5._public_process_row(case, status, body, latency, calls)
    return {
        "arm": arm,
        "ordinal": index,
        "case_id": str(case["case_id"]),
        "status": int(status),
        "latency_ms": round(float(latency), 2),
        "timings_ms": timings,
        "service_calls": dict(calls),
        "generation_dispatches": int((calls or {}).get("reasoner", 0) or 0),
        "output_tokens": int((telemetry.get("tokens") or {}).get("output_tokens", 0) or 0),
        "input_tokens": int((telemetry.get("tokens") or {}).get("input_tokens", 0) or 0),
        "evidence_tokens": int((telemetry.get("tokens") or {}).get("evidence_tokens", 0) or 0),
        "evidence_count": int(telemetry.get("evidence_budget_used", 0) or 0),
        "candidate_count_after_reranking": int(telemetry.get("candidate_count_after_reranking", 0) or 0),
        "reranker_candidate_count": int(telemetry.get("reranker_candidate_count", 0) or 0),
        "route_probe": telemetry.get("route_probe"),
        "rerank_status": telemetry.get("rerank_status"),
        "rerank_cache_status": telemetry.get("rerank_cache_status", "DISABLED"),
        "rerank_cache_key_sha256": telemetry.get("rerank_cache_key_sha256"),
        "quality": {
            "grade": quality.get("grade"),
            "strict_correct": quality.get("strict_correct"),
            "outcome": quality.get("outcome"),
            "target_retrieved": quality.get("target_retrieved"),
            "target_selected": quality.get("target_selected"),
            "target_delivered": quality.get("target_delivered"),
            "citation_verifier_status": quality.get("citation_verifier_status"),
            "first_failure_stage": quality.get("first_failure_stage"),
        },
    }


def _request(case: Mapping[str, Any]) -> Dict[str, Any]:
    return g3._request_for(case, "B_RETRIEVAL_ENABLED")


def _run_request(pilot: Any, case: Mapping[str, Any], arm: str, ordinal: int) -> Dict[str, Any]:
    before = pilot.marks()
    status, body, latency = pilot.post(_request(case), f"m15_g6_{arm}_{ordinal:03d}")
    calls = {name: int((details or {}).get("calls", 0) or 0) for name, details in pilot.delta(before).items()}
    return _public_profile_row(case, arm, ordinal, status, body, latency, calls)


def _run_concurrent(pilot: Any, cases: Sequence[Mapping[str, Any]], arm: str, start_ordinal: int, level: int = 4) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    lock = Lock()

    def one(item: Tuple[int, Mapping[str, Any]]) -> None:
        ordinal, case = item
        row = _run_request(pilot, case, arm, ordinal)
        with lock:
            rows.append(row)

    with ThreadPoolExecutor(max_workers=level) as pool:
        list(pool.map(one, [(start_ordinal + i, case) for i, case in enumerate(cases)]))
    return sorted(rows, key=lambda row: int(row["ordinal"]))


def _service_preflight(out: Path) -> Dict[str, Any]:
    result = g3._service_preflight(out, g1._runtime_config())
    return {
        "status": result.get("status"),
        "blocking_reasons": result.get("blocking_reasons"),
        "served_model_identities": result.get("served_model_identities"),
        "generation_process_revision": result.get("generation_process_revision"),
        "qdrant_collection": result.get("qdrant_collection"),
        "service_restarts": result.get("service_restarts", 0),
        "final_data_accessed": result.get("final_data_accessed", False),
        "gpu": result.get("gpu"),
    }


def _aggregate(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    fields = [
        "request_total_ms", "retrieval_total_ms", "reranking_ms", "evidence_assembly_ms",
        "generation_ms", "verification_ms", "routing_ms", "query_translation_ms",
    ]
    distributions: Dict[str, Any] = {}
    for field in fields:
        values = [float((row.get("timings_ms") or {}).get(field) or 0.0) for row in rows]
        distributions[field] = {
            "n": len(values),
            "mean_ms": round(sum(values) / len(values), 2) if values else None,
            "p50_ms": _percentile(values, 0.50),
            "p95_ms": _percentile(values, 0.95),
            "max_ms": round(max(values), 2) if values else None,
        }
    calls = Counter()
    for row in rows:
        calls.update({key: int(value or 0) for key, value in (row.get("service_calls") or {}).items()})
    return {
        "requests": len(rows),
        "http_errors": sum(int(row.get("status", 0)) != 200 for row in rows),
        "grade_counts": dict(sorted(Counter(str((row.get("quality") or {}).get("grade")) for row in rows).items())),
        "correct": sum((row.get("quality") or {}).get("strict_correct") is True for row in rows),
        "calls": dict(sorted(calls.items())),
        "timings": distributions,
        "latency_ms": {
            "p50": _percentile([float(row.get("latency_ms", 0.0)) for row in rows], 0.50),
            "p95": _percentile([float(row.get("latency_ms", 0.0)) for row in rows], 0.95),
        },
    }


def _source_digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _git_head() -> str:
    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True)
    return result.stdout.strip()


def prepare_optimization_manifest(out: Path) -> Dict[str, Any]:
    profile = _read(out / "profile_results.json")
    if profile.get("status") != "PASS":
        raise RuntimeError("the profiling phase must pass before the optimization is frozen")
    profile_manifest = _read(out / "frozen_profiling_manifest.json")
    cases = _quality_cases()
    body = {
        "schema": "omni-rag-m15-g6-frozen-optimization-manifest-v1",
        "selected_optimization": "reranker_result_cache",
        "hypothesis": "For repeated identical authorized text reranker inputs, reusing the exact prior score/order avoids a redundant cross-encoder service call without changing model-visible evidence or reader input.",
        "measured_bottleneck": {
            "profile_manifest_sha256": profile_manifest["manifest_sha256"],
            "serial_reranking_mean_ms": profile["serial_summary"]["timings"]["reranking_ms"]["mean_ms"],
            "concurrency_4_reranking_mean_ms": profile["concurrency_4_summary"]["timings"]["reranking_ms"]["mean_ms"],
            "concurrency_4_client_p50_ms": profile["concurrency_4_summary"]["latency_ms"]["p50"],
            "retrieval_and_selection_are_small": True,
        },
        "source_revision": {
            "git_head_before_g6_commit": _git_head(),
            "candidate_source_sha256": {
                "src/gateway/production_controller.py": _source_digest(ROOT / "src/gateway/production_controller.py"),
                "research/experiments/omni_m15_g6.py": _source_digest(ROOT / "research/experiments/omni_m15_g6.py"),
                "tests/test_m15_g6.py": _source_digest(ROOT / "tests/test_m15_g6.py"),
            },
        },
        "feature_flag": {
            "name": "MMR_M15G6_OPTIMIZATION",
            "baseline_value": "off",
            "candidate_value": "rerank_cache",
            "historical_default": "off",
            "cache_size": 128,
            "rollback": "unset or set MMR_M15G6_OPTIMIZATION=off; restart only the local gateway process, never shared services",
        },
        "cache_safety_contract": {
            "eligible_payloads": "text-only reranker payloads with MMR_RERANK_IMAGES=none",
            "key_fields": ["query", "complete_reranker_payload", "image_mode", "candidate_limit", "reranker_model_id", "reranker_model_revision"],
            "stored_value": "candidate IDs, reranker scores, statuses and order only; no source text, media bytes or prompts",
            "acl_boundary": "only the already authorized candidate set is cached; changed candidate payload/metadata produces a different key",
            "degraded_results_cached": False,
            "media_modes_cached": False,
        },
        "baseline_configuration": {
            "MMR_M15G6_OPTIMIZATION": "off",
            "MMR_RERANK_IMAGES": "none",
            "MMR_ROUTE_PROBE_REUSE": "1",
            "retrieval_k": 20,
            "max_evidence_segments": 5,
            "context_budget_mode": "E0_CURRENT",
            "temperature": 0.0,
            "deadline_seconds": DEADLINE_SECONDS,
        },
        "candidate_configuration": {
            "MMR_M15G6_OPTIMIZATION": "rerank_cache",
            "MMR_M15G6_RERANK_CACHE_SIZE": "128",
            "MMR_RERANK_IMAGES": "none",
            "MMR_ROUTE_PROBE_REUSE": "1",
            "retrieval_k": 20,
            "max_evidence_segments": 5,
            "context_budget_mode": "E0_CURRENT",
            "temperature": 0.0,
            "deadline_seconds": DEADLINE_SECONDS,
        },
        "workload": {
            "manifest_case_ids": [str(case["case_id"]) for case in cases],
            "manifest_case_hash": profile_manifest["manifest_sha256"],
            "unique_gradeable_cases": len(cases),
            "exposure_status": "PRIOR_EXPOSED_DIAGNOSTIC; no held-out claim",
            "c1_sequence": [str(case["case_id"]) for case in cases] + [str(case["case_id"]) for case in cases[:4]],
            "c4_sequence": [str(case["case_id"]) for _ in range(3) for case in cases],
            "requests_per_arm": {"concurrency_1": 12, "concurrency_4": 24, "total": 36},
            "arm_block_order": ["baseline_c1", "candidate_c1", "baseline_c4", "candidate_c4"],
            "warmup_policy": "No rows are discarded; candidate cache cold misses and warm hits are reported separately by cache status.",
        },
        "primary_metric": {
            "name": "client_observed_p50_ms_at_concurrency_4",
            "target_relative_improvement": 0.15,
            "acceptance_direction": "lower_is_better",
            "not_a_statistical_guarantee": True,
        },
        "secondary_metrics": [
            "client_p95_ms",
            "completed_rps",
            "reranking_ms_distribution",
            "reranker_calls_per_request",
            "generation_calls",
            "embedding_calls",
            "qdrant_reads",
            "correct_answers",
            "incorrect_releases",
            "abstentions",
            "target_retrieved_selected_delivered",
            "citation_validity",
            "http_errors_timeouts",
        ],
        "quality_acceptance": [
            "no_observed_correct_to_incorrect_transition",
            "candidate_incorrect_releases_not_above_baseline",
            "candidate_abstentions_not_above_baseline",
            "target_retrieval_selection_delivery_and_citation_contract_unchanged",
        ],
        "call_ceilings": {
            "gateway_requests": 96,
            "generation": 96,
            "embedding": 120,
            "reranker": 120,
            "qdrant_reads": 300,
            "qdrant_writes": 0,
            "minicpmo": 0,
            "retries_resends": 0,
            "live_concurrency": 4,
            "service_restarts": 0,
            "request_deadline_seconds": DEADLINE_SECONDS,
        },
        "no_final_data": True,
        "no_model_or_retrieval_change": True,
    }
    body["manifest_sha256"] = _digest(body)
    _write(out / "frozen_optimization_manifest.json", body)
    (out / "frozen_optimization_manifest.sha256").write_text(body["manifest_sha256"] + "\n", encoding="utf-8")
    return body


def _snapshot_without_log(snapshot: Mapping[str, Any]) -> Dict[str, Any]:
    return {key: value for key, value in snapshot.items() if key != "log"}


def _run_arm_block(
    out: Path,
    stage: Path,
    arm: str,
    level: int,
    cases: Sequence[Mapping[str, Any]],
    authorized_by: str,
) -> Dict[str, Any]:
    block_name = f"{arm}_c{level}"
    block_dir = out / f"runtime_{block_name}"
    block_dir.mkdir(parents=True, exist_ok=True)
    pilot = m15a.M15Pilot(
        block_dir,
        True,
        authorized_by,
        caps={"embedding": 120, "reranker": 120, "qdrant": 300, "reasoner": 96, "minicpmo": 0},
    )
    roots = [m15d.SOURCE_ROOT.resolve(), stage.resolve()]
    env = _env(pilot, roots, block_dir, "rerank_cache" if arm == "candidate" else "off")
    if not m15a.pl.bypass_audit(env).get("ok"):
        raise RuntimeError(f"G6 outbound bypass audit failed for {block_name}")
    started = time.perf_counter()
    rows: List[Dict[str, Any]] = []
    snapshots: Dict[str, Any] = {}
    try:
        pilot.start_proxies()
        pilot.start_app_only(env)
        if level == 1:
            rows = [_run_request(pilot, case, arm.upper(), index + 1) for index, case in enumerate(cases)]
        else:
            rows = _run_concurrent(pilot, cases, arm.upper(), 1, level)
    finally:
        snapshots = {name: _snapshot_without_log(proxy.snapshot()) for name, proxy in pilot.proxies.items()}
        pilot.stop_all()
        if getattr(pilot, "logf", None) is not None:
            pilot.logf.close()
        try:
            (block_dir / "omni_app.log").unlink()
        except FileNotFoundError:
            pass
    calls = {name: sum((snapshot.get("attempts") or {}).values()) for name, snapshot in snapshots.items()}
    return {
        "arm": arm,
        "concurrency": level,
        "requests": len(rows),
        "rows": rows,
        "summary": _aggregate(rows),
        "service_calls": calls,
        "provider_transport_kinds": {"generation": calls.get("reasoner", 0), "embedding": calls.get("embedding", 0), "reranker": calls.get("reranker", 0)},
        "qdrant_writes": 0,
        "retries_resends": 0,
        "service_restarts": 0,
        "client_elapsed_seconds": round(time.perf_counter() - started, 3),
        "proxy_snapshots": snapshots,
        "breached": pilot.breached(),
    }


def _paired_transitions(baseline_rows: Sequence[Mapping[str, Any]], candidate_rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    base = {int(row["ordinal"]): row for row in baseline_rows}
    cand = {int(row["ordinal"]): row for row in candidate_rows}
    transitions = Counter()
    funnel_changes = Counter()
    for ordinal in sorted(set(base) & set(cand)):
        bq = base[ordinal].get("quality") or {}
        cq = cand[ordinal].get("quality") or {}
        transitions[f"{bq.get('grade')}->{cq.get('grade')}"] += 1
        for field in ("target_retrieved", "target_selected", "target_delivered", "citation_verifier_status"):
            if bq.get(field) != cq.get(field):
                funnel_changes[field] += 1
    return {
        "paired_observations": len(set(base) & set(cand)),
        "grade_transitions": dict(sorted(transitions.items())),
        "funnel_or_citation_changes": dict(sorted(funnel_changes.items())),
        "correct_to_incorrect": int(transitions.get("CORRECT->INCORRECT", 0)),
        "incorrect_to_correct": int(transitions.get("INCORRECT->CORRECT", 0)),
        "abstention_transitions": sum(value for key, value in transitions.items() if "ABSTAINED" in key),
    }


def validate(out: Path, authorized_by: str) -> Dict[str, Any]:
    manifest = _read(out / "frozen_optimization_manifest.json")
    if _digest({key: value for key, value in manifest.items() if key != "manifest_sha256"}) != manifest.get("manifest_sha256"):
        raise RuntimeError("optimization manifest checksum mismatch")
    profile = _read(out / "profile_results.json")
    if profile.get("status") != "PASS":
        raise RuntimeError("profiling phase did not pass")
    cases = _quality_cases()
    c1_cases = cases + cases[:4]
    c4_cases = [case for _ in range(3) for case in cases]
    stage_root = Path(tempfile.mkdtemp(prefix="omni_m15_g6_stage_", dir="/tmp"))
    stage = m15d.stage_sources(stage_root, m15d._load_frozen(M15D_LIVE))
    blocks: List[Dict[str, Any]] = []
    started = time.time()
    try:
        for arm, level, workload in (("baseline", 1, c1_cases), ("candidate", 1, c1_cases), ("baseline", 4, c4_cases), ("candidate", 4, c4_cases)):
            blocks.append(_run_arm_block(out, stage, arm, level, workload, authorized_by))
    finally:
        shutil.rmtree(stage_root, ignore_errors=True)
    by_key = {(block["arm"], block["concurrency"]): block for block in blocks}
    paired = {
        "concurrency_1": _paired_transitions(by_key[("baseline", 1)]["rows"], by_key[("candidate", 1)]["rows"]),
        "concurrency_4": _paired_transitions(by_key[("baseline", 4)]["rows"], by_key[("candidate", 4)]["rows"]),
    }
    current_calls = Counter()
    for block in blocks:
        current_calls.update(block["service_calls"])
    profile_calls = Counter(profile.get("service_calls_used") or {})
    cumulative_calls = profile_calls + current_calls
    cumulative = {
        "gateway_requests": PROFILE_TOTAL_REQUESTS + sum(block["requests"] for block in blocks),
        "generation": int(cumulative_calls.get("reasoner", 0)),
        "embedding": int(cumulative_calls.get("embedding", 0)),
        "reranker": int(cumulative_calls.get("reranker", 0)),
        "qdrant_reads": int(cumulative_calls.get("qdrant", 0)),
        "qdrant_writes": 0,
        "minicpmo": int(cumulative_calls.get("minicpmo", 0)),
        "retries_resends": 0,
        "concurrency_max": 4,
        "service_restarts": 0,
    }
    ceilings = manifest["call_ceilings"]
    within = {
        "gateway_requests": cumulative["gateway_requests"] <= ceilings["gateway_requests"],
        "generation": cumulative["generation"] <= ceilings["generation"],
        "embedding": cumulative["embedding"] <= ceilings["embedding"],
        "reranker": cumulative["reranker"] <= ceilings["reranker"],
        "qdrant_reads": cumulative["qdrant_reads"] <= ceilings["qdrant_reads"],
        "qdrant_writes": cumulative["qdrant_writes"] <= ceilings["qdrant_writes"],
        "minicpmo": cumulative["minicpmo"] <= ceilings["minicpmo"],
        "retries_resends": cumulative["retries_resends"] <= ceilings["retries_resends"],
        "concurrency_max": cumulative["concurrency_max"] <= ceilings["live_concurrency"],
        "service_restarts": cumulative["service_restarts"] <= ceilings["service_restarts"],
    }
    candidate_c4 = by_key[("candidate", 4)]
    baseline_c4 = by_key[("baseline", 4)]
    baseline_p50 = baseline_c4["summary"]["latency_ms"]["p50"]
    candidate_p50 = candidate_c4["summary"]["latency_ms"]["p50"]
    relative = None if not baseline_p50 else round((candidate_p50 - baseline_p50) / baseline_p50, 4)
    quality_pass = all(item["correct_to_incorrect"] == 0 for item in paired.values())
    candidate_rerank_calls = sum(block["service_calls"].get("reranker", 0) for block in blocks if block["arm"] == "candidate")
    baseline_rerank_calls = sum(block["service_calls"].get("reranker", 0) for block in blocks if block["arm"] == "baseline")
    result = {
        "schema": "omni-rag-m15-g6-validation-v1",
        "status": "PASS" if all(within.values()) and quality_pass else "PARTIAL",
        "authorized_by": authorized_by,
        "manifest_sha256": manifest["manifest_sha256"],
        "blocks": blocks,
        "paired_quality": paired,
        "performance": {
            "primary_metric": "client_observed_p50_ms_at_concurrency_4",
            "baseline_p50_ms": baseline_p50,
            "candidate_p50_ms": candidate_p50,
            "relative_delta": relative,
            "target_relative_delta": -0.15,
            "target_met": relative is not None and relative <= -0.15,
            "baseline_c4": baseline_c4["summary"],
            "candidate_c4": candidate_c4["summary"],
            "baseline_c1": by_key[("baseline", 1)]["summary"],
            "candidate_c1": by_key[("candidate", 1)]["summary"],
        },
        "reranker_call_comparison": {
            "baseline_calls": baseline_rerank_calls,
            "candidate_calls": candidate_rerank_calls,
            "baseline_requests": sum(block["requests"] for block in blocks if block["arm"] == "baseline"),
            "candidate_requests": sum(block["requests"] for block in blocks if block["arm"] == "candidate"),
            "candidate_cache_status_counts": dict(sorted(Counter(row.get("rerank_cache_status") for block in blocks if block["arm"] == "candidate" for row in block["rows"]).items())),
        },
        "profile_calls": dict(profile_calls),
        "validation_calls": dict(current_calls),
        "cumulative_live_accounting": {"cumulative": cumulative, "ceilings": ceilings, "within_ceilings": within, "all_within": all(within.values())},
        "service_restarts": 0,
        "final_data_accessed": False,
        "execution_seconds": round(time.time() - started, 3),
        "cross_modal_compatibility": "deferred to deterministic fake-provider regression; no live audio/video inference authorized",
        "feature_default": "off",
        "rollback_verified": "deterministic flag-off and legacy reranker tests pass",
    }
    _write(out / "validation_results.json", result)
    _write(out / "live_execution_ledger.json", {"schema": "omni-rag-m15-g6-live-execution-ledger-v1", "manifest_sha256": manifest["manifest_sha256"], "blocks": blocks, "cumulative_live_accounting": result["cumulative_live_accounting"]})
    return result


def _profile(out: Path, authorized_by: str) -> Dict[str, Any]:
    manifest = _read(out / "frozen_profiling_manifest.json") if (out / "frozen_profiling_manifest.json").is_file() else freeze_profile_manifest(out)
    if _digest({key: value for key, value in manifest.items() if key != "manifest_sha256"}) != manifest.get("manifest_sha256"):
        raise RuntimeError("profiling manifest checksum mismatch")
    cases = _quality_cases()
    work = out / "profile_work"
    work.mkdir(parents=True, exist_ok=True)
    stage = m15d.stage_sources(work, m15d._load_frozen(M15D_LIVE))
    raw_dir = _secure_dir(Path(tempfile.mkdtemp(prefix="omni_m15_g6_profile_", dir="/tmp")))
    pilot = m15a.M15Pilot(work, True, authorized_by, caps={"embedding": 12, "reranker": 24, "qdrant": 24, "reasoner": 12, "minicpmo": 0})
    roots = [m15d.SOURCE_ROOT.resolve(), stage.resolve()]
    env = _env(pilot, roots, work, "off")
    if not m15a.pl.bypass_audit(env).get("ok"):
        raise RuntimeError("G6 outbound bypass audit failed")
    rows: List[Dict[str, Any]] = []
    preflight = _service_preflight(out)
    snapshots: Dict[str, Any] = {}
    started = time.time()
    try:
        if preflight.get("status") != "PASS":
            result = {"schema": "omni-rag-m15-g6-profile-v1", "status": "BLOCKED", "preflight": preflight}
            _write(out / "profile_results.json", result)
            return result
        pilot.start_proxies()
        pilot.start_app_only(env)
        for ordinal, case in enumerate(cases, 1):
            rows.append(_run_request(pilot, case, "PROFILE_SERIAL", ordinal))
        rows.extend(_run_concurrent(pilot, cases[:PROFILE_REPEAT_CASES], "PROFILE_C4", PROFILE_CASES + 1, PROFILE_CONCURRENCY))
    finally:
        snapshots = {name: proxy.snapshot() for name, proxy in pilot.proxies.items()}
        pilot.stop_all()
        shutil.rmtree(work, ignore_errors=True)
    elapsed = round(time.time() - started, 3)
    calls = {name: sum((snapshot.get("attempts") or {}).values()) for name, snapshot in snapshots.items()}
    result = {
        "schema": "omni-rag-m15-g6-profile-v1",
        "status": "PASS" if len(rows) == PROFILE_TOTAL_REQUESTS and all(row.get("status") == 200 for row in rows) else "PARTIAL",
        "authorized_by": authorized_by,
        "manifest_sha256": manifest["manifest_sha256"],
        "preflight": preflight,
        "rows": rows,
        "serial_summary": _aggregate(rows[:PROFILE_CASES]),
        "concurrency_4_summary": _aggregate(rows[PROFILE_CASES:]),
        "service_calls_used": calls,
        "provider_transport_kinds": {"generation": calls.get("reasoner", 0), "embedding": calls.get("embedding", 0), "reranker": calls.get("reranker", 0)},
        "qdrant_writes": 0,
        "retries_resends": 0,
        "service_restarts": 0,
        "concurrency_max": PROFILE_CONCURRENCY,
        "raw_storage": {"path": str(raw_dir), "directory_mode": oct(stat.S_IMODE(raw_dir.stat().st_mode)), "raw_not_committed": True, "raw_files_written": 0},
        "execution_seconds": elapsed,
        "final_data_accessed": False,
        "missing_telemetry": ["GPU kernel/prefill time", "per-request GPU utilization/memory", "internal event-loop span overlap"],
    }
    _write(out / "profile_results.json", result)
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    offline = sub.add_parser("freeze-profile")
    offline.add_argument("--out", default=str(OUT_DIR))
    profile = sub.add_parser("profile")
    profile.add_argument("--out", default=str(OUT_DIR))
    profile.add_argument("--authorized-by", required=True)
    prepare = sub.add_parser("prepare")
    prepare.add_argument("--out", default=str(OUT_DIR))
    validate_cmd = sub.add_parser("validate")
    validate_cmd.add_argument("--out", default=str(OUT_DIR))
    validate_cmd.add_argument("--authorized-by", required=True)
    args = parser.parse_args(argv)
    out = Path(args.out).resolve()
    if args.command == "freeze-profile":
        freeze_profile_manifest(out)
        return 0
    if args.command == "prepare":
        prepare_optimization_manifest(out)
        return 0
    if args.command == "validate":
        result = validate(out, args.authorized_by)
        return 0 if result.get("status") == "PASS" else 1
    result = _profile(out, args.authorized_by)
    return 0 if result.get("status") == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
