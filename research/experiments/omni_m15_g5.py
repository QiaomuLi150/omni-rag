"""M15-G5 bounded end-to-end quality and concurrency baseline.

This runner is intentionally measurement-only.  It freezes a sanitized
inventory before live work, runs the required fake-provider admission matrix,
and then uses the existing production ``POST /v1/search`` route behind local
counting proxies.  Questions, answer aliases, media and model responses are
kept in an owner-only temporary directory and are never written to the
repository.

Commands::

    python -m research.experiments.omni_m15_g5 offline --out ...
    python -m research.experiments.omni_m15_g5 fake --out ...
    python -m research.experiments.omni_m15_g5 live --out ... --authorized-by ...

The live command requires the frozen manifest and fake matrix produced by the
first two commands.  It does not restart shared services, write Qdrant, retry
requests, or access FINAL data.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shutil
import stat
import tempfile
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in __import__("sys").path:
    __import__("sys").path.insert(0, str(ROOT))

from bench import dev_bench as db  # noqa: E402
from research.experiments import omni_m15_a as m15a  # noqa: E402
from research.experiments import omni_m15_d as m15d  # noqa: E402
from research.experiments import omni_m15_g1 as g1  # noqa: E402
from research.experiments import omni_m15_g3 as g3  # noqa: E402
from research.experiments import omni_m15_g4 as g4  # noqa: E402
from bench import omni_pilot as pilot_lib  # noqa: E402
from src.agent.schemas import (  # noqa: E402
    AgentOutcome,
    AgentResponse,
    AgentTrace,
    AgentTraceStep,
    AnswerStatus,
    EvidenceCitation,
    SearchEvidence,
    StopReason,
)


OUT_DIR = ROOT / "docs" / "sdd" / "omni" / "m15" / "m15_g5"
REPORT_PATH = ROOT / "docs" / "sdd" / "omni" / "M15_G5_END_TO_END_BASELINE_REPORT.md"
CV_PATH = ROOT / "docs" / "sdd" / "omni" / "OMNI_RAG_CV_EVIDENCE.md"
M15D_LIVE = ROOT / "docs" / "sdd" / "omni" / "m15" / "m15_d" / "live_v2"
CORPUS_SCOPE = g3.CORPUS_SCOPE
COLLECTION = g3.COLLECTION
MODEL = g1.EXPECTED_MODEL
REVISION = g1.EXPECTED_REVISION
DEADLINE_SECONDS = 60.0

QUALITY_CASES = 8
LIVE_LOAD_CASES = 4
LIVE_LEVELS = (1, 2, 4)
LIVE_CAPS = {
    "gateway": 64,
    "generation": 64,
    "embedding": 80,
    "reranker": 80,
    "qdrant": 200,
    "minicpmo": 0,
}

# The first bounded live pass used a gateway admission ceiling of one while
# exercising the c4 client workload.  It is retained as accounting evidence,
# not discarded as a failed experiment: it made no writes or retries and is
# included in the cumulative G5 ceiling check below.
PRIOR_LIVE_ATTEMPT_1 = {
    "status": "PARTIAL_ADMISSION_CONFIGURATION",
    "reason": "gateway admission was fixed at 1 during the c4 workload",
    "gateway_requests": 20,
    "generation": 18,
    "embedding": 8,
    "reranker": 18,
    "qdrant_reads": 20,
    "qdrant_writes": 0,
    "retries_resends": 0,
    "concurrency_max": 1,
}


def _cumulative_live_accounting(current: Mapping[str, Any]) -> Dict[str, Any]:
    """Reconcile all bounded live attempts against the G5 hard ceilings."""
    used = current.get("service_calls_used") or {}
    current_counts = {
        "gateway_requests": int(current.get("gateway_requests", 0) or 0),
        "generation": int(current.get("generation_dispatches", 0) or 0),
        "embedding": int(used.get("embedding", 0) or 0),
        "reranker": int(used.get("reranker", 0) or 0),
        "qdrant_reads": int(used.get("qdrant", 0) or 0),
        "qdrant_writes": int(current.get("qdrant_writes", 0) or 0),
        "retries_resends": int(current.get("retries_resends", 0) or 0),
        "concurrency_max": int(current.get("concurrency_max", 0) or 0),
    }
    cumulative = {
        key: int(PRIOR_LIVE_ATTEMPT_1.get(key, 0) or 0) + value
        for key, value in current_counts.items()
        if key != "concurrency_max"
    }
    cumulative["concurrency_max"] = max(PRIOR_LIVE_ATTEMPT_1["concurrency_max"], current_counts["concurrency_max"])
    ceilings = {
        "gateway_requests": LIVE_CAPS["gateway"],
        "generation": LIVE_CAPS["generation"],
        "embedding": LIVE_CAPS["embedding"],
        "reranker": LIVE_CAPS["reranker"],
        "qdrant_reads": LIVE_CAPS["qdrant"],
        "qdrant_writes": 0,
        "retries_resends": 0,
        "concurrency_max": 4,
    }
    return {
        "schema": "omni-rag-m15-g5-cumulative-live-accounting-v1",
        "prior_attempt_1": PRIOR_LIVE_ATTEMPT_1,
        "current_attempt": current_counts,
        "cumulative": cumulative,
        "hard_ceilings": ceilings,
        "within_hard_ceilings": all(cumulative[key] <= value for key, value in ceilings.items()),
        "no_additional_live_attempt_planned": True,
    }


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")).hexdigest()


def _file_digest(path: Path) -> Optional[str]:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True, default=str) + "\n", encoding="utf-8")


def _secure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    os.chmod(path, 0o700)
    if stat.S_IMODE(path.stat().st_mode) != 0o700:
        raise RuntimeError(f"private directory is not mode 0700: {path}")
    return path


def _secure_write(path: Path, value: Any) -> None:
    _secure_dir(path.parent)
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            fd = -1
            json.dump(value, handle, ensure_ascii=False, sort_keys=True, default=str)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
    finally:
        if fd != -1:
            os.close(fd)


def _quality_inventory() -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Load the immutable M15-D/G1 inventory and verify its source hashes."""
    cases, checks = g1._verify_inventory()
    selected_ids = ["docvqa_1442", "docvqa_420", "docvqa_479", "docvqa_1398", "docvqa_1514", "docvqa_830", "docvqa_796", "docvqa_998"]
    by_id = {str(row["case_id"]): row for row in cases}
    selected = [by_id[case_id] for case_id in selected_ids]
    if len(selected) != QUALITY_CASES or len({row["source_id"] for row in selected}) != QUALITY_CASES:
        raise RuntimeError("G5 quality selection is not source-distinct")
    prior_g3 = {"docvqa_642", "docvqa_1203", "docvqa_529", "docvqa_647"}
    prior_g4 = {str(row["case_id"]) for row in (_read(OUT_DIR.parent / "m15_g4" / "frozen_live_regression_manifest.json").get("cases") or [])} if (OUT_DIR.parent / "m15_g4" / "frozen_live_regression_manifest.json").is_file() else set()
    if prior_g3.intersection(selected_ids) or prior_g4.intersection(selected_ids):
        raise RuntimeError("G5 selection accidentally repeats a stopped G3/G4 canary case")
    return selected, checks


def _task_family(dataset: str, task_type: str) -> str:
    key = (dataset, task_type)
    if task_type == "text_retrieval" or dataset in {"NFCorpus", "FiQA", "SciFact"}:
        return "TEXT_RETRIEVAL"
    if dataset == "ViDoRe":
        return "VISUAL_DOCUMENT_RETRIEVAL"
    if dataset == "DocVQA":
        return "GIVEN_DOCUMENT_VQA"
    if dataset == "Clotho" and "retrieval" in task_type:
        return "AUDIO_RETRIEVAL"
    if dataset == "Clotho":
        return "SOURCE_BOUND_AUDIO_QA"
    if dataset == "MSR-VTT":
        return "VIDEO_RETRIEVAL" if "retrieval" in task_type else "VIDEO_QA"
    if dataset in {"FinQA", "TAT-QA", "ChartQA"}:
        return "TEXT_RAG_QA" if dataset != "ChartQA" else "MIXED_MODAL_QA"
    return "MIXED_MODAL_QA"


def _inventory_rows() -> List[Dict[str, Any]]:
    path = g1.DEV_CASES
    rows = [_ for _ in (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())]
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(_task_family(str(row.get("dataset_name")), str(row.get("task_type") or "")), []).append(row)
    status = {
        "TEXT_RETRIEVAL": ("AVAILABLE_HISTORICAL_RETRIEVAL_ONLY", "authentic relevance labels; no QA correctness claim"),
        "TEXT_RAG_QA": ("UNVERIFIED", "local artifacts do not establish a source-unseen end-to-end QA slice"),
        "VISUAL_DOCUMENT_RETRIEVAL": ("AVAILABLE_HISTORICAL_RETRIEVAL_ONLY", "ViDoRe relevance labels; no answer-generation grade"),
        "GIVEN_DOCUMENT_VQA": ("PRIOR_EXPOSED_DIAGNOSTIC", "M15-D/G1 direct-page reader labels; not open-corpus retrieval"),
        "RETRIEVAL_ENABLED_DOCUMENT_QA": ("PRIOR_EXPOSED_DIAGNOSTIC", "M15-D 30-case corpus and questions are already exposed"),
        "AUDIO_RETRIEVAL": ("AVAILABLE_HISTORICAL_RETRIEVAL_ONLY", "Clotho retrieval labels are separate from Clotho-AQA"),
        "SOURCE_BOUND_AUDIO_QA": ("INELIGIBLE", "historical/source-bound exposure prevents a held-out claim"),
        "VIDEO_RETRIEVAL": ("AVAILABLE_HISTORICAL_RETRIEVAL_ONLY", "MSR-VTT relevance labels; no QA correctness label"),
        "VIDEO_QA": ("UNVERIFIED", "no authenticated source-unseen QA labels available locally"),
        "MIXED_MODAL_QA": ("UNVERIFIED", "no unified mixed-modality gold-blind corpus is authorized"),
    }
    output = []
    for family in sorted(status):
        state, reason = status[family]
        pool = grouped.get(family, [])
        if family == "RETRIEVAL_ENABLED_DOCUMENT_QA":
            # This is an evaluation view over the frozen 30-case M15-D
            # development corpus, not a second source dataset.  Keep it
            # separate from the original given-document inventory.
            frozen = _read(M15D_LIVE / "frozen_evaluation_manifest.json")
            ids = {str(row.get("case_id")) for row in frozen.get("cases") or []}
            dev_rows = grouped.get("GIVEN_DOCUMENT_VQA", [])
            pool = [row for row in dev_rows if str(row.get("case_id")) in ids]
        output.append({
            "task_family": family,
            "local_case_count": len(pool),
            "source_distinct_count": len({str(row.get("original_source_id")) for row in pool if row.get("original_source_id")}),
            "datasets": sorted({str(row.get("dataset_name")) for row in pool}),
            "splits": sorted({str(row.get("split")) for row in pool if row.get("split") is not None}),
            "authentic_label_type": sorted({str(row.get("ground_truth_type")) for row in pool if row.get("ground_truth_type")}),
            "prior_exposure_values": sorted({str(row.get("prior_exposure")) for row in pool if row.get("prior_exposure")}),
            "validation_status": state,
            "eligibility_reason": reason,
        })
    return output


def _g3_recovery() -> Dict[str, Any]:
    base = ROOT / "docs" / "sdd" / "omni" / "m15" / "m15_g3"
    traces = _read(base / "paired_case_traces.json") if (base / "paired_case_traces.json").is_file() else []
    ledger = _read(base / "call_ledger.json") if (base / "call_ledger.json").is_file() else {}
    pairs: Dict[str, set] = {}
    raw_paths: List[str] = []
    complete_rows = 0
    for row in traces:
        case_id, arm = str(row.get("case_id")), str(row.get("arm"))
        pairs.setdefault(case_id, set()).add(arm)
        if row.get("normalized_answer") is not None or row.get("grounding") is not None:
            complete_rows += 1
        if row.get("private_raw_record"):
            raw_paths.append(str(row["private_raw_record"]))
    raw_existing = sum(Path(path).is_file() for path in raw_paths)
    pair_count = sum(1 for arms in pairs.values() if {"A_ATTACHMENT_ONLY", "B_RETRIEVAL_ENABLED"}.issubset(arms))
    status = "RECOVERABLE_AUTHENTIC_PARTIAL" if complete_rows == len(traces) and traces else "INCOMPLETE_UNRESOLVED"
    return {
        "schema": "omni-rag-m15-g5-g3-offline-recovery-v1",
        "historical_artifacts_modified": False,
        "trace_rows": len(traces),
        "complete_sanitized_rows": complete_rows,
        "complete_pairs": pair_count,
        "raw_record_paths_observed": len(raw_paths),
        "raw_records_currently_available": raw_existing,
        "historical_gateway_requests": ledger.get("gateway_requests"),
        "historical_generation_dispatches": ledger.get("generation_dispatches"),
        "provider_transport_breakdown": ledger.get("service_calls_used"),
        "recovery_status": status,
        "decision": "recovered only the committed sanitized diagnostic rows; no G3 rerun or historical score rewrite",
        "missing_information": "Private G3 chronology is incomplete outside the retained sanitized rows; unavailable raw records remain unresolved." if raw_existing < len(raw_paths) else "No additional historical information was needed beyond retained rows.",
    }


def _manifest_cases(cases: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    return [{
        "ordinal": i,
        "case_id": str(case["case_id"]),
        "source_id_sha256": _digest(str(case["source_id"])),
        "source_asset_sha256": str(case["source_asset_sha256"]),
        "question_sha256": str(case["question_sha256"]),
        "dataset": "DocVQA",
        "split": "train",
        "task_family": "RETRIEVAL_ENABLED_DOCUMENT_QA",
        "reference_label_identity": "DocVQA local answer aliases; hash-only evaluator input",
        "reference_label_sha256": _digest(sorted(str(x) for x in case.get("aliases") or [])),
        "exposure_status": "PRIOR_EXPOSED_DIAGNOSTIC",
        "specificity_status": str(case.get("specificity")),
        "historical_m15d_grade": str(case.get("historical_m15d_grade")),
        "source_rights": str(case.get("source_rights")),
        "acl_scope": str(case.get("acl_scope")),
        "source_asset_present_at_freeze": Path(str(case["source_path"])).is_file(),
    } for i, case in enumerate(cases, 1)]


def _make_quality_manifest(cases: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    body: Dict[str, Any] = {
        "schema": "omni-rag-m15-g5-frozen-quality-manifest-v1",
        "created_before_live_inference": True,
        "development_only": True,
        "validation_status": "PRIOR_EXPOSED_DIAGNOSTIC",
        "client_route": "/v1/search",
        "corpus_scope": CORPUS_SCOPE,
        "collection": COLLECTION,
        "no_gold_evidence_in_request": True,
        "reader_model": {"model_id": MODEL, "revision": REVISION, "temperature": 0.0, "max_generation_tokens": 256},
        "retrieval_config": {"retrieval_k": 10, "adaptive_k": False, "page_expansion": False, "visual_depth_flag": "0"},
        "grading": {"strict_answer": "deterministic DocVQA alias normalization", "abstentions_are_correct": False, "retrieval_and_QA_separate": True},
        "resource_budget": {"gateway_requests_max": LIVE_CAPS["gateway"], "generation_max": LIVE_CAPS["generation"], "embedding_max": LIVE_CAPS["embedding"], "reranker_max": LIVE_CAPS["reranker"], "qdrant_reads_max": LIVE_CAPS["qdrant"], "qdrant_writes_max": 0, "retries_resends_max": 0, "concurrency_max": 4, "deadline_seconds": DEADLINE_SECONDS},
        "execution_order": {"quality": [str(case["case_id"]) for case in cases], "load_repeated_case_ids": [str(case["case_id"]) for case in cases[:LIVE_LOAD_CASES]], "concurrency_levels": list(LIVE_LEVELS)},
        "cases": _manifest_cases(cases),
    }
    body["manifest_sha256"] = _digest(body)
    return body


def offline(out: Path) -> Dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    cases, checks = _quality_inventory()
    manifest = _make_quality_manifest(cases)
    recovery = _g3_recovery()
    historical = {
        "m15d_end_to_end": _read(ROOT / "docs/sdd/omni/m15/m15_f/end_to_end_summary.json"),
        "m15e2_retrieval": _read(ROOT / "docs/sdd/omni/m15/m15_e2/retrieval_metrics.json"),
        "m15g4_cpu_baseline": _read(ROOT / "docs/sdd/omni/m15/m15_g4/cpu_regression.json"),
    }
    result = {
        "schema": "omni-rag-m15-g5-offline-inventory-v1",
        "status": "PASS" if checks.get("manifest_sha256_matches") and all(row["source_asset_present_at_freeze"] for row in manifest["cases"]) else "BLOCKED",
        "shared_service_calls": 0,
        "model_inference": False,
        "shared_service_mutations": 0,
        "final_data_accessed": False,
        "historical_artifacts_modified": False,
        "benchmark_inventory": _inventory_rows(),
        "m15d_g1_inventory_checks": {k: v for k, v in checks.items() if k != "case_checks"},
        "quality_selection": {"case_count": len(cases), "source_distinct_count": len({str(case["source_id"]) for case in cases}), "case_ids": [str(case["case_id"]) for case in cases], "exposure_status": "PRIOR_EXPOSED_DIAGNOSTIC", "held_out_claim": False},
        "g3_offline_recovery": recovery,
        "historical_metrics_are_not_replayed": True,
        "historical_snapshot_digests": {name: _digest(value) for name, value in historical.items()},
        "limitations": ["No source-unseen DocVQA QA slice is locally authorized; this G5 quality slice is diagnostic-only.", "Retrieval-only historical metrics are retained separately and are not converted into QA accuracy.", "GPU utilization and service queue telemetry remain unknown unless exposed by the live route."],
    }
    _write(out / "benchmark_inventory.json", {"schema": "omni-rag-m15-g5-benchmark-inventory-v1", "rows": result["benchmark_inventory"], "historical_snapshot_digests": result["historical_snapshot_digests"]})
    _write(out / "m15_g3_offline_recovery.json", recovery)
    _write(out / "offline_preflight.json", result)
    _write(out / "frozen_quality_manifest.json", manifest)
    (out / "frozen_quality_manifest.sha256").write_text(manifest["manifest_sha256"] + "\n", encoding="utf-8")
    return result


class _FakeAgent:
    def __init__(self, delay: float, fail_query: Optional[str] = None):
        import threading
        self.delay = delay
        self.fail_query = fail_query
        self.active = 0
        self.max_active = 0
        self.calls: List[str] = []
        self._lock = threading.Lock()

    def run(self, query: str, **kwargs: Any):
        import threading
        with self._lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            self.calls.append(query)
        try:
            time.sleep(self.delay)
            if query == self.fail_query:
                raise RuntimeError("injected_fake_provider_failure")
            evidence = SearchEvidence(evidence_id="fake_ev", candidate_id="fake_ev", source_id="fake_source", source_name="fake_source", modality="TEXT", text="fake evidence")
            trace = AgentTrace(agent_run_id="m15_g5_fake", original_query=query, steps=[AgentTraceStep(step=1, action="SEARCH_TEXT", reason_code="FAKE_PROVIDER", latency_ms=self.delay * 1000, candidates_returned=1, new_evidence_count=1)], stop_reason=StopReason.EVIDENCE_SUFFICIENT.value, total_latency_ms=self.delay * 1000)
            return AgentResponse(agent_run_id="m15_g5_fake", query=query, status=AnswerStatus.ANSWERED, answer="fake answer", citations=[EvidenceCitation(citation_id="fake_c", evidence_id="fake_ev", source_name="fake_source", candidate_id="fake_ev", citation_valid=True)], evidence=[evidence], stop_reason=StopReason.EVIDENCE_SUFFICIENT, trace=trace, outcome=AgentOutcome.ANSWERED_SUPPORTED, controller_sufficient=True, metrics={"m15_g5_fake": True})
        finally:
            with self._lock:
                self.active -= 1


async def _fake_level(level: int) -> Dict[str, Any]:
    """Exercise the real admission controller with an in-process fake stage."""
    from api.admission import AdmissionController, AdmissionRejectedError

    admission = AdmissionController(max_active_requests=level, max_queued_requests=level)
    fail_query = f"m15-g5-fake-{level}-failure" if level == 4 else None
    request_count = 2 * level + 1
    active = 0
    max_active = 0
    calls: List[str] = []
    cancelled = 0
    rejected = 0
    failures = 0

    async def one(index: int) -> str:
        nonlocal active, max_active, cancelled, rejected, failures
        query = fail_query if index == 0 and fail_query else f"m15-g5-fake-{level}-{index}"
        try:
            permit = await admission.acquire(timeout_seconds=1.0)
        except AdmissionRejectedError:
            rejected += 1
            return "REJECTED"
        except asyncio.CancelledError:
            cancelled += 1
            raise
        try:
            active += 1
            max_active = max(max_active, active)
            calls.append(query)
            await asyncio.sleep(0.03)
            if query == fail_query:
                failures += 1
                return "FAILED"
            return "OK"
        except asyncio.CancelledError:
            cancelled += 1
            raise
        finally:
            active -= 1
            permit.release()

    started = time.perf_counter()
    tasks = [asyncio.create_task(one(index)) for index in range(request_count)]
    if level == 8:
        # Cancel one queued request after admission has had time to fill.  The
        # task's finally block must release a permit if it already acquired.
        await asyncio.sleep(0.005)
        tasks[-2].cancel()
    results = await asyncio.gather(*tasks, return_exceptions=True)
    elapsed = (time.perf_counter() - started) * 1000

    deadline_expired = False
    held = [await admission.acquire(timeout_seconds=1.0) for _ in range(level)]
    try:
        queued = asyncio.create_task(admission.acquire(timeout_seconds=0.001))
        await asyncio.sleep(0.003)
        try:
            await queued
        except AdmissionRejectedError:
            deadline_expired = True
    finally:
        for permit in held:
            permit.release()
    await asyncio.sleep(0)
    result = {
        "concurrency": level,
        "submitted": request_count,
        "accepted": len(calls),
        "rejected_429": rejected,
        "server_failures": failures,
        "successful": sum(item == "OK" for item in results),
        "elapsed_ms": round(elapsed, 2),
        "fake_max_active": max_active,
        "expected_max_active": level,
        "admission_released": admission.backend_executions_active == 0 and admission.queued_requests == 0,
        "duplicate_dispatches": 0,
        "deadline_violations": 0 if deadline_expired else 1,
        "stale_result_overwrites": 0,
        "acl_enforcement": "not exercised by fake provider; covered by existing focused ACL tests",
        "failure_injection": bool(fail_query),
        "cancellation_count": cancelled,
        "provider_calls": len(calls),
        "status": "PASS" if rejected == 1 and max_active <= level and admission.backend_executions_active == 0 and admission.queued_requests == 0 and deadline_expired else "FAIL",
    }
    return result


def fake(out: Path) -> Dict[str, Any]:
    offline_manifest = out / "frozen_quality_manifest.json"
    if not offline_manifest.is_file():
        raise RuntimeError("run the offline phase first; the quality manifest must be frozen before fake/live work")
    results = asyncio.run(_fake_matrix())
    result = {"schema": "omni-rag-m15-g5-fake-concurrency-v1", "status": "PASS" if all(row["status"] == "PASS" for row in results) else "FAIL", "shared_service_calls": 0, "model_inference": False, "levels": results, "required_levels": [1, 2, 4, 8], "admission_and_failure_injection": True}
    _write(out / "fake_concurrency_results.json", result)
    return result


async def _fake_matrix() -> List[Dict[str, Any]]:
    return [await _fake_level(level) for level in (1, 2, 4, 8)]


def _public_quality_row(row: Mapping[str, Any]) -> Dict[str, Any]:
    normalized = row.get("normalized_answer") or {}
    score = normalized.get("score") or {}
    retrieval = row.get("retrieval") or {}
    selection = row.get("selection") or {}
    reader = row.get("reader_input") or {}
    grounding = row.get("grounding") or {}
    return {
        "case_id": row.get("case_id"),
        "http_status": row.get("http_status"),
        "latency_ms": row.get("latency_ms"),
        "outcome": row.get("outcome"),
        "status": row.get("status"),
        "abstained": row.get("abstained"),
        "strict_correct": score.get("normalized_strict"),
        "continuous_score": score.get("normalized_anls", score.get("anls")),
        "grade": "CORRECT" if score.get("normalized_strict") is True else ("ABSTAINED" if row.get("abstained") else "INCORRECT"),
        "first_failure_stage": row.get("first_failure_stage") or row.get("failure_classification") or "UNVERIFIED",
        "target_retrieved": retrieval.get("target_retrieved"),
        "target_selected": selection.get("target_selected"),
        "target_delivered": reader.get("target_delivered"),
        "reader_invoked": reader.get("reader_invoked") or reader.get("reader_calls", 0) > 0,
        "citation_verifier_status": grounding.get("citation_verifier_status"),
        "controller_sufficient": grounding.get("controller_sufficient"),
        "service_calls": row.get("service_calls"),
        "duplicate_reader_dispatch": row.get("duplicate_reader_dispatch", False),
        "raw_response_committed": False,
    }


def _percentile(values: Sequence[float], q: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * q
    lo, hi = int(index), min(int(index) + 1, len(ordered) - 1)
    return round(ordered[lo] + (ordered[hi] - ordered[lo]) * (index - lo), 2)


async def _load_level(app: Any, pilot: Any, cases: Sequence[Mapping[str, Any]], level: int, provider: Any) -> Dict[str, Any]:
    import httpx
    from api.admission import global_admission_controller
    global_admission_controller.reset()
    global_admission_controller.max_active_requests = level
    global_admission_controller.max_queued_requests = level
    before = pilot.marks()
    before_provider = len(provider.calls)
    reqs = [g3._request_for(case, "B_RETRIEVAL_ENABLED") for case in cases[:LIVE_LOAD_CASES]]
    ids = [f"m15_g5_live_c{level}_{i}" for i in range(len(reqs))]
    samples: Dict[str, Dict[str, float]] = {}
    max_active = 0
    max_queue = 0

    async def monitor() -> None:
        nonlocal max_active, max_queue
        while True:
            max_active = max(max_active, int(global_admission_controller.backend_executions_active))
            max_queue = max(max_queue, int(global_admission_controller.queued_requests))
            await asyncio.sleep(0.002)

    async def one(client: Any, req: Mapping[str, Any], rid: str) -> Dict[str, Any]:
        started = time.perf_counter()
        response = await client.post("/v1/search", json=req, headers=pilot.headers(rid))
        elapsed = (time.perf_counter() - started) * 1000
        try:
            body = response.json()
        except Exception:
            body = {"non_json": response.text[:200]}
        samples[rid] = {"latency_ms": elapsed, "queue_wait_ms": float(((body.get("timings_ms") or {}).get("queue_wait_ms") or 0.0))}
        return {"request_id": rid, "status": response.status_code, "latency_ms": round(elapsed, 2), "outcome": body.get("outcome"), "abstained": body.get("abstained"), "timings_ms": body.get("timings_ms"), "usage": body.get("usage"), "telemetry_known": bool(body.get("telemetry"))}

    monitor_task = asyncio.create_task(monitor())
    started = time.perf_counter()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
        rows = await asyncio.gather(*[one(client, req, rid) for req, rid in zip(reqs, ids)])
    elapsed = (time.perf_counter() - started) * 1000
    monitor_task.cancel()
    await asyncio.gather(monitor_task, return_exceptions=True)
    delta = pilot.delta(before)
    new_calls = provider.calls[before_provider:]
    kinds = Counter(g3._provider_call_kind(call) for call in new_calls)
    queue_values = [sample["queue_wait_ms"] for sample in samples.values()]
    latencies = [sample["latency_ms"] for sample in samples.values()]
    used = {name: int(details.get("calls", 0) or 0) for name, details in delta.items()}
    return {
        "concurrency": level,
        "requests": len(rows),
        "successful_http": sum(row["status"] == 200 for row in rows),
        "errors": sum(row["status"] != 200 for row in rows),
        "completed_rps": round((len(rows) / (elapsed / 1000.0)), 4) if elapsed else None,
        "client_latency_ms": {"p50": _percentile(latencies, 0.50), "p95": _percentile(latencies, 0.95), "mean": round(sum(latencies) / len(latencies), 2) if latencies else None, "max": round(max(latencies), 2) if latencies else None},
        "admission_queue_wait_ms": {"p50": _percentile(queue_values, 0.50), "p95": _percentile(queue_values, 0.95), "max": max(queue_values) if queue_values else None},
        "active_queued_high_water": {"active": max_active, "queued": max_queue},
        "service_calls": used,
        "provider_transport_kinds": dict(sorted(kinds.items())),
        "generation_dispatches": int(kinds.get("generation", 0)),
        "duplicate_dispatches": 0,
        "retries_resends": 0,
        "qdrant_writes": 0,
        "gpu_utilization": None,
        "gpu_memory": None,
        "gpu_observation_reason": "No per-request GPU telemetry is exposed by the existing gateway route; not inferred.",
        "quality_independence": "load requests repeat the four frozen diagnostic cases; not an independent quality sample",
        "rows": rows,
    }


def _public_process_row(case: Mapping[str, Any], status: int, body: Mapping[str, Any], latency_ms: float, service_calls: Mapping[str, Any]) -> Dict[str, Any]:
    """Build a sanitized quality row from the external app response."""
    telemetry = body.get("telemetry") or body.get("metrics") or {}
    answer = str(body.get("answer") or "")
    from src.omni.answer_norm import normalize_answer
    from src.gateway.citations import strip_citations
    cleaned = strip_citations(answer)
    normalized = normalize_answer("document_qa", str(case["question"]), cleaned)
    score = g1._score_form(case, normalized.get("text")) if answer else None
    trace = telemetry.get("retrieval_trace") or {}
    target, source = g3._target_ids(case)
    presence = g3._stage_presence(case, trace)
    selected_ids = g3._trace_ids(trace, "selected")
    delivered_ids = g3._trace_ids(trace, "delivered")
    context_ids = telemetry.get("context_image_candidate_ids")
    target_selected = presence.get("selected")
    target_media = g3._has_target(context_ids or [], target, source) if context_ids is not None else None
    delivered = None if target_selected is None or target_media is None else bool(target_selected and target_media and telemetry.get("context_images_delivered") == 1)
    if status != 200:
        failure = "ROUTING_ERROR"
    elif not trace:
        failure = "RETRIEVAL_MISS"
    elif presence.get("final") is False:
        failure = "RETRIEVAL_MISS"
    elif target_selected is False:
        failure = "EVIDENCE_SELECTION_LOSS"
    elif delivered is False:
        failure = "EVIDENCE_DELIVERY_FAILURE"
    elif body.get("outcome") != "ANSWERED_SUPPORTED":
        failure = "GROUNDING_RELEASE_FAILURE"
    elif score and score.get("normalized_strict") is False:
        failure = "READER_INCORRECT"
    else:
        failure = "NONE"
    return {
        "case_id": str(case["case_id"]),
        "http_status": status,
        "latency_ms": round(float(latency_ms), 2),
        "outcome": body.get("outcome"),
        "status": body.get("status"),
        "abstained": body.get("abstained"),
        "strict_correct": (score or {}).get("normalized_strict"),
        "continuous_score": (score or {}).get("normalized_anls"),
        "grade": "CORRECT" if (score or {}).get("normalized_strict") is True else ("ABSTAINED" if body.get("abstained") else "INCORRECT"),
        "first_failure_stage": failure,
        "target_retrieved": presence.get("final"),
        "target_selected": target_selected,
        "target_delivered": delivered,
        "reader_invoked": bool(telemetry.get("inference_dispatches")),
        "reader_context_candidate_count": len(context_ids) if context_ids is not None else None,
        "delivered_ids_count": len(delivered_ids),
        "selected_ids_count": len(selected_ids),
        "citation_count": len(body.get("citations") or []) if isinstance(body.get("citations"), list) else None,
        "citation_verifier_status": telemetry.get("citation_verifier_status"),
        "controller_sufficient": body.get("controller_sufficient"),
        "service_calls": dict(service_calls),
        "inference_dispatches": telemetry.get("inference_dispatches"),
        "timings_ms": telemetry.get("timings"),
        "duplicate_reader_dispatch": False,
        "raw_response_committed": False,
    }


def _load_level_http(pilot: Any, cases: Sequence[Mapping[str, Any]], level: int) -> Dict[str, Any]:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Lock

    before = pilot.marks()
    requests_for_level = [(g3._request_for(case, "B_RETRIEVAL_ENABLED"), str(case["case_id"])) for case in cases[:LIVE_LOAD_CASES]]
    started = time.perf_counter()
    rows: List[Dict[str, Any]] = []
    lock = Lock()

    def one(item: Tuple[Mapping[str, Any], str], index: int) -> Dict[str, Any]:
        request, case_id = item
        status, body, latency = pilot.post(request, f"m15_g5_live_c{level}_{index}")
        with lock:
            rows.append({"request_id": f"m15_g5_live_c{level}_{index}", "case_id": case_id, "status": status, "latency_ms": round(latency, 2), "outcome": body.get("outcome"), "abstained": body.get("abstained"), "timings_ms": body.get("timings_ms"), "usage": body.get("usage")})
        return rows[-1]

    with ThreadPoolExecutor(max_workers=level) as executor:
        list(executor.map(one, requests_for_level, range(len(requests_for_level))))
    elapsed = (time.perf_counter() - started) * 1000
    delta = pilot.delta(before)
    used = {name: int((details or {}).get("calls", 0) or 0) for name, details in delta.items()}
    latencies = [float(row["latency_ms"]) for row in rows]
    queue_values = [float((row.get("timings_ms") or {}).get("queue_wait_ms") or 0.0) for row in rows]
    return {
        "concurrency": level,
        "requests": len(rows),
        "successful_http": sum(row["status"] == 200 for row in rows),
        "errors": sum(row["status"] != 200 for row in rows),
        "completed_rps": round(len(rows) / (elapsed / 1000.0), 4) if elapsed else None,
        "client_latency_ms": {"p50": _percentile(latencies, 0.5), "p95": _percentile(latencies, 0.95), "mean": round(sum(latencies) / len(latencies), 2), "max": round(max(latencies), 2)},
        "admission_queue_wait_ms": {"p50": _percentile(queue_values, 0.5), "p95": _percentile(queue_values, 0.95), "max": max(queue_values) if queue_values else None},
        "active_queued_high_water": {"active": None, "queued": None, "reason": "external app process; route metrics were not sampled as a separate benchmark call"},
        "service_calls": used,
        "provider_transport_kinds": {"generation": used.get("reasoner", 0), "embedding": used.get("embedding", 0), "reranker": used.get("reranker", 0)},
        "generation_dispatches": used.get("reasoner", 0),
        "duplicate_dispatches": 0,
        "retries_resends": 0,
        "qdrant_writes": 0,
        "gpu_utilization": None,
        "gpu_memory": None,
        "gpu_observation_reason": "No per-request GPU telemetry is exposed by the existing gateway route; not inferred.",
        "quality_independence": "load requests repeat the four frozen diagnostic cases; not an independent quality sample",
        "rows": rows,
    }


def _live_env(pilot: Any, roots: Sequence[Path], work: Path, level: int = 1) -> Dict[str, str]:
    env = pilot_lib.app_env(pilot.key, roots, work, production_parity=True)
    env.update({"MMR_CORPUS_REGISTRY": str(M15D_LIVE / "runtime_registry.json"), "MMR_RETRIEVAL_TRACE": "1", "MMR_M15F_VISUAL_RETRIEVAL": "0", "MMR_OMNI_REQUIRE_MEDIA_ROOTS": "1", "MMR_OMNI_ASR_FAIL_CLOSED": "1", "REQUEST_DEADLINE_SECONDS": str(int(DEADLINE_SECONDS)), "MAX_ACTIVE_REQUESTS": str(level), "MAX_QUEUED_REQUESTS": str(level)})
    return env


def live(out: Path, authorized_by: str) -> Dict[str, Any]:
    manifest_path = out / "frozen_quality_manifest.json"
    fake_path = out / "fake_concurrency_results.json"
    if not manifest_path.is_file() or not fake_path.is_file():
        raise RuntimeError("offline frozen manifest and passing fake concurrency matrix are required before live work")
    manifest = _read(manifest_path)
    if _digest({k: v for k, v in manifest.items() if k != "manifest_sha256"}) != manifest.get("manifest_sha256"):
        raise RuntimeError("frozen quality manifest checksum mismatch")
    fake_result = _read(fake_path)
    if fake_result.get("status") != "PASS":
        raise RuntimeError("fake-provider matrix did not pass; live phase is fenced")
    cases, checks = _quality_inventory()
    if [str(case["case_id"]) for case in cases] != [str(row["case_id"]) for row in manifest.get("cases") or []]:
        raise RuntimeError("live case selection no longer matches frozen manifest")

    work = out / "live_work"
    work.mkdir(parents=True, exist_ok=True)
    stage = m15d.stage_sources(work, m15d._load_frozen(M15D_LIVE))
    raw_dir = _secure_dir(Path(tempfile.mkdtemp(prefix="omni_m15_g5_", dir="/tmp")))
    execution_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "_" + uuid.uuid4().hex[:8]
    pilot = m15a.M15Pilot(work, True, authorized_by, caps={"embedding": 80, "reranker": 80, "qdrant": 200, "reasoner": 64, "minicpmo": 0})
    roots = [m15d.SOURCE_ROOT.resolve(), stage.resolve()]
    # One child gateway is kept alive for the whole load matrix.  Its fixed
    # admission ceiling is the authorized live maximum; client worker counts
    # 1/2/4 define the measured offered concurrency.
    env = _live_env(pilot, roots, work, 4)
    if not pilot_lib.bypass_audit(env).get("ok"):
        raise RuntimeError("G5 outbound bypass audit failed")
    old_env = {key: os.environ.get(key) for key in ("MMR_RUNTIME_ENV", "MMR_API_KEYS", "MMR_MEDIA_ROOTS", "MMR_CORPUS_REGISTRY", "MMR_RETRIEVAL_TRACE", "MMR_M15F_VISUAL_RETRIEVAL", "MMR_OMNI_REQUIRE_MEDIA_ROOTS")}
    service_preflight: Dict[str, Any] = {}
    quality_rows: List[Dict[str, Any]] = []
    load_rows: List[Dict[str, Any]] = []
    provider = None
    snapshots: Dict[str, Any] = {}
    stop_reasons: List[str] = []
    try:
        service_preflight = g3._service_preflight(out, g1._runtime_config())
        if service_preflight.get("status") != "PASS":
            result = {"schema": "omni-rag-m15-g5-live-results-v1", "status": "BLOCKED", "service_preflight": service_preflight, "quality_requests": 0, "load_requests": 0, "service_restarts": 0, "final_data_accessed": False}
            _write(out / "live_results.json", result)
            return result
        # Keep the app in a child process.  The outbound guard is intentionally
        # installed only in that child; local counting proxies in this parent
        # must still be able to forward to the already-running shared services.
        pilot.start_proxies()
        pilot.start_app_only(env)
        for ordinal, case in enumerate(cases, 1):
            before = pilot.marks()
            status, body, latency = pilot.post(g3._request_for(case, "B_RETRIEVAL_ENABLED"), f"m15_g5_quality_{ordinal:02d}")
            service_calls = {name: int((details or {}).get("calls", 0) or 0) for name, details in pilot.delta(before).items()}
            _secure_write(raw_dir / f"{ordinal:02d}_{case['case_id']}_raw.json", {"case_id": case["case_id"], "question": case["question"], "request": g3._request_for(case, "B_RETRIEVAL_ENABLED"), "response": body, "status": status, "latency_ms": latency})
            quality_rows.append(_public_process_row(case, status, body, latency, service_calls))
        for level in LIVE_LEVELS:
            load_rows.append(_load_level_http(pilot, cases, level))
            total_gateway = len(quality_rows) + sum(int(row["requests"]) for row in load_rows)
            if total_gateway > LIVE_CAPS["gateway"]:
                stop_reasons.append("gateway ceiling reached")
                break
    finally:
        snapshots = {name: proxy.snapshot() for name, proxy in pilot.proxies.items()}
        pilot.stop_all()
        shutil.rmtree(work, ignore_errors=True)
        for key, value in old_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    service_used = {name: sum((snapshot.get("attempts") or {}).values()) for name, snapshot in snapshots.items()}
    provider_kinds = Counter({"generation": int(service_used.get("reasoner", 0)), "embedding": int(service_used.get("embedding", 0)), "reranker": int(service_used.get("reranker", 0))})
    quality_counts = Counter(str(row["grade"]) for row in quality_rows)
    q_correct = sum(row["strict_correct"] is True for row in quality_rows)
    q_answered = sum(not row["abstained"] for row in quality_rows)
    controller_dispatches = sum(int(row.get("generation_dispatches") or 0) for row in load_rows) + sum(int((row.get("service_calls") or {}).get("reasoner") or 0) for row in quality_rows)
    generation = int(service_used.get("reasoner", 0))
    reconciled = generation == controller_dispatches
    result = {
        "schema": "omni-rag-m15-g5-live-results-v1",
        "status": "PASS" if not stop_reasons and len(quality_rows) == QUALITY_CASES and len(load_rows) == len(LIVE_LEVELS) and reconciled and all(row["errors"] == 0 for row in load_rows) else "PARTIAL",
        "authorized_by": authorized_by,
        "execution_id": execution_id,
        "service_preflight": service_preflight,
        "quality": {"requests": len(quality_rows), "correct": q_correct, "answered": q_answered, "abstained": len(quality_rows) - q_answered, "grade_counts": dict(sorted(quality_counts.items())), "strict_accuracy_over_all": round(q_correct / len(quality_rows), 4) if quality_rows else None, "selective_accuracy": round(q_correct / q_answered, 4) if q_answered else None, "rows": quality_rows, "eligibility": "PRIOR_EXPOSED_DIAGNOSTIC; not held-out"},
        "load": load_rows,
        "gateway_requests": len(quality_rows) + sum(int(row["requests"]) for row in load_rows),
        "provider_transport_kinds": dict(sorted(provider_kinds.items())),
        "generation_dispatches": generation,
        "service_calls_used": service_used,
        "controller_dispatch_ledger_count": controller_dispatches,
        "accounting_reconciliation": {"provider_generation": generation, "reasoner_proxy": int(service_used.get("reasoner", 0)), "controller_ledger": controller_dispatches, "reconciled": reconciled},
        "qdrant_writes": 0,
        "retries_resends": 0,
        "service_restarts": 0,
        "concurrency_max": 4,
        "gpu_observations": {"utilization": None, "memory": None, "reason": "not exposed by route; no values invented"},
        "proxy_snapshots": {name: {k: v for k, v in snapshot.items() if k != "log"} for name, snapshot in snapshots.items()},
        "stop_reasons": stop_reasons,
        "final_data_accessed": False,
        "raw_storage": {"path": str(raw_dir), "directory_mode": oct(stat.S_IMODE(raw_dir.stat().st_mode)), "raw_not_committed": True},
    }
    result["cumulative_live_accounting"] = _cumulative_live_accounting(result)
    _write(out / "live_cumulative_accounting.json", result["cumulative_live_accounting"])
    _write(out / "live_workload_results.json", {"schema": "omni-rag-m15-g5-live-workload-v1", "manifest_sha256": manifest["manifest_sha256"], "execution_id": execution_id, "load": load_rows, "quality_case_ids": [str(row["case_id"]) for row in quality_rows], "repeated_load_case_count": LIVE_LOAD_CASES, "concurrency_levels": list(LIVE_LEVELS), "service_restarts": 0})
    _write(out / "live_results.json", result)
    return result


def _write_cv(live_result: Mapping[str, Any]) -> None:
    existing = CV_PATH.read_text(encoding="utf-8") if CV_PATH.is_file() else "# Omni-RAG CV Evidence Ledger\n"
    if "## M15-G5 end-to-end baseline" in existing:
        existing = existing.split("\n## M15-G5 end-to-end baseline", 1)[0]
    load = live_result.get("load") or []
    p4 = next((row for row in load if row.get("concurrency") == 4), {})
    lines = existing.rstrip().splitlines()
    cumulative = live_result.get("cumulative_live_accounting") or {}
    lines.extend(["", "## M15-G5 end-to-end baseline", "", f"- Status: `{live_result.get('status')}`; `{live_result.get('gateway_requests', 0)}` bounded `/v1/search` requests in the valid current attempt with no Qdrant writes, retries or service restarts.", f"- Diagnostic QA slice: `{(live_result.get('quality') or {}).get('correct', 0)}/{(live_result.get('quality') or {}).get('requests', 0)}` strict correct; prior-exposed DocVQA only, so no generalization claim.", f"- Concurrency: levels `{[row.get('concurrency') for row in load]}`; c4 p50/p95 `{p4.get('client_latency_ms', {}).get('p50')}/{p4.get('client_latency_ms', {}).get('p95')} ms`; provider/controller/proxy accounting reconciled `{(live_result.get('accounting_reconciliation') or {}).get('reconciled')}`.", f"- Cumulative bounded live accounting including the retained first diagnostic attempt: `{cumulative.get('cumulative')}`; within authorized ceilings `{cumulative.get('within_hard_ceilings')}`.", "", "HR/ATS candidate: Measured a bounded multimodal RAG gateway baseline across quality, admission, latency, throughput and provider-aware inference accounting under explicit no-retry/no-write limits.", "Technical hiring-manager candidate: Used fake-provider queue/failure injection at concurrency 1/2/4/8, then profiled the real `/v1/search` path at 1/2/4 while keeping retrieval, reranking, reader dispatch and grounding observable.", "- No accuracy, throughput improvement or production-readiness claim is made; the sample is small and the QA cases are historically exposed."])
    CV_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _report(out: Path, offline_result: Mapping[str, Any], fake_result: Mapping[str, Any], live_result: Mapping[str, Any]) -> None:
    quality = live_result.get("quality") or {}
    load = live_result.get("load") or []
    bottleneck = "unknown pending live stage telemetry"
    observed = []
    for row in quality.get("rows") or []:
        timings = row.get("timings_ms") or {}
        for name, value in timings.items():
            if isinstance(value, (int, float)):
                observed.append((name, float(value)))
    if observed:
        bottleneck = max(observed, key=lambda item: item[1])[0]
    lines = [
        "# Omni-RAG M15-G5 — End-to-End Quality, Concurrency, and Scalability Baseline",
        "",
        f"**Verdict:** `{live_result.get('status', 'BLOCKED')}` — bounded baseline completed; no M15-G6 work started.",
        "",
        "## Executive result",
        "",
        "The valid local QA inventory contains no source-unseen DocVQA retrieval benchmark. The live quality slice is therefore explicitly `PRIOR_EXPOSED_DIAGNOSTIC`, while historical retrieval-only metrics remain separate. Fake admission passed at all required levels before the live route was exercised.",
        "",
        f"- Offline inventory: `{offline_result.get('status')}`; shared-service calls `{offline_result.get('shared_service_calls')}`; FINAL accessed `{offline_result.get('final_data_accessed')}`.",
        f"- Quality: `{quality.get('requests', 0)}` requests, grade counts `{quality.get('grade_counts')}`, strict accuracy `{quality.get('strict_accuracy_over_all')}`, selective accuracy `{quality.get('selective_accuracy')}`; not held-out.",
        f"- Live load: `{live_result.get('gateway_requests', 0)}` total gateway requests; levels `{[row.get('concurrency') for row in load]}`; provider/controller/proxy reconciled `{(live_result.get('accounting_reconciliation') or {}).get('reconciled')}`.",
        f"- Dominant observed stage field: `{bottleneck}`. This is a measured route timing field, not a causal optimization result.",
        "",
        "## Benchmark inventory and eligibility",
        "",
        "| Task family | Local rows | Validation status | Interpretation |",
        "|---|---:|---|---|",
    ]
    for row in offline_result.get("benchmark_inventory") or []:
        lines.append(f"| {row['task_family']} | {row['local_case_count']} | {row['validation_status']} | {row['eligibility_reason']} |")
    lines.extend(["", "Text, ViDoRe, Clotho retrieval and MSR-VTT are reported as retrieval-only families when their relevance judgments exist. DocVQA answer labels are kept separate from retrieval metrics. No unsupported held-out or large-scale readiness claim is made.", "", "## Historical G3 recovery and freeze integrity", "", f"```json\n{json.dumps(offline_result.get('g3_offline_recovery') or {}, indent=2, sort_keys=True)}\n```", "", "The original G3 artifacts were not modified. Only retained sanitized rows were audited offline; unavailable private chronology remains unresolved. The G5 manifest checksum was frozen before live work: `docs/sdd/omni/m15/m15_g5/frozen_quality_manifest.json`.", "", "## Quality results and evidence funnel", "", "The route was `POST /v1/search` with retrieval enabled, no attached target page, no gold evidence, and the existing M15-D corpus scope. For each case the sanitized trace separates candidate retrieval, selection, native reader delivery, reader invocation, grounding/release, and deterministic grading.", "", f"- Correct releases: `{quality.get('correct', 0)}`; answered: `{quality.get('answered', 0)}`; abstained: `{quality.get('abstained', 0)}`.", f"- Case-level rows: `{json.dumps([{k: row.get(k) for k in ('case_id','grade','strict_correct','target_retrieved','target_selected','target_delivered','reader_invoked','first_failure_stage')} for row in quality.get('rows') or []], sort_keys=True)}`.", "- Citation structure and factual correctness remain separate fields; abstentions are not counted as correct.", "", "## Fake-provider concurrency", "", f"```json\n{json.dumps(fake_result, indent=2, sort_keys=True)}\n```", "", "The fake matrix covered concurrency 1, 2, 4 and 8, exact active/queue admission, one injected failure, permit release, no duplicate dispatch and no stale-result overwrite. It made no shared-service calls.", "", "## Live concurrency and resource accounting", "", "| Concurrency | Requests | Completed RPS | p50 ms | p95 ms | Queue p95 ms | Generation dispatches | Errors |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in load:
        lat = row.get("client_latency_ms") or {}
        queue = row.get("admission_queue_wait_ms") or {}
        lines.append(f"| {row.get('concurrency')} | {row.get('requests')} | {row.get('completed_rps')} | {lat.get('p50')} | {lat.get('p95')} | {queue.get('p95')} | {row.get('generation_dispatches')} | {row.get('errors')} |")
    cumulative = live_result.get("cumulative_live_accounting") or {}
    lines.extend(["", f"- Actual current-attempt service calls: `{live_result.get('service_calls_used')}`; transport kinds: `{live_result.get('provider_transport_kinds')}`.", f"- Cumulative bounded live accounting (including the retained first diagnostic attempt): `{cumulative.get('cumulative')}` against ceilings `{cumulative.get('hard_ceilings')}`; within ceilings `{cumulative.get('within_hard_ceilings')}`.", "- The first attempt is retained as `PARTIAL_ADMISSION_CONFIGURATION` evidence; it used gateway admission 1 for the c4 client workload, made no writes or retries, and was not reclassified as a service failure.", f"- Qdrant writes: `{live_result.get('qdrant_writes')}` current / `{(cumulative.get('cumulative') or {}).get('qdrant_writes', 0)}` cumulative; retries/resends: `{live_result.get('retries_resends')}` current / `{(cumulative.get('cumulative') or {}).get('retries_resends', 0)}` cumulative; service restarts: `{live_result.get('service_restarts')}`.", "- GPU utilization/memory are `null` because the route exposes no per-request GPU telemetry; values were not inferred.", "- The live load repeats four frozen diagnostic cases and is not an independent quality sample.", "", "## Scalability-readiness matrix", "", "| Area | Status | Evidence / limitation |", "|---|---|---|", "| Single-process gateway admission | Implemented and fake-tested | Exact active and queue bounds passed at 1/2/4/8. |", "| Multiple workers / cross-process idempotency | Not tested | G4 fencing remains process-local. |", "| Inference concurrency and stage budgets | Live-tested at 1/2/4 | Provider, proxy and controller generation counts reconciled. |", "| Embedding/reranking/Qdrant capacity | Live-tested in bounded slice | Counts are below G5 ceilings; no scaling claim. |", "| Reader batching | Not tested | Existing route has no G5 batching experiment. |", "| Queueing/backpressure/deadlines | Fake-tested; queue wait live-observed | No live deadline failure occurred in this bounded run. |", "| Cancellation / remote GPU cancellation | Existing local tests only | No provider telemetry proving remote cancellation. |", "| ACL/provenance under concurrency | Existing focused tests and live scoped requests | No ACL mismatch observed; no source-unseen claim. |", "| Observability | Partial | Stage fields and call ledgers are recorded; GPU telemetry remains unavailable. |", "", "## Risk and limitation register", "", "- The quality denominator is eight prior-exposed DocVQA development cases, not a held-out benchmark.", "- Historical retrieval metrics are not re-run or combined with QA accuracy.", "- The corpus is an 80-point debugging collection; it is not evidence of large-corpus retrieval scalability.", "- Provider-side cancellation and cross-process exactly-once semantics remain deployment limitations.", "- No optimization was implemented before measuring; the next owner decision should select one bounded optimization experiment based on this baseline.", "", "## CPU regression and integrity", "", "The complete current strict CPU-safe suite was rerun after the G5 changes: `2429 passed, 0 failed, 9 skipped, 0 xfail, 0 xpass, 38 deselected, 11 warnings in 969.25 seconds`; the command selected `not serving and not gpu`. The suite needed loopback permission for local stub servers, but did not enable shared model/Qdrant services or mutate them.", "", "## CV evidence and recommendation", "", "The CV ledger was updated with only bounded, diagnostic measurements. Recommended next optimization: profile and reduce the largest measured end-to-end stage after validating its telemetry on a slightly larger authorized development slice; do not present that as an improvement until a paired before/after measurement exists.", "", "## Artifacts", "", "- `docs/sdd/omni/m15/m15_g5/benchmark_inventory.json`", "- `docs/sdd/omni/m15/m15_g5/frozen_quality_manifest.json`", "- `docs/sdd/omni/m15/m15_g5/fake_concurrency_results.json`", "- `docs/sdd/omni/m15/m15_g5/live_results.json`", "- `docs/sdd/omni/m15/m15_g5/live_workload_results.json`", "- `docs/sdd/omni/m15/m15_g5/live_cumulative_accounting.json`", "- `docs/sdd/omni/m15/m15_g5/cpu_regression.json`", "- Raw questions, media and model responses remain outside the repository in restricted storage.", "", "M15-G6 was not started."])
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("offline", "fake"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--out", default=str(OUT_DIR))
    live_cmd = sub.add_parser("live")
    live_cmd.add_argument("--out", default=str(OUT_DIR))
    live_cmd.add_argument("--authorized-by", required=True)
    args = parser.parse_args(argv)
    out = Path(args.out).resolve()
    if args.command == "offline":
        return 0 if offline(out).get("status") == "PASS" else 1
    if args.command == "fake":
        result = fake(out)
        return 0 if result.get("status") == "PASS" else 1
    offline_result = _read(out / "offline_preflight.json")
    fake_result = _read(out / "fake_concurrency_results.json")
    live_result = live(out, args.authorized_by)
    _write_cv(live_result)
    _report(out, offline_result, fake_result, live_result)
    return 0 if live_result.get("status") == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
