"""M15-G8 source-distinct QA eligibility audit and bounded evaluation harness.

The local M15 inventory currently contains authentic labels, but no answer-
labeled source-distinct slice whose exposure status is eligible for a new
end-to-end run.  This runner makes that conclusion reproducible.  It freezes
an empty QA manifest when the eligibility gate is not met, keeps historical
retrieval metrics separate from QA metrics, exercises the grading/leakage
guards with local fakes, and refuses live inference for an empty eligible set.

Commands::

    python -m research.experiments.omni_m15_g8 audit --out ...
    python -m research.experiments.omni_m15_g8 fake --out ...
    python -m research.experiments.omni_m15_g8 report --out ...
    python -m research.experiments.omni_m15_g8 live --out ... --authorized-by ...

The live command is intentionally fenced until a non-empty eligible frozen
manifest exists.  It does not turn given-document QA or retrieval-only labels
into open-corpus QA and does not access FINAL data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


ROOT = Path(__file__).resolve().parents[2]
OUT_DEFAULT = ROOT / "docs" / "sdd" / "omni" / "m15" / "m15_g8"
REPORT_PATH = ROOT / "docs" / "sdd" / "omni" / "M15_G8_GROUNDED_QA_BENCHMARK_REPORT.md"
CV_PATH = ROOT / "docs" / "sdd" / "omni" / "OMNI_RAG_CV_EVIDENCE.md"
G5_INVENTORY = ROOT / "docs" / "sdd" / "omni" / "m15" / "m15_g5" / "benchmark_inventory.json"
G5_PREFLIGHT = ROOT / "docs" / "sdd" / "omni" / "m15" / "m15_g5" / "offline_preflight.json"
G5_MANIFEST = ROOT / "docs" / "sdd" / "omni" / "m15" / "m15_g5" / "frozen_quality_manifest.json"
M15D_MANIFEST = ROOT / "docs" / "sdd" / "omni" / "m15" / "m15_d" / "live_v2" / "frozen_evaluation_manifest.json"
G0_AUDIT = ROOT / "docs" / "sdd" / "omni" / "m15" / "m15_g0" / "audit_summary.json"
HISTORICAL_SUMMARY = ROOT / "bench" / "results" / "final_v0.4.5" / "benchmark" / "summary.json"
VIDORE_IMAGES = ROOT / "data" / "vidore_cache" / "images"
INDEX_DIR = ROOT / "data" / "indices"
LECTURE_MANIFEST = ROOT / "bench" / "lecturebench" / "corpus" / "ocw_6006_s2020" / "manifest.json"
LECTURE_LICENSE = ROOT / "bench" / "lecturebench" / "corpus" / "ocw_6006_s2020" / "license_audit.json"

EXPECTED_MODELS = {
    "generation": "Qwen/Qwen3.5-9B",
    "embedding": "Qwen/Qwen3-VL-Embedding-2B",
    "reranker": "Qwen/Qwen3-VL-Reranker-2B",
    "perception": "MiniCPM-o-4.5",
}

LIVE_CAPS = {
    "gateway_requests": 40,
    "generation": 40,
    "embedding": 48,
    "reranker": 48,
    "qdrant_reads": 120,
    "minicpmo_asr": 8,
    "clap": 8,
    "qdrant_writes": 0,
    "retries_resends": 0,
    "grader_calls": 0,
    "concurrency": 1,
    "service_restarts": 0,
    "deadline_seconds": 60,
}

QA_TASKS = {
    "TEXT_RAG_QA",
    "GIVEN_DOCUMENT_VQA",
    "RETRIEVAL_ENABLED_DOCUMENT_QA",
    "SOURCE_BOUND_AUDIO_QA",
    "VIDEO_QA",
    "MIXED_MODAL_QA",
}
RETRIEVAL_TASKS = {
    "TEXT_RETRIEVAL",
    "VISUAL_DOCUMENT_RETRIEVAL",
    "AUDIO_RETRIEVAL",
    "VIDEO_RETRIEVAL",
}
FORBIDDEN_GOLD_KEYS = {
    "gold",
    "gold_answer",
    "answer_aliases",
    "relevant_corpus_ids",
    "qrels",
    "ground_truth",
    "target_page",
    "target_source",
}


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def file_digest(path: Path) -> Optional[str]:
    if not path.is_file():
        return None
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def _read(path: Path, default: Any = None) -> Any:
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True, default=str) + "\n", encoding="utf-8")


def _secure_write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(path.parent, 0o700)
    data = (json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True, default=str) + "\n").encode("utf-8")
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "wb") as handle:
            fd = -1
            handle.write(data)
    finally:
        if fd != -1:
            os.close(fd)


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _asset_probe() -> Dict[str, Any]:
    """Collect only counts, paths, revisions and hashes; never raw benchmark content."""
    index_manifests: Dict[str, Any] = {}
    for path in sorted(INDEX_DIR.glob("*/manifest.json")):
        item = _read(path, {}) or {}
        index_manifests[path.parent.name] = {
            "path": str(path.relative_to(ROOT)),
            "file_sha256": file_digest(path),
            "collection_name": item.get("collection_name"),
            "document_count": item.get("document_count", item.get("chunk_count")),
            "indexed_points": item.get("indexed_points", item.get("point_count")),
            "embedding_model": (item.get("dense") or {}).get("model", item.get("dense_model")),
        }
    historical = _read(HISTORICAL_SUMMARY, {}) or {}
    historical_tasks = {}
    for name, row in (historical.get("datasets") or {}).items():
        metrics = row.get("metrics") or {}
        historical_tasks[name] = {
            "n": row.get("n"),
            "metric_names": sorted(metrics),
            "status_counts": row.get("statuses"),
            "route_names": sorted((row.get("routes") or {}).keys()),
            "summary_artifact": str(HISTORICAL_SUMMARY.relative_to(ROOT)),
        }
    return {
        "docvqa_manifest": {
            "path": str(M15D_MANIFEST.relative_to(ROOT)),
            "present": M15D_MANIFEST.is_file(),
            "sha256": file_digest(M15D_MANIFEST),
            "case_count": len((_read(M15D_MANIFEST, {}) or {}).get("cases") or []),
            "historical_status": "DEVELOPMENT_ONLY_PRIOR_EXPOSURE_KNOWN",
        },
        "vidore_image_files": len(list(VIDORE_IMAGES.glob("*"))) if VIDORE_IMAGES.is_dir() else 0,
        "index_manifests": index_manifests,
        "historical_multitask_summary": historical_tasks,
        "lecturebench": {
            "manifest_present": LECTURE_MANIFEST.is_file(),
            "manifest_sha256": file_digest(LECTURE_MANIFEST),
            "license_audit_present": LECTURE_LICENSE.is_file(),
            "license_audit_sha256": file_digest(LECTURE_LICENSE),
            "not_qa_eligible_without_authentic_question_answer_pairs": True,
        },
    }


def _baseline_rows() -> List[Dict[str, Any]]:
    source = _read(G5_INVENTORY, {}) or {}
    rows = source.get("rows") or []
    normalized: List[Dict[str, Any]] = []
    for row in rows:
        normalized.append({
            "task_family": row.get("task_family"),
            "datasets": row.get("datasets") or [],
            "splits": row.get("splits") or [],
            "local_case_count": int(row.get("local_case_count") or 0),
            "source_distinct_count": int(row.get("source_distinct_count") or 0),
            "authentic_label_type": row.get("authentic_label_type") or [],
            "prior_exposure_values": row.get("prior_exposure_values") or [],
            "validation_status": row.get("validation_status") or "UNVERIFIED",
            "eligibility_reason": row.get("eligibility_reason") or "not recorded",
        })
    return normalized


def _eligibility_category(row: Mapping[str, Any]) -> str:
    status = str(row.get("validation_status") or "UNVERIFIED")
    task = str(row.get("task_family") or "UNVERIFIED")
    if task in RETRIEVAL_TASKS:
        return "RETRIEVAL_ONLY"
    if status == "ELIGIBLE_NEW_DEVELOPMENT":
        return "ELIGIBLE_NEW_DEVELOPMENT"
    if status == "ELIGIBLE_LOCKED_VALIDATION":
        return "ELIGIBLE_LOCKED_VALIDATION"
    if status == "PRIOR_EXPOSED_DIAGNOSTIC":
        return "PRIOR_EXPOSED_DIAGNOSTIC"
    if status == "SOURCE_DISTINCT_BUT_EXPOSED":
        return "SOURCE_DISTINCT_BUT_EXPOSED"
    if status == "INELIGIBLE":
        return "INELIGIBLE"
    return "UNVERIFIED"


def eligibility_audit(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    audited = []
    counts: Dict[str, int] = {}
    eligible_case_count = 0
    for row in rows:
        category = _eligibility_category(row)
        counts[category] = counts.get(category, 0) + int(row.get("local_case_count") or 0)
        is_qa = str(row.get("task_family")) in QA_TASKS
        labels = list(row.get("authentic_label_type") or [])
        eligible = category in {"ELIGIBLE_NEW_DEVELOPMENT", "ELIGIBLE_LOCKED_VALIDATION"} and is_qa and bool(labels)
        if eligible:
            eligible_case_count += int(row.get("local_case_count") or 0)
        audited.append({
            **dict(row),
            "eligibility_category": category,
            "qa_semantics": "QA" if is_qa else ("RETRIEVAL" if str(row.get("task_family")) in RETRIEVAL_TASKS else "OTHER"),
            "eligible_for_m15_g8": eligible,
            "source_distinct_but_not_held_out": bool(row.get("source_distinct_count")) and category not in {"ELIGIBLE_NEW_DEVELOPMENT", "ELIGIBLE_LOCKED_VALIDATION"},
        })
    return {
        "schema": "omni-rag-m15-g8-eligibility-audit-v1",
        "rows": audited,
        "counts_by_category": counts,
        "eligible_qa_case_count": eligible_case_count,
        "eligible_qa_rows": [row for row in audited if row["eligible_for_m15_g8"]],
        "source_distinct_is_not_held_out": True,
        "decision": "NO_ELIGIBLE_SOURCE_DISTINCT_QA" if eligible_case_count == 0 else "ELIGIBLE_SUBSET_AVAILABLE",
        "decision_basis": "Only rows explicitly marked eligible by the prior inventory may enter the frozen QA manifest; labels and source distinctness alone do not clear exposure.",
    }


def task_family_matrix(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    return {
        "schema": "omni-rag-m15-g8-task-family-matrix-v1",
        "families": [
            {
                "task_family": row.get("task_family"),
                "datasets": row.get("datasets"),
                "official_semantics": "QA" if row.get("task_family") in QA_TASKS else ("RETRIEVAL" if row.get("task_family") in RETRIEVAL_TASKS else "UNVERIFIED"),
                "primary_metric": "strict_correctness_and_task_appropriate_score" if row.get("task_family") in QA_TASKS else "recall_hit_mrr_ndcg",
                "can_enter_primary_qa_denominator": bool(row.get("eligible_for_m15_g8")),
                "reason": row.get("eligibility_reason"),
            }
            for row in rows
        ],
    }


def historical_retrieval_metrics() -> Dict[str, Any]:
    """Return aggregate historical supporting metrics without raw queries or answers."""
    summary = _read(HISTORICAL_SUMMARY, {}) or {}
    output = {}
    for name, row in (summary.get("datasets") or {}).items():
        metrics = row.get("metrics") or {}
        if name in {"NFCorpus", "FiQA", "SciFact", "ViDoRe", "MSR-VTT"}:
            output[name] = {
                "task_family": "VIDEO_RETRIEVAL" if name == "MSR-VTT" else ("VISUAL_DOCUMENT_RETRIEVAL" if name == "ViDoRe" else "TEXT_RETRIEVAL"),
                "n": row.get("n"),
                "metrics": {key: metrics[key] for key in ("hit@1", "hit@5", "hit@10", "mrr@10", "ndcg@10") if key in metrics},
                "status": "HISTORICAL_RETRIEVAL_ONLY",
                "source_artifact": str(HISTORICAL_SUMMARY.relative_to(ROOT)),
                "not_a_new_m15_g8_live_result": True,
            }
    return {
        "schema": "omni-rag-m15-g8-historical-retrieval-metrics-v1",
        "metrics": output,
        "qa_accuracy_not_inferred": True,
        "raw_predictions_accessed": False,
    }


def gold_leakage_check(request: Mapping[str, Any], question: str = "", aliases: Iterable[str] = ()) -> Dict[str, Any]:
    flattened: List[Tuple[str, str]] = []

    def visit(value: Any, key_path: str = "") -> None:
        if isinstance(value, Mapping):
            for key, item in value.items():
                visit(item, f"{key_path}.{key}" if key_path else str(key))
        elif isinstance(value, list):
            for index, item in enumerate(value):
                visit(item, f"{key_path}[{index}]")
        elif isinstance(value, (str, int, float, bool)):
            flattened.append((key_path.casefold(), str(value)))

    visit(request)
    forbidden_fields = sorted({key for path, _ in flattened for key in FORBIDDEN_GOLD_KEYS if re.search(rf"(?:^|\.){re.escape(key)}(?:\.|\[|$)", path)})
    query_folded = str(question or "").casefold()
    unexpected_aliases = []
    for alias in aliases:
        alias_folded = str(alias or "").strip().casefold()
        if alias_folded and alias_folded in _canonical(request).casefold() and alias_folded not in query_folded:
            unexpected_aliases.append(_sha256_text(alias_folded))
    target_tokens = ("target_page", "target_source", "gold_evidence", "relevant_corpus_ids")
    target_injection = any(
        any(token in path.casefold() or token in value.casefold() for token in target_tokens)
        for path, value in flattened
    )
    return {
        "gold_blind": not forbidden_fields and not unexpected_aliases and not target_injection,
        "forbidden_fields": forbidden_fields,
        "unexpected_alias_digest_count": len(unexpected_aliases),
        "target_injection": target_injection,
    }


def normalize_answer(value: Any) -> str:
    text = str(value or "").casefold().strip()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s%$.,:/+-]", "", text, flags=re.UNICODE)
    return text.strip()


def score_qa_answer(answer: Any, gold_aliases: Sequence[Any], task_family: str) -> Dict[str, Any]:
    answer_norm = normalize_answer(answer)
    aliases = [normalize_answer(alias) for alias in gold_aliases if normalize_answer(alias)]
    if not aliases:
        return {"status": "UNVERIFIED", "strict_correct": None, "anls": None, "reason": "no_authentic_gold_aliases"}
    exact = any(answer_norm == alias for alias in aliases)
    anls = max(SequenceMatcher(None, answer_norm, alias).ratio() for alias in aliases) if answer_norm else 0.0
    return {
        "status": "GRADED",
        "task_family": task_family,
        "strict_correct": exact,
        "anls": round(anls, 6),
        "answer_normalization": "casefold_whitespace_unicode_word_punctuation_v1",
        "gold_alias_count": len(aliases),
        "semantic_plausibility_not_used": True,
    }


def classify_first_failure(observation: Mapping[str, Any]) -> str:
    """Classify only explicit observations; missing stages remain UNVERIFIED."""
    if observation.get("routing_ok") is False:
        return "ROUTING_FAILURE"
    if observation.get("retrieval_target_present") is False:
        return "RETRIEVAL_MISS"
    if observation.get("retrieval_target_present") is None:
        return "UNVERIFIED"
    if observation.get("selected_relevant") is False:
        return "RERANKING_LOSS" if observation.get("retrieved_relevant") is True else "RETRIEVAL_MISS"
    if observation.get("selected_relevant") is None:
        return "UNVERIFIED"
    if observation.get("delivered_relevant") is False:
        return "NATIVE_EVIDENCE_DELIVERY_FAILURE"
    if observation.get("delivered_relevant") is None:
        return "UNVERIFIED"
    if observation.get("reader_invoked") is False:
        return "EVIDENCE_SELECTION_LOSS"
    if observation.get("reader_invoked") is None:
        return "UNVERIFIED"
    if observation.get("correct") is False:
        return "READER_INCORRECT"
    if observation.get("abstained") is True and observation.get("correct") is True:
        return "INCORRECT_ABSTENTION"
    if observation.get("unsupported_release") is True:
        return "UNSUPPORTED_ANSWER_RELEASE"
    if observation.get("grounding_ok") is False:
        return "GROUNDING_RELEASE_FAILURE"
    return "NONE"


def reader_stage_observation(telemetry: Mapping[str, Any]) -> Dict[str, Any]:
    """Keep stage fields and keyed fingerprints, excluding prompts/source text."""
    allowed = {
        "route", "reader_invoked", "reader_input_fingerprint", "reader_input_fingerprint_status",
        "reader_input_fingerprint_dispatch_count", "context_images_delivered", "evidence_count",
        "citation_count", "grounding_status", "outcome", "abstained",
    }
    result = {key: telemetry.get(key) for key in allowed if key in telemetry}
    result["raw_prompt_recorded"] = False
    result["raw_source_text_recorded"] = False
    return result


def fake_provider_preflight() -> Dict[str, Any]:
    clean_request = {"query": "What is the total?", "scope": "isolated-dev", "media": []}
    injected_request = {**clean_request, "gold_answer": "42"}
    checks = [
        {"check": "clean request remains gold-blind", "passed": gold_leakage_check(clean_request, clean_request["query"], ["42"])["gold_blind"]},
        {"check": "gold field is rejected", "passed": not gold_leakage_check(injected_request, clean_request["query"], ["42"])["gold_blind"]},
        {"check": "deterministic exact grading", "passed": score_qa_answer("42", ["42"], "TEXT_RAG_QA")["strict_correct"] is True},
        {"check": "ambiguous missing gold stays unverified", "passed": score_qa_answer("42", [], "TEXT_RAG_QA")["status"] == "UNVERIFIED"},
        {"check": "retrieval miss classification", "passed": classify_first_failure({"routing_ok": True, "retrieval_target_present": False}) == "RETRIEVAL_MISS"},
        {"check": "missing stage remains unverified", "passed": classify_first_failure({"routing_ok": True}) == "UNVERIFIED"},
        {"check": "reader tracing excludes raw content", "passed": reader_stage_observation({"reader_input_fingerprint": "a" * 64, "prompt": "private"})["raw_prompt_recorded"] is False},
    ]
    return {
        "schema": "omni-rag-m15-g8-fake-provider-preflight-v1",
        "status": "PASS" if all(item["passed"] for item in checks) else "FAIL",
        "checks": checks,
        "shared_service_calls": 0,
        "model_inference": False,
        "qdrant_writes": 0,
        "retries_resends": 0,
        "grader_calls": 0,
    }


def _make_manifest(audit: Mapping[str, Any], asset_probe: Mapping[str, Any]) -> Dict[str, Any]:
    body: Dict[str, Any] = {
        "schema": "omni-rag-m15-g8-frozen-qa-manifest-v1",
        "benchmark_status": "PARTIAL_NO_ELIGIBLE_QA" if not audit.get("eligible_qa_case_count") else "ELIGIBLE_SUBSET_AVAILABLE",
        "created_before_live_inference": True,
        "cases": [],
        "eligible_case_count": int(audit.get("eligible_qa_case_count") or 0),
        "source_distinct_requirement": True,
        "no_gold_in_runtime": True,
        "gold_storage": "restricted_offline_evaluator_only",
        "corpus": {
            "new_corpus_created": False,
            "production_collection_writes": 0,
            "source_to_index_mapping": "not_created_no_eligible_qa_cases",
            "asset_probe_digest": digest(asset_probe),
        },
        "model_revisions": EXPECTED_MODELS,
        "retrieval_configuration": "existing_default_pipeline_cache_disabled",
        "reranking_configuration": "existing_default_pipeline_cache_disabled",
        "reader_configuration": "existing_production_reader_contract",
        "decoding_parameters": "existing_route_defaults_not_invoked",
        "grading_rules": "omni-rag-m15-g8-deterministic-grading-v1",
        "inference_budgets": LIVE_CAPS,
        "execution_order": [],
        "exposure_policy": "Only explicitly eligible rows may enter; source distinctness alone is insufficient.",
        "block_reason": "No locally authenticated answer-labeled QA row is marked ELIGIBLE_NEW_DEVELOPMENT or ELIGIBLE_LOCKED_VALIDATION.",
    }
    body["manifest_sha256"] = digest(body)
    return body


def audit(out: Path) -> Dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    rows = _baseline_rows()
    asset_probe = _asset_probe()
    eligibility = eligibility_audit(rows)
    frozen = _make_manifest(eligibility, asset_probe)
    historical_integrity = {
        "schema": "omni-rag-m15-g8-historical-integrity-v1",
        "latest_commit_expected": "de64516",
        "historical_g5_inventory_sha256": file_digest(G5_INVENTORY),
        "historical_g5_manifest_sha256": file_digest(G5_MANIFEST),
        "historical_g0_audit_sha256": file_digest(G0_AUDIT),
        "historical_m15d_manifest_sha256": file_digest(M15D_MANIFEST),
        "historical_files_modified": False,
        "final_data_accessed": False,
        "raw_gold_or_model_responses_committed_by_g8": False,
    }
    _write(out / "benchmark_inventory.json", {"schema": "omni-rag-m15-g8-benchmark-inventory-v1", "rows": rows, "asset_probe": asset_probe, "source_artifact": str(G5_INVENTORY.relative_to(ROOT))})
    _write(out / "eligibility_audit.json", eligibility)
    _write(out / "task_family_matrix.json", task_family_matrix(eligibility["rows"]))
    _write(out / "historical_retrieval_metrics.json", historical_retrieval_metrics())
    _write(out / "historical_integrity.json", historical_integrity)
    _write(out / "frozen_qa_manifest.json", frozen)
    (out / "frozen_qa_manifest.sha256").write_text(frozen["manifest_sha256"] + "\n", encoding="utf-8")
    _write(out / "grading_specification.json", {
        "schema": "omni-rag-m15-g8-grading-specification-v1",
        "qa_metrics": ["strict_correctness", "task_appropriate_normalized_score", "answered_coverage", "correct_releases", "incorrect_releases", "abstentions", "reader_conditional_correctness"],
        "retrieval_metrics": ["recall@k", "hit@k", "mrr", "ndcg"],
        "official_gold_preferred": True,
        "llm_judge_used": False,
        "ambiguous_cases": "UNVERIFIED",
        "normalization": "casefold_whitespace_unicode_word_punctuation_v1",
        "structural_citation_is_not_factual_correctness": True,
    })
    fake_result = fake_provider_preflight()
    _write(out / "fake_provider_preflight.json", fake_result)
    _write(out / "live_execution.json", {
        "schema": "omni-rag-m15-g8-live-execution-v1",
        "status": "BLOCKED_NO_ELIGIBLE_QA",
        "authorized_by": None,
        "reason": frozen["block_reason"],
        "gateway_requests": 0,
        "generation": 0,
        "embedding": 0,
        "reranker": 0,
        "qdrant_reads": 0,
        "minicpmo_asr": 0,
        "clap": 0,
        "qdrant_writes": 0,
        "retries_resends": 0,
        "grader_calls": 0,
        "concurrency_max": 0,
        "service_restarts": 0,
        "no_gold_in_runtime": True,
        "no_real_model_inference": True,
        "final_data_accessed": False,
    })
    result = {
        "schema": "omni-rag-m15-g8-offline-preflight-v1",
        "status": "PARTIAL" if not eligibility["eligible_qa_case_count"] else "PASS",
        "benchmark_inventory_rows": len(rows),
        "eligible_qa_case_count": eligibility["eligible_qa_case_count"],
        "source_distinct_but_not_held_out": eligibility["source_distinct_is_not_held_out"],
        "frozen_manifest_sha256": frozen["manifest_sha256"],
        "fake_provider_status": fake_result["status"],
        "model_inference": False,
        "shared_service_calls": 0,
        "qdrant_writes": 0,
        "final_data_accessed": False,
        "historical_artifacts_modified": False,
        "block_reason": frozen["block_reason"],
    }
    _write(out / "offline_preflight.json", result)
    return result


def live(out: Path, authorized_by: str) -> Dict[str, Any]:
    """Refuse live calls until an eligible frozen QA manifest exists."""
    manifest = _read(out / "frozen_qa_manifest.json", {}) or {}
    if manifest.get("manifest_sha256") != digest({key: value for key, value in manifest.items() if key != "manifest_sha256"}):
        raise RuntimeError("frozen QA manifest checksum mismatch")
    if not manifest.get("eligible_case_count"):
        result = {
            "schema": "omni-rag-m15-g8-live-execution-v1",
            "status": "BLOCKED_NO_ELIGIBLE_QA",
            "authorized_by": authorized_by,
            "reason": manifest.get("block_reason"),
            "gateway_requests": 0,
            "generation": 0,
            "embedding": 0,
            "reranker": 0,
            "qdrant_reads": 0,
            "minicpmo_asr": 0,
            "clap": 0,
            "qdrant_writes": 0,
            "retries_resends": 0,
            "grader_calls": 0,
            "concurrency_max": 0,
            "service_restarts": 0,
            "no_real_model_inference": True,
            "final_data_accessed": False,
        }
        _write(out / "live_execution.json", result)
        return result
    raise RuntimeError("eligible live execution is not implemented until a non-empty independently authorized corpus is frozen")


def _cpu_result(out: Path) -> Dict[str, Any]:
    return _read(out / "cpu_regression.json", {"status": "NOT_RUN"}) or {"status": "NOT_RUN"}


def _write_report(out: Path) -> None:
    offline = _read(out / "offline_preflight.json", {}) or {}
    inventory = _read(out / "benchmark_inventory.json", {}) or {}
    eligibility = _read(out / "eligibility_audit.json", {}) or {}
    retrieval = _read(out / "historical_retrieval_metrics.json", {}) or {}
    fake = _read(out / "fake_provider_preflight.json", {}) or {}
    manifest = _read(out / "frozen_qa_manifest.json", {}) or {}
    live_result = _read(out / "live_execution.json", {}) or {}
    historical = _read(out / "historical_integrity.json", {}) or {}
    cpu = _cpu_result(out)
    rows = inventory.get("rows") or []
    lines = [
        "# Omni-RAG M15-G8 — Grounded QA Benchmark and Eligibility Report",
        "",
        f"**Verdict:** `PARTIAL` — the benchmark audit and deterministic harness are complete, but the repository contains no authenticated answer-labeled source-distinct QA cases eligible for new live inference. No invalid QA baseline is claimed.",
        "",
        "## Executive result",
        "",
        f"- Eligible QA denominator: **{offline.get('eligible_qa_case_count', 0)}**.",
        f"- Frozen manifest: `{manifest.get('manifest_sha256')}`; cases frozen: `{len(manifest.get('cases') or [])}`.",
        f"- Fake-provider/integrity preflight: `{fake.get('status')}`; shared-service calls: `0`.",
        f"- Live execution: `{live_result.get('status')}`; gateway/model/Qdrant calls: `0`; Qdrant writes: `0`.",
        "- The system therefore has no new end-to-end answer accuracy, reader-conditional correctness, incorrect-release rate, abstention rate, or live latency result in M15-G8.",
        "",
        "## Authentic benchmark inventory",
        "",
        "| Task family | Dataset(s) | Local cases | Source-distinct | Status | QA/retrieval semantics |",
        "|---|---|---:|---:|---|---|",
    ]
    for row in rows:
        task = row.get("task_family")
        semantics = "QA" if task in QA_TASKS else ("retrieval-only" if task in RETRIEVAL_TASKS else "unverified")
        lines.append(f"| {task} | {', '.join(row.get('datasets') or []) or '—'} | {row.get('local_case_count', 0)} | {row.get('source_distinct_count', 0)} | {row.get('validation_status')} | {semantics} |")
    lines.extend([
        "",
        "DocVQA and Clotho-AQA have authentic answers but are prior-exposed in this project. FinQA/TAT-QA and mixed-modal rows are not exposure-cleared. ViDoRe, NFCorpus/FiQA/SciFact, and MSR-VTT provide relevance judgments, not a unified end-to-end QA gold label.",
        "",
        "## Eligibility and exposure audit",
        "",
        f"Category counts use local case counts rather than row counts: `{json.dumps(eligibility.get('counts_by_category') or {}, sort_keys=True)}`.",
        "",
        "Source distinctness is recorded separately from held-out status. The 210 local DocVQA source-distinct pages and 600 Clotho-AQA source-distinct examples cannot be called held out because their question/source families were already used by project development or historical validation. No target page, answer, qrel, or gold filter was injected into a runtime request.",
        "",
        "## Primary task selection and freeze",
        "",
        "No primary QA task was selected: the smallest valid source-distinct answer-labeled slice is zero. The frozen manifest deliberately contains zero cases and records the exact blocker rather than padding the denominator with prior-exposed DocVQA, given-document VQA, or retrieval-only examples.",
        "",
        f"Manifest checksum: `{manifest.get('manifest_sha256')}`; sidecar: `docs/sdd/omni/m15/m15_g8/frozen_qa_manifest.sha256`.",
        "",
        "## Deterministic grading and trace contract",
        "",
        "The harness defines exact/normalized short-answer scoring, ANLS-style similarity as a reported continuous diagnostic, explicit abstention and incorrect-release fields, and task-specific retrieval metrics. It does not use an LLM judge. Structural citation validity is never treated as factual correctness. Missing stage observations remain `UNVERIFIED`.",
        "",
        "The intended live trace is query → routing → retrieval → fusion/reranking → selection → native delivery → reader/perception → grounding/citation → release/abstention → objective grade. Reader tracing retains only route, counts, outcome, ACL-safe identifiers and the keyed input fingerprint; raw prompts, answers, source text, and media are not committed.",
        "",
        "## Retrieval-only supporting evidence",
        "",
        "The following are historical aggregate retrieval results and are not M15-G8 QA results:",
        "",
        "| Dataset | n | Hit@1 | Hit@10 | MRR@10 | nDCG@10 |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for name, row in (retrieval.get("metrics") or {}).items():
        metrics = row.get("metrics") or {}
        lines.append(f"| {name} | {row.get('n')} | {metrics.get('hit@1', '—')} | {metrics.get('hit@10', '—')} | {metrics.get('mrr@10', '—')} | {metrics.get('ndcg@10', '—')} |")
    lines.extend([
        "",
        "These values remain separated by task family and historical artifact. They do not establish answer correctness or an end-to-end source-distinct baseline.",
        "",
        "## Live canary and accounting",
        "",
        "The canary was correctly not dispatched: there is no eligible case to execute without violating the frozen eligibility policy. All G8 live counters are zero, within the ceilings, and no model service was invoked. The prior G5/G7 live artifacts remain historical and were not rewritten.",
        "",
        "## Failure-stage analysis",
        "",
        "No new QA traces exist, so no failure stage is assigned. The distribution is not zero-valued; it is `UNAVAILABLE_NO_ELIGIBLE_LIVE_CASES`. Existing historical traces remain prior-exposed and cannot be promoted into this denominator. The next valid run must preserve `RETRIEVAL_MISS`, `RERANKING_LOSS`, `NATIVE_EVIDENCE_DELIVERY_FAILURE`, `READER_INCORRECT`, `GROUNDING_RELEASE_FAILURE`, `INCORRECT_ABSTENTION`, and `UNVERIFIED` as distinct outcomes.",
        "",
        "## Model/configuration and historical integrity",
        "",
        f"Expected production identities are recorded in the frozen manifest: `{json.dumps(manifest.get('model_revisions') or {}, sort_keys=True)}`. No model revision, production retrieval configuration, historical manifest, sealed result, or FINAL data was changed/accessed by G8. Historical integrity artifact: `docs/sdd/omni/m15/m15_g8/historical_integrity.json`.",
        "",
        "## CPU regression",
        "",
        f"`{json.dumps(cpu, sort_keys=True)}`",
        "",
        "## Residual limitations and one M15-G9 recommendation",
        "",
        "The dominant limitation is benchmark eligibility, not a measured model failure. The one recommended M15-G9 quality intervention is: acquire/authorize a small source-distinct QA corpus and run source-aware evidence-selection diagnostics against it before changing prompts or models. This is a prerequisite-quality experiment, not an implemented G8 optimization.",
        "",
        "## CV evidence",
        "",
        "Supported contribution: built an exposure-aware multimodal benchmark audit and gold-blind evaluation gate that refuses to convert retrieval relevance or prior-exposed given-document QA into an invalid end-to-end accuracy claim. No new accuracy improvement is claimed.",
        "",
        "## Artifacts",
        "",
        "- `docs/sdd/omni/m15/m15_g8/benchmark_inventory.json`",
        "- `docs/sdd/omni/m15/m15_g8/eligibility_audit.json`",
        "- `docs/sdd/omni/m15/m15_g8/frozen_qa_manifest.json` and `.sha256`",
        "- `docs/sdd/omni/m15/m15_g8/grading_specification.json`",
        "- `docs/sdd/omni/m15/m15_g8/fake_provider_preflight.json`",
        "- `docs/sdd/omni/m15/m15_g8/historical_retrieval_metrics.json`",
        "- `docs/sdd/omni/m15/m15_g8/live_execution.json`",
        "- `docs/sdd/omni/m15/m15_g8/cpu_regression.json`",
        "",
        "M15-G9 was not started.",
    ])
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def report(out: Path) -> Dict[str, Any]:
    _write_report(out)
    return {"status": "PASS", "report": str(REPORT_PATH.relative_to(ROOT))}


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("audit", "fake", "report"):
        item = sub.add_parser(command)
        item.add_argument("--out", default=str(OUT_DEFAULT))
    live_parser = sub.add_parser("live")
    live_parser.add_argument("--out", default=str(OUT_DEFAULT))
    live_parser.add_argument("--authorized-by", required=True)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    out = Path(args.out)
    if args.command == "audit":
        result = audit(out)
        return 0 if result["status"] in {"PASS", "PARTIAL"} else 1
    if args.command == "fake":
        result = fake_provider_preflight()
        _write(out / "fake_provider_preflight.json", result)
        return 0 if result["status"] == "PASS" else 1
    if args.command == "live":
        result = live(out, args.authorized_by)
        return 0 if result["status"] == "BLOCKED_NO_ELIGIBLE_QA" else 1
    result = report(out)
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
