#!/usr/bin/env python3
"""M16-T offline cross-source evidence-set selection audit.

This script replays only the persisted M16-S fused/reranked identities and
label-free corpus metadata.  Gold support is loaded into evaluator-only
metrics after selection; it is never passed to the selector.  No gateway,
Qdrant or model service is contacted.
"""

from __future__ import annotations

try:
    from scripts._paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
except ImportError:
    from _paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
import argparse
import hashlib
import json
import math
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.gateway.evidence_selectors import select_cross_source


ROOT = project_root(repo_root(__file__))
M16S_ROOT = ROOT / "evaluation-data" / "m16s"
DEFAULT_M16S_FROZEN = M16S_ROOT / "frozen_v1"
DEFAULT_M16S_LIVE = M16S_ROOT / "live_acceptance_v1"
DEFAULT_OUTPUT = ROOT / "evaluation-data" / "m16t" / "offline_v1"
SCHEMA = "omni-rag-m16t-offline-selection-v1"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temp.replace(path)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    temp.replace(path)


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1))
    return round(float(ordered[index]), 4)


def support_ids(evaluator: dict[str, Any]) -> list[str]:
    return list(dict.fromkeys(
        f"{str(item.get('doc_part') or '').lower()}:{item.get('doc_id')}"
        for item in evaluator.get("supporting_context") or []
    ))


def candidate_kind(modality: Any) -> str:
    value = str(modality or "").lower()
    if "image" in value or "visual" in value:
        return "image"
    if "table" in value:
        return "table"
    return "text"


def required_kinds(values: Iterable[str]) -> set[str]:
    result: set[str] = set()
    for value in values:
        value = str(value).lower()
        if value in {"image", "visual"}:
            result.add("image")
        elif value in {"table", "text"}:
            result.add(value)
    return result


def kind_satisfies(kind: str, requirement: str) -> bool:
    return kind == requirement or (requirement == "text" and kind == "table")


def stage_sets(trace: dict[str, Any]) -> dict[str, set[str]]:
    channels = trace.get("channels") or {}
    channel_union = {
        str(candidate.get("candidate_id"))
        for channel in ("text", "visual")
        for candidate in (channels.get(channel) or [])
    }
    fusion = {str(candidate.get("candidate_id")) for candidate in trace.get("fusion") or []}
    reranked = {str(value) for value in ((trace.get("reranker") or {}).get("output_candidate_ids") or [])}
    selected = {str(value) for value in ((trace.get("evidence_selection") or {}).get("selected_ids") or [])}
    return {"channel_union": channel_union, "fusion": fusion, "reranked": reranked, "selected": selected}


def candidate_pool(trace: dict[str, Any], manifest: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    reranker = trace.get("reranker") or {}
    ranks = reranker.get("output_ranks") or {}
    scores = reranker.get("output_scores") or {}
    pool: list[dict[str, Any]] = []
    for candidate_id in reranker.get("output_candidate_ids") or []:
        item = manifest.get(str(candidate_id)) or {}
        score = (scores.get(str(candidate_id)) or {}).get("rerank_score")
        pool.append({
            "candidate_id": str(candidate_id),
            "source_id": item.get("source_id"),
            "source_name": item.get("source_name"),
            "source_url": item.get("source_url"),
            "content": item.get("content"),
            "modality": item.get("modality"),
            "image_path": item.get("image_path"),
            "rerank_rank": ranks.get(str(candidate_id)),
            "rerank_score": score,
        })
    return pool


def physical_complete(required: set[str], selected: list[dict[str, Any]]) -> bool:
    selected_ids = {str(item.get("candidate_id")) for item in selected}
    selected_images = {
        str(item.get("candidate_id"))
        for item in selected
        if candidate_kind(item.get("modality")) == "image"
        and item.get("image_path")
        and Path(str(item["image_path"])).is_file()
    }
    return all(
        candidate_id in (selected_images if candidate_id.startswith("image:") else selected_ids)
        for candidate_id in required
    )


def modality_complete(required: set[str], selected: list[dict[str, Any]]) -> bool:
    kinds = [candidate_kind(item.get("modality")) for item in selected]
    return all(any(kind_satisfies(kind, requirement) for kind in kinds) for requirement in required)


def selected_support_recall(required: set[str], selected: list[dict[str, Any]]) -> float:
    if not required:
        return 1.0
    selected_ids = {str(item.get("candidate_id")) for item in selected}
    return len(required & selected_ids) / len(required)


def case_row(
    qid: str,
    evaluator: dict[str, Any],
    request: dict[str, Any],
    trace: dict[str, Any],
    manifest: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], float]:
    required = set(support_ids(evaluator))
    stages = stage_sets(trace)
    pool = candidate_pool(trace, manifest)
    request_kinds = required_kinds(request.get("required_modalities") or [])
    started = time.perf_counter()
    proposed, diagnostics = select_cross_source(
        pool,
        query=str(request.get("question") or ""),
        required_modalities=set(request.get("required_modalities") or []),
        limit=5,
        native_image_limit=5,
    )
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    baseline_ids = stages["selected"]
    proposed_ids = {str(item.get("candidate_id")) for item in proposed}
    reranked = stages["reranked"]
    discarded_support = []
    for candidate_id in sorted(required & reranked - baseline_ids):
        candidate = next((item for item in pool if item["candidate_id"] == candidate_id), {})
        displaced = []
        for selected_id in sorted(baseline_ids - required):
            selected_candidate = next((item for item in pool if item["candidate_id"] == selected_id), {})
            displaced.append({
                "candidate_id": selected_id,
                "rank": selected_candidate.get("rerank_rank"),
                "modality": candidate_kind(selected_candidate.get("modality")),
            })
        discarded_support.append({
            "candidate_id": candidate_id,
            "rank": candidate.get("rerank_rank"),
            "modality": candidate_kind(candidate.get("modality")),
            "displaced_candidates": displaced,
        })
    row = {
        "qid": qid,
        "support_ids_evaluator_only": sorted(required),
        "minimum_required_blocks": len(required),
        "candidate_pool_count": len(pool),
        "stage_support_counts": {
            stage: len(required & values)
            for stage, values in stages.items()
        },
        "stage_complete": {
            stage: required <= values
            for stage, values in stages.items()
        },
        "budget_feasible": {
            str(budget): {
                stage: len(required) <= budget and required <= stages[stage]
                for stage in ("channel_union", "fusion", "reranked")
            }
            for budget in (5, 8, 12)
        },
        "reranked_max_possible_complete_at_5": len(required) <= 5 and required <= reranked,
        "baseline_selected_ids": sorted(baseline_ids),
        "baseline_selected_complete": required <= baseline_ids,
        "baseline_physical_complete": physical_complete(required, [manifest.get(cid, {}) | {"candidate_id": cid} for cid in baseline_ids]),
        "baseline_modality_complete": modality_complete(request_kinds, [manifest.get(cid, {}) | {"candidate_id": cid} for cid in baseline_ids]),
        "baseline_support_recall": round(len(required & baseline_ids) / max(len(required), 1), 6),
        "proposed_selected_ids": [str(item.get("candidate_id")) for item in proposed],
        "proposed_selected_complete": required <= proposed_ids,
        "proposed_physical_complete": physical_complete(required, proposed),
        "proposed_modality_complete": modality_complete(request_kinds, proposed),
        "proposed_support_recall": round(len(required & proposed_ids) / max(len(required), 1), 6),
        "proposed_distinct_source_count": len({str(item.get("source_id") or item.get("candidate_id")) for item in proposed}),
        "baseline_distinct_source_count": len({str(manifest.get(cid, {}).get("source_id") or cid) for cid in baseline_ids}),
        "proposed_native_image_ids": [
            str(item.get("candidate_id"))
            for item in proposed
            if candidate_kind(item.get("modality")) == "image"
            and item.get("image_path")
            and Path(str(item["image_path"])).is_file()
        ],
        "vanilla_discarded_support": discarded_support,
        "selector_diagnostics": diagnostics,
    }
    return row, elapsed_ms


def run(frozen_root: Path, live_root: Path, output_dir: Path) -> dict[str, Any]:
    evaluators = {row["qid"]: row for row in read_jsonl(frozen_root / "frozen_evaluator.jsonl")}
    requests = {row["qid"]: row for row in read_jsonl(frozen_root / "frozen_requests.jsonl")}
    manifest = {row["item_id"]: row for row in read_jsonl(frozen_root / "corpus_manifest.jsonl")}
    snapshots = {
        row["qid"]: row
        for row in read_jsonl(live_root / "retrieval_snapshot.jsonl")
    }
    rows: list[dict[str, Any]] = []
    selector_latencies: list[float] = []
    for qid in sorted(evaluators):
        row, elapsed_ms = case_row(
            qid,
            evaluators[qid],
            requests[qid],
            (snapshots[qid].get("response") or {}).get("telemetry", {}).get("retrieval_trace") or {},
            manifest,
        )
        rows.append(row)
        selector_latencies.append(elapsed_ms)

    def count(path: str) -> int:
        value: Any = rows
        for part in path.split("."):
            if isinstance(value, list):
                return sum(bool(item.get(part)) for item in value)
            value = value[part]
        return int(bool(value))

    stage_summary = {
        stage: {
            "complete": sum(row["stage_complete"][stage] for row in rows),
            "support_recall_mean": round(statistics.mean(
                row["stage_support_counts"][stage] / row["minimum_required_blocks"]
                for row in rows
            ), 6),
        }
        for stage in ("channel_union", "fusion", "reranked", "selected")
    }
    budget_summary = {
        str(budget): {
            stage: sum(row["budget_feasible"][str(budget)][stage] for row in rows)
            for stage in ("channel_union", "fusion", "reranked")
        }
        for budget in (5, 8, 12)
    }
    summary = {
        "schema": SCHEMA,
        "offline_only": True,
        "model_calls": 0,
        "gateway_requests": 0,
        "source_artifacts": {
            "m16s_frozen_root": str(frozen_root),
            "m16s_live_root": str(live_root),
            "frozen_evaluator_sha256": hashlib.sha256((frozen_root / "frozen_evaluator.jsonl").read_bytes()).hexdigest(),
            "retrieval_snapshot_sha256": hashlib.sha256((live_root / "retrieval_snapshot.jsonl").read_bytes()).hexdigest(),
        },
        "cohort": {"questions": len(rows), "fresh": False, "consumed_fresh_cohort": False},
        "support_budget_feasibility": budget_summary,
        "stage_summary": stage_summary,
        "headroom": {
            "baseline_selected_complete": sum(row["baseline_selected_complete"] for row in rows),
            "reranked_complete_fit_5_max": sum(row["reranked_max_possible_complete_at_5"] for row in rows),
            "recoverable_selection_headroom": sum(row["reranked_max_possible_complete_at_5"] for row in rows)
            - sum(row["baseline_selected_complete"] for row in rows),
        },
        "baseline": {
            "selected_complete": sum(row["baseline_selected_complete"] for row in rows),
            "physical_complete": sum(row["baseline_physical_complete"] for row in rows),
            "modality_complete": sum(row["baseline_modality_complete"] for row in rows),
            "support_recall_mean": round(statistics.mean(row["baseline_support_recall"] for row in rows), 6),
            "distinct_sources_mean": round(statistics.mean(row["baseline_distinct_source_count"] for row in rows), 6),
        },
        "proposed": {
            "policy": "cross_source_v1",
            "selected_complete": sum(row["proposed_selected_complete"] for row in rows),
            "physical_complete": sum(row["proposed_physical_complete"] for row in rows),
            "modality_complete": sum(row["proposed_modality_complete"] for row in rows),
            "support_recall_mean": round(statistics.mean(row["proposed_support_recall"] for row in rows), 6),
            "distinct_sources_mean": round(statistics.mean(row["proposed_distinct_source_count"] for row in rows), 6),
            "selected_blocks_mean": round(statistics.mean(len(row["proposed_selected_ids"]) for row in rows), 6),
            "selection_latency_ms": {"p50": percentile(selector_latencies, 0.50), "p95": percentile(selector_latencies, 0.95)},
            "relationship_selected_blocks": sum(
                sum(item.get("reason") == "explicit_source_relationship" for item in row["selector_diagnostics"].get("selected") or [])
                for row in rows
            ),
        },
        "paired": {
            "proposed_complete_gain": sum(row["proposed_selected_complete"] and not row["baseline_selected_complete"] for row in rows),
            "proposed_complete_loss": sum(row["baseline_selected_complete"] and not row["proposed_selected_complete"] for row in rows),
            "proposed_physical_gain": sum(row["proposed_physical_complete"] and not row["baseline_physical_complete"] for row in rows),
            "proposed_physical_loss": sum(row["baseline_physical_complete"] and not row["proposed_physical_complete"] for row in rows),
            "upstream_candidate_pool_unchanged": True,
            "citation_and_authorization_logic_changed": False,
        },
        "case_counts": {
            "support_blocks": dict(sorted(Counter(row["minimum_required_blocks"] for row in rows).items())),
            "baseline_selected_complete": sum(row["baseline_selected_complete"] for row in rows),
            "proposed_selected_complete": sum(row["proposed_selected_complete"] for row in rows),
            "proposed_physical_complete": sum(row["proposed_physical_complete"] for row in rows),
            "proposed_modality_incomplete": sum(not row["proposed_modality_complete"] for row in rows),
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "summary.json", summary)
    write_jsonl(output_dir / "case_diagnostics.jsonl", rows)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frozen-root", type=Path, default=DEFAULT_M16S_FROZEN)
    parser.add_argument("--live-root", type=Path, default=DEFAULT_M16S_LIVE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(json.dumps(run(args.frozen_root, args.live_root, args.output_dir), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
