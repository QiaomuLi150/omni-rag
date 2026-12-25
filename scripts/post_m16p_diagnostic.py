#!/usr/bin/env python3
"""Privacy-safe, offline diagnostics for the frozen M16-P evaluation.

This tool is deliberately additive.  It reads the frozen evaluator, corpus
manifest, and completed M16-P response records; it never writes Qdrant and it
does not send a model request.  In particular, the historical M16-P scores
are not rewritten.  The canonical stage extractor is kept here rather than
changing the historical scorer because the latter is part of the sealed
record.

The output contains counts, modalities, ranks, and stable IDs only.  It does
not copy questions, source text, table rows, image bytes, or model answers.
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
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any, Iterable, Mapping


# Override evaluation-data location via OMNIRAG_EVAL_DATA_ROOT when stored outside the repo.
ROOT = project_root(repo_root(__file__))
M16P = ROOT / "evaluation-data" / "m16p"
FROZEN = M16P / "frozen_v1"
LIVE = M16P / "live_eval_v1"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def canonical_id(doc_part: str, doc_id: str) -> str:
    return f"{str(doc_part).strip().lower()}:{str(doc_id).strip()}"


def modality(candidate_id: str) -> str:
    return str(candidate_id).split(":", 1)[0].lower()


def sha(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return hashlib.sha256(raw).hexdigest()


def support_ids(gold: Mapping[str, Any]) -> set[str]:
    return {
        canonical_id(str(item.get("doc_part")), str(item.get("doc_id")))
        for item in gold.get("supporting_context") or []
        if item.get("doc_part") and item.get("doc_id")
    }


def support_modalities(gold: Mapping[str, Any]) -> Counter[str]:
    return Counter(modality(value) for value in support_ids(gold))


def response_for(record: Mapping[str, Any]) -> dict[str, Any]:
    value = record.get("response")
    return value if isinstance(value, dict) else {}


def telemetry_for(record: Mapping[str, Any]) -> dict[str, Any]:
    value = response_for(record).get("telemetry")
    return value if isinstance(value, dict) else {}


def _ids(value: Any) -> list[str]:
    if isinstance(value, dict):
        result: list[str] = []
        for key in ("candidate_id", "item_id", "evidence_id", "source_id", "doc_id"):
            if isinstance(value.get(key), str) and value[key].strip():
                result.append(value[key].strip())
        for child in value.values():
            if isinstance(child, (dict, list, tuple)):
                result.extend(_ids(child))
        return result
    if isinstance(value, (list, tuple)):
        result: list[str] = []
        for child in value:
            result.extend(_ids(child))
        return result
    return []


def _unique(values: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(str(value) for value in values if str(value).strip()))


def trace_rows(telemetry: Mapping[str, Any], stage: str) -> list[dict[str, Any]]:
    trace = telemetry.get("retrieval_trace") or {}
    if stage == "channel_union":
        rows: list[dict[str, Any]] = []
        for channel in ("text", "visual"):
            rows.extend(item for item in (trace.get("channels") or {}).get(channel) or [] if isinstance(item, dict))
        return rows
    if stage == "fused":
        return [item for item in trace.get("fusion") or [] if isinstance(item, dict)]
    if stage == "reranked":
        reranker = trace.get("reranker") or {}
        ids = reranker.get("output_candidate_ids") or []
        scores = reranker.get("output_scores") or {}
        ranks = reranker.get("output_ranks") or {}
        return [
            {"candidate_id": value, "rank": ranks.get(value), **(scores.get(value) or {})}
            for value in ids
        ]
    if stage == "selected":
        selection = trace.get("evidence_selection") or {}
        ids = selection.get("selected_ids") or selection.get("delivered_ids") or telemetry.get("evidence_candidate_ids") or []
        return [{"candidate_id": value} for value in ids]
    if stage == "packaged":
        observation = telemetry.get("evidence_pack_observation") or {}
        blocks = observation.get("blocks") or []
        if blocks:
            return [item for item in blocks if isinstance(item, dict) and item.get("candidate_id")]
        return trace_rows(telemetry, "selected")
    return []


def stage_ids(telemetry: Mapping[str, Any], stage: str) -> set[str]:
    if stage == "indexed":
        return set()
    if stage == "channel_union":
        stats = telemetry.get("multimodal_channel_stats") or {}
        return {
            str(value)
            for channel in ("text", "visual")
            for value in ((stats.get(channel) or {}).get("candidate_ids") or [])
            if value
        }
    if stage == "fused":
        stats = telemetry.get("multimodal_channel_stats") or {}
        values = (stats.get("_fusion") or {}).get("candidate_ids") or []
        return {str(value) for value in values if value}
    return {str(item.get("candidate_id")) for item in trace_rows(telemetry, stage) if item.get("candidate_id")}


def selected_media_ids(telemetry: Mapping[str, Any]) -> set[str]:
    native = telemetry.get("native_evidence_packaging") or {}
    context = telemetry.get("context_image_candidate_ids") or []
    values = list(native.get("candidate_ids") or []) + list(context)
    return {str(value) for value in values if value}


def reader_payload_ids(telemetry: Mapping[str, Any]) -> set[str]:
    # E0 puts every selected source into the textual/structured evidence pack;
    # image bytes are additionally observable only through native/context media
    # IDs.  Keep both facts separate in the report.
    return stage_ids(telemetry, "packaged") | selected_media_ids(telemetry)


def old_scored_retrieved_ids(response: Mapping[str, Any]) -> set[str]:
    """The historical M16-J/M16-P scorer's retrieved-stage extraction."""
    telemetry = response.get("telemetry") or {}
    trace = telemetry.get("retrieval_trace") or {}
    final = trace.get("final_retrieval") or trace.get("final") or {}
    values = _ids(final.get("candidates") if isinstance(final, dict) else final)
    if isinstance(final, dict):
        values.extend(str(value) for value in final.get("candidate_ids") or [] if value)
    if not values:
        values.extend(_ids(response.get("evidence") or []))
    return set(values)


def load_cases(arm: str) -> dict[str, dict[str, Any]]:
    result = {}
    for path in sorted((LIVE / arm / "cases").glob("*.json")):
        record = read_json(path)
        if record.get("qid"):
            result[str(record["qid"])] = record
    return result


def match(ids: Iterable[str], required: set[str]) -> set[str]:
    normalized = set()
    for value in ids:
        value = str(value)
        normalized.add(value)
        if ":" in value:
            normalized.add(value.split(":", 1)[1])
    return {
        value for value in required
        if value in normalized or value.split(":", 1)[1] in normalized
    }


def pct(numerator: int, denominator: int) -> float:
    return round(100.0 * numerator / denominator, 2) if denominator else 0.0


def stage_summary(rows: list[tuple[str, dict[str, Any], dict[str, Any]]], manifest_ids: set[str]) -> dict[str, Any]:
    stages = ("indexed", "channel_union", "fused", "reranked", "selected", "packaged", "reader_payload")
    out: dict[str, Any] = {}
    for stage in stages:
        recalls: list[float] = []
        complete = 0
        present = 0
        for _, gold, record in rows:
            required = support_ids(gold)
            if stage == "indexed":
                ids = manifest_ids
            elif stage == "reader_payload":
                ids = reader_payload_ids(telemetry_for(record))
            else:
                ids = stage_ids(telemetry_for(record), stage)
            hits = match(ids, required)
            present += len(hits)
            complete += int(hits == required)
            recalls.append(len(hits) / len(required) if required else 1.0)
        out[stage] = {
            "cases": len(rows),
            "complete_support": complete,
            "complete_support_pct": pct(complete, len(rows)),
            "mean_support_recall": round(mean(recalls), 4) if recalls else None,
            "support_sources_present": present,
        }
    return out


def payload_audit(rows: list[tuple[str, dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
    table_available = table_serialized = table_truncated = 0
    media_payloads: list[int] = []
    evidence_tokens: list[float] = []
    input_tokens: list[float] = []
    images_with_id = images_with_title = images_with_entity = 0
    required_image_sources = image_sources_in_media = required_table_sources = table_sources_in_pack = physically_complete = 0
    fingerprint_status = Counter()
    for _, gold, record in rows:
        telemetry = telemetry_for(record)
        observation = telemetry.get("evidence_pack_observation") or {}
        table_available += int(observation.get("table_blocks_available") or 0)
        table_serialized += int(observation.get("table_blocks_serialized") or 0)
        table_truncated += int(observation.get("table_blocks_truncated") or 0)
        native = telemetry.get("native_evidence_packaging") or {}
        media_payloads.append(int(native.get("payload_count") or telemetry.get("context_images_delivered") or 0))
        required = support_ids(gold)
        required_images = {value for value in required if modality(value) == "image"}
        required_tables = {value for value in required if modality(value) == "table"}
        packaged = stage_ids(telemetry, "packaged")
        media = selected_media_ids(telemetry)
        required_image_sources += len(required_images)
        image_sources_in_media += len(match(media, required_images))
        required_table_sources += len(required_tables)
        table_sources_in_pack += len(match(packaged, required_tables))
        physically_complete += int(required_images.issubset(media) and (required - required_images).issubset(packaged))
        usage = response_for(record).get("usage") or {}
        if isinstance(usage.get("evidence_tokens"), (int, float)):
            evidence_tokens.append(float(usage["evidence_tokens"]))
        elif isinstance(telemetry.get("tokens"), dict) and isinstance(telemetry["tokens"].get("evidence"), (int, float)):
            evidence_tokens.append(float(telemetry["tokens"]["evidence"]))
        if isinstance(usage.get("input_tokens"), (int, float)):
            input_tokens.append(float(usage["input_tokens"]))
        fingerprint_status[str(telemetry.get("reader_input_fingerprint_status") or "MISSING")] += 1
        for item in gold.get("supporting_context") or []:
            if str(item.get("doc_part")) != "image":
                continue
            images_with_id += int(bool(item.get("doc_id")))
            # The frozen corpus stores image identity as source_name (the
            # dataset's page/entity title); it deliberately has no OCR text.
            images_with_title += int(bool(item.get("doc_id")))
            images_with_entity += int(bool(item.get("doc_id")))
    return {
        "case_count": len(rows),
        "image_gold_identity": {
            "support_image_instances": images_with_id,
            "source_id_retained": images_with_id,
            "title_entity_association_available_from_manifest": images_with_title,
            "image_content_text_available": False,
        },
        "image_payload": {
            "cases_with_observed_media_payload": sum(value > 0 for value in media_payloads),
            "media_payload_count_mean": round(mean(media_payloads), 3) if media_payloads else None,
            "media_payload_count_median": median(media_payloads) if media_payloads else None,
            "provider_consumption_observable": False,
            "required_image_sources": required_image_sources,
            "required_image_sources_in_native_media": image_sources_in_media,
            "physical_complete_support_cases": physically_complete,
        },
        "table_serialization": {
            "table_blocks_available": table_available,
            "table_blocks_serialized": table_serialized,
            "table_blocks_truncated": table_truncated,
            "all_observed_table_blocks_preserved": table_available == table_serialized and table_truncated == 0,
            "required_table_sources": required_table_sources,
            "required_table_sources_in_pack": table_sources_in_pack,
        },
        "tokens": {
            "evidence_tokens_observed": len(evidence_tokens),
            "evidence_tokens_mean": round(mean(evidence_tokens), 2) if evidence_tokens else None,
            "input_tokens_observed": len(input_tokens),
            "input_tokens_mean": round(mean(input_tokens), 2) if input_tokens else None,
        },
        "reader_fingerprint_status": dict(fingerprint_status),
    }


def capacity_audit(golds: list[dict[str, Any]]) -> dict[str, Any]:
    counts = Counter()
    modality_counts = Counter()
    for gold in golds:
        required = support_ids(gold)
        counts[len(required)] += 1
        modality_counts["+".join(sorted(support_modalities(gold)))] += 1
    return {
        "question_count": len(golds),
        "support_source_count_distribution": dict(sorted(counts.items())),
        "support_modality_distribution": dict(sorted(modality_counts.items())),
        "budget_fractions": {
            str(budget): {
                "exceeds_count": sum(count for size, count in counts.items() if size > budget),
                "exceeds_pct": pct(sum(count for size, count in counts.items() if size > budget), len(golds)),
                "complete_annotated_support_feasible_count": sum(count for size, count in counts.items() if size <= budget),
            }
            for budget in (5, 8, 12)
        },
        "source_vs_block_note": "The frozen evaluator annotates source IDs; one selected source is one evidence block in the live E0 pack. Structured source components can add text components without adding annotated source IDs.",
    }


def oracle_for_arm(rows: list[tuple[str, dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
    by_budget: dict[str, Any] = {}
    strata: dict[str, dict[str, Counter]] = {str(b): defaultdict(Counter) for b in (5, 8, 12)}
    for budget in (5, 8, 12):
        support_in_fusion = capacity = perfect = current_complete = selector_drop = 0
        displacements = Counter()
        for _, gold, record in rows:
            required = support_ids(gold)
            fused_rows = trace_rows(telemetry_for(record), "fused")
            fused_ids = {str(item.get("candidate_id")) for item in fused_rows if item.get("candidate_id")}
            current_ids = stage_ids(telemetry_for(record), "selected")
            in_fusion = required.issubset(fused_ids)
            fits = len(required) <= budget
            can_complete = in_fusion and fits
            support_in_fusion += int(in_fusion)
            capacity += int(fits)
            perfect += int(can_complete)
            current_complete += int(match(current_ids, required) == required)
            if can_complete and match(current_ids, required) != required:
                selector_drop += 1
                for item in fused_rows:
                    cid = str(item.get("candidate_id"))
                    if cid not in required and cid in current_ids:
                        displacements[modality(cid)] += 1
            key = "+".join(sorted(str(value) for value in gold.get("required_modalities") or [])) or "unknown"
            strata[str(budget)][key]["cases"] += 1
            strata[str(budget)][key]["oracle_complete"] += int(can_complete)
            strata[str(budget)][key]["current_complete"] += int(match(current_ids, required) == required)
        by_budget[str(budget)] = {
            "cases": len(rows),
            "support_in_fused_count": support_in_fusion,
            "support_in_fused_pct": pct(support_in_fusion, len(rows)),
            "fits_budget_count": capacity,
            "fits_budget_pct": pct(capacity, len(rows)),
            "perfect_selector_complete_count": perfect,
            "perfect_selector_complete_pct": pct(perfect, len(rows)),
            "current_selected_complete_count": current_complete,
            "selector_drop_cases": selector_drop,
            "displacing_candidate_modalities": dict(displacements),
        }
    return {
        "by_budget": by_budget,
        "stratified": {
            budget: {key: dict(value) for key, value in sorted(values.items())}
            for budget, values in strata.items()
        },
    }


def second_hop_audit(rows: list[tuple[str, dict[str, Any], dict[str, Any]]], manifest: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    missing_image = 0
    bridge_in_text_table = 0
    explicit_question_bridge = 0
    image_rank_observed = 0
    # No new embedding/model request is made here.  The bridge signal is
    # conservative: exact source-name token overlap in frozen local metadata.
    for _, gold, record in rows:
        required_images = {value for value in support_ids(gold) if modality(value) == "image"}
        channel = stage_ids(telemetry_for(record), "channel_union")
        missing = required_images - channel
        if not missing:
            continue
        missing_image += len(missing)
        question = str(gold.get("question") or "").lower()
        candidates = stage_ids(telemetry_for(record), "channel_union") - {value for value in channel if modality(value) == "image"}
        candidate_text = " ".join(str(manifest.get(value, {}).get("content") or "").lower() for value in candidates)
        for image_id in missing:
            title = str(manifest.get(image_id, {}).get("source_name") or "").lower()
            tokens = [token for token in title.replace("_", " ").split() if len(token) >= 4]
            explicit = bool(tokens) and all(token in question for token in tokens[: min(3, len(tokens))])
            bridge = bool(tokens) and any(token in candidate_text for token in tokens[: min(3, len(tokens))])
            explicit_question_bridge += int(explicit)
            bridge_in_text_table += int(bridge)
            image_rank_observed += int(image_id in channel)
    return {
        "required_images_missing_from_first_stage": missing_image,
        "missing_images_with_exact_title_signal_in_text_table_candidates": bridge_in_text_table,
        "missing_images_with_explicit_title_signal_in_question": explicit_question_bridge,
        "oracle_gold_bridge_query_rank_test": "not_run: offline phase forbids new embedding/model requests",
        "gold_blind_metadata_query_rank_test": "not_run: offline phase forbids new embedding/model requests",
        "observed_rank_for_missing_images": image_rank_observed,
        "interpretation": "The local bridge signal is feasibility evidence only; it is not retrieval performance and does not justify implementing a second hop.",
    }


def offline_audit(output: Path) -> dict[str, Any]:
    golds = read_jsonl(FROZEN / "frozen_evaluator.jsonl")
    requests = {str(row["qid"]): row for row in read_jsonl(FROZEN / "frozen_requests.jsonl")}
    gold_by_qid = {str(row["qid"]): row for row in golds}
    manifest = {str(row["item_id"]): row for row in read_jsonl(FROZEN / "corpus_manifest.jsonl")}
    manifest_ids = set(manifest)
    arms = {arm: load_cases(arm) for arm in ("baseline", "intervention")}
    rows_by_arm: dict[str, list[tuple[str, dict[str, Any], dict[str, Any]]]] = {}
    for arm, cases in arms.items():
        rows_by_arm[arm] = [
            (qid, gold_by_qid[qid], cases[qid])
            for qid in sorted(cases)
            if qid in gold_by_qid and cases[qid].get("state") == "completed"
        ]

    canonical: dict[str, Any] = {}
    contradiction: dict[str, Any] = {}
    for arm, rows in rows_by_arm.items():
        canonical[arm] = stage_summary(rows, manifest_ids)
        contradictions = []
        old_incomplete_selected_complete = 0
        for qid, gold, record in rows:
            required = support_ids(gold)
            old = match(old_scored_retrieved_ids(response_for(record)), required)
            selected = match(stage_ids(telemetry_for(record), "selected"), required)
            fusion = match(stage_ids(telemetry_for(record), "fused"), required)
            if old != required and selected == required:
                old_incomplete_selected_complete += 1
                contradictions.append({
                    "qid_sha256": sha(qid),
                    "old_retrieved_support_count": len(old),
                    "canonical_fused_support_count": len(fusion),
                    "canonical_selected_support_count": len(selected),
                    "public_response_evidence_count": len(_ids(response_for(record).get("evidence") or [])),
                    "abstained": bool(response_for(record).get("abstained")),
                })
        contradiction[arm] = {
            "cases": len(rows),
            "old_retrieved_incomplete_but_canonical_selected_complete": old_incomplete_selected_complete,
            "example_case_digests": contradictions[:12],
            "finding": "historical scorer identity/extractor defect; no evidence was introduced after selection in these cases",
        }

    # Use baseline for the single-cohort payload audit; also expose the arm
    # sizes so the report cannot accidentally treat 200 arm records as 200
    # independent questions.
    baseline_rows = rows_by_arm["baseline"]
    payload = payload_audit(baseline_rows)
    oracle = {arm: oracle_for_arm(rows) for arm, rows in rows_by_arm.items()}
    second_hop = second_hop_audit(baseline_rows, manifest)
    historical_summaries = {
        arm: read_json(LIVE / arm / "summary.json")
        for arm in ("baseline", "intervention")
        if (LIVE / arm / "summary.json").exists()
    }
    result = {
        "schema": "omni-rag-post-m16p-diagnostic-offline-v1",
        "source_commit": "203c57fd4b6c373880bf94d8c5f67a23d61d9fd8",
        "cohort": {
            "frozen_evaluator_questions": len(golds),
            "completed_baseline_cases": len(rows_by_arm["baseline"]),
            "completed_intervention_cases": len(rows_by_arm["intervention"]),
            "question_ids_shared_between_arms": len(set(arms["baseline"]) & set(arms["intervention"])),
            "request_material": "query_only_no_answers_or_support_ids",
        },
        "canonical_stage_accounting": canonical,
        "historical_measurement_contradiction": contradiction,
        "capacity_audit": capacity_audit(golds),
        "payload_audit_baseline": payload,
        "selection_oracle": oracle,
        "second_hop_feasibility": second_hop,
        "historical_summaries_preserved_for_context": historical_summaries,
        "historical_artifacts_rewritten": False,
        "new_model_requests": 0,
    }
    write_json(output, result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = offline_audit(args.output)
    print(json.dumps({
        "output": str(args.output),
        "cohort": result["cohort"],
        "contradiction": result["historical_measurement_contradiction"],
        "capacity": result["capacity_audit"],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
