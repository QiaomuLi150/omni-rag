#!/usr/bin/env python3
"""Run the bounded, crash-safe M16-J MultiModalQA paired evaluation.

The harness calls the actual gateway route once per arm and never retries or
resends a request.  A durable ``started`` record is written before each POST;
an interrupted request is therefore unresolved rather than replayed.  Gold
answers and support IDs are read only by the local scoring stage and are never
included in request bodies.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import string
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import httpx


ARM_NAMES = ("production", "cross_source")
FORBIDDEN_REQUEST_KEYS = (
    "answer",
    "answers",
    "gold",
    "supporting_context",
    "metadata_context_ids",
    "intermediate_answers",
)


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temp.replace(path)


def _write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(value, encoding="utf-8")
    temp.replace(path)


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _sha256(value: Any) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _contains_forbidden_key(value: Any) -> bool:
    if isinstance(value, dict):
        if any(str(key).lower() in FORBIDDEN_REQUEST_KEYS for key in value):
            return True
        return any(_contains_forbidden_key(child) for child in value.values())
    if isinstance(value, (list, tuple)):
        return any(_contains_forbidden_key(child) for child in value)
    return False


def _request_body(
    row: Dict[str, Any],
    arm: str,
    corpus_stem: str,
    evidence_replay_ids: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    base: Dict[str, Any] = {
        "query": str(row["question"]),
        "corpus_scope": f"{corpus_stem}_unified",
        "request_options": {
            "include_evidence": True,
            "include_trace": True,
            "reranker_bypass_mode": "off",
            "retrieval_k": 20,
            "max_evidence_segments": 5,
        },
    }
    if arm == "cross_source":
        base["request_options"]["multi_modal_plan"] = {
            "enabled": True,
            "requested_modalities": ["text", "visual"],
            "retrieval_channels": ["text", "visual"],
            "scopes": {
                "text": f"{corpus_stem}_text",
                "visual": f"{corpus_stem}_visual",
            },
            "source_filters": {},
            "per_channel_k": 10,
            "max_candidates": 12,
            "reader_evidence_budget": 5,
            "require_all_modalities": True,
            "linkage_mode": "cross_source",
            "rerank": True,
        }
    if evidence_replay_ids:
        base["request_options"]["evidence_replay_ids"] = [str(value) for value in evidence_replay_ids]
    if _contains_forbidden_key(base):
        raise ValueError(f"gold-bearing field leaked into request body for {row['qid']}")
    return base


def _response_from_http(response: httpx.Response) -> Any:
    try:
        return response.json()
    except Exception:
        return {"raw_response_text": response.text[:20000]}


def _ids_from_row(value: Any) -> Set[str]:
    ids: Set[str] = set()
    if isinstance(value, dict):
        for key in ("candidate_id", "evidence_id", "item_id", "source_id", "document_id", "doc_id"):
            item = value.get(key)
            if isinstance(item, str) and item.strip():
                ids.add(item.strip())
        for child in value.values():
            if isinstance(child, (dict, list, tuple)):
                ids.update(_ids_from_row(child))
    elif isinstance(value, (list, tuple)):
        for child in value:
            ids.update(_ids_from_row(child))
    return ids


def _id_aliases(value: str) -> Set[str]:
    value = str(value).strip()
    aliases = {value}
    if ":" in value:
        aliases.add(value.split(":", 1)[1])
    return aliases


def _support_aliases(gold: Dict[str, Any]) -> Dict[str, Set[str]]:
    result: Dict[str, Set[str]] = {}
    for item in gold.get("supporting_context") or []:
        doc_id = str(item.get("doc_id") or "").strip()
        if doc_id:
            result[doc_id] = _id_aliases(doc_id) | _id_aliases(f"{item.get('doc_part', '')}:{doc_id}")
    return result


def _matched_support(ids: Iterable[str], support: Dict[str, Set[str]]) -> Set[str]:
    normalized = set()
    for value in ids:
        normalized.update(_id_aliases(value))
    return {doc_id for doc_id, aliases in support.items() if normalized.intersection(aliases)}


def _candidate_ids(response: Dict[str, Any], stage: str) -> Set[str]:
    telemetry = response.get("telemetry") or {}
    trace = telemetry.get("retrieval_trace") or {}
    if stage == "delivered":
        ids = _ids_from_row(response.get("evidence") or [])
        ids.update(_ids_from_row(response.get("citations") or []))
        selection = trace.get("evidence_selection") or {}
        ids.update(str(value) for value in selection.get("delivered_ids") or [] if value)
        return ids
    if stage == "retrieved":
        final = trace.get("final_retrieval") or trace.get("final") or {}
        ids = _ids_from_row(final.get("candidates") if isinstance(final, dict) else final)
        ids.update(str(value) for value in (final.get("candidate_ids") or []) if value)
        if not ids:
            ids.update(_ids_from_row(response.get("evidence") or []))
        return ids
    return set()


def _channel_ids(response: Dict[str, Any], channel: str) -> Set[str]:
    telemetry = response.get("telemetry") or {}
    stats = telemetry.get("multimodal_channel_stats") or {}
    item = stats.get(channel) or {}
    return {str(value) for value in item.get("candidate_ids") or [] if value}


def _fusion_ids(response: Dict[str, Any]) -> Set[str]:
    telemetry = response.get("telemetry") or {}
    stats = telemetry.get("multimodal_channel_stats") or {}
    item = stats.get("_fusion") or {}
    return {str(value) for value in item.get("candidate_ids") or [] if value}


def _gold_answers(gold: Dict[str, Any]) -> List[str]:
    answers: List[str] = []
    for item in gold.get("answers") or []:
        value = item.get("answer") if isinstance(item, dict) else item
        if isinstance(value, list):
            answers.extend(str(part) for part in value)
        elif value is not None:
            answers.append(str(value))
    return [value for value in answers if value.strip()]


def _normalize(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).lower()
    text = re.sub(r"\[[^\]]{1,80}\]", " ", text)
    text = text.replace("answer:", " ")
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = [token for token in text.split() if token not in {"a", "an", "the"}]
    return " ".join(tokens)


def _f1(prediction: str, gold: str) -> float:
    pred_tokens = _normalize(prediction).split()
    gold_tokens = _normalize(gold).split()
    if not pred_tokens or not gold_tokens:
        return float(bool(pred_tokens == gold_tokens))
    overlap = Counter(pred_tokens) & Counter(gold_tokens)
    common = sum(overlap.values())
    if common == 0:
        return 0.0
    precision = common / len(pred_tokens)
    recall = common / len(gold_tokens)
    return 2.0 * precision * recall / (precision + recall)


def _modality_from_id(value: str) -> Optional[str]:
    prefix = str(value).split(":", 1)[0].lower()
    return {"image": "image", "table": "table", "text": "text"}.get(prefix)


def _first_loss(arm: str, response: Optional[Dict[str, Any]], gold: Dict[str, Any], answer_grade: str) -> str:
    if not response:
        return "HTTP_OR_RESPONSE_FAILURE"
    if str(response.get("outcome") or "") == "FAILED" or str(response.get("status") or "") == "TOOL_FAILURE":
        return "INFERENCE_BUDGET_OR_READER_FAILURE"
    support = _support_aliases(gold)
    if not support:
        return "NO_GOLD_SUPPORT_IDS"
    telemetry = response.get("telemetry") or {}
    if arm == "cross_source":
        plan = telemetry.get("multimodal_plan") or {}
        if not plan:
            return "ROUTING_OR_PLAN_DISPATCH"
        channel_union = _channel_ids(response, "text") | _channel_ids(response, "visual")
        fusion = _fusion_ids(response)
        if not _matched_support(channel_union, support):
            return "CHANNEL_RETRIEVAL"
        retrieved_ids = fusion or _candidate_ids(response, "retrieved")
        if not _matched_support(retrieved_ids, support):
            return "RRF_FUSION"
    else:
        route = str(response.get("route") or telemetry.get("route_selected") or "")
        if route and route not in {"QWEN_IMAGE", "QWEN_TEXT"}:
            return "ROUTING"
        retrieved_ids = _candidate_ids(response, "retrieved")
        if not _matched_support(retrieved_ids, support):
            return "RETRIEVAL"
    delivered_ids = _candidate_ids(response, "delivered")
    matched_retrieved = _matched_support(retrieved_ids, support)
    matched_delivered = _matched_support(delivered_ids, support)
    if matched_retrieved != matched_delivered:
        return "EVIDENCE_SELECTION_OR_DELIVERY"
    if answer_grade == "CORRECT_EM":
        citation_ids = _ids_from_row(response.get("citations") or [])
        if citation_ids and not _matched_support(citation_ids, support):
            return "ATTRIBUTION_ONLY"
        return "NONE"
    if answer_grade == "PARTIAL_F1":
        return "READER_OR_SEMANTIC_GRADING"
    reader = telemetry.get("reader_dispatches") or []
    if reader and all(str(item.get("terminal_state") or "") in {"COMPLETED", "ANSWERED", ""} for item in reader):
        return "READER_OR_SEMANTIC_GRADING"
    return "READER_OR_FORMAT"


def score_record(record: Dict[str, Any], gold: Dict[str, Any]) -> Dict[str, Any]:
    response = record.get("response") if isinstance(record.get("response"), dict) else None
    answers = _gold_answers(gold)
    predicted = str(response.get("answer") or "") if response else ""
    em = max((_normalize(predicted) == _normalize(answer) for answer in answers), default=False)
    f1 = max((_f1(predicted, answer) for answer in answers), default=0.0)
    abstained = bool(response and response.get("abstained"))
    if not response or record.get("state") != "completed":
        answer_grade = "UNRESOLVED"
    elif abstained:
        answer_grade = "ABSTAINED"
    elif em:
        answer_grade = "CORRECT_EM"
    elif f1 > 0.0:
        answer_grade = "PARTIAL_F1"
    else:
        answer_grade = "INCORRECT"
    support = _support_aliases(gold)
    retrieved = _candidate_ids(response or {}, "retrieved")
    delivered = _candidate_ids(response or {}, "delivered")
    retrieved_match = _matched_support(retrieved, support)
    delivered_match = _matched_support(delivered, support)
    required_parts = {str(item.get("doc_part")) for item in gold.get("supporting_context") or []}
    delivered_parts = {
        _modality_from_id(value)
        for value in delivered
        if _modality_from_id(value)
    }
    citations = response.get("citations") or [] if response else []
    citation_ids = _ids_from_row(citations)
    evidence_ids = _ids_from_row((response or {}).get("evidence") or [])
    structural_citation_ok = bool(citations) and bool(citation_ids) and citation_ids.issubset(evidence_ids | delivered)
    return {
        "qid": gold.get("qid"),
        "split": gold.get("split"),
        "arm": record.get("arm"),
        "required_modalities": gold.get("required_modalities") or [],
        "gold_support_count": len(support),
        "gold_support_doc_parts": sorted(required_parts),
        "retrieved_support_count": len(retrieved_match),
        "retrieved_support_recall": round(len(retrieved_match) / len(support), 4) if support else None,
        "delivered_support_count": len(delivered_match),
        "delivered_support_recall": round(len(delivered_match) / len(support), 4) if support else None,
        "delivered_modalities": sorted(delivered_parts),
        "modality_coverage_complete": required_parts.issubset(delivered_parts),
        "predicted_answer": predicted,
        "gold_answers": answers,
        "answer_em": bool(em),
        "answer_f1": round(f1, 4),
        "answer_grade": answer_grade,
        "outcome": response.get("outcome") if response else None,
        "status": response.get("status") if response else None,
        "route": response.get("route") if response else None,
        "citation_count": len(citations),
        "structural_citation_ok": structural_citation_ok,
        "citation_support_hit": bool(_matched_support(citation_ids, support)),
        "timings_ms": response.get("timings_ms") if response else {},
        "usage": response.get("usage") if response else {},
        "telemetry": {
            key: (response.get("telemetry") or {}).get(key)
            for key in (
                "inference_dispatches",
                "reader_dispatches",
                "multimodal_channel_stats",
                "multimodal_delivered_modalities",
                "context_images_delivered",
                "context_image_candidate_ids",
                "reader_input_fingerprint",
                "reader_input_fingerprint_status",
                "citation_verifier_status",
            )
            if key in (response.get("telemetry") or {})
        },
        "first_loss": _first_loss(record.get("arm", ""), response, gold, answer_grade),
        "request_id": record.get("request_id"),
        "elapsed_ms": record.get("elapsed_ms"),
    }


def _qdrant_counts(qdrant_url: str, collections: Sequence[str]) -> Dict[str, Optional[int]]:
    counts: Dict[str, Optional[int]] = {}
    try:
        with httpx.Client(timeout=10.0) as client:
            for collection in collections:
                response = client.get(qdrant_url.rstrip("/") + "/collections/" + collection)
                response.raise_for_status()
                counts[collection] = int((response.json().get("result") or {}).get("points_count") or 0)
    except Exception:
        for collection in collections:
            counts.setdefault(collection, None)
    return counts


def _record_path(output_root: Path, row: Dict[str, Any], arm: str, suffix: str = "") -> Path:
    suffix_text = f"_{suffix}" if suffix else ""
    return output_root / "cases" / f"{row['split']}_{row['qid']}_{arm}{suffix_text}.json"


def _existing_success(output_root: Path, row: Dict[str, Any], arm: str) -> Optional[Dict[str, Any]]:
    prefix = f"{row['split']}_{row['qid']}_{arm}"
    for path in sorted((output_root / "cases").glob(prefix + "*.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if record.get("state") == "completed" and int(record.get("http_status") or 0) == 200:
            return record
    return None


def _one_arm(
    endpoint: str,
    row: Dict[str, Any],
    arm: str,
    path: Path,
    timeout_s: float,
    corpus_stem: str,
    request_prefix: str,
    evidence_replay_ids: Optional[Sequence[str]] = None,
    reference_record: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], bool]:
    request_id = f"{request_prefix}_{row['split']}_{row['qid']}_{arm}"
    if path.exists():
        prior = json.loads(path.read_text(encoding="utf-8"))
        if prior.get("state") == "started":
            return {
                "state": "unresolved",
                "recovered_from_started": True,
                "arm": arm,
                "qid": row["qid"],
                "split": row["split"],
                "request_id": request_id,
                "error": "durable started marker exists; refusing resend",
            }, False
        return prior, False
    body = _request_body(row, arm, corpus_stem, evidence_replay_ids=evidence_replay_ids)
    started = {
        "schema": "omni-rag-m16j-request-record-v1",
        "state": "started",
        "arm": arm,
        "qid": row["qid"],
        "split": row["split"],
        "endpoint": endpoint,
        "request_id": request_id,
        "request_sha256": _sha256(body),
        "started_at_unix": time.time(),
    }
    _write(path, started)
    t0 = time.perf_counter()
    try:
        with httpx.Client(
            timeout=httpx.Timeout(timeout_s, connect=10.0),
            headers={"X-Request-ID": request_id},
            follow_redirects=False,
        ) as client:
            response = client.post(endpoint.rstrip("/") + "/v1/search", json=body)
        payload = _response_from_http(response)
        record = {
            **started,
            "state": "completed",
            "http_status": response.status_code,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "response_sha256": _sha256(payload),
            "response": payload,
            "completed_at_unix": time.time(),
        }
    except Exception as exc:
        record = {
            **started,
            "state": "unresolved",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "error_type": type(exc).__name__,
            "error": str(exc),
            "completed_at_unix": time.time(),
        }
    _write(path, record)
    if record.get("state") == "completed" and int(record.get("http_status") or 0) == 200 and reference_record:
        reference_response = reference_record.get("response") or {}
        actual_response = record.get("response") or {}

        def _retrieval_signature(response: Dict[str, Any]) -> Dict[str, Any]:
            stats = (response.get("telemetry") or {}).get("multimodal_channel_stats") or {}
            return {
                channel: list((stats.get(channel) or {}).get("candidate_ids") or [])
                for channel in ("text", "visual", "_fusion")
            }

        reference_telemetry = reference_response.get("telemetry") or {}
        actual_telemetry = actual_response.get("telemetry") or {}
        reference_selected = list(reference_telemetry.get("evidence_candidate_ids") or [])
        actual_selected = list(actual_telemetry.get("evidence_candidate_ids") or [])
        record["evidence_replay_parity"] = {
            "reference_request_id": reference_record.get("request_id"),
            "reference_selected_ids": reference_selected,
            "actual_selected_ids": actual_selected,
            "selected_exact": reference_selected == actual_selected,
            "retrieval_channels_exact": _retrieval_signature(reference_response) == _retrieval_signature(actual_response),
            "reader_delivery_exact": all(
                list((reference_response.get("telemetry") or {}).get(key) or [])
                == list((actual_response.get("telemetry") or {}).get(key) or [])
                for key in (
                    "evidence_candidate_ids",
                    "context_image_candidate_ids",
                    "context_omitted_candidate_ids",
                    "context_truncated_candidate_ids",
                )
            ),
            "retrieval_reference": _retrieval_signature(reference_response),
            "retrieval_actual": _retrieval_signature(actual_response),
        }
        _write(path, record)
    return record, True


def _aggregate(output_root: Path, evaluator: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    selected_records: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for path in sorted((output_root / "cases").glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        key = (str(record.get("qid")), str(record.get("arm")))
        current = selected_records.get(key)
        rank = (
            int(record.get("state") == "completed" and int(record.get("http_status") or 0) == 200),
            int(record.get("state") == "completed"),
            float(record.get("completed_at_unix") or 0.0),
        )
        current_rank = (
            int(current is not None and current.get("state") == "completed" and int(current.get("http_status") or 0) == 200),
            int(current is not None and current.get("state") == "completed"),
            float((current or {}).get("completed_at_unix") or 0.0),
        )
        if current is None or rank > current_rank:
            selected_records[key] = record
    records: List[Dict[str, Any]] = list(selected_records.values())
    scores: List[Dict[str, Any]] = []
    for record in records:
        gold = evaluator.get(str(record.get("qid")))
        if gold is not None:
            scores.append(score_record(record, gold))
    _write_text(
        output_root / "scores.jsonl",
        "\n".join(json.dumps(item, ensure_ascii=False, sort_keys=True) for item in scores)
        + ("\n" if scores else ""),
    )

    def runtime_metrics(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        completed = [row for row in rows if row.get("answer_grade") != "UNRESOLVED"]
        latencies = sorted(
            float((row.get("timings_ms") or {}).get("total_server_ms"))
            for row in completed
            if (row.get("timings_ms") or {}).get("total_server_ms") is not None
        )
        input_tokens = sum(int((row.get("usage") or {}).get("input_tokens") or 0) for row in completed)
        output_tokens = sum(int((row.get("usage") or {}).get("output_tokens") or 0) for row in completed)
        total_tokens = sum(int((row.get("usage") or {}).get("total_tokens") or 0) for row in completed)
        provider_calls = 0
        physical_dispatches = 0
        prompt_chars = 0
        prompt_char_rows = 0
        images_delivered = 0
        fingerprints = 0
        citations_verified = 0
        outcomes = Counter()
        answer_grades = Counter()
        for row in completed:
            outcomes[str(row.get("outcome"))] += 1
            answer_grades[str(row.get("answer_grade"))] += 1
            telemetry = row.get("telemetry") or {}
            dispatches = telemetry.get("reader_dispatches") or []
            provider_calls += sum(int(item.get("provider_call_count") or 0) for item in dispatches)
            prompt_values = [int(item.get("prompt_chars") or 0) for item in dispatches if item.get("prompt_chars") is not None]
            prompt_chars += sum(prompt_values)
            prompt_char_rows += len(prompt_values)
            ledger = telemetry.get("inference_dispatches") or {}
            physical_dispatches += int(ledger.get("physical_dispatch_count") or 0)
            images_delivered += int(telemetry.get("context_images_delivered") or 0)
            fingerprints += int(telemetry.get("reader_input_fingerprint_status") == "RECORDED")
            citations_verified += int(telemetry.get("citation_verifier_status") == "VERIFIED")
        return {
            "completed": len(completed),
            "total_server_latency_ms": {
                "p50": round(median(latencies), 2) if latencies else None,
                "p95": round(latencies[min(len(latencies) - 1, max(0, int(len(latencies) * 0.95) - 1))], 2) if latencies else None,
                "mean": round(sum(latencies) / len(latencies), 2) if latencies else None,
            },
            "reader_provider_calls": provider_calls,
            "physical_reader_dispatches": physical_dispatches,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
            "reader_prompt_chars_total": prompt_chars,
            "reader_prompt_chars_mean": round(prompt_chars / prompt_char_rows, 2) if prompt_char_rows else None,
            "context_images_delivered": images_delivered,
            "reader_input_fingerprints_recorded": fingerprints,
            "structurally_verified_citation_responses": citations_verified,
            "outcomes": dict(outcomes),
            "answer_grades": dict(answer_grades),
        }

    by_arm: Dict[str, Any] = {}
    for arm in ARM_NAMES:
        arm_scores = [item for item in scores if item.get("arm") == arm]
        completed = [item for item in arm_scores if item.get("answer_grade") != "UNRESOLVED"]
        by_arm[arm] = {
            "records": len(arm_scores),
            "completed": len(completed),
            "em_count": sum(bool(item.get("answer_em")) for item in completed),
            "em_rate_over_completed": round(sum(bool(item.get("answer_em")) for item in completed) / len(completed), 4) if completed else None,
            "mean_f1_over_completed": round(sum(float(item.get("answer_f1") or 0.0) for item in completed) / len(completed), 4) if completed else None,
            "mean_retrieved_support_recall": round(sum(float(item.get("retrieved_support_recall") or 0.0) for item in completed) / len(completed), 4) if completed else None,
            "mean_delivered_support_recall": round(sum(float(item.get("delivered_support_recall") or 0.0) for item in completed) / len(completed), 4) if completed else None,
            "first_loss": dict(Counter(item.get("first_loss") for item in completed)),
            "runtime": runtime_metrics(arm_scores),
        }
    by_arm_split: Dict[str, Any] = {}
    for arm in ARM_NAMES:
        for split in ("development", "heldout"):
            rows = [
                item for item in scores
                if item.get("arm") == arm and (item.get("split") == split or (split == "heldout" and item.get("split") == "held_out"))
            ]
            by_arm_split[f"{arm}:{split}"] = runtime_metrics(rows)
    by_split: Dict[str, Any] = {}
    for split in ("development", "heldout"):
        split_scores = [
            item for item in scores
            if (item.get("split") == split or (split == "heldout" and item.get("split") == "held_out"))
        ]
        by_split[split] = {"records": len(split_scores), "by_arm": {arm: sum(item.get("arm") == arm for item in split_scores) for arm in ARM_NAMES}}
    return {
        "schema": "omni-rag-m16j-paired-evaluation-summary-v1",
        "record_count": len(records),
        "score_count": len(scores),
        "completed_http_requests": sum(record.get("state") == "completed" for record in records),
        "unresolved_records": sum(record.get("state") != "completed" for record in records),
        "by_arm": by_arm,
        "by_arm_split": by_arm_split,
        "by_split": by_split,
        "scores_path": str(output_root / "scores.jsonl"),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--evaluator", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--endpoint", default="http://127.0.0.1:18012")
    parser.add_argument("--qdrant-url", default="http://127.0.0.1:6333")
    parser.add_argument("--collections", nargs="+", default=[])
    parser.add_argument("--mode", choices=("canary", "full"), default="canary")
    parser.add_argument("--canary-count", type=int, default=4)
    parser.add_argument("--canary-split", default="development", help="split used to select canary rows")
    parser.add_argument("--arms", nargs="+", choices=ARM_NAMES, default=list(ARM_NAMES))
    parser.add_argument("--request-suffix", default="")
    parser.add_argument("--repair-failed", action="store_true", help="send a new uniquely named request only when no prior HTTP-200 record exists")
    parser.add_argument("--timeout-s", type=float, default=180.0)
    parser.add_argument("--corpus-stem", default="m16j_mmqa", help="immutable corpus collection stem")
    parser.add_argument("--request-prefix", default="m16j", help="durable request-id prefix")
    parser.add_argument(
        "--replay-reference-root",
        type=Path,
        default=None,
        help="completed reference-arm output root whose selected evidence is replayed and parity-checked",
    )
    args = parser.parse_args()

    requests = _read_jsonl(args.requests)
    evaluator_rows = _read_jsonl(args.evaluator)
    evaluator = {str(row["qid"]): row for row in evaluator_rows}
    if set(str(row["qid"]) for row in requests) != set(evaluator):
        raise SystemExit("request/evaluator qid sets differ")
    selected = [row for row in requests if args.mode == "full" or row.get("split") == args.canary_split]
    if args.mode == "canary":
        selected = selected[: max(1, args.canary_count)]
    if not selected:
        raise SystemExit("selected evaluation cohort is empty")
    intended_requests = len(selected) * len(args.arms)
    if intended_requests > 120:
        raise SystemExit(f"refusing to exceed the bounded 120-request evaluation ceiling: {intended_requests}")

    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    collections = list(dict.fromkeys(args.collections))
    qdrant_before = _qdrant_counts(args.qdrant_url, collections)
    invocation = {
        "schema": "omni-rag-m16j-invocation-v1",
        "mode": args.mode,
        "endpoint": args.endpoint,
        "canary_split": args.canary_split,
        "corpus_stem": args.corpus_stem,
        "request_prefix": args.request_prefix,
        "qid_order": [str(row["qid"]) for row in selected],
        "selected_counts": dict(Counter(str(row.get("split")) for row in selected)),
        "intended_new_gateway_requests": intended_requests,
        "total_gateway_request_ceiling": 120,
        "retries": 0,
        "resends": 0,
        "qdrant_counts_before": qdrant_before,
        "started_at_unix": time.time(),
    }
    invocation_path = output_root / "invocations" / f"{args.mode}_{int(time.time())}.json"
    _write(invocation_path, invocation)

    new_calls = 0
    for row in selected:
        for arm in args.arms:
            successful = _existing_success(output_root, row, arm)
            if successful is not None:
                record, sent = successful, False
            else:
                base_path = _record_path(output_root, row, arm)
                path = base_path
                if args.repair_failed and args.request_suffix:
                    path = _record_path(output_root, row, arm, args.request_suffix)
                reference_record = None
                replay_ids = None
                if args.replay_reference_root is not None:
                    reference_path = _record_path(args.replay_reference_root.resolve(), row, arm)
                    if not reference_path.exists():
                        raise SystemExit(f"missing completed replay reference: {reference_path}")
                    reference_record = json.loads(reference_path.read_text(encoding="utf-8"))
                    if reference_record.get("state") != "completed" or int(reference_record.get("http_status") or 0) != 200:
                        raise SystemExit(f"replay reference is not a successful HTTP-200 record: {reference_path}")
                    replay_ids = list(((reference_record.get("response") or {}).get("telemetry") or {}).get("evidence_candidate_ids") or [])
                record, sent = _one_arm(
                    args.endpoint,
                    row,
                    arm,
                    path,
                    args.timeout_s,
                    args.corpus_stem,
                    args.request_prefix,
                    evidence_replay_ids=replay_ids,
                    reference_record=reference_record,
                )
            new_calls += int(sent)
            print(json.dumps({
                "qid": row["qid"],
                "split": row["split"],
                "arm": arm,
                "state": record.get("state"),
                "http_status": record.get("http_status"),
                "elapsed_ms": record.get("elapsed_ms"),
                "new_call": sent,
            }, sort_keys=True), flush=True)

    qdrant_after = _qdrant_counts(args.qdrant_url, collections)
    summary = _aggregate(output_root, evaluator)
    invocation.update({
        "new_gateway_requests": new_calls,
        "qdrant_counts_after": qdrant_after,
        "qdrant_point_count_delta": {
            collection: (qdrant_after.get(collection) - qdrant_before.get(collection))
            if qdrant_after.get(collection) is not None and qdrant_before.get(collection) is not None else None
            for collection in collections
        },
        "summary": summary,
        "completed_at_unix": time.time(),
    })
    _write(invocation_path, invocation)
    _write(output_root / "summary.json", summary)
    print(json.dumps({"invocation": str(invocation_path), "new_gateway_requests": new_calls, "summary": summary}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, httpx.HTTPError) as exc:
        print(f"m16j paired evaluation refused: {exc}", file=sys.stderr)
        raise SystemExit(2)
