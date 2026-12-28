#!/usr/bin/env python3
"""Offline M16-K forensic audit for persisted Omni-RAG evaluations.

This module deliberately reads durable request/response records and evaluator
labels without sending requests.  The official score implementation follows
AllenAI MultiModalQA ``baselines/evaluate.py`` semantics: list-valued answers,
order-insensitive exact match, number normalization, and one-to-one span F1.
Gold labels are never placed in request material.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import re
import string
import unicodedata
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple


ARM_NAMES = ("production", "cross_source")


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _is_number(text: str) -> bool:
    try:
        float(text)
        return True
    except (TypeError, ValueError):
        return False


_NUMBER_WORDS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}


def _word_number(text: str) -> Optional[float]:
    words = text.replace("-", " ").split()
    if not words or any(word not in _NUMBER_WORDS and word not in {"and", "hundred", "thousand"} for word in words):
        return None
    total = 0
    current = 0
    for word in words:
        if word == "and":
            continue
        if word == "hundred":
            current = max(current, 1) * 100
        elif word == "thousand":
            total += max(current, 1) * 1000
            current = 0
        else:
            current += _NUMBER_WORDS[word]
    return float(total + current)


def _normalize_number(text: str) -> str:
    if _is_number(text):
        return str(float(text))
    value = _word_number(text)
    return str(value) if value is not None else text


def official_normalize_answer(text: Any) -> str:
    """Port of the official evaluator's _normalize_answer function."""
    exclude = set(string.punctuation)
    parts: List[str] = []
    for token in re.split(" |-", str(text).lower()):
        if not _is_number(token):
            token = "".join(ch for ch in token if ch not in exclude)
        token = re.sub(r"\b(a|an|the)\b", " ", token)
        token = " ".join(token.split())
        token = _normalize_number(token)
        if token.strip():
            parts.append(token)
    return " ".join(parts).strip()


def _answer_to_bags(answer: Any) -> Tuple[List[str], List[Set[str]]]:
    raw_spans = answer if isinstance(answer, (list, tuple)) else [answer]
    normalized = [official_normalize_answer(span) for span in raw_spans]
    return normalized, [set(span.split()) for span in normalized]


def _match_numbers_if_present(gold: Set[str], predicted: Set[str]) -> bool:
    gold_numbers = {word for word in gold if _is_number(word)}
    predicted_numbers = {word for word in predicted if _is_number(word)}
    return not gold_numbers or bool(gold_numbers.intersection(predicted_numbers))


def _bag_f1(predicted: Set[str], gold: Set[str]) -> float:
    intersection = len(gold.intersection(predicted))
    precision = 1.0 if not predicted else intersection / float(len(predicted))
    recall = 1.0 if not gold else intersection / float(len(gold))
    if precision == 0.0 and recall == 0.0:
        return 0.0
    return (2 * precision * recall) / (precision + recall)


def official_list_em(predicted: Any, gold: Any) -> float:
    predicted_spans, _ = _answer_to_bags(predicted)
    gold_spans, _ = _answer_to_bags(gold)
    return float(set(predicted_spans) == set(gold_spans) and len(predicted_spans) == len(gold_spans))


def official_list_f1(predicted: Any, gold: Any) -> float:
    _, predicted_bags = _answer_to_bags(predicted)
    _, gold_bags = _answer_to_bags(gold)
    if not gold_bags and not predicted_bags:
        return 0.0
    if len(predicted_bags) > 12 or len(gold_bags) > 12:
        raise ValueError("unexpectedly large MultiModalQA answer list")
    @lru_cache(maxsize=None)
    def best_score(gold_index: int, remaining_predicted: Tuple[int, ...]) -> float:
        if gold_index >= len(gold_bags) or not remaining_predicted:
            return 0.0
        score = best_score(gold_index + 1, remaining_predicted)  # leave this gold span unmatched
        for predicted_index in remaining_predicted:
            if _match_numbers_if_present(gold_bags[gold_index], predicted_bags[predicted_index]):
                remainder = tuple(item for item in remaining_predicted if item != predicted_index)
                score = max(score, _bag_f1(predicted_bags[predicted_index], gold_bags[gold_index]) + best_score(gold_index + 1, remainder))
        return score

    best = best_score(0, tuple(range(len(predicted_bags))))
    return round(best / max(len(gold_bags), len(predicted_bags)), 2)


def local_normalize(text: Any) -> str:
    value = unicodedata.normalize("NFKC", str(text or "")).lower()
    value = re.sub(r"\[[^\]]{1,80}\]", " ", value)
    value = value.replace("answer:", " ")
    value = value.translate(str.maketrans("", "", string.punctuation))
    return " ".join(token for token in value.split() if token not in {"a", "an", "the"})


def local_f1(predicted: Any, gold: Any) -> float:
    predicted_tokens = local_normalize(predicted).split()
    gold_tokens = local_normalize(gold).split()
    if not predicted_tokens or not gold_tokens:
        return float(predicted_tokens == gold_tokens)
    overlap = Counter(predicted_tokens) & Counter(gold_tokens)
    common = sum(overlap.values())
    if not common:
        return 0.0
    precision = common / len(predicted_tokens)
    recall = common / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def local_em(predicted: Any, gold: Any) -> bool:
    return local_normalize(predicted) == local_normalize(gold)


def gold_answers(gold: Mapping[str, Any]) -> List[str]:
    values: List[str] = []
    for item in gold.get("answers") or []:
        value = item.get("answer") if isinstance(item, Mapping) else item
        if isinstance(value, list):
            values.extend(str(part) for part in value)
        elif value is not None:
            values.append(str(value))
    return [value for value in values if value.strip()]


def response_of(record: Mapping[str, Any]) -> Dict[str, Any]:
    value = record.get("response")
    return value if isinstance(value, dict) else {}


def raw_answer(record: Mapping[str, Any]) -> str:
    return str(response_of(record).get("answer") or "")


def clean_citations(text: str) -> str:
    return re.sub(r"\s*\[[^\[\]]+\]", "", text or "").strip()


def extract_leading_answer(text: str) -> str:
    """A gold-blind diagnostic only; it is not used in historical scoring."""
    value = clean_citations(text)
    if re.match(r"(?i)^(unable to answer|insufficient evidence|i cannot|the provided evidence does not)", value):
        return ""
    binary = re.match(r"(?i)^(yes|no)\b", value)
    if binary:
        return binary.group(1).lower()
    labeled = re.search(r"(?is)(?:^|\n)\s*answer\s*[:：]\s*(.*)$", value)
    if labeled:
        return labeled.group(1).strip().splitlines()[0].strip()
    return value


def _aliases(value: Any) -> Set[str]:
    text = str(value or "").strip()
    if not text:
        return set()
    return {text, text.split(":", 1)[1] if ":" in text else text}


def supporting_context(gold: Mapping[str, Any]) -> Dict[str, Dict[str, str]]:
    result: Dict[str, Dict[str, str]] = {}
    for item in gold.get("supporting_context") or []:
        doc_id = str(item.get("doc_id") or "").strip()
        part = str(item.get("doc_part") or "").strip()
        if doc_id:
            result[doc_id] = {"doc_id": doc_id, "doc_part": part}
    return result


def matched_support(ids: Iterable[str], support: Mapping[str, Mapping[str, str]]) -> Set[str]:
    normalized: Set[str] = set()
    for value in ids:
        normalized.update(_aliases(value))
    matched: Set[str] = set()
    for doc_id, item in support.items():
        aliases = _aliases(doc_id) | _aliases(f"{item.get('doc_part')}:{doc_id}")
        if normalized.intersection(aliases):
            matched.add(doc_id)
    return matched


def recursive_ids(value: Any) -> Set[str]:
    ids: Set[str] = set()
    if isinstance(value, Mapping):
        for key in ("candidate_id", "evidence_id", "item_id", "source_id", "document_id", "doc_id"):
            item = value.get(key)
            if isinstance(item, str) and item.strip():
                ids.add(item.strip())
        for child in value.values():
            if isinstance(child, (Mapping, list, tuple)):
                ids.update(recursive_ids(child))
    elif isinstance(value, (list, tuple)):
        for child in value:
            ids.update(recursive_ids(child))
    return ids


def _candidate_ids_from_trace(response: Mapping[str, Any]) -> Set[str]:
    telemetry = response.get("telemetry") or {}
    trace = telemetry.get("retrieval_trace") or {}
    final = trace.get("final_retrieval") or trace.get("final") or {}
    if isinstance(final, Mapping):
        ids = {str(item.get("candidate_id")) for item in final.get("candidates") or [] if item.get("candidate_id")}
        ids.update(str(value) for value in final.get("candidate_ids") or [] if value)
        if ids:
            return ids
    return {str(item.get("candidate_id")) for item in telemetry.get("stage_ledger") or [] if item.get("candidate_id")}


def _channel_ids(response: Mapping[str, Any], channel: str) -> Set[str]:
    stats = (response.get("telemetry") or {}).get("multimodal_channel_stats") or {}
    return {str(value) for value in (stats.get(channel) or {}).get("candidate_ids") or [] if value}


def _fusion_ids(response: Mapping[str, Any]) -> Set[str]:
    stats = (response.get("telemetry") or {}).get("multimodal_channel_stats") or {}
    return {str(value) for value in (stats.get("_fusion") or {}).get("candidate_ids") or [] if value}


def _reader_dispatch(response: Mapping[str, Any]) -> Dict[str, Any]:
    telemetry = response.get("telemetry") or {}
    dispatches = telemetry.get("reader_dispatches") or []
    if dispatches and isinstance(dispatches[0], dict):
        return dispatches[0]
    # M16-M live responses expose the same evidence/terminal facts in the
    # top-level telemetry ledger rather than the older reader_dispatches list.
    # Keep this fallback diagnostic-only; it does not infer unavailable prompt
    # or provider-call fields.
    inference = telemetry.get("inference_dispatches") or {}
    completed = int(inference.get("completed_generation_count") or 0) > 0
    selected_ids = [str(value) for value in telemetry.get("evidence_candidate_ids") or [] if value]
    delivered_ids = sorted(recursive_ids(response.get("evidence") or []))
    image_ids = [str(value) for value in telemetry.get("context_image_candidate_ids") or [] if value]
    return {
        "terminal_state": "COMPLETED" if completed else "UNRESOLVED",
        "evidence_contract": {
            "selected_evidence_ids": selected_ids,
            "delivered_canonical_evidence_ids": delivered_ids,
        },
        "media": [{"candidate_id": value} for value in image_ids],
    }


def _evidence_stages(record: Mapping[str, Any], gold: Mapping[str, Any]) -> Dict[str, Any]:
    response = response_of(record)
    telemetry = response.get("telemetry") or {}
    arm = str(record.get("arm") or "")
    support = supporting_context(gold)
    required_count = len(support)
    text_ids = _channel_ids(response, "text")
    visual_ids = _channel_ids(response, "visual")
    fusion_ids = _fusion_ids(response)
    retrieval_ids = fusion_ids if arm == "cross_source" and fusion_ids else _candidate_ids_from_trace(response)
    dispatch = _reader_dispatch(response)
    contract = dispatch.get("evidence_contract") or {}
    selected_ids = {str(value) for value in contract.get("selected_evidence_ids") or [] if value}
    delivered_ids = {str(value) for value in contract.get("delivered_canonical_evidence_ids") or [] if value}
    if not delivered_ids:
        delivered_ids = recursive_ids(response.get("evidence") or [])
    stage_ids: Dict[str, Set[str]] = {
        "channel_union": text_ids | visual_ids,
        "retrieved": retrieval_ids,
        "fusion": fusion_ids,
        "selected": selected_ids,
        "delivered": delivered_ids,
    }
    matched = {name: matched_support(ids, support) for name, ids in stage_ids.items()}
    complete = {name: len(value) == required_count for name, value in matched.items()}
    image_support = {doc_id for doc_id, item in support.items() if item.get("doc_part") == "image"}
    image_candidates = set(str(value) for value in telemetry.get("context_image_candidate_ids") or [])
    media = dispatch.get("media") or []
    context_images_delivered = int(telemetry.get("context_images_delivered") or 0)
    native_payload = bool(media and context_images_delivered > 0)
    required_image_native_payload = bool(
        image_support
        and image_candidates
        and matched_support(image_candidates, {key: support[key] for key in image_support})
        and native_payload
    )
    blocks = (contract.get("pack_observation") or {}).get("blocks") or []
    table_support = {doc_id for doc_id, item in support.items() if item.get("doc_part") == "table"}
    table_blocks = [block for block in blocks if str(block.get("candidate_id") or "").startswith("table:")]
    table_serialized = bool(table_blocks and any(int(block.get("delivered_text_chars") or 0) > 0 for block in table_blocks))
    delivered_table_ids = {
        str(block.get("candidate_id"))
        for block in table_blocks
        if int(block.get("delivered_text_chars") or 0) > 0
    }
    required_table_serialized = bool(table_support and matched_support(delivered_table_ids, {key: support[key] for key in table_support}))
    context_truncated = bool(telemetry.get("context_truncated_candidate_ids") or telemetry.get("context_omitted_candidate_ids") or any(block.get("truncated") for block in blocks))
    return {
        "required_support_count": required_count,
        "required_support_ids": sorted(support),
        "stage_candidate_counts": {name: len(ids) for name, ids in stage_ids.items()},
        "stage_matched_support_counts": {name: len(value) for name, value in matched.items()},
        "stage_complete": complete,
        "channel_candidate_ids": sorted(text_ids | visual_ids),
        "fusion_candidate_ids": sorted(fusion_ids),
        "retrieved_candidate_ids": sorted(retrieval_ids),
        "selected_evidence_ids": sorted(selected_ids),
        "delivered_evidence_ids": sorted(delivered_ids),
        "image_native_candidate_ids": sorted(image_candidates),
        "context_images_delivered": context_images_delivered,
        "native_image_payload_delivered": native_payload,
        "required_image_native_payload_delivered": required_image_native_payload,
        "table_serialized": table_serialized,
        "required_table_serialized": required_table_serialized,
        "context_truncated_or_omitted": context_truncated,
        "reader_prompt_chars": int(dispatch.get("prompt_chars") or 0),
        "reader_evidence_budget_requested": int(telemetry.get("evidence_budget_requested") or 0),
        "reader_evidence_budget_used": int(telemetry.get("evidence_budget_used") or 0),
        "reader_media_count": len(media),
        "reader_media_bytes": sum(int(item.get("length") or 0) for item in media if isinstance(item, Mapping)),
        "reader_fingerprint_status": telemetry.get("reader_input_fingerprint_status"),
        "citation_verifier_status": telemetry.get("citation_verifier_status"),
        "evidence_contract": contract,
    }


def _structural_citation(response: Mapping[str, Any]) -> bool:
    citations = response.get("citations") or []
    if not citations:
        return False
    citation_ids = recursive_ids(citations)
    evidence_ids = recursive_ids(response.get("evidence") or [])
    return bool(citation_ids) and citation_ids.issubset(evidence_ids)


def _pattern(raw: str, response: Mapping[str, Any], official_em: bool, extracted_em: bool) -> str:
    if not raw.strip():
        return "EMPTY_OUTPUT"
    if re.match(r"(?i)^(unable to answer|insufficient evidence|i cannot|the provided evidence does not)", raw.strip()):
        return "ABSTENTION_TEXT"
    if extracted_em and not official_em:
        return "ANSWER_EXTRACTION_CONTAMINATION"
    if re.search(r"\[[^\]]+\]", raw):
        return "EXPLANATION_OR_CITATION_CONTAMINATION"
    if isinstance(response.get("answer"), list):
        return "LIST_VALUED_OUTPUT"
    return "NON_EXACT_READER_OUTPUT"


def score_case(record: Mapping[str, Any], gold: Mapping[str, Any], historical: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    response = response_of(record)
    answers = gold_answers(gold)
    raw = raw_answer(record)
    cleaned = clean_citations(raw)
    extracted = extract_leading_answer(raw)
    official_raw_em = any(official_list_em(raw, answer_list) for answer_list in [answers])
    official_raw_f1 = max((official_list_f1(raw, answers),), default=0.0)
    official_clean_em = official_list_em(cleaned, answers)
    official_clean_f1 = official_list_f1(cleaned, answers)
    official_extracted_em = official_list_em(extracted, answers)
    official_extracted_f1 = official_list_f1(extracted, answers)
    local_em_value = any(local_em(raw, answer) for answer in answers)
    local_f1_value = max((local_f1(raw, answer) for answer in answers), default=0.0)
    stage = _evidence_stages(record, gold)
    outcome = str(response.get("outcome") or "")
    reader_completed = str(_reader_dispatch(response).get("terminal_state") or "") in {"COMPLETED", "ANSWERED", ""}
    if record.get("state") != "completed" or int(record.get("http_status") or 0) != 200:
        first_loss = "HTTP_OR_RESPONSE_FAILURE"
    elif outcome == "FAILED":
        first_loss = "INFERENCE_BUDGET_OR_READER_FAILURE"
    elif str(record.get("arm")) == "cross_source" and not stage["stage_complete"]["channel_union"]:
        first_loss = "CHANNEL_RETRIEVAL"
    elif str(record.get("arm")) == "cross_source" and not stage["stage_complete"]["fusion"]:
        first_loss = "RRF_FUSION"
    elif str(record.get("arm")) != "cross_source" and not stage["stage_complete"]["retrieved"]:
        first_loss = "RETRIEVAL"
    elif not stage["stage_complete"]["selected"]:
        first_loss = "EVIDENCE_SELECTION"
    elif not stage["stage_complete"]["delivered"]:
        first_loss = "EVIDENCE_DELIVERY"
    elif str(response.get("abstained")).lower() == "true" or outcome == "ABSTAINED_NO_EVIDENCE":
        first_loss = "UNSUPPORTED_ABSTENTION_WITH_COMPLETE_SUPPORT" if stage["stage_complete"]["delivered"] else "UNKNOWN"
    elif not reader_completed or not raw.strip():
        first_loss = "READER_OR_FORMAT_FAILURE"
    elif official_raw_em:
        first_loss = "NONE"
    elif official_extracted_em and not official_raw_em:
        first_loss = "ANSWER_EXTRACTION_CONTAMINATION"
    elif raw.strip():
        first_loss = "READER_OR_SEMANTIC_GRADING"
    else:
        first_loss = "UNKNOWN"
    historical_match = None
    if historical is not None:
        historical_match = {
            "answer_em_same": bool(historical.get("answer_em")) == bool(local_em_value),
            "answer_f1_delta": round(float(historical.get("answer_f1") or 0.0) - float(local_f1_value), 6),
        }
    return {
        "qid": gold.get("qid"),
        "split": gold.get("split"),
        "arm": record.get("arm"),
        "question": gold.get("question"),
        "question_type": gold.get("question_type"),
        "required_modalities": gold.get("required_modalities") or [],
        "gold_answer_cardinality": len(answers),
        "gold_answers": answers,
        "raw_answer": raw,
        "cleaned_answer": cleaned,
        "diagnostic_extracted_answer": extracted,
        "official_raw_em": bool(official_raw_em),
        "official_raw_f1": round(float(official_raw_f1), 4),
        "official_clean_em": bool(official_clean_em),
        "official_clean_f1": round(float(official_clean_f1), 4),
        "official_extracted_em": bool(official_extracted_em),
        "official_extracted_f1": round(float(official_extracted_f1), 4),
        "local_em": bool(local_em_value),
        "local_f1": round(float(local_f1_value), 4),
        "answer_pattern": _pattern(raw, response, bool(official_raw_em), bool(official_extracted_em)),
        "outcome": response.get("outcome"),
        "status": response.get("status"),
        "abstained": bool(response.get("abstained")),
        "structural_citation_ok": _structural_citation(response),
        "citation_count": len(response.get("citations") or []),
        "stages": stage,
        "first_loss": first_loss,
        "historical_comparison": historical_match,
        "timings_ms": response.get("timings_ms") or {},
        "usage": response.get("usage") or {},
        "reader_model": _reader_dispatch(response).get("provider_model") or _reader_dispatch(response).get("model"),
    }


def _mean(rows: Sequence[Mapping[str, Any]], key: str) -> Optional[float]:
    values = [float(row[key]) for row in rows if row.get(key) is not None]
    return round(sum(values) / len(values), 4) if values else None


def _group_summary(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "records": len(rows),
        "official_raw_em": sum(bool(row.get("official_raw_em")) for row in rows),
        "official_raw_f1_mean": _mean(rows, "official_raw_f1"),
        "official_clean_em": sum(bool(row.get("official_clean_em")) for row in rows),
        "official_clean_f1_mean": _mean(rows, "official_clean_f1"),
        "diagnostic_extracted_em": sum(bool(row.get("official_extracted_em")) for row in rows),
        "diagnostic_extracted_f1_mean": _mean(rows, "official_extracted_f1"),
        "local_em": sum(bool(row.get("local_em")) for row in rows),
        "local_f1_mean": _mean(rows, "local_f1"),
        "answered_supported": sum(row.get("outcome") == "ANSWERED_SUPPORTED" for row in rows),
        "abstained": sum(row.get("outcome") == "ABSTAINED_NO_EVIDENCE" for row in rows),
        "failed": sum(row.get("outcome") == "FAILED" for row in rows),
        "complete_retrieval": sum(bool((row.get("stages") or {}).get("stage_complete", {}).get("retrieved")) for row in rows),
        "complete_selected": sum(bool((row.get("stages") or {}).get("stage_complete", {}).get("selected")) for row in rows),
        "complete_delivered": sum(bool((row.get("stages") or {}).get("stage_complete", {}).get("delivered")) for row in rows),
        "native_image_payload_delivered": sum(bool((row.get("stages") or {}).get("native_image_payload_delivered")) for row in rows),
        "required_image_native_payload_delivered": sum(bool((row.get("stages") or {}).get("required_image_native_payload_delivered")) for row in rows),
        "table_serialized": sum(bool((row.get("stages") or {}).get("table_serialized")) for row in rows),
        "required_table_serialized": sum(bool((row.get("stages") or {}).get("required_table_serialized")) for row in rows),
        "structural_citation_ok": sum(bool(row.get("structural_citation_ok")) for row in rows),
        "mean_retrieved_support_recall": _mean([
            {"v": ((row.get("stages") or {}).get("stage_matched_support_counts", {}).get("retrieved", 0) / max(1, (row.get("stages") or {}).get("required_support_count", 1)))}
            for row in rows
        ], "v"),
        "mean_delivered_support_recall": _mean([
            {"v": ((row.get("stages") or {}).get("stage_matched_support_counts", {}).get("delivered", 0) / max(1, (row.get("stages") or {}).get("required_support_count", 1)))}
            for row in rows
        ], "v"),
        "first_loss": dict(Counter(row.get("first_loss") for row in rows)),
        "answer_patterns": dict(Counter(row.get("answer_pattern") for row in rows)),
    }


def audit(
    requests_path: Path,
    evaluator_path: Path,
    live_root: Path,
    output_path: Path,
    historical_scores_path: Optional[Path] = None,
) -> Dict[str, Any]:
    requests = read_jsonl(requests_path)
    evaluator_rows = read_jsonl(evaluator_path)
    evaluator = {str(row["qid"]): row for row in evaluator_rows}
    historical: Dict[Tuple[str, str], Dict[str, Any]] = {}
    if historical_scores_path and historical_scores_path.is_file():
        for row in read_jsonl(historical_scores_path):
            historical[(str(row.get("qid")), str(row.get("arm")))] = row
    records: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for path in sorted((live_root / "cases").glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        key = (str(record.get("qid")), str(record.get("arm")))
        current = records.get(key)
        if current is None or float(record.get("completed_at_unix") or 0) > float(current.get("completed_at_unix") or 0):
            records[key] = record
    cases = [score_case(record, evaluator[str(record["qid"])], historical.get(key)) for key, record in sorted(records.items()) if str(record.get("qid")) in evaluator]
    write_jsonl(output_path.with_suffix(".cases.jsonl"), cases)
    by_arm = {arm: _group_summary([row for row in cases if row.get("arm") == arm]) for arm in ARM_NAMES}
    by_qtype: Dict[str, Any] = {}
    for qtype in sorted({str(row.get("question_type")) for row in cases}):
        by_qtype[qtype] = {arm: _group_summary([row for row in cases if row.get("question_type") == qtype and row.get("arm") == arm]) for arm in ARM_NAMES}
    by_modality: Dict[str, Any] = {}
    for modality in sorted({"+".join(sorted(row.get("required_modalities") or [])) for row in cases}):
        by_modality[modality] = {arm: _group_summary([row for row in cases if "+".join(sorted(row.get("required_modalities") or [])) == modality and row.get("arm") == arm]) for arm in ARM_NAMES}
    transitions: Counter[str] = Counter()
    case_by_key = {(row["qid"], row["arm"]): row for row in cases}
    for qid in sorted({row["qid"] for row in cases}):
        p = case_by_key.get((qid, "production"))
        c = case_by_key.get((qid, "cross_source"))
        if p and c:
            transitions[f"{int(bool(p['official_raw_em']))}->{int(bool(c['official_raw_em']))}"] += 1
    request_fields = sorted({key for row in requests for key in row.keys()})
    historical_checks = [row.get("historical_comparison") for row in cases if row.get("historical_comparison") is not None]
    summary = {
        "schema": "omni-rag-m16k-forensics-v1",
        "official_evaluator_reference": "https://github.com/allenai/multimodalqa/blob/master/baselines/evaluate.py",
        "requests_count": len(requests),
        "durable_unique_records": len(cases),
        "request_manifest_fields": request_fields,
        "by_arm": by_arm,
        "by_question_type": by_qtype,
        "by_required_modality": by_modality,
        "paired_official_raw_em_transitions": dict(transitions),
        "historical_local_score_reconciliation": {
            "rows_compared": len(historical_checks),
            "em_mismatches": sum(not item.get("answer_em_same") for item in historical_checks),
            "max_f1_delta": max((abs(float(item.get("answer_f1_delta") or 0)) for item in historical_checks), default=0.0),
        },
        "gold_separation": {
            "gold_fields_in_request_manifest": sorted(set(request_fields).intersection({"answer", "answers", "supporting_context", "metadata_context_ids", "intermediate_answers", "gold"})),
            "gold_fields_sent_by_this_audit": [],
        },
        "cases_path": str(output_path.with_suffix(".cases.jsonl")),
    }
    write_json(output_path, summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--evaluator", type=Path, required=True)
    parser.add_argument("--live-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--historical-scores", type=Path)
    args = parser.parse_args()
    summary = audit(args.requests, args.evaluator, args.live_root, args.output, args.historical_scores)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
