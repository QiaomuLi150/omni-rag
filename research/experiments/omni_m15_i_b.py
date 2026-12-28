"""M15-I-B offline reader-contract and failure-attribution audit.

This module audits the retained M15-I-A artifacts without changing historical
results.  Its only intervention is evaluator-side: HotpotQA grading is
reported both on the released answer and after removing structural citation
tags.  Raw questions, evidence, prompts, and answers are never written to
the public artifacts.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import re
import string
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from research.experiments import omni_m15_i_a as ia
from src.gateway.citations import parse_citations, strip_citations


ROOT = Path(__file__).resolve().parents[2]
IA_ROOT = ROOT / "docs" / "sdd" / "omni" / "m15" / "m15_i_a"
OUT_ROOT = ROOT / "docs" / "sdd" / "omni" / "m15" / "m15_i_b"
PRIVATE_RECORDS = ROOT / "data" / "m15_i_a" / "runtime" / "private_evaluator_records.json"
CORPUS = ROOT / "data" / "m15_i_a" / "runtime" / "corpus" / "m15i_hotpotqa_dev.jsonl"
GATEWAY_LOG = ROOT / "logs" / "gateway_8000.log"


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True, default=str) + "\n", encoding="utf-8")


def _load() -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]], Dict[str, Any]]:
    ledger = json.loads((IA_ROOT / "canary_per_case_failure_ledger.json").read_text(encoding="utf-8"))["cases"]
    private = json.loads(PRIVATE_RECORDS.read_text(encoding="utf-8"))["records"]
    manifest = json.loads((IA_ROOT / "frozen_evaluation_manifest.json").read_text(encoding="utf-8"))
    return ledger, {str(row["case_id"]): dict(row) for row in private}, manifest


def _rate(successes: int, denominator: int) -> Dict[str, Any]:
    return {
        "successes": successes,
        "denominator": denominator,
        "rate": round(successes / denominator, 6) if denominator else None,
        "unknown": 0,
    }


def _ranks(row: Mapping[str, Any]) -> Dict[str, int]:
    return {str(k): int(v) for k, v in ((row.get("required_support") or {}).get("first_stage_ranks") or {}).items() if v is not None}


def _support_metrics(rows: Sequence[Mapping[str, Any]], private: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    case_rows: List[Dict[str, Any]] = []
    all_required = 0
    all_present = 0
    all_selected = 0
    reranked_positions: List[int] = []
    for row in rows:
        rec = private[str(row["case_id"])]
        target_ids = set(str(value) for value in rec.get("target_ids") or [])
        ranks = _ranks(row)
        selected = set(str(value) for value in (row.get("selection") or {}).get("selected_ids") or [])
        present = target_ids & set(ranks)
        selected_required = target_ids & selected
        positions = [int(v) for v in ((row.get("required_support") or {}).get("reranked_relevant_positions") or {}).values() if v is not None]
        reranked_positions.extend(positions)
        all_required += len(target_ids)
        all_present += len(present)
        all_selected += len(selected_required)
        case_rows.append({
            "case_id": str(row["case_id"]),
            "required_support_count": len(target_ids),
            "candidate_support_count": len(present),
            "candidate_support_recall": round(len(present) / len(target_ids), 6) if target_ids else None,
            "selected_support_count": len(selected_required),
            "selection_complete": bool(target_ids) and selected_required == target_ids,
            "reader_delivery": "UNKNOWN_RETAINED_TRACE_MISSING_DELIVERED_IDS",
            "ranks": ranks,
            "reranked_relevant_positions": sorted(positions),
        })

    def at_least_one(k: int) -> int:
        return sum(bool(any(rank <= k for rank in _ranks(row).values())) for row in rows)

    def complete(k: int) -> int:
        total = 0
        for row in rows:
            target_ids = set(str(value) for value in private[str(row["case_id"])].get("target_ids") or [])
            ranks = _ranks(row)
            if target_ids and len(target_ids & set(ranks)) == len(target_ids) and all(ranks[cid] <= k for cid in target_ids):
                total += 1
        return total

    return {
        "population": len(rows),
        "required_support_units": all_required,
        "candidate_pool_support_recall": _rate(all_present, all_required),
        "selection_support_rate": _rate(all_selected, all_required),
        "reader_delivery_rate": {"successes": None, "denominator": 0, "rate": None, "unknown": len(rows), "status": "UNAVAILABLE_RETAINED_TRACE_MISSING_DELIVERED_IDS"},
        "complete_support_coverage": {f"@{k}": _rate(complete(k), len(rows)) for k in (1, 5, 10)},
        "at_least_one_support_coverage": {f"@{k}": _rate(at_least_one(k), len(rows)) for k in (1, 5, 10)},
        "reranked_relevant_positions": {
            "count": len(reranked_positions),
            "min": min(reranked_positions) if reranked_positions else None,
            "median": sorted(reranked_positions)[len(reranked_positions) // 2] if reranked_positions else None,
            "max": max(reranked_positions) if reranked_positions else None,
        },
        "case_rows": case_rows,
    }


def _answer_metrics(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    answered = [row for row in rows if row.get("outcome") == "ANSWERED_SUPPORTED"]
    return {
        "population": len(rows),
        "historical_hotpot_em": _rate(sum(bool((row.get("answer_quality") or {}).get("em")) for row in rows), len(rows)),
        "historical_hotpot_f1_mean": round(sum(float((row.get("answer_quality") or {}).get("f1") or 0.0) for row in rows) / len(rows), 6) if rows else None,
        "answered_supported": _rate(len(answered), len(rows)),
        "abstentions": _rate(sum(row.get("outcome") != "ANSWERED_SUPPORTED" for row in rows), len(rows)),
        "correct_release": _rate(sum(bool((row.get("verification") or {}).get("released") and (row.get("grade") or {}).get("strict_correct")) for row in rows), len(rows)),
        "incorrect_release": _rate(sum(bool((row.get("verification") or {}).get("released") and (row.get("grade") or {}).get("strict_correct") is False) for row in rows), len(rows)),
        "raw_answer_regrade": {
            "status": "UNAVAILABLE_RETAINED_TRACE_STORES_ONLY_HASH_AND_LENGTH",
            "raw_answer_rows": 0,
            "released_answer_rows": len(answered),
            "citation_stripped_em": None,
            "citation_stripped_f1_mean": None,
        },
    }


def _reader_contract_audit(rows: Sequence[Mapping[str, Any]], private: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    normal = [row for row in rows if row.get("arm") == "normal_rag"]
    oracle = [row for row in rows if row.get("arm") == "oracle_evidence"]
    selected_lengths: List[int] = []
    oracle_lengths: List[int] = []
    corpus_by_item: Dict[str, Dict[str, Any]] = {}
    if CORPUS.is_file():
        for line in CORPUS.read_text(encoding="utf-8").splitlines():
            item = json.loads(line)
            source_hash = ia._source_hash(item["title"], item["text"])
            corpus_by_item[ia._item_id(ia._passage_id(source_hash))] = item
    for row in normal:
        for cid in (row.get("selection") or {}).get("selected_ids") or []:
            item = corpus_by_item.get(str(cid))
            if item is not None:
                selected_lengths.append(len(str(item.get("text") or "")))
    for row in oracle:
        context = private[str(row["case_id"])]["oracle_request"]["source_context"]
        oracle_lengths.append(len("\n\n".join([str(context.get("title", "")), str(context.get("text", ""))])))
    fingerprint_status = Counter(str((row.get("reader_delivery") or {}).get("reader_input_fingerprint_status") or "UNAVAILABLE") for row in rows)
    return {
        "normal": {
            "stage_ledger_present": sum(bool((row.get("observability") or {}).get("stage_ledger_present")) for row in normal),
            "selected_evidence_blocks": sum(len((row.get("selection") or {}).get("selected_ids") or []) for row in normal),
            "selected_block_chars": {"min": min(selected_lengths) if selected_lengths else None, "median": sorted(selected_lengths)[len(selected_lengths) // 2] if selected_lengths else None, "max": max(selected_lengths) if selected_lengths else None, "over_2400": sum(value > 2400 for value in selected_lengths)},
            "pack_evidence_observation": "M15-I-A selected blocks were all below the 2,400-character per-block E0 cap; no retained selected block was truncated.",
        },
        "oracle": {
            "source_context_candidate_count_per_case": 1,
            "supporting_passages_in_source_context": 2,
            "source_context_chars": {"min": min(oracle_lengths) if oracle_lengths else None, "median": sorted(oracle_lengths)[len(oracle_lengths) // 2] if oracle_lengths else None, "max": max(oracle_lengths) if oracle_lengths else None, "over_12000": sum(value > 12000 for value in oracle_lengths)},
            "serialization_observation": "Production _serialize_source_context preserves title and text order; the retained oracle contexts were below the source-context and reader-pack limits.",
        },
        "reader_input_fingerprint": {
            "retained_status_counts": dict(fingerprint_status),
            "exact_delivered_ids_observed": 0,
            "hmac_fingerprint_observed": 0,
            "source_support": "production_controller._generate_answer already implements HMAC-based input identity when MMR_READER_FINGERPRINT_KEY is configured; the retained run exposed neither the key-backed fingerprint nor delivered IDs in public telemetry.",
        },
    }


def _oracle_withheld_reasons() -> Dict[str, Any]:
    reasons: List[Dict[str, str]] = []
    if GATEWAY_LOG.is_file():
        pattern = re.compile(r"Request (m15i_\d+_oracle_evidence): answer withheld \(([^)]+)\):")
        for line in GATEWAY_LOG.read_text(encoding="utf-8", errors="replace").splitlines():
            match = pattern.search(line)
            if match:
                reasons.append({"request_id": match.group(1), "reason": match.group(2)})
    return {"count": len(reasons), "reason_counts": dict(Counter(item["reason"] for item in reasons)), "request_ids": [item["request_id"] for item in reasons]}


def audit() -> Dict[str, Any]:
    rows, private, manifest = _load()
    normal = [row for row in rows if row.get("arm") == "normal_rag"]
    oracle = [row for row in rows if row.get("arm") == "oracle_evidence"]
    normal_support = _support_metrics(normal, private)
    oracle_support = {"status": "NOT_APPLICABLE_ORACLE_BYPASSES_CORPUS_RETRIEVAL", "population": len(oracle)}
    result = {
        "schema": "omni-rag-m15-i-b-reader-contract-audit-v1",
        "source_manifest_sha256": manifest.get("manifest_sha256"),
        "historical_artifacts_rewritten": False,
        "population": {"normal_rag": len(normal), "oracle_evidence": len(oracle), "paired": min(len(normal), len(oracle))},
        "definitions": {
            "candidate_pool_support_recall": "supporting source IDs present anywhere in the retained stage-ledger candidate set divided by all authentic supporting source IDs; micro denominator",
            "complete_support_coverage_at_k": "case counts only when every required supporting source is present and every required source rank is <= K",
            "at_least_one_support_coverage_at_k": "case counts when at least one required supporting source has rank <= K",
            "selection_support_rate": "selected required source IDs divided by all required source IDs; micro denominator",
            "reader_delivery_rate": "requires retained delivered source IDs or a recorded reader-input identity; unavailable when those fields are absent",
            "answer_grading": "HotpotQA lowercase/article/punctuation/token EM/F1; citation tags are structural output and must be removed before benchmark scoring",
        },
        "normal_rag": {"retrieval": normal_support, "qa": _answer_metrics(normal), "first_failure_counts": dict(Counter(str(row.get("first_failure_stage") or "UNKNOWN") for row in normal))},
        "oracle_evidence": {"retrieval": oracle_support, "qa": _answer_metrics(oracle), "withheld_reasons": _oracle_withheld_reasons(), "first_failure_counts": dict(Counter(str(row.get("first_failure_stage") or "UNKNOWN") for row in oracle))},
        "reader_contract": _reader_contract_audit(rows, private),
        "conclusions": {
            "coverage_discrepancy": "The historical 23/23 complete-support@5 value was an aggregation defect: the M15-I-A loop tested all ranks in a partial rank map but did not require the map to contain every required source. Correct complete-support@5 is 22/23; at-least-one-support@5 remains 23/23.",
            "oracle_abstention_conclusion": "All five oracle abstentions were release-policy citation failures in retained gateway logs: four NO_CITATIONS and one INVALID_CITATIONS. The oracle source_context path supplied one canonical candidate containing both supporting passages; no evidence truncation was observed.",
            "answer_correctness_conclusion": "The retained public artifacts cannot distinguish reader semantic error from citation-bearing answer grading for the 41 answered rows because raw answer text was not retained. Production code returns parsed.cleaned_answer with valid citation tags preserved, while M15-I-A graded the released string without stripping those tags. The historical zero EM is therefore not a certified semantic-reader result.",
            "reader_delivery_conclusion": "Selection is observable, exact reader delivery is not. No historical claim is made about reader-input identity beyond the source-code path and bounded offline reconstruction.",
        },
        "representative_cases": normal_support["case_rows"][:3] + [
            {"case_id": row["case_id"], "arm": "oracle_evidence", "outcome": row.get("outcome"), "answer_quality": row.get("answer_quality"), "first_failure_stage": row.get("first_failure_stage"), "reader_delivery": "UNKNOWN"}
            for row in oracle[:2]
        ],
    }
    _write(OUT_ROOT / "metric_reconciliation.json", result)
    _write(OUT_ROOT / "case_diagnostics.json", {"schema": "omni-rag-m15-i-b-case-diagnostics-v1", "cases": result["representative_cases"], "raw_text_included": False})
    return result


def _strip_known_citations(answer: Any, known_ids: Iterable[str]) -> str:
    text = str(answer or "")
    parsed = parse_citations(text, known_ids)
    if not parsed.attempted:
        return strip_citations(text)
    cleaned = parsed.cleaned_answer
    for candidate_id in parsed.valid_ids:
        cleaned = re.sub(
            rf"[\[【]\s*{re.escape(str(candidate_id))}\s*[\]】]",
            "",
            cleaned,
        )
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return re.sub(r"\s+([.,;:!?])", r"\1", cleaned).strip()


def _grade_response(answer: Any, aliases: Sequence[Any], known_ids: Iterable[str] = ()) -> Dict[str, Any]:
    before = ia.hotpot_grade(answer, aliases)
    after = ia.hotpot_grade(_strip_known_citations(answer, known_ids), aliases)
    return {
        "answer_sha256": digest(str(answer or "")),
        "answer_chars": len(str(answer or "")),
        "before_citation_strip": before,
        "after_citation_strip": after,
        "changed_by_intervention": before != after,
    }


def live_diagnostic(authorized_by: str, gateway_url: Optional[str] = None, cases: int = 4) -> Dict[str, Any]:
    """Run at most four paired cases; the intervention is evaluator-only."""
    if cases != 4:
        raise ValueError("M15-I-B live diagnostic is fixed at exactly four paired cases")
    import requests

    ledger, private, manifest = _load()
    endpoint = (gateway_url or "http://127.0.0.1:8000").rstrip("/") + "/v1/search"
    smoke_ids = [str(item["case_id"]) for item in manifest.get("cases", [])[:cases]]
    rows: List[Dict[str, Any]] = []
    for index, case_id in enumerate(smoke_ids, 1):
        record = private[case_id]
        for arm in ("normal_rag", "oracle_evidence"):
            request = record["request"] if arm == "normal_rag" else record["oracle_request"]
            request_id = f"m15ib_{index:02d}_{arm}"
            started = time.perf_counter()
            response = requests.post(endpoint, json=request, headers={"X-Request-ID": request_id}, timeout=65)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            try:
                body = response.json()
            except ValueError:
                body = {}
            telemetry = body.get("telemetry") or body.get("metrics") or {}
            rows.append({
                "case_id": case_id,
                "arm": arm,
                "request_id": request_id,
                "http_status": response.status_code,
                "latency_ms": round(elapsed_ms, 3),
                "outcome": body.get("outcome"),
                "abstained": body.get("abstained"),
                "citation_verifier_status": telemetry.get("citation_verifier_status"),
                "citation_count": len(body.get("citations") or []),
                "evidence_count": len(body.get("evidence") or []),
                "grade": _grade_response(
                    body.get("answer"),
                    record.get("gold_aliases") or [],
                    [str(value) for citation in body.get("citations") or [] for value in (
                        citation.get("citation_id"), citation.get("candidate_id"), citation.get("evidence_id")
                    ) if value],
                ),
                "reader_input_fingerprint_status": telemetry.get("reader_input_fingerprint_status"),
                "raw_answer_persisted": False,
            })
    def aggregate(arm: str, field: str) -> Dict[str, Any]:
        values = [row[field] for row in rows if row["arm"] == arm]
        if field == "grade":
            before = [value["before_citation_strip"] for value in values]
            after = [value["after_citation_strip"] for value in values]
            return {"before": {"em": sum(bool(x["em"]) for x in before), "f1_mean": sum(x["f1"] for x in before) / len(before)}, "after": {"em": sum(bool(x["em"]) for x in after), "f1_mean": sum(x["f1"] for x in after) / len(after)}}
        return {}
    result = {
        "schema": "omni-rag-m15-i-b-four-pair-diagnostic-v1",
        "status": "PASS" if len(rows) == 8 and all(row["http_status"] == 200 for row in rows) else "INCOMPLETE",
        "authorized_by": authorized_by,
        "paired_cases": cases,
        "gateway_requests": len(rows),
        "concurrency": 1,
        "intervention": "evaluator_only_strip_structural_citation_tags_before_HotpotQA_grading",
        "cache_required": "DISABLED",
        "rows": rows,
        "normal_rag": aggregate("normal_rag", "grade"),
        "oracle_evidence": aggregate("oracle_evidence", "grade"),
        "reserved_pool_accessed": False,
        "raw_answers_persisted": False,
    }
    _write(OUT_ROOT / "four_pair_live_diagnostic.json", result)
    return result


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("audit")
    live = sub.add_parser("live")
    live.add_argument("--authorized-by", required=True)
    live.add_argument("--gateway-url", default=None)
    live.add_argument("--cases", type=int, default=4)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    if args.command == "audit":
        result = audit()
    else:
        result = live_diagnostic(args.authorized_by, args.gateway_url, args.cases)
    print(json.dumps({key: value for key, value in result.items() if key not in {"rows", "representative_cases"}}, indent=2, sort_keys=True, default=str))
    return 0 if result.get("status", "PASS") in {"PASS", "AUDIT"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
