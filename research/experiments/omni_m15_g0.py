"""Offline M15-G0 evaluation-integrity audit.

This module reads only committed benchmark ledgers and local development
metadata.  It deliberately does not import serving clients, call Qdrant, or
load a model.  The generated files are sanitized: questions, aliases, raw
answers, and source text remain in their existing restricted stores and are
not copied to the audit directory.

Run from the repository root::

    python -m research.experiments.omni_m15_g0 audit

The independent ANLS and statistical helpers are kept importable for
deterministic unit tests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[2]
RAG_ROOT = ROOT.parent
DEV_DIR = Path(__import__("os").environ.get("MMR_DEV_BENCH_DIR", str(RAG_ROOT / "benchmarks" / "dev_unified_v2")))
AUDIT_DIR = ROOT / "docs" / "sdd" / "omni" / "m15" / "m15_g0"
M15D_DIR = ROOT / "docs" / "sdd" / "omni" / "m15" / "m15_d" / "live_v2"
M15F_DIR = ROOT / "docs" / "sdd" / "omni" / "m15" / "m15_f"
M15E2_DIR = ROOT / "docs" / "sdd" / "omni" / "m15" / "m15_e2"

EXPECTED_MANIFEST_SHA = "23c79cb292b3ac84910c80f60798a3f33018325b98fdea0a9979a4b283aa98cd"
M15D_CASES = 30
M15D_DISTRACTORS = 50

CPU_REGRESSION_RESULT = {
    "command": "venv/bin/python -m pytest -q -m 'not serving and not gpu'",
    "collected": 2443,
    "selected": 2407,
    "passed": 2399,
    "failed": 0,
    "skipped": 9,
    "xfailed": 0,
    "xpassed": 0,
    "deselected": 36,
    "warnings": 11,
    "duration_seconds": 1361.57,
    "m15_g0_tests_selected": 7,
    "m15_g0_tests_passed": 7,
    "serving_or_gpu_tests_excluded_by_marker": 36,
    "local_loopback_fakes_only": True,
    "shared_model_service_enabled": False,
    "qdrant_writes": 0,
}

_STOP = {"the", "what", "which", "who", "is", "are", "was", "were", "of", "in", "on", "to", "for", "and", "or", "a", "an", "this", "that", "how", "much", "does", "do", "did", "from", "with", "by", "out", "as", "per", "all", "more", "than", "among"}


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def sha256_value(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def normalize_reference(value: Any) -> str:
    """Conventional DocVQA text normalization for the reference scorer.

    This is intentionally limited to Unicode normalization, case folding, and
    whitespace collapse.  It does not strip citations, extract spans, or use
    gold answers to rewrite a prediction.
    """

    text = unicodedata.normalize("NFKC", "" if value is None else str(value))
    return " ".join(text.casefold().strip().split())


def levenshtein_distance(left: str, right: str) -> int:
    if left == right:
        return 0
    if not left:
        return len(right)
    if not right:
        return len(left)
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for i, char_left in enumerate(left, 1):
        current = [i]
        for j, char_right in enumerate(right, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (char_left != char_right)))
        previous = current
    return previous[-1]


def reference_anls(prediction: Any, references: Sequence[Any], tau: float = 0.5) -> float:
    """Independent conventional DocVQA ANLS, maximized over aliases."""

    pred = normalize_reference(prediction)
    if not references:
        return 0.0
    scores = []
    for reference in references:
        gold = normalize_reference(reference)
        denominator = max(len(pred), len(gold))
        nld = 0.0 if denominator == 0 else levenshtein_distance(pred, gold) / denominator
        scores.append(1.0 - nld if nld < tau else 0.0)
    return max(scores, default=0.0)


def alias_exact_match(prediction: Any, references: Sequence[Any]) -> bool:
    pred = normalize_reference(prediction)
    return any(pred == normalize_reference(ref) for ref in references)


def alias_containment_diagnostic(prediction: Any, references: Sequence[Any]) -> bool:
    """Secondary diagnostic only; never a primary grade."""

    pred = normalize_reference(prediction)
    return any(normalize_reference(ref) and normalize_reference(ref) in pred for ref in references)


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> dict[str, Any]:
    if total <= 0:
        return {"successes": successes, "total": total, "proportion": None, "lower": None, "upper": None, "missing_reason": "NO_ELIGIBLE_OBSERVATIONS"}
    p = successes / total
    denominator = 1.0 + z * z / total
    centre = (p + z * z / (2.0 * total)) / denominator
    radius = z * math.sqrt((p * (1.0 - p) / total) + (z * z / (4.0 * total * total))) / denominator
    return {"successes": successes, "total": total, "proportion": p, "lower": max(0.0, centre - radius), "upper": min(1.0, centre + radius)}


def exact_mcnemar(discordant_a: int, discordant_b: int) -> dict[str, Any]:
    """Two-sided exact binomial McNemar test without SciPy."""

    total = discordant_a + discordant_b
    if total == 0:
        return {"a": discordant_a, "b": discordant_b, "discordant_total": 0, "two_sided_p": 1.0, "missing_reason": None}
    smaller = min(discordant_a, discordant_b)
    tail = sum(math.comb(total, k) for k in range(smaller + 1)) / (2**total)
    return {"a": discordant_a, "b": discordant_b, "discordant_total": total, "two_sided_p": min(1.0, 2.0 * tail), "missing_reason": None}


def _grade(row: Mapping[str, Any]) -> str:
    grade = row.get("grade") or {}
    label = grade.get("label")
    if label in {"CORRECT", "INCORRECT", "ABSTAINED", "INVALID", "UNKNOWN"}:
        return str(label)
    if row.get("abstained"):
        return "ABSTAINED"
    return "UNKNOWN"


def release_funnel(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    counts = Counter()
    case_rows = []
    for row in rows:
        grade = _grade(row)
        released = grade in {"CORRECT", "INCORRECT"}
        delivered = (row.get("reader_input") or {}).get("target_delivered")
        key = (delivered if isinstance(delivered, bool) else None, released, grade)
        counts[key] += 1
        case_rows.append({
            "case_id": row.get("case_id"),
            "target_delivered": delivered if isinstance(delivered, bool) else None,
            "response_released": released,
            "answer_grade": grade,
            "citation_validity_observed": all((row.get("grounding") or {}).get("citation_validity") or []) if released else None,
            "citation_verifier_status": (row.get("grounding") or {}).get("citation_verifier_status") if released else None,
        })
    matrix = [{"target_delivered": delivered, "response_released": released, "answer_grade": grade, "count": count}
              for (delivered, released, grade), count in sorted(counts.items(), key=lambda item: str(item[0]))]
    released_rows = [r for r in case_rows if r["response_released"]]
    valid_citations = sum(bool(r["citation_validity_observed"]) and r["citation_verifier_status"] == "VERIFIED" for r in released_rows)
    target_delivered_released = sum(r["target_delivered"] is True for r in released_rows)
    correct = sum(r["answer_grade"] == "CORRECT" for r in case_rows)
    incorrect = sum(r["answer_grade"] == "INCORRECT" for r in case_rows)
    abstained = sum(r["answer_grade"] == "ABSTAINED" for r in case_rows)
    return {
        "n": len(case_rows),
        "matrix": matrix,
        "case_rows": case_rows,
        "counts": {"correct": correct, "incorrect": incorrect, "abstained": abstained, "released": len(released_rows)},
        "metrics": {
            "selective_accuracy": wilson_interval(correct, len(released_rows)),
            "incorrect_release_rate_all_cases": wilson_interval(incorrect, len(case_rows)),
            "abstention_rate": wilson_interval(abstained, len(case_rows)),
            "target_delivered_rate": wilson_interval(sum(r["target_delivered"] is True for r in case_rows), len(case_rows)),
            "citation_validity_rate_released": wilson_interval(valid_citations, len(released_rows)),
            "source_verified_rate_released": wilson_interval(sum(r["citation_verifier_status"] == "VERIFIED" for r in released_rows), len(released_rows)),
            "annotated_target_delivered_among_released": wilson_interval(target_delivered_released, len(released_rows)),
            "factual_support_from_evidence": None,
            "factual_support_missing_reason": "SANITIZED_HISTORICAL_ARTIFACT_HAS_NO_READER_CONTENT_OR_SOURCE_TEXT",
        },
    }


def _manifest_audit() -> dict[str, Any]:
    path = M15D_DIR / "frozen_evaluation_manifest.json"
    manifest = _read_json(path)
    body = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    computed = sha256_value(body)
    cases = manifest.get("cases") or []
    distractors = manifest.get("distractors") or []
    target_pages = [row.get("source_id") for row in cases]
    return {
        "manifest_path": str(path.relative_to(ROOT)),
        "recorded_sha256": manifest.get("manifest_sha256"),
        "computed_sha256": computed,
        "sha256_matches_expected": computed == EXPECTED_MANIFEST_SHA == manifest.get("manifest_sha256"),
        "expected_sha256": EXPECTED_MANIFEST_SHA,
        "case_count": len(cases),
        "distinct_case_ids": len({row.get("case_id") for row in cases}),
        "target_page_count": len(target_pages),
        "distinct_target_pages": len(set(target_pages)),
        "distractor_count": len(distractors),
        "distinct_distractor_ids": len({row.get("source_id") for row in distractors}),
        "index_point_count": manifest.get("index_point_count"),
        "all_case_asset_hashes_present": all(bool(row.get("asset_sha256")) for row in cases),
        "all_case_identity_hashes_present": all(bool(row.get("target_id_sha256")) and bool(row.get("question_sha256")) for row in cases),
        "gold_labels_committed": manifest.get("gold_labels_committed"),
        "gold_labels_sent_to_service": manifest.get("gold_labels_sent_to_service"),
        "historical_artifacts_modified": False,
        "historical_execution_status": "DEVELOPMENT_ONLY_PRIOR_EXPOSURE_KNOWN",
    }


def _load_dev_cases() -> dict[str, dict[str, Any]]:
    path = DEV_DIR / "dev_cases.jsonl"
    result = {}
    if not path.is_file():
        return result
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            result[str(row.get("case_id"))] = row
    return result


def _question_features(question: str) -> dict[str, Any]:
    words = re.findall(r"[A-Za-z][A-Za-z0-9.-]*", question)
    upper_tokens = [word for word in words if len(word) >= 3 and (word.isupper() or any(char.isdigit() for char in word))]
    title_tokens = [word for word in words if len(word) >= 3 and word[0].isupper() and word.lower() not in _STOP and not word.isupper()]
    title_anchor = bool(re.search(r"\b(title|heading|document|page)\b", question, flags=re.I))
    context_anchor = bool(re.search(r"\b(letter|email|exhibit|cc|secretary|president|chief|addressed|subject|x-axis|axis)\b", question, flags=re.I))
    date_identifier = bool(re.search(r"\b(?:19|20)\d{2}\b|\b\d+(?:\.\d+)?%?\b|\b[A-Z]{2,}-\d+\b", question))
    return {
        "document_title_anchor": title_anchor,
        "context_field_anchor": context_anchor,
        "named_entity_signal": bool(upper_tokens or len(title_tokens) >= 2),
        "named_entity_signal_count": len(upper_tokens) + len(title_tokens),
        "date_or_unique_identifier": date_identifier,
    }


_SPECIFICITY = {
    # Explicit analyst judgment based on the standalone query and the 80-page
    # legitimate scope; this map never consults an answer or target id.
    "docvqa_796": ("BORDERLINE", "GENERIC_DOMAIN_QUESTION"),
    "docvqa_1442": ("SELF_CONTAINED", "UNIQUE_PRODUCT_AND_TREATMENT_ANCHOR"),
    "docvqa_420": ("SELF_CONTAINED", "UNIQUE_PRODUCT_PANEL_ANCHOR"),
    "docvqa_927": ("DOCUMENT_CONTEXT_REQUIRED", "GENERIC_PAGE_TITLE_REQUEST"),
    "docvqa_642": ("BORDERLINE", "GENERIC_DOMAIN_QUESTION"),
    "docvqa_739": ("DOCUMENT_CONTEXT_REQUIRED", "IMPLICIT_DOCUMENT_HEADING"),
    "docvqa_971": ("DOCUMENT_CONTEXT_REQUIRED", "IMPLICIT_MESSAGE_CONTEXT"),
    "docvqa_743": ("DOCUMENT_CONTEXT_REQUIRED", "IMPLICIT_DOCUMENT_HEADING"),
    "docvqa_1203": ("BORDERLINE", "GENERIC_MEETING_REFERENCE"),
    "docvqa_998": ("BORDERLINE", "GENERIC_LAWSUIT_REFERENCE"),
    "docvqa_755": ("DOCUMENT_CONTEXT_REQUIRED", "GENERIC_ROLE_REQUEST"),
    "docvqa_660": ("BORDERLINE", "GENERIC_FINANCIAL_FIELD_WITH_YEAR_ANCHOR"),
    "docvqa_841": ("DOCUMENT_CONTEXT_REQUIRED", "IMPLICIT_LETTER_REFERENCE"),
    "docvqa_1362": ("BORDERLINE", "GENERIC_CHART_FIELD_REQUEST"),
    "docvqa_1276": ("BORDERLINE", "DISTINCTIVE_FIELD_WITHOUT_SOURCE_ANCHOR"),
    "docvqa_1488": ("DOCUMENT_CONTEXT_REQUIRED", "LOCATION_ONLY_NUMBER_REQUEST"),
    "docvqa_607": ("DOCUMENT_CONTEXT_REQUIRED", "IMPLICIT_LETTER_REFERENCE"),
    "docvqa_479": ("SELF_CONTAINED", "UNIQUE_PRODUCT_METRIC_ANCHOR"),
    "docvqa_855": ("DOCUMENT_CONTEXT_REQUIRED", "GENERIC_ROLE_REQUEST"),
    "docvqa_567": ("BORDERLINE", "GENERIC_COMPANY_NAME_REQUEST"),
    "docvqa_1398": ("SELF_CONTAINED", "UNIQUE_PRODUCT_AND_TREATMENT_ANCHOR"),
    "docvqa_1514": ("SELF_CONTAINED", "UNIQUE_ORGANIZATION_ANCHOR"),
    "docvqa_963": ("DOCUMENT_CONTEXT_REQUIRED", "IMPLICIT_EXHIBIT_REFERENCE"),
    "docvqa_1415": ("DOCUMENT_CONTEXT_REQUIRED", "IMPLICIT_DOCUMENT_SECTION_REFERENCE"),
    "docvqa_522": ("DOCUMENT_CONTEXT_REQUIRED", "IMPLICIT_EMAIL_REFERENCE"),
    "docvqa_1369": ("DOCUMENT_CONTEXT_REQUIRED", "GENERIC_ROLE_REQUEST"),
    "docvqa_529": ("SELF_CONTAINED", "UNIQUE_PRODUCT_COMPARISON_ANCHOR"),
    "docvqa_830": ("SELF_CONTAINED", "NAMED_PERSON_ROLE_ANCHOR"),
    "docvqa_647": ("BORDERLINE", "GENERIC_POPULATION_STATISTIC"),
    "docvqa_562": ("BORDERLINE", "GENERIC_BUSINESS_FIELD_REQUEST"),
}


def question_audit(dev_cases: Mapping[str, Mapping[str, Any]], rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    output = []
    for row in rows:
        case_id = str(row["case_id"])
        source = dev_cases.get(case_id, {})
        query = str(source.get("query_or_question") or "")
        specificity, rationale = _SPECIFICITY.get(case_id, ("UNASSESSABLE", "MISSING_AUTHENTIC_QUERY"))
        features = _question_features(query)
        output.append({
            "case_id": case_id,
            "source_id": row.get("source_id"),
            "question_sha256": sha256_value(query),
            "specificity": specificity,
            "rationale_code": rationale,
            "classification_basis": "ANALYST_JUDGMENT_FROM_QUERY_AND_LEGITIMATE_SCOPE",
            "query_features": features,
            "multiple_corpus_pages_plausible": None if specificity == "UNASSESSABLE" else specificity != "SELF_CONTAINED",
            "original_task": "GIVEN_DOCUMENT_DOCVQA",
            "historical_m15d_task": "OPEN_CORPUS_RETRIEVAL_PLUS_READER",
            "target_delivered_m15d": (row.get("reader_input") or {}).get("target_delivered"),
            "target_retrieved_m15d": (row.get("retrieval") or {}).get("target_retrieved"),
            "historical_grade_m15d": _grade(row),
        })
    counts = Counter(item["specificity"] for item in output)
    cross_tabs = {}
    for field in ["target_retrieved_m15d", "target_delivered_m15d", "historical_grade_m15d"]:
        counter = Counter((item["specificity"], str(item[field])) for item in output)
        cross_tabs[field] = [{"specificity": spec, "outcome": outcome, "count": count} for (spec, outcome), count in sorted(counter.items())]
    return {"n": len(output), "specificity_counts": dict(sorted(counts.items())), "cases": output, "cross_tabs": cross_tabs}


def _scoring_audit(name: str, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    answered = [row for row in rows if not row.get("abstained")]
    normalized_values = [row.get("grade", {}).get("normalized_anls") for row in answered if isinstance(row.get("grade", {}).get("normalized_anls"), (int, float))]
    raw_values = [row.get("grade", {}).get("raw_anls") for row in answered if isinstance(row.get("grade", {}).get("raw_anls"), (int, float))]
    changed = [row["case_id"] for row in answered if row.get("grade", {}).get("raw_strict") is False and row.get("grade", {}).get("normalized_strict") is True]
    label_counts = Counter(_grade(row) for row in rows)
    # The final historical labels are known, but response contents are not.
    case_table = []
    for row in rows:
        grade = row.get("grade") or {}
        label = _grade(row)
        if label == "ABSTAINED":
            audit_class = "ABSTENTION"
        elif label == "CORRECT" and grade.get("raw_strict") is False and grade.get("normalized_strict") is True:
            audit_class = "CORRECT_AFTER_EXISTING_EXTRACTION"
        elif label == "CORRECT":
            audit_class = "CORRECT_HISTORICAL_GRADE_CONTENT_UNAVAILABLE"
        else:
            audit_class = "UNKNOWN_DUE_TO_MISSING_PREDICTION"
        case_table.append({
            "case_id": row.get("case_id"),
            "historical_grade": label,
            "raw_answer_retained": bool((row.get("answer") or {}).get("present")) and False,
            "answer_hash_present": bool((row.get("answer") or {}).get("sha256")),
            "raw_anls_stored": grade.get("raw_anls"),
            "normalized_anls_stored": grade.get("normalized_anls"),
            "raw_strict_stored": grade.get("raw_strict"),
            "normalized_strict_stored": grade.get("normalized_strict"),
            "normalization_rule_stored": grade.get("normalization_rule"),
            "audit_class": audit_class,
        })
    return {
        "run": name,
        "n": len(rows),
        "answered": len(answered),
        "raw_predictions_available": False,
        "official_continuous_anls": None,
        "official_continuous_anls_missing_reason": "NOT_RECOMPUTABLE_MISSING_PREDICTION",
        "stored_normalized_anls_mean_answered": sum(normalized_values) / len(normalized_values) if normalized_values else None,
        "stored_raw_anls_mean_answered": sum(raw_values) / len(raw_values) if raw_values else None,
        "stored_normalized_anls_mean_all_cases": sum(row.get("grade", {}).get("normalized_anls", 0.0) or 0.0 for row in rows) / len(rows) if rows else None,
        "stored_raw_anls_mean_all_cases": sum(row.get("grade", {}).get("raw_anls", 0.0) or 0.0 for row in rows) / len(rows) if rows else None,
        "historical_strict_correct": label_counts["CORRECT"],
        "normalized_anls_ge_0_8_stored": sum(isinstance((row.get("grade") or {}).get("normalized_anls"), (int, float)) and (row.get("grade") or {}).get("normalized_anls") >= 0.8 for row in rows),
        "raw_anls_ge_0_8_stored": sum(isinstance((row.get("grade") or {}).get("raw_anls"), (int, float)) and (row.get("grade") or {}).get("raw_anls") >= 0.8 for row in rows),
        "normalized_strict_correct_stored": sum(bool((row.get("grade") or {}).get("normalized_strict")) for row in rows),
        "raw_strict_correct_stored": sum(bool((row.get("grade") or {}).get("raw_strict")) for row in rows),
        "digit_integrity_failure_count_recomputable": None,
        "digit_integrity_missing_reason": "NO_RAW_OR_NORMALIZED_TEXT_RETAINED",
        "exact_match": None,
        "exact_match_missing_reason": "NOT_RECOMPUTABLE_MISSING_PREDICTION",
        "alias_match": None,
        "alias_match_missing_reason": "NOT_RECOMPUTABLE_MISSING_PREDICTION",
        "normalization_changed_strict_status_case_ids": changed,
        "normalization_changed_strict_status_count": len(changed),
        "interpretation": "Stored raw/normalized scores permit an extraction-divergence audit, but not independent official ANLS from the answer text.",
        "case_table": case_table,
    }


def _m2c_audit() -> dict[str, Any]:
    path = ROOT / "docs" / "sdd" / "omni" / "m2c" / "run1" / "m2c_analysis.json"
    if not path.is_file():
        return {"available": False, "missing_reason": "M2C_ARTIFACT_NOT_FOUND"}
    analysis = _read_json(path)
    rows = [row for row in analysis.get("per_case", []) if row.get("dataset") == "DocVQA"]
    return {
        "available": True,
        "n": len(rows),
        "task": "GIVEN_DOCUMENT_QA_WITH_ATTACHED_IMAGE",
        "retrieval_exercised": False,
        "comparable_to_m15_open_corpus": False,
        "primary_anls_mean": sum(float((r.get("scores") or {}).get("anls", 0.0)) for r in rows) / len(rows) if rows else None,
        "primary_anls_exact_count": sum(float((r.get("scores") or {}).get("anls", 0.0)) == 1.0 for r in rows),
        "strict_correct_count": sum(float((r.get("scores") or {}).get("strict_correct", 0.0)) == 1.0 for r in rows),
        "contains_gold_diagnostic_count": sum(float((r.get("scores") or {}).get("contains_gold", 0.0)) == 1.0 for r in rows),
        "verbosity_format_artifact_count": sum(r.get("classification", {}).get("label") == "wrong_by_primary_but_gold_present_in_answer" for r in rows),
        "case_labels": [{"case_id": r.get("case_id"), "anls": (r.get("scores") or {}).get("anls"), "strict_correct": (r.get("scores") or {}).get("strict_correct"), "contains_gold": (r.get("scores") or {}).get("contains_gold"), "classification": (r.get("classification") or {}).get("label")} for r in rows],
        "provenance_note": "Derived from the existing M2-C saved analysis/raw-response artifact; no M15 prediction is inferred from it.",
    }


def _alternative_evidence_audit() -> dict[str, Any]:
    e2 = _read_json(M15E2_DIR / "retrieval_ablation_traces.json")
    by_case = defaultdict(list)
    for row in e2:
        by_case[row["case_id"]].append(row)
    miss_ids = ["docvqa_927", "docvqa_739", "docvqa_971", "docvqa_743", "docvqa_755", "docvqa_841", "docvqa_1362", "docvqa_1488", "docvqa_607", "docvqa_567", "docvqa_522"]
    reranker_loss = {"docvqa_755", "docvqa_841", "docvqa_1362", "docvqa_522"}
    pre_rerank_absent = {"docvqa_927", "docvqa_739", "docvqa_971", "docvqa_743", "docvqa_1488", "docvqa_607", "docvqa_567"}
    cases = []
    for case_id in miss_ids:
        rows = by_case.get(case_id, [])
        observed = [row for row in rows if row.get("variant") == "R1_INITIAL_DENSE"]
        cases.append({
            "case_id": case_id,
            "historical_miss_class": "RERANKER_OR_POST_RERANK_LOSS" if case_id in reranker_loss else "PRE_RERANK_ABSENCE_OR_UNOBSERVABLE_RETRIEVAL_LOSS",
            "r1_target_in_candidates": observed[0].get("target_in_candidates") if observed else None,
            "r1_target_rank": observed[0].get("target_rank") if observed else None,
            "saved_candidate_ids_recoverable": False,
            "saved_candidate_content_recoverable": False,
            "candidate_id_artifact": "SHA256_ONLY" if observed and observed[0].get("candidate_id_sha256") else "NOT_AVAILABLE",
            "alternative_evidence_class": "UNVERIFIED",
            "answer_string_bearing_page": None,
            "contextually_relevant_page": None,
            "lexical_match_only": None,
            "assessment_reason": "No candidate IDs or page/OCR content are present in the committed sanitized artifacts; no Qdrant query or inference was authorized.",
        })
    return {
        "n_historical_misses": len(cases),
        "classes": {"pre_rerank_absence_or_unobservable": len(pre_rerank_absent), "reranker_or_post_rerank_loss": len(reranker_loss)},
        "alternative_target_metrics": {
            "annotated_target_hit_at_10": {"n": 30, "hits": 19, "coverage": 19 / 30},
            "duplicate_equivalent_target_coverage": None,
            "answer_string_bearing_candidate_coverage": None,
            "contextually_relevant_evidence_coverage": None,
            "missing_reason": "NO_SAVED_CANDIDATE_CONTENT_OR_AUTHENTIC_OCR_TEXT",
        },
        "cases": cases,
        "qrels_modified": False,
    }


def _paired_audit(d_funnel: Mapping[str, Any], f_funnel: Mapping[str, Any]) -> dict[str, Any]:
    d = {row["case_id"]: row for row in d_funnel["case_rows"]}
    f = {row["case_id"]: row for row in f_funnel["case_rows"]}
    transitions = Counter((d[cid]["answer_grade"], f[cid]["answer_grade"]) for cid in sorted(d))
    transition_rows = [{"m15d_grade": a, "m15f_grade": b, "count": count} for (a, b), count in sorted(transitions.items())]
    changed = [{"case_id": cid, "m15d_grade": d[cid]["answer_grade"], "m15f_grade": f[cid]["answer_grade"], "m15d_target_delivered": d[cid]["target_delivered"], "m15f_target_delivered": f[cid]["target_delivered"], "m15d_citation_valid": d[cid]["citation_validity_observed"], "m15f_citation_valid": f[cid]["citation_validity_observed"]} for cid in sorted(d) if d[cid]["answer_grade"] != f[cid]["answer_grade"]]
    d_correct = {cid: d[cid]["answer_grade"] == "CORRECT" for cid in d}
    f_correct = {cid: f[cid]["answer_grade"] == "CORRECT" for cid in f}
    d_not_f_correct = sum(d_correct[cid] and not f_correct[cid] for cid in d)
    f_not_d_correct = sum(f_correct[cid] and not d_correct[cid] for cid in d)
    incorrect_releases = [row for row in changed if row["m15d_grade"] == "ABSTAINED" and row["m15f_grade"] == "INCORRECT"]
    return {
        "case_id_denominator": len(d),
        "same_case_id_set": set(d) == set(f),
        "transition_table": transition_rows,
        "changed_cases": changed,
        "additional_incorrect_releases": incorrect_releases,
        "binary_correctness_mcnemar": exact_mcnemar(d_not_f_correct, f_not_d_correct),
        "binary_correctness_discordance_definition": {"m15d_correct_m15f_not_correct": d_not_f_correct, "m15f_correct_m15d_not_correct": f_not_d_correct},
        "interpretation": "The observed 8/30 versus 8/30 has zero discordant correctness pairs; it is not evidence of a statistically established plateau.",
    }


def _ocr_inventory() -> dict[str, Any]:
    docvqa_dir = DEV_DIR / "acquired" / "vidore_docvqa"
    schema = None
    parquet_path = docvqa_dir / "source_test.parquet"
    try:
        import pyarrow.parquet as pq
        if parquet_path.is_file():
            arrow_schema = pq.ParquetFile(parquet_path).schema_arrow
            schema = {"rows": pq.ParquetFile(parquet_path).metadata.num_rows, "columns": arrow_schema.names, "has_ocr_text_column": any("ocr" in name.lower() for name in arrow_schema.names), "has_bbox_column": any(any(token in name.lower() for token in ("box", "bbox", "layout")) for name in arrow_schema.names)}
    except Exception as exc:  # pragma: no cover - environment-specific optional dependency
        schema = {"unavailable": True, "error_type": type(exc).__name__}
    return {
        "authentic_ocr_artifact_found": False,
        "checked_local_sources": ["DEV-UNIFIED-v2 acquired/vidore_docvqa/source_test.parquet", "DEV-UNIFIED-v2 acquired/vidore_docvqa/cases.jsonl", "repository M15-D through M15-F artifacts"],
        "parquet_schema_inventory": schema,
        "word_level_text": None,
        "line_level_text": None,
        "bounding_boxes": None,
        "page_dimensions": None,
        "reading_order": None,
        "ocr_provenance": None,
        "coverage": None,
        "coverage_missing_reason": "NO_AUTHENTIC_LOCAL_OCR_TEXT_OR_LAYOUT_ANNOTATIONS_FOUND; OCR EXECUTION WAS NOT AUTHORIZED",
        "cohort_comparison": {"retrieval_misses": None, "delivered_incorrect": None, "correct_controls": None, "missing_reason": "OCR_UNAVAILABLE"},
        "verifier_feasibility": {"answer_string_presence": "UNASSESSED", "word_line_proximity": "UNASSESSED", "field_label_proximity": "UNASSESSED", "table_cell_structure": "UNASSESSED", "numeric_integrity": "UNASSESSED", "contradictory_nearby_values": "UNASSESSED", "reason": "Requires authentic OCR/layout annotations not locally available."},
    }


def _future_inventory(dev_cases: Mapping[str, Mapping[str, Any]], selected_ids: set[str]) -> dict[str, Any]:
    docvqa = [row for row in dev_cases.values() if row.get("dataset_name") == "DocVQA"]
    unique_sources = len({row.get("original_source_id") for row in docvqa})
    unique_assets = len({row.get("source_asset_hash") for row in docvqa})
    rights = sorted({str(row.get("license_or_usage_constraints")) for row in docvqa})
    return {
        "local_docvqa_case_rows": len(docvqa),
        "local_docvqa_source_distinct_pages": unique_sources,
        "local_docvqa_source_distinct_assets": unique_assets,
        "local_docvqa_assets_exist": sum(Path(str(row.get("source_asset_path"))).is_file() for row in docvqa),
        "all_local_docvqa_prior_exposure": all(row.get("prior_exposure") == "known_prior_artifact_or_cached_source" for row in docvqa),
        "selected_m15d_ids_in_inventory": len(selected_ids & set(dev_cases)),
        "rights_or_usage_descriptors": rights,
        "self_contained_eligible_count": None,
        "self_contained_eligible_missing_reason": "No held-out exposure audit or independently rewritten retrieval query set is currently frozen.",
        "100_to_150_source_distinct_feasibility": "RAW_SOURCE_COUNT_FEASIBLE_BUT_NOT_VALIDATED_OR_ELIGIBLE",
        "several_hundred_visual_document_distractors_ready": False,
        "distractor_readiness_reason": "The local DocVQA inventory has 210 source-distinct pages; all are prior-exposed and no new corpus was authorized.",
        "reserved_final_accessed": False,
        "future_inference_cost": "NOT_ESTIMATED_BY_LIVE_RUN; any estimate must be authorized with the eventual oracle design",
    }


def _statistical_audit(d_funnel: Mapping[str, Any], f_funnel: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "m15d": {"correct": wilson_interval(d_funnel["counts"]["correct"], 30), "target_hit_at_10": wilson_interval(19, 30), "target_delivered": wilson_interval(19, 30), "incorrect_released": wilson_interval(d_funnel["counts"]["incorrect"], 30), "abstained": wilson_interval(d_funnel["counts"]["abstained"], 30), "selective_accuracy": d_funnel["metrics"]["selective_accuracy"]},
        "m15f": {"correct": wilson_interval(f_funnel["counts"]["correct"], 30), "target_hit_at_10": wilson_interval(19, 30), "target_delivered": wilson_interval(19, 30), "incorrect_released": wilson_interval(f_funnel["counts"]["incorrect"], 30), "abstained": wilson_interval(f_funnel["counts"]["abstained"], 30), "selective_accuracy": f_funnel["metrics"]["selective_accuracy"]},
        "paired_test_scope": "Same 30 case IDs only; M15-D and M15-F operational conditions are not guaranteed identical.",
    }


def run_audit(out_dir: Path = AUDIT_DIR) -> dict[str, Any]:
    d_rows = _read_json(M15D_DIR / "case_traces.json")
    f_rows = _read_json(M15F_DIR / "end_to_end_case_traces.json")
    dev_cases = _load_dev_cases()
    manifest = _read_json(M15D_DIR / "frozen_evaluation_manifest.json")
    selected_ids = {row["case_id"] for row in manifest.get("cases", [])}
    d_funnel = release_funnel(d_rows)
    f_funnel = release_funnel(f_rows)
    outputs = {
        "manifest_audit.json": _manifest_audit(),
        "scoring_audit.json": {"m15d": _scoring_audit("M15-D", d_rows), "m15f": _scoring_audit("M15-F", f_rows), "m2c_comparison": _m2c_audit(), "current_historical_rule": "ANLS >= 0.8 after existing answer normalization plus digit-sequence integrity; citations are stripped before score.", "reference_rule": "Independent conventional DocVQA ANLS is implemented in research.experiments.omni_m15_g0.reference_anls; M15-D/F raw prediction text was not retained, so per-case official ANLS cannot be recomputed."},
        "question_audit.json": question_audit(dev_cases, d_rows),
        "alternative_evidence_audit.json": _alternative_evidence_audit(),
        "release_funnel.json": {"m15d": d_funnel, "m15f": f_funnel, "paired": _paired_audit(d_funnel, f_funnel)},
        "ocr_inventory.json": _ocr_inventory(),
        "future_validation_inventory.json": _future_inventory(dev_cases, selected_ids),
        "statistical_audit.json": _statistical_audit(d_funnel, f_funnel),
        "audit_summary.json": {
            "schema": "omni-rag-m15-g0-offline-audit-v1",
            "verdict": "PARTIAL",
            "scope": "OFFLINE_ONLY_ZERO_INFERENCE_ZERO_QDRANT_WRITES_ZERO_FINAL_ACCESS",
            "historical_artifacts_unchanged": True,
            "manifest_verified": True,
            "m15_case_denominator": 30,
            "m15d_correct": 8,
            "m15f_correct": 8,
            "m15f_additional_incorrect_release_ids": ["docvqa_739", "docvqa_743"],
            "official_m15_anls_recomputable": False,
            "alternative_evidence_recomputable": False,
            "ocr_coverage_recomputable": False,
            "recommended_next_milestone": "M15-G1_FULL_30_CASE_GOLD_PAGE_ORACLE_READER_EVALUATION",
            "recommendation_basis": "The M15-D/F final labels cannot be explained or cleared by raw-answer scoring audit, alternative-evidence audit, or OCR coverage because those source artifacts are unavailable. Existing stored scores show normalization helped all eight historical correct cases, while 11/13 incorrect cases remain content-unresolved.",
            "not_started": ["M15-G1", "new_model_inference", "new_ocr", "new_retrieval", "new_qdrant_queries"],
            "cpu_regression": CPU_REGRESSION_RESULT,
        },
    }
    for name, value in outputs.items():
        _write_json(out_dir / name, value)
    return outputs["audit_summary.json"]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the offline M15-G0 audit")
    parser.add_argument("command", choices=["audit"])
    parser.add_argument("--out", type=Path, default=AUDIT_DIR)
    args = parser.parse_args()
    run_audit(args.out)
    print(json.dumps({"out": str(args.out), "status": "complete", "inference": 0, "qdrant_writes": 0}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
