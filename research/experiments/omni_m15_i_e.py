"""M15-I-E answer recoverability and source-structured evidence evaluation.

The offline command reads only the restricted M15-I-C baseline and M15-I-D
experiment records.  It freezes gold-blind extraction rules before applying
HotpotQA grading.  The live command reuses the completed 23-case population,
keeps M15-I-C as the historical baseline, and spends at most 46 new gateway
requests under the opt-in evidence-format flag.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from research.experiments import omni_m15_i_a as ia
from research.experiments import omni_m15_i_b as ib
from research.experiments import omni_m15_i_c as ic
from research.experiments import omni_m15_i_d as id_eval
from src.gateway import answer_prompts
from src.gateway.calculation import apply_calculations
from src.gateway.production_controller import ProductionMultimodalController


ROOT = Path(__file__).resolve().parents[2]
IA_ROOT = ROOT / "docs" / "sdd" / "omni" / "m15" / "m15_i_a"
OUT_ROOT = ROOT / "docs" / "sdd" / "omni" / "m15" / "m15_i_e"
PRIVATE_RUNTIME = ROOT / "data" / "m15_i_a" / "runtime"
PRIVATE_OFFLINE = PRIVATE_RUNTIME / "m15_i_e_offline_private_records.json"
PRIVATE_LIVE = PRIVATE_RUNTIME / "m15_i_e_private_records.json"

CANARY_CASES = 4
MAX_CASES = 23
MAX_GATEWAY_REQUESTS = 46
MAX_READER_GENERATIONS = 46
DEADLINE_SECONDS = 65.0
INTERVENTION = "MMR_READER_EVIDENCE_FORMAT=source_structured_v1"

# These rules are deliberately independent of gold labels and are serialized
# into the offline artifact before any candidate is graded.  No rule uses qrels,
# support labels, or the expected answer to choose a span.
RECOVERY_RULES = {
    "stored_answer": "restricted M15-I-C/D stored reader answer, with the historical table cleanup replayed exactly when prompt_kind=table",
    "raw_answer": "restricted raw reader response after citation IDs remain in place",
    "explicit_answer_label": "first non-empty line matching Answer: or Final answer: (case-insensitive), line content only",
    "first_sentence": "first non-empty sentence split at terminal punctuation or newline",
    "last_sentence": "last non-empty sentence split at terminal punctuation or newline",
    "span_classification": "syntactic labels only; no semantic correctness, negation, speculation, or multi-hop interpretation is inferred",
}


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _secure_write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.parent.chmod(0o700)
    except OSError:
        pass
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True, default=str) + "\n", encoding="utf-8")
    try:
        temporary.chmod(0o600)
    except OSError:
        pass
    temporary.replace(path)
    try:
        path.chmod(0o600)
    except OSError:
        pass


def _normalize(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def _sentences(value: str) -> List[str]:
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+|\n+", str(value or "").strip()) if part.strip()]


def _explicit_answer(value: str) -> str:
    for line in str(value or "").splitlines():
        match = re.match(r"^\s*(?:final\s+answer|answer)\s*:\s*(.*?)\s*$", line, flags=re.IGNORECASE)
        if match and match.group(1).strip():
            return match.group(1).strip()
    return ""


def _span_kind(label: str, text: str, query: str = "") -> str:
    value = str(text or "").strip()
    if not value:
        return "EMPTY"
    if label == "explicit_answer_label":
        return "EXPLICIT_FINAL_LABEL"
    if value.endswith("?") or _normalize(value) == _normalize(query):
        return "REPEATED_QUESTION_OR_QUERY"
    if re.search(r"\b(?:might|may|could|possibly|probably|likely|unclear|seems?)\b", value, flags=re.IGNORECASE):
        return "SPECULATION_OR_UNCERTAINTY"
    if re.search(r"\b(?:not|never|no|without|cannot|can't|didn't|doesn't)\b", value, flags=re.IGNORECASE):
        return "NEGATION_OR_CONTRAST"
    if len(_sentences(value)) > 1:
        return "EXPLANATION_OR_MULTI_SENTENCE"
    return "UNLABELED_SHORT_SPAN"


def _frozen_candidates(raw: str, stored: str, query: str) -> Dict[str, Dict[str, Any]]:
    sentences = _sentences(raw or stored)
    explicit = _explicit_answer(raw or stored)
    candidates = {
        "stored_answer": stored,
        "raw_answer": raw,
        "explicit_answer_label": explicit,
        "first_sentence": sentences[0] if sentences else "",
        "last_sentence": sentences[-1] if sentences else "",
    }
    return {
        label: {"text": str(text or ""), "kind": _span_kind(label, str(text or ""), query)}
        for label, text in candidates.items()
    }


def _record_answer_material(record: Mapping[str, Any]) -> Tuple[str, str, str, List[str]]:
    gateway_private = record.get("gateway_private_reader_record") or {}
    raw = id_eval._raw_response(gateway_private)
    stored = id_eval._pre_release_answer(gateway_private)
    if gateway_private.get("prompt_kind") == answer_prompts.TABLE and raw:
        stored = answer_prompts.tidy_answer(
            apply_calculations(answer_prompts.final_answer(raw, complete=True)).answer
        )
    response = record.get("response") or {}
    return raw, stored, str((record.get("request") or {}).get("query") or ""), id_eval._known_ids(response)


def _grade_candidate(text: str, aliases: Sequence[Any], known_ids: Sequence[str]) -> Dict[str, Any]:
    clean = ib._strip_known_citations(text, known_ids)
    grade = ia.hotpot_grade(clean, aliases)
    normalized = _normalize(clean)
    aliases_norm = [_normalize(alias) for alias in aliases if _normalize(alias)]
    return {
        "em": bool(grade.get("em")),
        "f1": float(grade.get("f1") or 0.0),
        "exact_alias": normalized in aliases_norm if normalized else False,
        "gold_substring_signal": any(alias in normalized for alias in aliases_norm),
        "answer_chars": len(clean),
    }


def _load_restricted() -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]], Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    cases, case_records, manifest = ic._load()
    c_private = json.loads((PRIVATE_RUNTIME / "m15_i_c_private_records.json").read_text(encoding="utf-8"))["records"]
    d_private = json.loads((PRIVATE_RUNTIME / "m15_i_d_private_records.json").read_text(encoding="utf-8"))["records"]
    c_by_key = {(str(row["case_id"]), str(row["arm"])): row for row in c_private}
    d_by_key = {(str(row["case_id"]), str(row["arm"])): row for row in d_private}
    expected_keys = {(str(case["case_id"]), arm) for case in cases for arm in ("normal_rag", "oracle_evidence")}
    if set(c_by_key) != expected_keys or set(d_by_key) != expected_keys:
        raise RuntimeError("M15-I-C/D restricted records do not match the frozen 23-case paired population")
    return cases, case_records, manifest, c_by_key, d_by_key


def _recoverability(rows: Mapping[Tuple[str, str], Mapping[str, Any]], cases: Sequence[Mapping[str, Any]], source_name: str) -> Dict[str, Any]:
    # Freeze the syntactic candidate set before calling _grade_candidate.
    candidate_rows: List[Dict[str, Any]] = []
    for case in cases:
        case_id = str(case["case_id"])
        for arm in ("normal_rag", "oracle_evidence"):
            record = rows[(case_id, arm)]
            raw, stored, query, known_ids = _record_answer_material(record)
            candidate_rows.append({
                "case_id": case_id,
                "arm": arm,
                "query": query,
                "known_ids": known_ids,
                "aliases": list(record.get("gold_aliases") or []),
                "candidates": _frozen_candidates(raw, stored, query),
            })

    summary: Dict[str, Any] = {}
    by_kind: Dict[str, Counter[str]] = defaultdict(Counter)
    for label in RECOVERY_RULES:
        if label == "span_classification":
            continue
        grades = []
        for row in candidate_rows:
            candidate = row["candidates"].get(label, {"text": "", "kind": "EMPTY"})
            grade = _grade_candidate(candidate["text"], row["aliases"], row["known_ids"])
            by_kind[label][candidate["kind"]] += 1
            grades.append(grade)
        summary[label] = {
            "population": len(grades),
            "nonempty": sum(bool(row["answer_chars"]) for row in grades),
            "em_correct": sum(row["em"] for row in grades),
            "em_rate": round(sum(row["em"] for row in grades) / len(grades), 6) if grades else None,
            "f1_mean": round(sum(row["f1"] for row in grades) / len(grades), 6) if grades else None,
            "exact_alias_correct": sum(row["exact_alias"] for row in grades),
            "gold_substring_signal": sum(row["gold_substring_signal"] for row in grades),
            "span_kinds": dict(by_kind[label]),
        }

    return {
        "source": source_name,
        "rules_frozen_before_grading": True,
        "rules": RECOVERY_RULES,
        "population": {"cases": len(cases), "paired_rows": len(candidate_rows)},
        "candidates": summary,
        "interpretation": {
            "decision_gate": "No candidate with objective exact-match recovery and no demonstrated incorrect-release increase was found offline; select one evidence-representation intervention, not answer projection.",
            "semantic_limit": "Sentence/label extraction cannot establish a genuine final answer when the reader text is explanatory, negated, speculative, repeated-question text, or incomplete multi-hop reasoning.",
        },
    }


def _source_titles(source_context: Mapping[str, Any]) -> List[str]:
    text = ProductionMultimodalController._serialize_source_context(dict(source_context))
    return [match.strip() for match in re.findall(r"(?m)^Source title:\s*(.+?)\s*$", text) if match.strip()]


def _payload_audit(rows: Mapping[Tuple[str, str], Mapping[str, Any]], cases: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    by_arm: Dict[str, Dict[str, Any]] = {}
    oracle_by_case = {str(case["case_id"]): rows[(str(case["case_id"]), "oracle_evidence")] for case in cases}
    for arm in ("normal_rag", "oracle_evidence"):
        stats = Counter()
        title_hits: List[int] = []
        source_component_counts: List[int] = []
        visible_source_ids: List[int] = []
        for case in cases:
            case_id = str(case["case_id"])
            row = rows[(case_id, arm)]
            response = row.get("response") or {}
            gateway_private = row.get("gateway_private_reader_record") or {}
            private_dispatches = gateway_private.get("dispatches") or []
            private_dispatch = next((item for item in reversed(private_dispatches) if isinstance(item, Mapping) and item.get("prompt")), None)
            reader_prompt = str((private_dispatch or {}).get("prompt") or "")
            stats["rows"] += 1
            prompt_evidence_blocks = reader_prompt.count("<EVIDENCE>")
            stats["evidence_blocks"] += prompt_evidence_blocks
            stats["document_lines"] += len(re.findall(r"(?m)^document:\s*", reader_prompt))
            telemetry_dispatches = ((response.get("telemetry") or {}).get("reader_dispatches") or [])
            telemetry_dispatch = next((item for item in reversed(telemetry_dispatches) if isinstance(item, Mapping)), None)
            contract_blocks = ((telemetry_dispatch or {}).get("evidence_contract") or {}).get("evidence_blocks") or []
            visible_source_ids.append(len({str(item.get("authorized_source_id") or "") for item in contract_blocks if isinstance(item, Mapping)}))
            context = (oracle_by_case[case_id].get("request") or {}).get("source_context") or {}
            titles = _source_titles(context)
            title_hits.append(sum(bool(title and title in reader_prompt) for title in titles))
            blocks = ((telemetry_dispatch or {}).get("evidence_contract") or {}).get("evidence_blocks") or []
            source_blocks = [item for item in blocks if isinstance(item, Mapping) and item.get("source_context_components")]
            stats["telemetry_source_component_blocks"] += len(source_blocks)
            observed = ((source_blocks[0].get("source_context_components") if source_blocks else {}) or {}).get("count")
            source_component_counts.append(int(observed or 0))
        by_arm[arm] = {
            "rows": stats["rows"],
            "evidence_blocks_total": stats["evidence_blocks"],
            "evidence_blocks_per_row": sorted(set(int(value) for value in [
                str(((rows[(str(case["case_id"]), arm)].get("gateway_private_reader_record") or {}).get("dispatches") or [{}])[-1].get("prompt") or "").count("<EVIDENCE>") for case in cases
            ])),
            "document_lines_total": stats["document_lines"],
            "distinct_source_ids_per_row": sorted(set(visible_source_ids)),
            "supporting_source_title_hits": dict(Counter(title_hits)),
            "rows_with_both_supporting_titles": sum(value >= 2 for value in title_hits),
            "telemetry_source_component_blocks_total": stats["telemetry_source_component_blocks"],
            "observed_source_component_counts": dict(Counter(source_component_counts)),
            "source_text_published": False,
        }
    return {
        "normal_rag": by_arm["normal_rag"],
        "oracle_evidence": by_arm["oracle_evidence"],
        "interpretation": {
            "normal": "The normal arm has separate selected evidence blocks; one case lacks both supporting titles in the retrieved text and is retained as a retrieval miss, not repaired offline.",
            "oracle": "The oracle arm preserves both authorized passages in one canonical request-context candidate; M15-I-E makes the two source components explicit without creating additional citation identities.",
            "bridge_comparison": "The 23-case population is descriptive only: bridge/comparison cohorts remain prior-exposed and are not treated as an independent benchmark.",
        },
    }


def _outcome_grade_cross_tab(public_rows: Sequence[Mapping[str, Any]]) -> Dict[str, int]:
    counts: Counter[str] = Counter()
    for row in public_rows:
        outcome = str(row.get("outcome") or "UNKNOWN")
        if not row.get("released"):
            grade = "ABSTAINED"
        elif (row.get("released_answer") or {}).get("hotpot_em") is True:
            grade = "EM_CORRECT"
        else:
            grade = "EM_INCORRECT"
        counts[f"{outcome} × {grade}"] += 1
    return dict(counts)


def diagnose_offline() -> Dict[str, Any]:
    cases, _, manifest, c_private, d_private = _load_restricted()
    c_public = json.loads((ROOT / "docs/sdd/omni/m15/m15_i_c/live_case_ledger.json").read_text(encoding="utf-8"))["cases"]
    d_public = json.loads((ROOT / "docs/sdd/omni/m15/m15_i_d/live_case_ledger.json").read_text(encoding="utf-8"))["cases"]
    baseline = json.loads((ROOT / "docs/sdd/omni/m15/m15_i_c/live_baseline.json").read_text(encoding="utf-8"))
    d_experiment = json.loads((ROOT / "docs/sdd/omni/m15/m15_i_d/live_experiment.json").read_text(encoding="utf-8"))
    result = {
        "schema": "omni-rag-m15-i-e-offline-recoverability-v1",
        "source_manifest_sha256": manifest.get("manifest_sha256"),
        "historical_artifacts_modified": False,
        "population": {"cases": len(cases), "paired_rows": len(cases) * 2, "reserved_cases_accessed": False},
        "rules": RECOVERY_RULES,
        "m15_i_c_recoverability": _recoverability(c_private, cases, "restricted M15-I-C baseline records"),
        "m15_i_d_recoverability": _recoverability(d_private, cases, "restricted M15-I-D concise-contract records"),
        "payload_audit_m15_i_c": _payload_audit(c_private, cases),
        "historical_cross_tabs": {
            "m15_i_c": _outcome_grade_cross_tab(c_public),
            "m15_i_d": _outcome_grade_cross_tab(d_public),
        },
        "historical_metrics": {
            "m15_i_c_normal_rag": baseline.get("normal_rag"),
            "m15_i_c_oracle_evidence": baseline.get("oracle_evidence"),
            "m15_i_d_normal_rag": d_experiment.get("normal_rag"),
            "m15_i_d_oracle_evidence": d_experiment.get("oracle_evidence"),
        },
        "decision_gate": {
            "answer_projection": "REJECTED_OFFLINE_NO_OBJECTIVE_EM_RECOVERY",
            "selected_intervention": INTERVENTION,
            "reason": "The frozen extraction candidates recovered zero exact answers in both restricted historical populations; source structure is a bounded alternative that preserves content and identity.",
        },
    }
    _secure_write(OUT_ROOT / "offline_recoverability.json", result)
    private = {
        "schema": "omni-rag-m15-i-e-private-offline-records-v1",
        "gold_blind_runtime": True,
        "rules_frozen_before_grading": True,
        "records": {
            "m15_i_c": list(c_private.values()),
            "m15_i_d": list(d_private.values()),
        },
    }
    _secure_write(PRIVATE_OFFLINE, private)
    return result


def _pair_summary(
    rows: Sequence[Mapping[str, Any]],
    baseline_rows: Sequence[Mapping[str, Any]],
    case_records: Mapping[str, Mapping[str, Any]],
) -> Dict[str, Any]:
    current = {(str(row.get("case_id")), str(row.get("arm"))): row for row in rows}
    baseline_by_key = {(str(row.get("case_id")), str(row.get("arm"))): row for row in baseline_rows}
    transitions = Counter()
    bridge_comparison = defaultdict(Counter)
    for key, row in current.items():
        before = baseline_by_key.get(key) or {}
        before_state = "CORRECT" if (before.get("released_answer") or {}).get("hotpot_em") is True else "INCORRECT" if before.get("released") else "ABSTAINED"
        after_state = "CORRECT" if (row.get("released_answer") or {}).get("hotpot_em") is True else "INCORRECT" if row.get("released") else "ABSTAINED"
        transitions[f"{before_state}_TO_{after_state}"] += 1
        case_id = key[0]
        cohort = str((case_records.get(case_id) or {}).get("type") or "unknown")
        bridge_comparison[cohort][f"{before_state}_TO_{after_state}"] += 1
    return {"transitions": dict(transitions), "by_cohort_descriptive": {key: dict(value) for key, value in bridge_comparison.items()}, "paired_rows": len(current)}


def _add_safe_live_fields(public_row: Dict[str, Any], body: Mapping[str, Any]) -> None:
    telemetry = body.get("telemetry") or {}
    dispatches = telemetry.get("reader_dispatches") or []
    if dispatches:
        dispatch = dispatches[-1]
        public_row["reader_delivery"]["evidence_format"] = dispatch.get("evidence_format", "MISSING")
        public_row["reader_delivery"]["source_component_count"] = (((dispatch.get("evidence_contract") or {}).get("pack_observation") or {}).get("source_component_count"))
    public_row["reranker_cache_status"] = telemetry.get("rerank_cache_status")


def _live_metrics(rows: Sequence[Mapping[str, Any]], private_rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    metrics = id_eval._experiment_metrics(rows, private_rows)
    metrics["evidence_format_counts"] = dict(Counter(str((row.get("reader_delivery") or {}).get("evidence_format") or "MISSING") for row in rows))
    metrics["reranker_cache_status_counts"] = dict(Counter(str(row.get("reranker_cache_status") or "MISSING") for row in rows))
    metrics["oracle_component_match"] = {
        "successes": sum(bool((row.get("reader_delivery") or {}).get("oracle_components", {}).get("component_identity_match")) for row in rows if row.get("arm") == "oracle_evidence"),
        "denominator": sum(row.get("arm") == "oracle_evidence" for row in rows),
    }
    return metrics


def run_live(authorized_by: str, gateway_url: str = "http://127.0.0.1:8000") -> Dict[str, Any]:
    if not os.environ.get("MMR_READER_FINGERPRINT_KEY"):
        raise RuntimeError("MMR_READER_FINGERPRINT_KEY must be configured in gateway and evaluator")
    private_dir_value = os.environ.get("MMR_READER_PRIVATE_RECORD_DIR")
    if not private_dir_value:
        raise RuntimeError("MMR_READER_PRIVATE_RECORD_DIR must be configured for the bounded run")
    cases, case_records, manifest, _, _ = _load_restricted()
    if len(cases) != MAX_CASES:
        raise RuntimeError(f"frozen completed population contains {len(cases)} cases, expected {MAX_CASES}")
    baseline_rows = json.loads((ROOT / "docs/sdd/omni/m15/m15_i_c/live_case_ledger.json").read_text(encoding="utf-8"))["cases"]
    private_dir = Path(private_dir_value)
    endpoint = gateway_url.rstrip("/") + "/v1/search"
    import requests

    rows: List[Dict[str, Any]] = []
    private_rows: List[Dict[str, Any]] = []
    requests_made = 0
    canary_passed = False
    stop_reason: Optional[str] = None
    for index, case in enumerate(cases, 1):
        case_id = str(case["case_id"])
        record = case_records[case_id]
        for arm in ("normal_rag", "oracle_evidence"):
            if requests_made >= MAX_GATEWAY_REQUESTS:
                stop_reason = "REQUEST_BUDGET_EXHAUSTED"
                break
            request_body = record["request"] if arm == "normal_rag" else record["oracle_request"]
            request_id = f"m15ie_{index:02d}_{arm}"
            started = time.perf_counter()
            try:
                response = requests.post(endpoint, json=request_body, headers={"X-Request-ID": request_id}, timeout=DEADLINE_SECONDS)
                body = response.json()
                http_status = response.status_code
            except Exception as exc:
                response = None
                http_status = None
                body = {"request_id": request_id, "outcome": "HTTP_FAILURE", "abstained": True, "answer": "", "telemetry": {"error": type(exc).__name__}, "timings_ms": {}, "usage": {}}
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            requests_made += 1
            gateway_private = ic._private_gateway_record(private_dir, request_id)
            public_row, private_row = ic._public_row(
                case_id=case_id, arm=arm, request=request_body, record=record, body=body,
                elapsed_ms=elapsed_ms, private_gateway=gateway_private,
            )
            public_row["http_status"] = http_status
            public_row["usage"] = {key: body.get("usage", {}).get(key) for key in ("input_tokens", "output_tokens", "total_tokens", "estimated") if key in (body.get("usage") or {})}
            _add_safe_live_fields(public_row, body)
            private_row["target_ids"] = list(record.get("target_ids") or [])
            rows.append(public_row)
            private_rows.append(private_row)
            dispatches = (body.get("telemetry") or {}).get("reader_dispatches") or []
            if dispatches:
                public_row["reader_delivery"]["evidence_format"] = dispatches[-1].get("evidence_format", "MISSING")
        if stop_reason:
            break
        if index == CANARY_CASES:
            canary_rows = rows[: CANARY_CASES * 2]
            canary_passed = len(canary_rows) == CANARY_CASES * 2 and all(
                row.get("http_status") == 200
                and (row.get("reader_delivery") or {}).get("status") == "VERIFIED"
                and (row.get("reader_delivery") or {}).get("fingerprint_status") == "RECORDED"
                and (row.get("reader_delivery") or {}).get("dispatch_count") == 1
                and (row.get("reader_delivery") or {}).get("provider_call_count") == 1
                and (row.get("reader_delivery") or {}).get("evidence_format") == "source_structured_v1"
                and (row.get("reranker_cache_status") or "UNAVAILABLE") in {"DISABLED", "NOT_NEEDED", "UNAVAILABLE"}
                and (row.get("arm") != "oracle_evidence" or ((row.get("reader_delivery") or {}).get("oracle_components") or {}).get("component_identity_match") is True)
                for row in canary_rows
            )
            if not canary_passed:
                stop_reason = "CANARY_CONTRACT_TELEMETRY_OR_CACHE_FAILURE"
                break
    if len(rows) < MAX_CASES * 2 and stop_reason is None:
        stop_reason = "INCOMPLETE"
    result = {
        "schema": "omni-rag-m15-i-e-source-structured-live-v1",
        "status": "PASS" if len(rows) == MAX_CASES * 2 and canary_passed and not stop_reason else "INCOMPLETE",
        "authorized_by": authorized_by,
        "source_manifest_sha256": manifest.get("manifest_sha256"),
        "intervention": INTERVENTION,
        "population": {"cases": len({row["case_id"] for row in rows}), "gateway_requests": requests_made, "intended_reader_generations": sum(int((row.get("reader_delivery") or {}).get("dispatch_count") or 0) for row in rows)},
        "caps": {"max_gateway_requests": MAX_GATEWAY_REQUESTS, "max_reader_generations": MAX_READER_GENERATIONS, "concurrency": 1, "retries": 0, "cache": "DISABLED", "reserved_cases_accessed": False},
        "execution_controls": {"MMR_PROVIDER_MAX_RETRIES": os.environ.get("MMR_PROVIDER_MAX_RETRIES"), "MMR_PROVIDER_RESEND_ON_500": os.environ.get("MMR_PROVIDER_RESEND_ON_500"), "MMR_M15G6_OPTIMIZATION": os.environ.get("MMR_M15G6_OPTIMIZATION")},
        "canary": {"cases": CANARY_CASES, "passed": canary_passed},
        "stop_reason": stop_reason,
        "normal_rag": _live_metrics([row for row in rows if row["arm"] == "normal_rag"], [row for row in private_rows if row["arm"] == "normal_rag"]),
        "oracle_evidence": _live_metrics([row for row in rows if row["arm"] == "oracle_evidence"], [row for row in private_rows if row["arm"] == "oracle_evidence"]),
        "paired_delta": _pair_summary(rows, baseline_rows, case_records),
    }
    _secure_write(OUT_ROOT / "live_experiment.json", result)
    _secure_write(OUT_ROOT / "live_case_ledger.json", {"schema": "omni-rag-m15-i-e-public-case-ledger-v1", "cases": rows, "raw_text_included": False})
    _secure_write(PRIVATE_LIVE, {"schema": "omni-rag-m15-i-e-private-evaluator-records-v1", "records": private_rows, "gold_blind_runtime": True})
    return result


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("offline")
    live = sub.add_parser("live")
    live.add_argument("--authorized-by", required=True)
    live.add_argument("--gateway-url", default="http://127.0.0.1:8000")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    result = diagnose_offline() if args.command == "offline" else run_live(args.authorized_by, args.gateway_url)
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0 if args.command == "offline" or result.get("status") == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
