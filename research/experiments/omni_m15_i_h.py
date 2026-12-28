"""M15-I-H independent legacy-versus-typed gateway evaluation.

The ``audit`` and ``freeze`` commands are offline and gold-blind with respect
to selection.  The ``live`` command performs the one authorized paired
retrieval evaluation against two isolated gateway processes.  Raw requests,
gold aliases, evidence, and model responses stay in a mode-0600 evaluator
record; public artifacts contain hashes, IDs, counts, and structural
telemetry only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
IA_ROOT = ROOT / "docs" / "sdd" / "omni" / "m15" / "m15_i_a"
IG_ROOT = ROOT / "docs" / "sdd" / "omni" / "m15" / "m15_i_g"
OUT_ROOT = ROOT / "docs" / "sdd" / "omni" / "m15" / "m15_i_h"
RUNTIME_ROOT = ROOT / "data" / "m15_i_a" / "runtime"
PRIVATE_POOL = RUNTIME_ROOT / "private_evaluator_records.json"
PRIVATE_RECORDS = RUNTIME_ROOT / "m15_i_h_private_records.json"
CORPUS_MANIFEST = ROOT / "docs" / "sdd" / "omni" / "m15" / "m15_i_a" / "corpus_manifest.json"

SELECTION_SEED = 20261112
PRIMARY_CASES = 100
PRIMARY_REQUESTS = 200
ORACLE_CASES = 20
ORACLE_REQUESTS = 40
TOTAL_REQUESTS = PRIMARY_REQUESTS + ORACLE_REQUESTS
CANARY_CASES = 4
REQUEST_TIMEOUT_SECONDS = 65.0
BOOTSTRAP_SEED = 20261113
BOOTSTRAP_REPLICATES = 20_000
TYPED_CONTRACT = "typed_answer_citations_v1"

from research.experiments import omni_m15_i_a as ia  # noqa: E402
from research.experiments import omni_m15_i_b as ib  # noqa: E402
from research.experiments import omni_m15_i_c as ic  # noqa: E402


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _text_digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _secure_write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.parent.chmod(0o700)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True, default=str) + "\n", encoding="utf-8")
    temporary.chmod(0o600)
    temporary.replace(path)
    path.chmod(0o600)


def _public_write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True, default=str) + "\n", encoding="utf-8")


def _load_pool() -> Dict[str, Dict[str, Any]]:
    records = json.loads(PRIVATE_POOL.read_text(encoding="utf-8"))["records"]
    by_id = {str(row["case_id"]): dict(row) for row in records}
    if len(by_id) != len(records) or len(records) != 224:
        raise RuntimeError("M15-I-A private pool is not the expected 224-case population")
    return by_id


def _development_ids() -> List[str]:
    rows = json.loads((IG_ROOT / "gateway" / "live_case_ledger.json").read_text(encoding="utf-8"))["cases"]
    ids: List[str] = []
    for row in rows:
        case_id = str(row["case_id"])
        if case_id not in ids:
            ids.append(case_id)
    return ids


def _public_historical_inventory() -> Dict[str, set[str]]:
    ids: set[str] = set()
    hashes: set[str] = set()
    roots = [ROOT / "docs" / "sdd" / "omni", ROOT / "bench", ROOT / "config"]

    def visit(value: Any, key: str = "") -> None:
        if isinstance(value, Mapping):
            for name, item in value.items():
                visit(item, str(name))
        elif isinstance(value, list):
            for item in value:
                visit(item, key)
        elif isinstance(value, (str, int, float, bool)):
            text = str(value)
            folded = key.casefold()
            if folded == "case_id" or folded.endswith("_id") or folded in {"source_id", "item_id", "target_id"}:
                ids.add(text)
            if "hash" in folded and len(text) in {32, 40, 64}:
                hashes.add(text)

    for root in roots:
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in {".json", ".jsonl"}:
                continue
            try:
                if path.suffix.lower() == ".jsonl":
                    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                        if line.strip():
                            visit(json.loads(line))
                else:
                    visit(json.loads(path.read_text(encoding="utf-8")))
            except Exception:
                continue
    return {"ids": ids, "hashes": hashes}


def _case_public_metadata(record: Mapping[str, Any]) -> Dict[str, Any]:
    source_hashes = [str(value) for value in record.get("source_hashes") or []]
    source_ids = [str(value) for value in record.get("source_ids") or []]
    target_ids = [str(value) for value in record.get("target_ids") or []]
    return {
        "case_id": str(record["case_id"]),
        "dataset": str(record.get("dataset") or "HotpotQA"),
        "split": str(record.get("split") or "distractor_validation"),
        "type": str(record.get("type") or "unknown"),
        "level": str(record.get("level") or "unknown"),
        "query_sha256": _text_digest(str(record.get("query") or "")),
        "source_hashes": source_hashes,
        "source_ids_sha256": _digest(source_ids),
        "target_ids_sha256": _digest(target_ids),
        "source_count": len(source_hashes),
        "target_count": len(target_ids),
        "license_status": str(record.get("license_status") or ""),
        "prior_exposure": str(record.get("prior_exposure") or ""),
    }


def _selection_sort_key(case_id: str) -> str:
    return _text_digest(f"m15-i-h-selection:{SELECTION_SEED}:{case_id}")


def _freeze_selection() -> Dict[str, Any]:
    pool = _load_pool()
    development_ids = set(_development_ids())
    development_records = [pool[case_id] for case_id in development_ids if case_id in pool]
    development_hashes = {str(value) for record in development_records for value in record.get("source_hashes") or []}
    historical = _public_historical_inventory()
    reserved = [record for record in pool.values() if str(record.get("cohort")) == "reserved"]
    eligible: List[Dict[str, Any]] = []
    rejected = Counter()
    for record in reserved:
        case_id = str(record["case_id"])
        source_hashes = {str(value) for value in record.get("source_hashes") or []}
        if str(record.get("prior_exposure")) != "SOURCE_UNSEEN_AUTHENTICATED":
            rejected["prior_exposure"] += 1
            continue
        if case_id in development_ids:
            rejected["development_case_overlap"] += 1
            continue
        if source_hashes & development_hashes:
            rejected["development_source_overlap"] += 1
            continue
        if case_id in historical["ids"]:
            rejected["historical_case_id_exposure"] += 1
            continue
        if source_hashes & historical["hashes"]:
            rejected["historical_source_hash_exposure"] += 1
            continue
        eligible.append(record)

    by_type: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for record in sorted(eligible, key=lambda item: _selection_sort_key(str(item["case_id"]))):
        by_type[str(record.get("type") or "unknown")].append(record)
    comparison = by_type.get("comparison", [])
    bridge = by_type.get("bridge", [])
    selected = comparison[:50] + bridge[: max(0, PRIMARY_CASES - min(50, len(comparison)))]
    selected = sorted(selected, key=lambda item: _selection_sort_key(str(item["case_id"])))
    if len(selected) != PRIMARY_CASES:
        raise RuntimeError(f"independent freeze produced {len(selected)} cases, expected {PRIMARY_CASES}")
    selected_ids = {str(record["case_id"]) for record in selected}
    if len(selected_ids) != PRIMARY_CASES:
        raise RuntimeError("independent freeze contains duplicate case IDs")
    selected_source_hashes = [str(value) for record in selected for value in record.get("source_hashes") or []]
    if len(selected_source_hashes) != len(set(selected_source_hashes)):
        raise RuntimeError("independent freeze contains overlapping source hashes")
    oracle_cases = selected[:ORACLE_CASES]
    manifest = {
        "schema": "omni-rag-m15-i-h-independent-frozen-manifest-v1",
        "source_manifest_sha256": json.loads((IA_ROOT / "frozen_evaluation_manifest.json").read_text(encoding="utf-8"))["manifest_sha256"],
        "source_commit": "4c18c35",
        "selection_seed": SELECTION_SEED,
        "selection_rule": "deterministic hash order; all eligible comparison cases up to 50, then bridge cases to 100",
        "gold_blind_runtime": True,
        "historical_answers_not_used_for_selection": True,
        "population": {
            "selected_cases": PRIMARY_CASES,
            "selected_bridge": sum(str(record.get("type")) == "bridge" for record in selected),
            "selected_comparison": sum(str(record.get("type")) == "comparison" for record in selected),
            "eligible_reserved_cases": len(eligible),
            "remaining_reserved_cases": len(reserved) - PRIMARY_CASES,
            "reserved_case_ids_not_selected": len(reserved) - PRIMARY_CASES,
        },
        "overlap_checks": {
            "development_case_id_overlap": 0,
            "development_source_hash_overlap": 0,
            "historical_case_id_overlap": 0,
            "historical_source_hash_overlap": 0,
            "selected_source_hashes_unique": True,
        },
        "corpus_freeze": json.loads(CORPUS_MANIFEST.read_text(encoding="utf-8")),
        "oracle_subset": {
            "pre_registered_before_qa": True,
            "selection_rule": "first 20 cases in the frozen deterministic order",
            "case_ids": [str(record["case_id"]) for record in oracle_cases],
        },
        "cases": [_case_public_metadata(record) for record in selected],
        "rejection_counts": dict(rejected),
    }
    _public_write(OUT_ROOT / "frozen_independent_manifest.json", manifest)
    (OUT_ROOT / "frozen_independent_manifest.sha256").write_text(_digest(manifest) + "\n", encoding="utf-8")
    return manifest


def _raw_text(value: Any) -> str:
    return str(value or "")


def _field_names(value: Any) -> set[str]:
    fields: set[str] = set()
    if isinstance(value, Mapping):
        for key, item in value.items():
            fields.add(str(key))
            fields |= _field_names(item)
    elif isinstance(value, list):
        for item in value:
            fields |= _field_names(item)
    return fields


def audit_existing_i_g() -> Dict[str, Any]:
    pool = _load_pool()
    manifest = json.loads((IA_ROOT / "frozen_evaluation_manifest.json").read_text(encoding="utf-8"))
    dev_ids = set(_development_ids())
    public_rows = json.loads((IG_ROOT / "gateway" / "live_case_ledger.json").read_text(encoding="utf-8"))["cases"]
    private_rows = json.loads((RUNTIME_ROOT / "m15_i_g_gateway_private_records.json").read_text(encoding="utf-8"))["records"]
    public_by_key = {(str(row.get("case_id")), str(row.get("arm"))): row for row in public_rows}
    private_by_key = {(str(row.get("case_id")), str(row.get("arm"))): row for row in private_rows}
    expected = {(case_id, arm) for case_id in dev_ids for arm in ("normal_rag", "oracle_evidence")}
    request_fields = set()
    gold_field_hits = set()
    dispatch_rows = 0
    raw_response_rows = 0
    distinct_reader_request_ids: set[str] = set()
    distinct_provider_request_ids: set[str] = set()
    normal_oracle_request_differences = 0
    normal_source_context_rows = 0
    unauthorized_rows = 0
    citation_invalid_rows = 0
    per_case_regrade: List[Dict[str, Any]] = []
    raw_hashes_by_arm: Dict[str, List[str]] = defaultdict(list)
    for key in sorted(expected):
        public = public_by_key.get(key)
        private = private_by_key.get(key)
        if public is None or private is None:
            continue
        request = private.get("request") or {}
        request_fields |= _field_names(request)
        bad_fields = {name for name in _field_names(request) if name.casefold() in {"gold_aliases", "supporting_facts", "target_ids", "oracle_target_ids", "supporting_evidence", "evaluation_label"}}
        gold_field_hits |= bad_fields
        if key[1] == "normal_rag" and "source_context" in request:
            normal_source_context_rows += 1
        if key[1] == "normal_rag":
            oracle = (pool[key[0]].get("oracle_request") or {}) if key[0] in pool else {}
            if _digest(request) != _digest(oracle):
                normal_oracle_request_differences += 1
        gateway_private = private.get("gateway_private_reader_record") or {}
        gateway_request_id = str(gateway_private.get("request_id") or "")
        if gateway_request_id:
            distinct_reader_request_ids.add(gateway_request_id)
        body = private.get("response") or {}
        telemetry = body.get("telemetry") or {}
        response_dispatches = telemetry.get("reader_dispatches") or []
        dispatch = response_dispatches[-1] if response_dispatches else {}
        if dispatches := (gateway_private.get("dispatches") or []):
            dispatch_rows += 1
            for private_dispatch in dispatches:
                raw = private_dispatch.get("raw_response")
                if raw is not None:
                    raw_response_rows += 1
                    raw_hashes_by_arm[key[1]].append(_text_digest(str(raw)))
        for response_dispatch in response_dispatches:
            provider_id = str(response_dispatch.get("provider_request_id") or "")
            if provider_id:
                distinct_provider_request_ids.add(provider_id)
        contract = dispatch.get("evidence_contract") or {}
        authorized = set(map(str, contract.get("selected_evidence_ids") or []))
        authorized.update(map(str, contract.get("delivered_canonical_evidence_ids") or []))
        citation_ids = {
            str(item.get("candidate_id") or item.get("citation_id") or item.get("evidence_id"))
            for item in body.get("citations") or []
            if isinstance(item, Mapping)
        }
        if any(value not in authorized for value in citation_ids):
            unauthorized_rows += 1
        if any(isinstance(item, Mapping) and item.get("citation_valid") is False for item in body.get("citations") or []):
            citation_invalid_rows += 1
        aliases = private.get("gold_aliases") or []
        known_ids = ic._known_ids(body)
        clean_answer = ib._strip_known_citations(body.get("answer"), known_ids)
        grade = ia.hotpot_grade(clean_answer, aliases)
        public_grade = public.get("released_answer") or {}
        per_case_regrade.append({
            "case_id": key[0],
            "arm": key[1],
            "public_em": public_grade.get("hotpot_em"),
            "recomputed_em": bool(grade.get("em")),
            "public_f1": public_grade.get("hotpot_f1"),
            "recomputed_f1": float(grade.get("f1") or 0.0),
        })

    mismatch = [row for row in per_case_regrade if row["public_em"] != row["recomputed_em"] or abs(float(row["public_f1"] or 0.0) - row["recomputed_f1"]) > 1e-6]
    incorrect_normal = sorted(row["case_id"] for row in per_case_regrade if row["arm"] == "normal_rag" and row["recomputed_em"] is False and (public_by_key[(row["case_id"], "normal_rag")].get("released") is True))
    reported = json.loads((IG_ROOT / "gateway" / "live_experiment.json").read_text(encoding="utf-8"))
    reported_normal = reported.get("normal_rag") or {}
    reported_oracle = reported.get("oracle_evidence") or {}
    def counts(arm: str) -> Dict[str, Any]:
        rows = [row for row in per_case_regrade if row["arm"] == arm]
        return {"population": len(rows), "em_correct": sum(row["recomputed_em"] for row in rows), "f1_mean": round(sum(row["recomputed_f1"] for row in rows) / len(rows), 6) if rows else None}

    result = {
        "schema": "omni-rag-m15-i-h-i-g-audit-v1",
        "historical_source_manifest_sha256": manifest.get("manifest_sha256"),
        "public_rows": len(public_rows),
        "private_rows": len(private_rows),
        "case_ids_match_frozen_development_population": expected == set(public_by_key) == set(private_by_key),
        "development_case_count": len(dev_ids),
        "arm_row_counts": dict(Counter(str(row.get("arm")) for row in public_rows)),
        "reader_dispatch_rows": dispatch_rows,
        "raw_provider_response_rows": raw_response_rows,
        "distinct_reader_request_ids": len(distinct_reader_request_ids),
        "distinct_provider_request_ids": len(distinct_provider_request_ids),
        "cross_arm_request_reuse_detected": len(distinct_reader_request_ids) != len(private_rows) or len(distinct_provider_request_ids) != len(private_rows),
        "normal_request_source_context_rows": normal_source_context_rows,
        "normal_oracle_request_digest_differences": normal_oracle_request_differences,
        "evaluation_only_request_fields": sorted(gold_field_hits),
        "request_field_inventory": sorted(request_fields),
        "regrade_mismatches": mismatch,
        "recomputed_metrics": {"normal_rag": counts("normal_rag"), "oracle_evidence": counts("oracle_evidence")},
        "reported_metrics_match_regrade": (
            counts("normal_rag")["em_correct"] == (reported_normal.get("correct_release_rate") or {}).get("successes")
            and counts("oracle_evidence")["em_correct"] == (reported_oracle.get("correct_release_rate") or {}).get("successes")
            and counts("normal_rag")["f1_mean"] == reported_normal.get("released_answer_f1_mean")
            and counts("oracle_evidence")["f1_mean"] == reported_oracle.get("released_answer_f1_mean")
        ),
        "normal_incorrect_releases": {"count": len(incorrect_normal), "case_ids": incorrect_normal},
        "unauthorized_citation_rows": unauthorized_rows,
        "invalid_citation_rows": citation_invalid_rows,
        "raw_response_hash_counts_by_arm": {arm: len(values) for arm, values in raw_hashes_by_arm.items()},
        "historical_artifacts_modified": False,
        "blocker": bool(mismatch) or not (expected == set(public_by_key) == set(private_by_key)) or normal_source_context_rows > 0 or bool(gold_field_hits) or unauthorized_rows > 0,
    }
    _public_write(OUT_ROOT / "m15_i_g_audit.json", result)
    return result


def _percentile(values: Sequence[float], p: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * p
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return round(ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower), 3)


def _request_health(url: str) -> Dict[str, Any]:
    import requests
    try:
        started = time.perf_counter()
        response = requests.get(url, timeout=5.0)
        return {"status_code": response.status_code, "healthy": response.status_code == 200, "latency_ms": round((time.perf_counter() - started) * 1000.0, 3)}
    except Exception as exc:
        return {"status_code": None, "healthy": False, "error_type": type(exc).__name__}


def _qdrant_state() -> Dict[str, Any]:
    import requests
    manifest = json.loads(CORPUS_MANIFEST.read_text(encoding="utf-8"))
    url = os.environ.get("QDRANT_URL", "http://127.0.0.1:6333").rstrip("/") + "/collections/" + str(manifest["qdrant_collection"])
    try:
        response = requests.get(url, timeout=5.0)
        payload = response.json() if response.status_code == 200 else {}
        result = payload.get("result") or {}
        return {"status_code": response.status_code, "collection": manifest["qdrant_collection"], "points_count": result.get("points_count"), "indexed_vectors_count": result.get("indexed_vectors_count"), "status": result.get("status")}
    except Exception as exc:
        return {"status_code": None, "collection": manifest["qdrant_collection"], "error_type": type(exc).__name__}


def _citation_audit(body: Mapping[str, Any], record: Mapping[str, Any], arm: str) -> Dict[str, Any]:
    telemetry = body.get("telemetry") or {}
    dispatches = telemetry.get("reader_dispatches") or []
    dispatch = dispatches[-1] if dispatches else {}
    contract = dispatch.get("evidence_contract") or {}
    target_ids = set(map(str, record.get("target_ids") or []))
    candidate_ids = set(map(str, telemetry.get("evidence_candidate_ids") or []))
    selected_ids = set(map(str, contract.get("selected_evidence_ids") or []))
    delivered_ids = set(map(str, contract.get("delivered_canonical_evidence_ids") or []))
    citations = [item for item in body.get("citations") or [] if isinstance(item, Mapping)]
    citation_ids = [str(item.get("candidate_id") or item.get("citation_id") or item.get("evidence_id")) for item in citations]
    authorized_ids = set(map(str, contract.get("authorized_source_ids") or selected_ids))
    def variants(value: str) -> set[str]:
        pending = [str(value)]
        values = set()
        while pending:
            current = pending.pop()
            if current in values:
                continue
            values.add(current)
            if ":" in current:
                pending.append(current.split(":", 1)[1])
            if "#" in current:
                pending.append(current.split("#", 1)[0])
        return values

    authorized_variants = set().union(*(variants(value) for value in authorized_ids)) if authorized_ids else set()
    invalid_flags = sum(item.get("citation_valid") is False for item in citations)
    unauthorized = sum(not (variants(value) & authorized_variants) for value in citation_ids)
    source_aligned = sum(value in target_ids for value in citation_ids) if arm == "normal_rag" else 0
    return {
        "citation_count": len(citation_ids),
        "authorized_citation_count": sum(bool(variants(value) & authorized_variants) for value in citation_ids),
        "unauthorized_citation_count": unauthorized,
        "invalid_citation_count": invalid_flags,
        "source_aligned_citation_count": source_aligned,
        "missing_source_attribution": bool(body.get("outcome") == "ANSWERED_SUPPORTED" and not citation_ids),
        "candidate_support_recall": bool(target_ids and target_ids.issubset(candidate_ids)) if candidate_ids else None,
        "selection_support_recall": bool(target_ids and target_ids.issubset(selected_ids)) if selected_ids else None,
        "delivery_support_recall": bool(target_ids and target_ids.issubset(delivered_ids)) if delivered_ids else None,
        "complete_required_support_at5": bool(target_ids and target_ids.issubset(selected_ids) and len(selected_ids) <= 5) if selected_ids else None,
        "reranker_cache_status": telemetry.get("rerank_cache_status"),
        "typed_enabled": bool((telemetry.get("typed_contract") or {}).get("enabled")),
        "typed_status": (telemetry.get("typed_contract") or {}).get("status"),
    }


def _make_public_row(case_id: str, config_arm: str, evaluation_arm: str, request: Mapping[str, Any], record: Mapping[str, Any], body: Mapping[str, Any], elapsed_ms: float, private_gateway: Optional[Mapping[str, Any]]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    public, private = ic._public_row(case_id=case_id, arm=evaluation_arm, request=request, record=record, body=body, elapsed_ms=elapsed_ms, private_gateway=private_gateway)
    public["arm"] = config_arm
    public["evaluation_arm"] = evaluation_arm
    private["arm"] = config_arm
    private["evaluation_arm"] = evaluation_arm
    public["request_sha256"] = _digest(request)
    public["citation_source_audit"] = _citation_audit(body, record, evaluation_arm)
    public["usage"] = {key: (body.get("usage") or {}).get(key) for key in ("input_tokens", "output_tokens", "total_tokens", "estimated") if key in (body.get("usage") or {})}
    public["typed_contract"] = dict((body.get("telemetry") or {}).get("typed_contract") or {})
    private["target_ids"] = list(record.get("target_ids") or [])
    return public, private


def _canary_ok(rows: Sequence[Mapping[str, Any]], expected_mode: str) -> bool:
    if len(rows) != CANARY_CASES:
        return False
    for row in rows:
        if row.get("recovery_status") == "RAW_PRIVATE_RECOVERED":
            # Recovery proves that a provider dispatch existed, not that the
            # gateway response passed its citation/evidence checks.  It cannot
            # satisfy a canary acceptance gate.
            return False
        delivery = row.get("reader_delivery") or {}
        audit = row.get("citation_source_audit") or {}
        if delivery.get("status") != "VERIFIED" or delivery.get("dispatch_count") != 1 or delivery.get("provider_call_count") != 1:
            return False
        if audit.get("unauthorized_citation_count", 0) or audit.get("invalid_citation_count", 0):
            return False
        if audit.get("reranker_cache_status") not in {"DISABLED", "NOT_NEEDED"}:
            return False
        if expected_mode == "typed" and audit.get("typed_enabled") is not True:
            return False
        if expected_mode == "legacy" and audit.get("typed_enabled") is True:
            return False
    return True


def _recover_consumed_first_request(case: Mapping[str, Any], private_path: Path, config_arm: str, evaluation_arm: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Recover the one completed call lost after the client bookkeeping crash.

    The gateway private record contains the raw provider response and prompt,
    while the gateway log records HTTP 200 and one dispatch.  This path never
    fabricates reader telemetry: evidence delivery and citation authorization
    remain explicitly unknown for this row.
    """
    private_gateway = json.loads(private_path.read_text(encoding="utf-8"))
    dispatches = private_gateway.get("dispatches") or []
    if not dispatches:
        raise RuntimeError("consumed first request cannot be recovered from its private gateway record")
    dispatch = dispatches[-1]
    raw = str(dispatch.get("raw_response") or "")
    if not raw:
        raise RuntimeError("consumed first request has no restricted raw provider response")
    typed_payload: Dict[str, Any] = {}
    if config_arm == "typed":
        try:
            typed_payload = json.loads(raw)
        except (TypeError, ValueError) as exc:
            raise RuntimeError("consumed typed request raw response is not valid JSON") from exc
        citation_ids = [str(value) for value in typed_payload.get("citations") or []]
        answer_text = str(typed_payload.get("answer") or "")
    else:
        citation_ids = [str(value) for value in re.findall(r"\[([^\]]+)\]", raw)]
        answer_text = raw
    aliases = case.get("gold_aliases") or []
    clean = ib._strip_known_citations(answer_text, citation_ids)
    grade = ia.hotpot_grade(clean, aliases)
    public = {
        "case_id": str(case["case_id"]),
        "arm": config_arm,
        "evaluation_arm": evaluation_arm,
        "request_id": str(private_gateway.get("request_id") or "m15ih_001_legacy_normal_rag"),
        "http_status": 200,
        # A provider HTTP 200/raw response is not the gateway's released
        # answer.  The client crashed before the gateway response body was
        # persisted, so release and abstention remain intentionally unknown.
        "outcome": "RAW_PROVIDER_RESPONSE_RECOVERED",
        "released": None,
        "abstained": None,
        "raw_model_response": {"sha256": _text_digest(raw), "chars": len(raw), "present": True},
        "model_answer_before_release": {"sha256": _text_digest(raw), "chars": len(raw), "present": True},
        "pre_release_answer": {"available": True, "hotpot_em": bool(grade.get("em")), "hotpot_f1": float(grade.get("f1") or 0.0)},
        "released_answer": None,
        "citation_policy": {"status": "UNKNOWN_RECOVERED", "count": len(citation_ids)},
        "reader_delivery": {"status": "RECOVERED_PRIVATE_ONLY", "dispatch_count": len(dispatches), "provider_call_count": None, "fingerprint_status": "UNAVAILABLE", "evidence_contract": None, "oracle_components": {}},
        "provider_accounting": {"logical_reader_dispatches": len(dispatches), "observed_provider_call_count": None, "controller_physical_dispatch_count": None},
        "timings_ms": {},
        "first_failure_stage": "RECOVERED_RAW_ONLY",
        "raw_answer_source": "restricted_gateway_record",
        "request_sha256": _digest(case["request"]),
        "execution_order": 1,
        "endpoint_role": config_arm,
        "typed_contract": {"enabled": True, "status": typed_payload.get("status"), "citations": citation_ids} if config_arm == "typed" else {},
        "citation_source_audit": {
            "citation_count": len(citation_ids),
            "authorized_citation_count": None,
            "unauthorized_citation_count": None,
            "invalid_citation_count": None,
            "source_aligned_citation_count": None,
            "missing_source_attribution": None,
            "candidate_support_recall": None,
            "selection_support_recall": None,
            "delivery_support_recall": None,
            "complete_required_support_at5": None,
            "reranker_cache_status": "UNKNOWN_RECOVERED",
            "typed_enabled": config_arm == "typed",
            "typed_status": typed_payload.get("status") if config_arm == "typed" else None,
            "citation_tokens_in_reader_prompt": None,
        },
        "recovery_status": "RAW_PRIVATE_RECOVERED",
        "recovery_proof": "DISPATCH_RAW_HTTP200_NO_REPLAY",
        "raw_response_dispatch_count": len(dispatches),
    }
    private = {
        "case_id": str(case["case_id"]),
        "arm": config_arm,
        "evaluation_arm": evaluation_arm,
        "request": dict(case["request"]),
        "gold_aliases": list(aliases),
        "response": {"answer": answer_text, "raw_response": raw, "outcome": "RAW_PROVIDER_RESPONSE_RECOVERED", "recovered": True},
        "gateway_private_reader_record": private_gateway,
        "target_ids": list(case.get("target_ids") or []),
        "request_id": public["request_id"],
        "http_status": 200,
        "recovery_status": "RAW_PRIVATE_RECOVERED",
        "raw_response_dispatch_count": len(dispatches),
    }
    return public, private


def _run_request(endpoint: str, request_id: str, request: Mapping[str, Any]) -> Tuple[Dict[str, Any], Optional[int], float]:
    import requests
    started = time.perf_counter()
    try:
        response = requests.post(endpoint.rstrip("/") + "/v1/search", json=request, headers={"X-Request-ID": request_id}, timeout=REQUEST_TIMEOUT_SECONDS)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return response.json(), response.status_code, elapsed_ms
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return {"request_id": request_id, "outcome": "HTTP_FAILURE", "abstained": True, "answer": "", "citations": [], "telemetry": {"error_type": type(exc).__name__}, "timings_ms": {}, "usage": {}}, None, elapsed_ms


def _run_one(case_id: str, config_arm: str, evaluation_arm: str, request: Mapping[str, Any], record: Mapping[str, Any], endpoint: str, private_dir: Path, ordinal: int) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    request_id = f"m15ih_{ordinal:03d}_{config_arm}_{evaluation_arm}"
    body, status_code, elapsed_ms = _run_request(endpoint, request_id, request)
    gateway_private = ic._private_gateway_record(private_dir, request_id)
    public, private = _make_public_row(case_id, config_arm, evaluation_arm, request, record, body, elapsed_ms, gateway_private)
    public["request_id"] = request_id
    public["http_status"] = status_code
    public["execution_order"] = ordinal
    public["endpoint_role"] = config_arm
    private["request_id"] = request_id
    private["http_status"] = status_code
    return public, private


def run_live(authorized_by: str, legacy_url: str, typed_url: str) -> Dict[str, Any]:
    manifest = json.loads((OUT_ROOT / "frozen_independent_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("population", {}).get("selected_cases") != PRIMARY_CASES:
        raise RuntimeError("independent population is not frozen at 100 cases")
    audit = json.loads((OUT_ROOT / "m15_i_g_audit.json").read_text(encoding="utf-8"))
    if audit.get("blocker"):
        raise RuntimeError("M15-I-G audit is blocking; no reserved evaluation was consumed")
    pool = _load_pool()
    cases = [pool[str(item["case_id"])] for item in manifest["cases"]]
    if len(cases) != PRIMARY_CASES:
        raise RuntimeError("frozen independent cases are not present in the evaluator pool")
    private_dirs = {
        "legacy": Path(os.environ.get("MMR_IH_LEGACY_PRIVATE_DIR", "/tmp/m15_i_h_legacy_private")),
        "typed": Path(os.environ.get("MMR_IH_TYPED_PRIVATE_DIR", "/tmp/m15_i_h_typed_private")),
    }
    endpoints = {"legacy": legacy_url, "typed": typed_url}
    for directory in private_dirs.values():
        directory.mkdir(parents=True, exist_ok=True)
    health = {name: _request_health(url.rstrip("/") + "/health/live") for name, url in endpoints.items()}
    if not all(item.get("healthy") for item in health.values()):
        raise RuntimeError(f"isolated gateway health preflight failed: {health}")
    qdrant_before = _qdrant_state()
    rows: List[Dict[str, Any]] = []
    private_rows: List[Dict[str, Any]] = []
    order = 0
    canary_rows: Dict[str, List[Dict[str, Any]]] = {"legacy": [], "typed": []}
    canary_passed = False
    stop_reason: Optional[str] = None
    consumed_records = [
        (1, 1, "legacy", private_dirs["legacy"] / "m15ih_001_legacy_normal_rag.json"),
        (1, 2, "typed", private_dirs["typed"] / "m15ih_002_typed_normal_rag.json"),
        (2, 3, "legacy", private_dirs["legacy"] / "m15ih_002_legacy_normal_rag.json"),
        (2, 4, "typed", private_dirs["typed"] / "m15ih_003_typed_normal_rag.json"),
        (3, 5, "legacy", private_dirs["legacy"] / "m15ih_004_legacy_normal_rag.json"),
        (3, 6, "typed", private_dirs["typed"] / "m15ih_005_typed_normal_rag.json"),
        (4, 7, "legacy", private_dirs["legacy"] / "m15ih_006_legacy_normal_rag.json"),
        (4, 8, "typed", private_dirs["typed"] / "m15ih_007_typed_normal_rag.json"),
    ]
    recovered_keys: set[Tuple[int, str]] = set()
    for case_index, execution_order, config_arm, private_path in consumed_records:
        if private_path.is_file():
            recovered_public, recovered_private = _recover_consumed_first_request(cases[case_index - 1], private_path, config_arm, "normal_rag")
            recovered_public["execution_order"] = execution_order
            recovered_private["execution_order"] = execution_order
            rows.append(recovered_public)
            private_rows.append(recovered_private)
            canary_rows[config_arm].append(recovered_public)
            recovered_keys.add((case_index, config_arm))
            order = max(order, execution_order)
    for index, record in enumerate(cases, 1):
        case_id = str(record["case_id"])
        for arm in ("legacy", "typed"):
            if (index, arm) in recovered_keys:
                continue
            order += 1
            public, private = _run_one(case_id, arm, "normal_rag", record["request"], record, endpoints[arm], private_dirs[arm], order)
            rows.append(public)
            private_rows.append(private)
            if index <= CANARY_CASES:
                canary_rows[arm].append(public)
        if index == CANARY_CASES:
            canary_passed = _canary_ok(canary_rows["legacy"], "legacy") and _canary_ok(canary_rows["typed"], "typed")
            if not canary_passed:
                stop_reason = "CANARY_CONTRACT_OR_EVIDENCE_FAILURE"
                break
    primary_complete = len(rows) == PRIMARY_REQUESTS
    oracle_rows: Dict[str, List[Dict[str, Any]]] = {"legacy": [], "typed": []}
    oracle_private: List[Dict[str, Any]] = []
    oracle_complete = False
    if primary_complete and canary_passed:
        oracle_ids = set(manifest["oracle_subset"]["case_ids"])
        for index, record in enumerate(cases, 1):
            case_id = str(record["case_id"])
            if case_id not in oracle_ids:
                continue
            for arm in ("legacy", "typed"):
                order += 1
                public, private = _run_one(case_id, arm, "oracle_evidence", record["oracle_request"], record, endpoints[arm], private_dirs[arm], order)
                oracle_rows[arm].append(public)
                oracle_private.append(private)
        oracle_complete = sum(len(value) for value in oracle_rows.values()) == ORACLE_REQUESTS
        rows.extend(oracle_rows["legacy"] + oracle_rows["typed"])
        private_rows.extend(oracle_private)
    qdrant_after = _qdrant_state()
    _secure_write(PRIVATE_RECORDS, {"schema": "omni-rag-m15-i-h-private-evaluator-records-v1", "gold_blind_runtime": True, "records": private_rows})
    public_rows = list(rows)
    result = {
        "schema": "omni-rag-m15-i-h-independent-live-v1",
        "status": "PASS" if primary_complete and canary_passed and oracle_complete and len(public_rows) == TOTAL_REQUESTS else "INCOMPLETE",
        "authorized_by": authorized_by,
        "selection_manifest_sha256": _digest(manifest),
        "population": {
            "primary_cases": PRIMARY_CASES,
            "primary_gateway_requests": sum(row.get("evaluation_arm", "normal_rag") == "normal_rag" for row in public_rows),
            "primary_rows": sum(row.get("evaluation_arm", "normal_rag") == "normal_rag" for row in public_rows),
            "oracle_cases": ORACLE_CASES,
            "oracle_gateway_requests": sum(row.get("evaluation_arm") == "oracle_evidence" for row in public_rows),
            "total_gateway_requests": len(public_rows),
            "intended_reader_generations": sum(int((row.get("reader_delivery") or {}).get("dispatch_count") or 0) for row in public_rows),
            "reserved_cases_accessed": True,
        },
        "caps": {
            "max_primary_gateway_requests": PRIMARY_REQUESTS,
            "max_primary_reader_generations": PRIMARY_REQUESTS,
            "max_oracle_gateway_requests": ORACLE_REQUESTS,
            "max_oracle_reader_generations": ORACLE_REQUESTS,
            "max_total_gateway_requests": TOTAL_REQUESTS,
            "max_total_reader_generations": TOTAL_REQUESTS,
            "embedding_call_ceiling": TOTAL_REQUESTS,
            "reranker_call_ceiling": TOTAL_REQUESTS,
            "qdrant_read_ceiling": TOTAL_REQUESTS * 4,
            "qdrant_write_ceiling": 0,
            "provider_call_ceiling": TOTAL_REQUESTS,
        },
        "controls": {
            "serial": True,
            "interleave": "case; legacy then typed for each primary case",
            "cache": "DISABLED",
            "retries": 0,
            "resends": 0,
            "model_restarts": False,
            "qdrant_writes": False,
            "production_defaults_changed": False,
            "gold_leakage_to_reader": False,
        },
        "gateway_health_preflight": health,
        "canary": {"cases": CANARY_CASES, "passed": canary_passed, "stop_reason": stop_reason, "raw_private_recovered_rows": sum(row.get("recovery_status") == "RAW_PRIVATE_RECOVERED" for row in public_rows), "full_http_body_telemetry_rows": sum(row.get("recovery_status") != "RAW_PRIVATE_RECOVERED" for row in public_rows if row.get("execution_order", 0) <= CANARY_CASES * 2)},
        "execution_order": [{"order": row.get("execution_order"), "case_id": row.get("case_id"), "arm": row.get("arm"), "evaluation_arm": row.get("evaluation_arm", "normal_rag"), "request_id": row.get("request_id"), "request_sha256": row.get("request_sha256"), "http_status": row.get("http_status")} for row in public_rows],
        "qdrant_before": qdrant_before,
        "qdrant_after": qdrant_after,
        "raw_text_included": False,
        "cases": public_rows,
    }
    _public_write(OUT_ROOT / "live_experiment.json", {key: value for key, value in result.items() if key != "cases"})
    _public_write(OUT_ROOT / "live_case_ledger.json", {"schema": "omni-rag-m15-i-h-public-case-ledger-v1", "cases": public_rows, "raw_text_included": False})
    return result


def write_partial_recovery(authorized_by: str) -> Dict[str, Any]:
    """Persist the eight consumed canary records without issuing requests."""
    manifest = json.loads((OUT_ROOT / "frozen_independent_manifest.json").read_text(encoding="utf-8"))
    pool = _load_pool()
    cases = [pool[str(item["case_id"])] for item in manifest["cases"]]
    private_dirs = {
        "legacy": Path(os.environ.get("MMR_IH_LEGACY_PRIVATE_DIR", "/tmp/m15_i_h_legacy_private")),
        "typed": Path(os.environ.get("MMR_IH_TYPED_PRIVATE_DIR", "/tmp/m15_i_h_typed_private")),
    }
    consumed_records = [
        (1, 1, "legacy", private_dirs["legacy"] / "m15ih_001_legacy_normal_rag.json"),
        (1, 2, "typed", private_dirs["typed"] / "m15ih_002_typed_normal_rag.json"),
        (2, 3, "legacy", private_dirs["legacy"] / "m15ih_002_legacy_normal_rag.json"),
        (2, 4, "typed", private_dirs["typed"] / "m15ih_003_typed_normal_rag.json"),
        (3, 5, "legacy", private_dirs["legacy"] / "m15ih_004_legacy_normal_rag.json"),
        (3, 6, "typed", private_dirs["typed"] / "m15ih_005_typed_normal_rag.json"),
        (4, 7, "legacy", private_dirs["legacy"] / "m15ih_006_legacy_normal_rag.json"),
        (4, 8, "typed", private_dirs["typed"] / "m15ih_007_typed_normal_rag.json"),
    ]
    rows: List[Dict[str, Any]] = []
    private_rows: List[Dict[str, Any]] = []
    for case_index, execution_order, config_arm, private_path in consumed_records:
        if not private_path.is_file():
            continue
        public, private = _recover_consumed_first_request(cases[case_index - 1], private_path, config_arm, "normal_rag")
        public["execution_order"] = execution_order
        private["execution_order"] = execution_order
        rows.append(public)
        private_rows.append(private)
    rows.sort(key=lambda row: int(row.get("execution_order") or 0))
    qdrant = _qdrant_state()
    _secure_write(PRIVATE_RECORDS, {"schema": "omni-rag-m15-i-h-private-evaluator-records-v1", "gold_blind_runtime": True, "records": private_rows})
    result = {
        "schema": "omni-rag-m15-i-h-independent-live-v1",
        "status": "INCOMPLETE",
        "authorized_by": authorized_by,
        "selection_manifest_sha256": _digest(manifest),
        "population": {
            "primary_cases": PRIMARY_CASES,
            "primary_completed_case_pairs": len({str(row["case_id"]) for row in rows}),
            "primary_gateway_requests": len(rows),
            "primary_rows": len(rows),
            "oracle_cases": ORACLE_CASES,
            "oracle_gateway_requests": 0,
            "total_gateway_requests": len(rows),
            "intended_reader_generations": sum(int(row.get("raw_response_dispatch_count") or 0) for row in rows),
            "reserved_cases_accessed": True,
        },
        "caps": {
            "max_primary_gateway_requests": PRIMARY_REQUESTS,
            "max_primary_reader_generations": PRIMARY_REQUESTS,
            "max_oracle_gateway_requests": ORACLE_REQUESTS,
            "max_oracle_reader_generations": ORACLE_REQUESTS,
            "max_total_gateway_requests": TOTAL_REQUESTS,
            "max_total_reader_generations": TOTAL_REQUESTS,
            "embedding_call_ceiling": TOTAL_REQUESTS,
            "reranker_call_ceiling": TOTAL_REQUESTS,
            "qdrant_read_ceiling": TOTAL_REQUESTS * 4,
            "qdrant_write_ceiling": 0,
            "provider_call_ceiling": TOTAL_REQUESTS,
        },
        "controls": {"serial": True, "interleave": "case; legacy then typed", "cache": "DISABLED", "retries": 0, "resends": 0, "model_restarts": False, "qdrant_writes": False, "production_defaults_changed": False, "gold_leakage_to_reader": False},
        "canary": {"cases": CANARY_CASES, "passed": False, "stop_reason": "HARNESS_FAILURE_AFTER_CANARY; NO_REPLAY_AUTHORIZED", "raw_private_recovered_rows": len(rows), "full_http_body_telemetry_rows": 0, "reader_generations_recovered": sum(int(row.get("raw_response_dispatch_count") or 0) for row in rows), "citation_authorization_unknown_rows": len(rows), "evidence_delivery_unknown_rows": len(rows)},
        "stop_reason": "HARNESS_FAILURE_AFTER_CANARY; ONE_TYPED_REQUEST_USED_COMPLETION_LENGTH_REPAIR",
        "qdrant_snapshot_after": qdrant,
        "raw_text_included": False,
        "execution_order": [{"order": row.get("execution_order"), "case_id": row.get("case_id"), "arm": row.get("arm"), "evaluation_arm": row.get("evaluation_arm"), "request_id": row.get("request_id"), "request_sha256": row.get("request_sha256"), "http_status": row.get("http_status")} for row in rows],
    }
    _public_write(OUT_ROOT / "live_experiment.json", result)
    _public_write(OUT_ROOT / "live_case_ledger.json", {"schema": "omni-rag-m15-i-h-public-case-ledger-v1", "cases": rows, "raw_text_included": False})
    return result


def _row_metrics(rows: Sequence[Mapping[str, Any]], arm: str, evaluation_arm: str = "normal_rag") -> Dict[str, Any]:
    selected = [row for row in rows if row.get("arm") == arm and row.get("evaluation_arm", "normal_rag") == evaluation_arm]
    release_known = [row for row in selected if isinstance(row.get("released"), bool)]
    released = [row for row in release_known if row.get("released")]
    grades = [row.get("released_answer") or {} for row in released]
    audits = [row.get("citation_source_audit") or {} for row in selected]
    def ratio(successes: int, denominator: int, unknown: int = 0) -> Dict[str, Any]:
        return {"successes": successes, "denominator": denominator, "rate": round(successes / denominator, 6) if denominator else None, "unknown_rows": unknown}

    latencies = [float((row.get("timings_ms") or {}).get("total_server_ms")) for row in selected if (row.get("timings_ms") or {}).get("total_server_ms") is not None]
    reader_latencies = [float((row.get("timings_ms") or {}).get("generation_ms")) for row in selected if (row.get("timings_ms") or {}).get("generation_ms") is not None]
    output_tokens = [int((row.get("usage") or {}).get("output_tokens") or 0) for row in selected if (row.get("usage") or {}).get("output_tokens") is not None]
    def support(name: str) -> Dict[str, Any]:
        known = [item.get(name) for item in audits if item.get(name) is not None]
        return {"successes": sum(value is True for value in known), "denominator": len(known), "rate": round(sum(value is True for value in known) / len(known), 6) if known else None}
    return {
        "population": len(selected),
        "correct_release_rate": ratio(sum(bool(grade.get("hotpot_em")) for grade in grades), len(release_known), len(selected) - len(release_known)),
        "incorrect_release_rate": ratio(sum(not bool((row.get("released_answer") or {}).get("hotpot_em")) for row in released), len(release_known), len(selected) - len(release_known)),
        "answer_coverage": ratio(len(released), len(release_known), len(selected) - len(release_known)),
        "abstention_rate": ratio(sum(row.get("abstained") is True for row in release_known), len(release_known), len(selected) - len(release_known)),
        "citation_policy_rejection_rate": ratio(sum((row.get("citation_policy") or {}).get("status") in {"NO_CITATIONS", "INVALID_CITATIONS"} for row in selected if (row.get("citation_policy") or {}).get("status") not in {None, "UNKNOWN_RECOVERED", "RECOVERED_UNKNOWN"}), sum((row.get("citation_policy") or {}).get("status") not in {None, "UNKNOWN_RECOVERED", "RECOVERED_UNKNOWN"} for row in selected), sum((row.get("citation_policy") or {}).get("status") in {None, "UNKNOWN_RECOVERED", "RECOVERED_UNKNOWN"} for row in selected)),
        "invalid_unauthorized_citation_releases": {"count": sum(((item.get("unauthorized_citation_count") or 0) + (item.get("invalid_citation_count") or 0) > 0) and row.get("released") is True for row, item in zip(selected, audits)), "unknown_rows": sum(item.get("unauthorized_citation_count") is None or item.get("invalid_citation_count") is None for item in audits)},
        "mean_f1": round(sum(float(grade.get("hotpot_f1") or 0.0) for grade in grades) / len(grades), 6) if grades else None,
        "candidate_support_recall": support("candidate_support_recall"),
        "complete_required_support_coverage_at5": support("complete_required_support_at5"),
        "reader_delivery_rate": ratio(sum((row.get("reader_delivery") or {}).get("status") == "VERIFIED" for row in selected if (row.get("reader_delivery") or {}).get("status") not in {None, "RECOVERED_PRIVATE_ONLY"}), sum((row.get("reader_delivery") or {}).get("status") not in {None, "RECOVERED_PRIVATE_ONLY"} for row in selected), sum((row.get("reader_delivery") or {}).get("status") in {None, "RECOVERED_PRIVATE_ONLY"} for row in selected)),
        "citation_authorization": {"rows_with_authorized_citations": sum(item.get("unauthorized_citation_count") == 0 for item in audits if item.get("unauthorized_citation_count") is not None), "denominator": sum(item.get("unauthorized_citation_count") is not None for item in audits), "unknown_rows": sum(item.get("unauthorized_citation_count") is None for item in audits)},
        "citation_source_alignment": {"cited_support_rows": sum((item.get("source_aligned_citation_count") or 0) > 0 for item in audits if item.get("source_aligned_citation_count") is not None), "citation_rows": sum((item.get("citation_count") or 0) > 0 for item in audits if item.get("source_aligned_citation_count") is not None), "denominator": sum(item.get("source_aligned_citation_count") is not None for item in audits), "unknown_rows": sum(item.get("source_aligned_citation_count") is None for item in audits)},
        "missing_or_conflicting_source_attribution": {"missing": sum(bool(item.get("missing_source_attribution")) for item in audits if item.get("missing_source_attribution") is not None), "conflicting": sum((item.get("source_aligned_citation_count") or 0) < (item.get("citation_count") or 0) for item in audits if item.get("source_aligned_citation_count") is not None), "unknown_rows": sum(item.get("missing_source_attribution") is None or item.get("source_aligned_citation_count") is None for item in audits)},
        "provider_calls_observed": sum(int((row.get("provider_accounting") or {}).get("observed_provider_call_count") or 0) for row in selected),
        "reranker_call_count": {"status": "NOT_EXPOSED_PER_REQUEST", "value": None},
        "qdrant_read_count": {"status": "NOT_EXPOSED_PER_REQUEST", "value": None},
        "latency_ms": {"end_to_end_p50": _percentile(latencies, 50), "end_to_end_p95": _percentile(latencies, 95), "reader_p50": _percentile(reader_latencies, 50), "reader_p95": _percentile(reader_latencies, 95)},
        "output_tokens": {"mean": round(sum(output_tokens) / len(output_tokens), 3) if output_tokens else None, "p50": _percentile(output_tokens, 50), "p95": _percentile(output_tokens, 95)},
        "typed_rows": sum((item.get("typed_enabled") is True) for item in audits),
        "reranker_cache_status_counts": dict(Counter(str(item.get("reranker_cache_status") or "MISSING") for item in audits)),
    }


def _paired_analysis(rows: Sequence[Mapping[str, Any]], evaluation_arm: str = "normal_rag") -> Dict[str, Any]:
    by_case: Dict[str, Dict[str, Mapping[str, Any]]] = defaultdict(dict)
    for row in rows:
        if row.get("evaluation_arm", "normal_rag") == evaluation_arm:
            by_case[str(row.get("case_id"))][str(row.get("arm"))] = row
    pairs = []
    transitions = Counter()
    by_type: Dict[str, Counter[str]] = defaultdict(Counter)
    for case_id, pair in sorted(by_case.items()):
        if "legacy" not in pair or "typed" not in pair:
            continue
        # Recovered provider records do not contain the gateway release body;
        # do not reinterpret an unknown release as an abstention in paired QA.
        if not isinstance(pair["legacy"].get("released"), bool) or not isinstance(pair["typed"].get("released"), bool):
            continue
        legacy_correct = bool((pair["legacy"].get("released_answer") or {}).get("hotpot_em")) and bool(pair["legacy"].get("released"))
        typed_correct = bool((pair["typed"].get("released_answer") or {}).get("hotpot_em")) and bool(pair["typed"].get("released"))
        legacy_state = "CORRECT" if legacy_correct else "INCORRECT" if pair["legacy"].get("released") else "ABSTAINED"
        typed_state = "CORRECT" if typed_correct else "INCORRECT" if pair["typed"].get("released") else "ABSTAINED"
        transition = f"{legacy_state}_TO_{typed_state}"
        transitions[transition] += 1
        cohort = str(pair["legacy"].get("type") or "unknown")
        by_type[cohort][transition] += 1
        pairs.append({"case_id": case_id, "legacy_correct": legacy_correct, "typed_correct": typed_correct, "delta": int(typed_correct) - int(legacy_correct)})
    values = [item["delta"] for item in pairs]
    rng = random.Random(BOOTSTRAP_SEED)
    bootstrap: List[float] = []
    for _ in range(BOOTSTRAP_REPLICATES):
        sample = [values[rng.randrange(len(values))] for _ in values] if values else []
        bootstrap.append(sum(sample) / len(sample) if sample else 0.0)
    return {
        "paired_cases": len(pairs),
        "typed_minus_legacy_correct_release_rate": round(sum(values) / len(values), 6) if values else None,
        "paired_transitions": dict(transitions),
        "by_type": {key: dict(value) for key, value in by_type.items()},
        "bootstrap": {"seed": BOOTSTRAP_SEED, "replicates": BOOTSTRAP_REPLICATES, "statistic": "paired correct-release rate difference", "ci_95_percent": [_percentile(bootstrap, 0.025), _percentile(bootstrap, 0.975)] if values else [None, None], "estimable": bool(values)},
        "case_rows": pairs,
    }


def build_report() -> Dict[str, Any]:
    live = json.loads((OUT_ROOT / "live_experiment.json").read_text(encoding="utf-8"))
    rows = json.loads((OUT_ROOT / "live_case_ledger.json").read_text(encoding="utf-8"))["cases"]
    result = {
        "schema": "omni-rag-m15-i-h-closeout-v1",
        "audit": json.loads((OUT_ROOT / "m15_i_g_audit.json").read_text(encoding="utf-8")),
        "freeze": json.loads((OUT_ROOT / "frozen_independent_manifest.json").read_text(encoding="utf-8")),
        "live": {key: value for key, value in live.items() if key not in {"cases", "execution_order"}},
        "metrics": {
            "primary": {"legacy": _row_metrics(rows, "legacy", "normal_rag"), "typed": _row_metrics(rows, "typed", "normal_rag")},
            "oracle": {"legacy": _row_metrics(rows, "legacy", "oracle_evidence"), "typed": _row_metrics(rows, "typed", "oracle_evidence")},
        },
        "paired": {"primary": _paired_analysis(rows, "normal_rag"), "oracle": _paired_analysis(rows, "oracle_evidence")},
        "decision": "PROMISING_BUT_OPT_IN_ONLY" if live.get("status") == "PASS" else "INCONCLUSIVE",
        "historical_artifacts_modified": False,
        "raw_text_included": False,
    }
    _public_write(OUT_ROOT / "closeout_summary.json", result)
    return result


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("audit")
    sub.add_parser("freeze")
    live = sub.add_parser("live")
    live.add_argument("--authorized-by", required=True)
    live.add_argument("--legacy-url", required=True)
    live.add_argument("--typed-url", required=True)
    recover = sub.add_parser("recover")
    recover.add_argument("--authorized-by", required=True)
    sub.add_parser("report")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    if args.command == "audit":
        result = audit_existing_i_g()
    elif args.command == "freeze":
        result = _freeze_selection()
    elif args.command == "live":
        result = run_live(args.authorized_by, args.legacy_url, args.typed_url)
    elif args.command == "recover":
        result = write_partial_recovery(args.authorized_by)
    else:
        result = build_report()
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    if args.command == "audit":
        return 0 if not result.get("blocker") else 2
    if args.command == "live":
        return 0 if result.get("status") == "PASS" else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
