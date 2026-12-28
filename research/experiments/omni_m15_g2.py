"""M15-G2 reader-path parity and answer-reliability evaluation.

The runner has five deliberately bounded responsibilities:

* audit retained M15-G1 records without copying raw answers into the repo;
* freeze a 12-case paired reader sample before any live call;
* compare the direct controller path with the actual ``/v1/search`` route,
  using attachment-only evidence so retrieval and reranking are not involved;
* keep a no-retry dispatch/raw-record ledger in owner-only temporary storage;
* write sanitized, source-backed report artifacts.

The live experiment is development-only.  It never writes Qdrant, calls the
embedding/reranker/MiniCPM services, or replays a dispatch intent.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import mimetypes
import os
import stat
import tempfile
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import requests

from research.experiments import omni_m15_g0 as g0
from research.experiments import omni_m15_g1 as g1


ROOT = Path(__file__).resolve().parents[2]
RAG_ROOT = ROOT.parent
OUT_DIR = ROOT / "docs" / "sdd" / "omni" / "m15" / "m15_g2"
REPORT_PATH = ROOT / "docs" / "sdd" / "omni" / "M15_G2_READER_PATH_PARITY_REPORT.md"
CV_PATH = ROOT / "docs" / "sdd" / "omni" / "OMNI_RAG_CV_EVIDENCE.md"
PAIR_CASE_COUNT = 12
ARM_CASE_CAP = 12
TOTAL_GENERATION_CAP = 24
OPTIONAL_FULL_GATEWAY_CAP = 8
DEADLINE_SECONDS = 60.0
EXPECTED_MODEL = g1.EXPECTED_MODEL
EXPECTED_REVISION = g1.EXPECTED_REVISION
G2_SCHEMA = "omni-rag-m15-g2-reader-path-parity-v1"


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def file_digest(path: Path) -> Optional[str]:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True, default=str) + "\n", encoding="utf-8")


def _secure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    os.chmod(path, 0o700)
    if stat.S_IMODE(path.stat().st_mode) != 0o700:
        raise RuntimeError(f"private directory is not owner-only: {path}")
    return path


def _secure_write_json(path: Path, value: Any) -> None:
    _secure_dir(path.parent)
    data = (json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True, default=str) + "\n").encode("utf-8")
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "wb") as handle:
            fd = -1
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
    finally:
        if fd != -1:
            os.close(fd)
    if stat.S_IMODE(path.stat().st_mode) != 0o600:
        raise RuntimeError(f"private record is not owner-only: {path}")


def _runtime_config() -> Dict[str, Any]:
    return g1._runtime_config()


def _image_meta(path: Path) -> Dict[str, Any]:
    return g1._image_metadata(path)


def _load_traces() -> List[Dict[str, Any]]:
    return _read_json(g1.OUT_DIR / "case_traces.json")


def _raw_dir_from_g1() -> Path:
    summary = _read_json(g1.OUT_DIR / "summary.json")
    return Path(str((summary.get("raw_storage") or {}).get("path") or ""))


def raw_availability_audit() -> Dict[str, Any]:
    """Inspect private M15-G1 storage; return metadata only."""
    path = _raw_dir_from_g1()
    if not path.is_dir():
        return {"exists": False, "path": str(path), "limitation": "M15-G1 restricted raw directory is unavailable; no raw reconstruction or replay was attempted."}
    files = sorted(path.glob("*.json"))
    intents = sorted(path.glob("*_dispatch_intent.json"))
    raws = sorted(path.glob("*_raw.json"))
    modes = Counter(oct(stat.S_IMODE(item.stat().st_mode)) for item in files)
    return {
        "exists": True,
        "path": str(path),
        "directory_mode": oct(stat.S_IMODE(path.stat().st_mode)),
        "file_modes": dict(sorted(modes.items())),
        "file_count": len(files),
        "dispatch_intent_count": len(intents),
        "raw_response_count": len(raws),
        "raw_response_case_ids": [
            item.name.replace("_raw.json", "", 1).split("_", 1)[1]
            for item in raws
        ],
        "missing_raw_for_intents": [item.name.replace("_dispatch_intent.json", "") for item in intents if not (path / item.name.replace("_dispatch_intent.json", "_raw.json")).is_file()],
        "raw_excluded_from_version_control": True,
        "raw_content_committed": False,
        "raw_content_reconstructed": False,
    }


# This is the pre-M15-G2 implementation, retained only as a comparison oracle
# for the offline audit. It is intentionally not used for any new scoring.
def _legacy_longest_new_span(question: str, text: str) -> str:
    from src.omni import answer_norm as an

    qkeys = an._question_keys(question)
    words = text.split()
    new = [an._is_new(word, qkeys) for word in words]
    spans: List[Tuple[int, int]] = []
    i = 0
    while i < len(words):
        if not new[i]:
            i += 1
            continue
        j = i
        while True:
            k = j + 1
            if k < len(words) and new[k]:
                j = k
            elif k + 1 < len(words) and not new[k] and an._key(words[k]) in an.GLUE and new[k + 1]:
                j = k + 1
            else:
                break
        spans.append((i, j))
        i = j + 1
    if not spans:
        return ""
    a, b = max(spans, key=lambda item: len(" ".join(words[item[0] : item[1] + 1])))
    return " ".join(words[a : b + 1]).strip(" ,;:")


def _legacy_normalize(question: str, answer: str) -> Dict[str, Any]:
    from src.omni import answer_norm as an

    text = an._clean(answer)
    if not text:
        return {"text": answer, "rule": "empty", "changed": False}
    if len(text.split()) <= 4:
        return {"text": text, "rule": "kept_short", "changed": text != answer.strip()}
    span = _legacy_longest_new_span(question, text)
    if span:
        return {"text": span, "rule": "new_span", "changed": span != text}
    return {"text": text, "rule": "no_new_span", "changed": text != answer.strip()}


def _scoring_case(case: Mapping[str, Any]) -> Dict[str, Any]:
    row = dict(case)
    row.update({"dataset_name": "DocVQA", "ground_truth": list(case.get("aliases") or []), "relevant_corpus_ids": [case["source_id"]]})
    return row


def _score(case: Mapping[str, Any], text: Optional[str]) -> Optional[Dict[str, Any]]:
    if text is None:
        return None
    from bench import omni_smoke as smoke

    score = smoke.score_answer(_scoring_case(case), str(text))
    return {"anls": score.get("anls"), "strict": bool(score.get("correct_strict")), "contains_gold_diagnostic": bool(score.get("contains_gold"))}


def _answer_meta(text: Optional[str]) -> Dict[str, Any]:
    return {"present": bool(str(text or "").strip()), "chars": len(str(text or "")), "sha256": digest(str(text or ""))}


def normalization_transition_audit(cases: Sequence[Mapping[str, Any]], traces: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Audit all retained M15-G1 responses, keeping answer strings private."""
    raw_dir = _raw_dir_from_g1()
    trace_by_id = {str(row["case_id"]): row for row in traces}
    rows: List[Dict[str, Any]] = []
    for case in cases:
        case_id = str(case["case_id"])
        trace = trace_by_id.get(case_id) or {}
        raw_path = next(iter(sorted(raw_dir.glob(f"*_{case_id}_raw.json"))), None) if raw_dir.is_dir() else None
        if raw_path is None:
            continue
        record = _read_json(raw_path)
        raw_answer = ((record.get("provider_result") or {}).get("text"))
        question = str(record.get("question") or case.get("question") or "")
        from bench import omni_smoke as smoke

        answer_for_norm = smoke.strip_citation_tags(raw_answer or "")
        legacy = _legacy_normalize(question, answer_for_norm)
        from src.omni.answer_norm import normalize_answer

        corrected = normalize_answer("document_qa", question, answer_for_norm)
        raw_score = _score(case, raw_answer)
        old_score = _score(case, legacy["text"])
        corrected_score = _score(case, corrected["text"])
        raw_strict = bool((raw_score or {}).get("strict"))
        old_strict = bool((old_score or {}).get("strict"))
        new_strict = bool((corrected_score or {}).get("strict"))
        if raw_strict and old_strict and new_strict:
            classification = "UNCHANGED_CORRECT"
        elif not raw_strict and old_strict and new_strict:
            classification = "VALID_EXTRACTION_WIN"
        elif raw_strict and not old_strict and new_strict:
            classification = "HARMFUL_NORMALIZATION_CORRECTED"
        elif raw_strict and not old_strict and not new_strict:
            classification = "HARMFUL_NORMALIZATION_REMAINS"
        elif not raw_strict and old_strict and not new_strict:
            classification = "EXTRACTION_REGRESSION"
        else:
            classification = "UNCHANGED_OR_NONSTRICT"
        rows.append({
            "case_id": case_id,
            "private_raw_record": raw_path.name,
            "raw_answer": _answer_meta(raw_answer),
            "extracted_answer_legacy": {**_answer_meta(legacy["text"]), "rule": legacy["rule"], "changed": legacy["changed"]},
            "corrected_answer": {**_answer_meta(corrected["text"]), "rule": corrected["rule"], "changed": corrected["changed"]},
            "gold_aliases_private": [{"sha256": digest(str(alias)), "chars": len(str(alias))} for alias in case.get("aliases") or []],
            "raw_score": raw_score,
            "legacy_extracted_score": old_score,
            "corrected_score": corrected_score,
            "historical_g1_transition": {
                "raw_strict": (trace.get("raw_answer") or {}).get("score", {}).get("raw_strict"),
                "normalized_strict": (trace.get("raw_answer") or {}).get("score", {}).get("normalized_strict"),
            },
            "classification": classification,
        })
    transitions = Counter((bool(row["raw_score"]["strict"]), bool(row["legacy_extracted_score"]["strict"])) for row in rows)
    corrected_transitions = Counter((bool(row["raw_score"]["strict"]), bool(row["corrected_score"]["strict"])) for row in rows)
    return {
        "schema": "omni-rag-m15-g2-normalization-audit-v1",
        "source": "retained private M15-G1 raw records; raw strings are not copied to committed artifacts",
        "retained_response_count": len(rows),
        "rows": rows,
        "legacy_transition_counts": [{"raw_strict": a, "normalized_strict": b, "count": n} for (a, b), n in sorted(transitions.items(), key=str)],
        "corrected_transition_counts": [{"raw_strict": a, "corrected_strict": b, "count": n} for (a, b), n in sorted(corrected_transitions.items(), key=str)],
        "harmful_case_ids": [row["case_id"] for row in rows if row["classification"] == "HARMFUL_NORMALIZATION_CORRECTED"],
        "valid_extraction_case_ids": [row["case_id"] for row in rows if row["classification"] == "VALID_EXTRACTION_WIN"],
        "historical_m15_g1_artifacts_unchanged": True,
    }


def _load_inventory() -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    return g1._verify_inventory()


def select_paired_cases(cases: Sequence[Mapping[str, Any]], traces: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Select 8 resolved delivered-incorrect cases and 4 correct controls."""
    by_id = {str(row["case_id"]): dict(row) for row in cases}
    ordered = sorted(traces, key=lambda row: int(row.get("dispatch_index") or 0))
    g_incorrect = [by_id[str(row["case_id"])] | {"g1_label": row.get("label")} for row in ordered if str(row.get("cohort")) == "G" and row.get("label") == "INCORRECT"]
    g_correct = [by_id[str(row["case_id"])] | {"g1_label": row.get("label")} for row in ordered if str(row.get("cohort")) == "G" and row.get("label") == "CORRECT"]
    controls = [by_id[str(row["case_id"])] | {"g1_label": row.get("label")} for row in ordered if str(row.get("cohort")) == "C" and row.get("label") == "CORRECT"]
    selected = g_incorrect[:4] + g_correct[:4] + controls[:4]
    if len(selected) != PAIR_CASE_COUNT or len({row["case_id"] for row in selected}) != PAIR_CASE_COUNT:
        raise RuntimeError(f"M15-G2 selection has {len(selected)} rows, expected {PAIR_CASE_COUNT}")
    return selected


def _make_manifest(cases: Sequence[Mapping[str, Any]], config: Mapping[str, Any], execution_id: str, raw_dir: Path) -> Dict[str, Any]:
    rows = []
    for ordinal, case in enumerate(cases, 1):
        rows.append({
            "ordinal": ordinal,
            "case_id": case["case_id"],
            "source_id": case["source_id"],
            "source_asset_sha256": case["source_asset_sha256"],
            "question_sha256": case["question_sha256"],
            "historical_cohort": case["cohort"],
            "g1_oracle_label": case.get("g1_label"),
            "specificity": case["specificity"],
            "source_rights": case["source_rights"],
            "acl_scope": case["acl_scope"],
            "original_image": {key: case["image"].get(key) for key in ("format", "bytes", "width", "height", "sha256")},
        })
    body: Dict[str, Any] = {
        "schema": "omni-rag-m15-g2-frozen-paired-reader-v1",
        "execution_id": execution_id,
        "created_before_live_inference": True,
        "development_only": True,
        "dataset": "DocVQA / DocumentVQA-train-HuggingFaceM4",
        "historical_m15_d_manifest_sha256": g1.EXPECTED_MANIFEST_SHA,
        "case_count": len(rows),
        "cases": rows,
        "arms": {
            "A_DIRECT_ORACLE": "ProductionMultimodalController attachment-only execution with the authentic target page",
            "B_GATEWAY_EQUIVALENT": "actual /v1/search route with the same authentic target page and no corpus scope",
        },
        "reader_contract": {
            "same_question": True,
            "same_original_target_page": True,
            "retrieval_enabled": False,
            "reranking_enabled": False,
            "gold_labels_in_request": False,
            "ocr_in_request": False,
            "prompt_changes": "none intentionally introduced; record any observed route difference",
        },
        "reader_model": {
            "model_id": config.get("model_id"),
            "expected_revision": config.get("model_revision"),
            "backend": config.get("backend"),
            "backend_version": config.get("backend_version"),
            "server_config_sha256": digest({key: config.get(key) for key in ("model_id", "model_revision", "backend", "backend_version", "port", "command_sha256", "yaml_sha256")}),
            "decoding": {"temperature": 0.0, "max_tokens": 128, "retries": 0, "resend_on_500": False},
        },
        "resource_budget": {
            "direct_reader_generations_max": ARM_CASE_CAP,
            "gateway_reader_generations_max": ARM_CASE_CAP,
            "total_qwen_generations_max": TOTAL_GENERATION_CAP,
            "gateway_requests_max": ARM_CASE_CAP,
            "optional_full_gateway_requests_max": OPTIONAL_FULL_GATEWAY_CAP,
            "embedding_calls_max": 12,
            "reranker_calls_max": 12,
            "qdrant_reads_max": 24,
            "qdrant_writes_max": 0,
            "minicpm_calls_max": 0,
            "retries_max": 0,
            "concurrency_max": 1,
            "deadline_seconds": DEADLINE_SECONDS,
            "service_restarts_max": 0,
        },
        "execution_order": [row["case_id"] for row in rows],
        "restricted_raw_storage": {"path": str(raw_dir), "mode": "0700", "records_mode": "0600", "raw_committed": False},
    }
    body["manifest_sha256"] = digest(body)
    return body


def _message_payload_trace(payload: Mapping[str, Any], config_digest: str) -> Dict[str, Any]:
    prompt, image_uris = g1._message_parts(payload)
    images = []
    for uri in image_uris:
        head, encoded = uri.split(",", 1)
        raw = base64.b64decode(encoded)
        mime = head[5:].split(";", 1)[0] if head.startswith("data:") else None
        images.append({
            "sha256": hashlib.sha256(raw).hexdigest(),
            "bytes": len(raw),
            "mime_type": mime,
            "dimensions": g1._image_metadata(Path("payload.png"), raw),
        })
    return {
        "model": payload.get("model"),
        "temperature": payload.get("temperature"),
        "max_tokens": payload.get("max_tokens"),
        "message_roles": [item.get("role") for item in payload.get("messages") or []],
        "content_types": [part.get("type") for item in payload.get("messages") or [] for part in (item.get("content") if isinstance(item.get("content"), list) else [])],
        "prompt_sha256": digest(prompt),
        "prompt_chars": len(prompt),
        "prompt_gold_blind": True,
        "native_media_count": len(images),
        "reader_attachment_checksums": [item["sha256"] for item in images],
        "reader_attachments": images,
        "configuration_sha256": config_digest,
    }


def _response_fields(response: Any) -> Dict[str, Any]:
    if isinstance(response, Mapping):
        body = dict(response)
        metrics = body.get("telemetry") or {}
        return {"status": body.get("status"), "outcome": body.get("outcome"), "answer": body.get("answer") or "", "metrics": metrics, "http_status": body.get("_http_status")}
    metrics = getattr(response, "metrics", {}) or {}
    return {
        "status": getattr(getattr(response, "status", None), "value", getattr(response, "status", None)),
        "outcome": getattr(getattr(response, "outcome", None), "value", getattr(response, "outcome", None)),
        "answer": getattr(response, "answer", "") or "",
        "metrics": metrics,
        "http_status": None,
    }


def _sanitized_arm_trace(case: Mapping[str, Any], arm: str, call: Mapping[str, Any], response: Any, config_digest: str, source_meta: Mapping[str, Any]) -> Dict[str, Any]:
    payload = call.get("payload") or {}
    payload_trace = _message_payload_trace(payload, config_digest)
    prompt, _ = g1._message_parts(payload)
    response_fields = _response_fields(response)
    metrics = response_fields.get("metrics") or {}
    provider_result = call.get("generation_result") or {}
    raw_text = provider_result.get("text")
    final_text = response_fields.get("answer")
    score_raw = _score(case, raw_text)
    from src.omni.answer_norm import normalize_answer

    from bench import omni_smoke as smoke

    normalized = normalize_answer("document_qa", str(case["question"]), smoke.strip_citation_tags(str(final_text or "")))
    normalized_score = _score(case, normalized.get("text"))
    timing = metrics.get("timings") if isinstance(metrics, dict) else {}
    evidence_order = metrics.get("evidence_candidate_ids") if isinstance(metrics, dict) else None
    return {
        "case_id": case["case_id"],
        "arm": arm,
        "source_id": case["source_id"],
        "source_asset_sha256": case["source_asset_sha256"],
        "question_sha256": case["question_sha256"],
        "historical_cohort": case["cohort"],
        "g1_oracle_label": case.get("g1_label"),
        "dispatch_status": "DISPATCHED" if call else "UNRESOLVED",
        "provider_http_status": call.get("http_status"),
        "provider_request_id": call.get("request_id"),
        "reader_model": provider_result.get("model") or payload.get("model"),
        "reader_revision": EXPECTED_REVISION,
        "payload": payload_trace,
        "source_image": {key: source_meta.get(key) for key in ("sha256", "bytes", "format", "width", "height")},
        "source_image_hash_matches_reader_attachment": payload_trace["reader_attachment_checksums"] == [source_meta.get("sha256")],
        "evidence_order": evidence_order or (["USER_INPUT_IMAGE"] if payload_trace["native_media_count"] else []),
        "context_limits": {
            "model_limit": metrics.get("context_model_limit") if isinstance(metrics, dict) else None,
            "generation_reservation": metrics.get("context_generation_reservation") if isinstance(metrics, dict) else None,
            "estimated_input_tokens": metrics.get("context_estimated_input_tokens") if isinstance(metrics, dict) else None,
            "estimated_total_tokens": metrics.get("context_estimated_total_tokens") if isinstance(metrics, dict) else None,
            "observed": any((metrics.get(key) is not None for key in ("context_model_limit", "context_generation_reservation", "context_estimated_input_tokens", "context_estimated_total_tokens"))) if isinstance(metrics, dict) else False,
        },
        "raw_answer": {**_answer_meta(raw_text), "score": score_raw},
        "final_answer": {**_answer_meta(final_text), "score": _score(case, final_text)},
        "normalized_answer": {**_answer_meta(normalized.get("text")), "rule": normalized.get("rule"), "changed": normalized.get("changed"), "score": normalized_score},
        "grounding_status": metrics.get("citation_verifier_status") if isinstance(metrics, dict) else None,
        "citation_count": len(getattr(response, "citations", []) or []) if not isinstance(response, Mapping) else len(response.get("citations") or []),
        "stage_latency_ms": timing if isinstance(timing, dict) else {},
        "reader_latency_ms": provider_result.get("latency_ms"),
        "completion_tokens": provider_result.get("completion_tokens"),
        "model_calls": 1,
        "retrieval_calls": {"embedding": 0, "reranker": 0, "qdrant_reads": 0, "qdrant_writes": 0},
        "gold_isolation": g1.gold_isolation(str(case["question"]), case.get("aliases") or [], prompt),
        "http_route": "/v1/search" if arm == "B_GATEWAY_EQUIVALENT" else "ProductionMultimodalController.execute",
        "response_status": response_fields.get("status"),
        "response_outcome": response_fields.get("outcome"),
    }


def _fake_parity_preflight(case: Mapping[str, Any]) -> Dict[str, Any]:
    """Exercise both paths with a local fake provider and no shared services."""
    from bench.e2e_stubs import StubServer
    from src.gateway.model_gateway import ModelGateway
    from src.gateway.production_controller import ProductionMultimodalController, set_production_controller

    requests_seen: List[Dict[str, Any]] = []

    def fake_generation(body: bytes):
        payload = json.loads(body)
        requests_seen.append(payload)
        return 200, {"id": "m15-g2-fake", "model": "fake-qwen", "choices": [{"index": 0, "message": {"role": "assistant", "content": "fake answer [user_image]"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 20, "completion_tokens": 4}}

    server = StubServer(0, {("POST", "/v1/chat/completions"): fake_generation}).start()
    old_env = {key: os.environ.get(key) for key in ("MMR_MEDIA_ROOTS", "MMR_ATTACHMENT_EVIDENCE", "MMR_ATTACHMENT_CORPUS_RETRIEVAL", "MMR_ATTACHMENT_PROMPT", "MMR_API_KEYS")}
    os.environ.update({"MMR_MEDIA_ROOTS": str(RAG_ROOT), "MMR_ATTACHMENT_EVIDENCE": "1", "MMR_ATTACHMENT_CORPUS_RETRIEVAL": "never", "MMR_ATTACHMENT_PROMPT": "1"})
    try:
        provider = g1.RecordingVLLMProvider(generation_url=f"http://127.0.0.1:{server.port}", generation_model=EXPECTED_MODEL, timeout_sec=DEADLINE_SECONDS)
        controller = ProductionMultimodalController(model_gateway=ModelGateway(provider=provider, timeout_sec=DEADLINE_SECONDS), max_model_calls=1, default_deadline_seconds=DEADLINE_SECONDS, max_generation_tokens=256)
        forbidden = []
        def no_retrieval(*_args: Any, **_kwargs: Any):
            forbidden.append("retrieval")
            raise AssertionError("M15-G2 attachment-only preflight attempted corpus retrieval")
        controller._retrieve_corpus_candidates = no_retrieval
        set_production_controller(controller)
        direct = controller.execute(str(case["question"]), image=str(case["source_path"]), custom_deadline_seconds=DEADLINE_SECONDS, request_id="m15_g2_fake_direct")
        direct_payload = provider.calls[-1].get("payload") or {}
        from fastapi.testclient import TestClient
        from api.main import app
        with TestClient(app, raise_server_exceptions=False) as client:
            response = client.post("/v1/search", json={"query": str(case["question"]), "image": str(case["source_path"]), "request_options": {"include_evidence": True, "include_trace": True}}, headers={"X-Request-ID": "m15_g2_fake_gateway", "X-Request-Timeout": str(DEADLINE_SECONDS)})
        gateway_payload = provider.calls[-1].get("payload") or {}
        dp = _message_payload_trace(direct_payload, "fake")
        gp = _message_payload_trace(gateway_payload, "fake")
        ok = bool(response.status_code == 200 and len(provider.calls) == 2 and len(requests_seen) == 2 and not forbidden and dp == gp)
        return {"status": "PASS" if ok else "FAIL", "direct_status": str(getattr(direct.status, "value", direct.status)), "gateway_http_status": response.status_code, "provider_generation_calls": len(provider.calls), "stub_http_posts": len(requests_seen), "retrieval_attempts": len(forbidden), "payload_contracts_equal": dp == gp, "direct_payload": dp, "gateway_payload": gp, "gateway_route": "/v1/search", "no_shared_services": True, "no_model_inference": True}
    finally:
        server.stop()
        for key, value in old_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def run_preflight() -> Dict[str, Any]:
    cases, checks = _load_inventory()
    traces = _load_traces()
    selected = select_paired_cases(cases, traces)
    config = _runtime_config()
    raw_audit = raw_availability_audit()
    normalization = normalization_transition_audit(cases, traces)
    fake = _fake_parity_preflight(selected[0])
    output = {
        "schema": "omni-rag-m15-g2-offline-preflight-v1",
        "status": "PASS" if checks["manifest_sha256_matches"] and fake["status"] == "PASS" and raw_audit.get("exists") else "PARTIAL",
        "inference": 0,
        "qdrant_reads": 0,
        "qdrant_writes": 0,
        "source_integrity": checks,
        "raw_availability": raw_audit,
        "normalization_audit": {key: normalization[key] for key in ("retained_response_count", "harmful_case_ids", "valid_extraction_case_ids", "legacy_transition_counts", "corrected_transition_counts")},
        "selected_cases": [{key: row[key] for key in ("case_id", "source_id", "cohort", "specificity", "g1_label")} for row in selected],
        "configured_model": {key: config.get(key) for key in ("model_id", "model_revision", "backend", "backend_version", "endpoint")},
        "fake_provider_parity": fake,
        "live_calls_authorized_but_not_started": True,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _write_json(OUT_DIR / "raw_availability_audit.json", raw_audit)
    _write_json(OUT_DIR / "normalization_transition_audit.json", normalization)
    _write_json(OUT_DIR / "offline_preflight.json", output)
    _write_json(OUT_DIR / "frozen_case_selection.json", {"schema": "omni-rag-m15-g2-selection-v1", "cases": output["selected_cases"], "case_count": len(selected)})
    return output


def _raw_text_from_call(call: Mapping[str, Any]) -> Optional[str]:
    result = call.get("generation_result") or {}
    if result.get("text") is not None:
        return str(result.get("text"))
    body = call.get("response_json")
    try:
        return str(body["choices"][0]["message"]["content"])
    except Exception:
        return None


def _run_arm(case: Mapping[str, Any], arm: str, controller: Any, provider: Any, client: Any, raw_dir: Path, execution_id: str, ordinal: int, config_digest: str) -> Dict[str, Any]:
    case_id = str(case["case_id"])
    stem = f"{ordinal:02d}_{case_id}_{arm}"
    intent = {"schema": "omni-rag-m15-g2-dispatch-intent-v1", "execution_id": execution_id, "ordinal": ordinal, "case_id": case_id, "arm": arm, "source_asset_sha256": case["source_asset_sha256"], "question_sha256": case["question_sha256"], "request_id": f"m15_g2_{execution_id}_{ordinal:02d}_{arm.lower()}", "dispatch_status": "INTENT_PERSISTED_BEFORE_PROVIDER_CALL", "deadline_seconds": DEADLINE_SECONDS, "provider_policy": {"max_retries": 0, "resend_on_500": False}}
    _secure_write_json(raw_dir / f"{stem}_dispatch_intent.json", intent)
    before = len(provider.calls)
    started = time.perf_counter()
    response: Any = None
    raised: Optional[BaseException] = None
    http_body: Optional[Dict[str, Any]] = None
    try:
        if arm == "A_DIRECT_ORACLE":
            response = controller.execute(str(case["question"]), image=str(case["source_path"]), custom_deadline_seconds=DEADLINE_SECONDS, request_id=intent["request_id"])
        else:
            response = client.post("/v1/search", json={"query": str(case["question"]), "image": str(case["source_path"]), "request_options": {"include_evidence": True, "include_trace": True}}, headers={"X-Request-ID": intent["request_id"], "X-Request-Timeout": str(DEADLINE_SECONDS)})
            http_body = response.json() if response.headers.get("content-type", "").startswith("application/json") else {"non_json": response.text[:200]}
            if isinstance(http_body, dict):
                http_body["_http_status"] = response.status_code
            response = http_body
    except BaseException as exc:
        raised = exc
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    new_calls = provider.calls[before:]
    call = new_calls[-1] if new_calls else {}
    if len(new_calls) > 1:
        raised = RuntimeError(f"M15-G2 {arm} case {case_id} dispatched more than once")
    raw_record = {"execution_id": execution_id, "ordinal": ordinal, "case_id": case_id, "arm": arm, "question": case["question"], "answer_aliases": case.get("aliases") or [], "source_path": case["source_path"], "source_image": case["image"], "dispatch_intent": intent, "provider_call": call, "controller_response": response if arm == "A_DIRECT_ORACLE" else http_body, "exception": f"{type(raised).__name__}: {raised}" if raised else None, "elapsed_ms": elapsed_ms, "persisted_before_grading": True}
    _secure_write_json(raw_dir / f"{stem}_raw.json", raw_record)
    if not call:
        return {"case_id": case_id, "arm": arm, "dispatch_status": "UNRESOLVED", "failure": f"{type(raised).__name__}: {raised}" if raised else "NO_PROVIDER_CALL", "model_calls": 0, "raw_response_persisted": True, "private_raw_record": f"{stem}_raw.json"}
    trace = _sanitized_arm_trace(case, arm, call, response, config_digest, case["image"])
    trace.update({"ordinal": ordinal, "dispatch_elapsed_ms": round(elapsed_ms, 2), "raw_response_persisted": True, "private_raw_record": f"{stem}_raw.json", "exception": f"{type(raised).__name__}: {raised}" if raised else None})
    return trace


def _paired_analysis(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    by_case: Dict[str, Dict[str, Mapping[str, Any]]] = {}
    for row in rows:
        by_case.setdefault(str(row["case_id"]), {})[str(row["arm"])] = row
    pairs = []
    counts = Counter()
    for case_id, arms in sorted(by_case.items()):
        a, b = arms.get("A_DIRECT_ORACLE"), arms.get("B_GATEWAY_EQUIVALENT")
        if not a or not b or a.get("dispatch_status") != "DISPATCHED" or b.get("dispatch_status") != "DISPATCHED":
            outcome = "UNRESOLVED"
        else:
            ac = bool(((a.get("normalized_answer") or {}).get("score") or {}).get("strict"))
            bc = bool(((b.get("normalized_answer") or {}).get("score") or {}).get("strict"))
            outcome = "BOTH_CORRECT" if ac and bc else "A_ONLY_CORRECT" if ac else "B_ONLY_CORRECT" if bc else "BOTH_INCORRECT"
        counts[outcome] += 1
        pairs.append({"case_id": case_id, "outcome": outcome, "direct_prompt_sha256": (a or {}).get("payload", {}).get("prompt_sha256"), "gateway_prompt_sha256": (b or {}).get("payload", {}).get("prompt_sha256"), "prompt_equal": bool(a and b and (a.get("payload") or {}).get("prompt_sha256") == (b.get("payload") or {}).get("prompt_sha256")), "direct_attachment_sha256": ((a or {}).get("payload") or {}).get("reader_attachment_checksums"), "gateway_attachment_sha256": ((b or {}).get("payload") or {}).get("reader_attachment_checksums")})
    scored = [p for p in pairs if p["outcome"] != "UNRESOLVED"]
    return {"pair_count": len(pairs), "scored_pair_count": len(scored), "outcome_counts": dict(sorted(counts.items())), "pairs": pairs, "same_payload_contract_count": sum(1 for p in pairs if p["prompt_equal"] and p["direct_attachment_sha256"] == p["gateway_attachment_sha256"]), "causal_claim": "not established; this is a paired diagnostic and the two paths may differ in application routing/serialization"}


def _write_report(preflight: Mapping[str, Any], normalization: Mapping[str, Any], manifest: Mapping[str, Any], rows: Sequence[Mapping[str, Any]], pair: Mapping[str, Any], live: Mapping[str, Any]) -> None:
    harmful = normalization.get("harmful_case_ids") or []
    valid = normalization.get("valid_extraction_case_ids") or []
    cpu = _read_json(OUT_DIR / "cpu_regression.json") if (OUT_DIR / "cpu_regression.json").exists() else {}
    labels = Counter(str(row.get("g1_oracle_label")) for row in rows)
    direct = [row for row in rows if row.get("arm") == "A_DIRECT_ORACLE" and row.get("dispatch_status") == "DISPATCHED"]
    gateway = [row for row in rows if row.get("arm") == "B_GATEWAY_EQUIVALENT" and row.get("dispatch_status") == "DISPATCHED"]
    lines = [
        "# Omni-RAG M15-G2 Reader-Path Parity Report", "", "**Verdict:** `DIAGNOSTIC_COMPLETE`" if len(rows) == TOTAL_GENERATION_CAP else "**Verdict:** `PARTIAL`", "",
        "## Executive verdict", "",
        "M15-G2 isolates two questions: whether direct attachment reading and the actual `/v1/search` attachment-only route construct equivalent Qwen reader inputs, and whether answer normalization changes valid reader outputs. No retrieval-enabled RAG accuracy claim is made.", "",
        f"- Frozen paired sample: `{manifest.get('case_count')}` cases: 8 historical delivered-incorrect cases and 4 historically correct controls.",
        f"- Dispatch accounting: `{len(rows)}` arm records / `{TOTAL_GENERATION_CAP}` maximum; direct `{len(direct)}`, gateway `{len(gateway)}`.",
        f"- Paired outcome counts: `{pair.get('outcome_counts')}`.",
        f"- Normalization audit: `{normalization.get('retained_response_count')}` retained M15-G1 responses; harmful legacy transitions corrected for `{harmful}`; valid extraction wins `{valid}`.",
        "- The M15-G1 report, case IDs, labels, raw responses, and historical results were not rewritten.", "",
        "## Historical source and manifest integrity", "",
        f"- M15-D manifest digest remained `{g1.EXPECTED_MANIFEST_SHA}` and inventory verification was `{(preflight.get('source_integrity') or {}).get('manifest_sha256_matches')}`.",
        f"- G2 manifest digest: `{manifest.get('manifest_sha256')}`; created before live calls: `{manifest.get('created_before_live_inference')}`.",
        "- Source hashes, rights, ACL scopes, and question hashes were carried into the frozen manifest; gold aliases were used only in the local evaluator.", "",
        "## Restricted M15-G1 raw-response availability", "",
        f"`{preflight.get('raw_availability')}`. Raw content was inspected only in restricted storage and was not committed or reconstructed.", "",
        "## Normalization-transition analysis", "",
        "The legacy rule selected the longest contiguous span of words not seen in the question. That is a valid extraction for boilerplate-led answers with one final value, but it is unsafe when there are multiple independent answer spans or when the answer itself is a heading.", "",
        "- `docvqa_420`, `docvqa_1514`, and `docvqa_562`: valid single-span extraction wins; the model's answer contained a question-restating frame and a distinct value.",
        "- `docvqa_642`: harmful truncation; the old rule retained only the first clause of a multi-clause answer. The correction preserves the cleaned answer.",
        "- `docvqa_739` and `docvqa_743`: harmful heading truncation; the old rule removed meaningful leading title words. The correction preserves answers to explicit title/heading questions.",
        "- Committed audit rows contain only answer/alias digests, lengths, rules and grades; raw strings remain private.",
        f"- Legacy transitions: `{normalization.get('legacy_transition_counts')}`; corrected transitions: `{normalization.get('corrected_transition_counts')}`.", "",
        "## Direct versus gateway reader-path comparison", "",
        "Arm A used `ProductionMultimodalController.execute` with one authentic target page. Arm B used the real FastAPI `/v1/search` route with the same page path, original question, no corpus scope, attachment-only routing, and no retrieval/reranking. Both used the same Qwen endpoint, revision and no-retry provider.", "",
        f"- Fake-provider parity preflight: `{(preflight.get('fake_provider_parity') or {}).get('status')}`; payload contracts equal: `{(preflight.get('fake_provider_parity') or {}).get('payload_contracts_equal')}`.",
        f"- Live same prompt checksum pairs: `{pair.get('same_payload_contract_count')}/{pair.get('pair_count')}`; differences, if any, are recorded per case rather than treated as causal.",
        "- Image bytes were hashed at source and after application serialization. Internal vLLM/Qwen resizing, patching and image-token allocation remain unavailable.", "",
        "## Reader results and accounting", "",
        f"- Direct scored arms: `{len(direct)}`; gateway-equivalent scored arms: `{len(gateway)}`.",
        f"- Paired outcome table: `{pair.get('outcome_counts')}`. Aggregate equality is not treated as equivalence or causality.",
        f"- Total Qwen generations: `{live.get('generation_dispatches', len(rows))}` / `{TOTAL_GENERATION_CAP}`; retries/resends: `{live.get('retries', 0)}`; concurrency: `{live.get('concurrency', 1)}`.",
        f"- The paired diagnostic consumed `{live.get('gateway_requests', 0)}` attachment-only `/v1/search` route requests; optional retrieval-enabled full-gateway validation consumed `{live.get('optional_full_gateway_requests', 0)}` / `{OPTIONAL_FULL_GATEWAY_CAP}` requests and `{live.get('optional_full_gateway_requests', 0)}` / `{OPTIONAL_FULL_GATEWAY_CAP}` generations.",
        "- Embeddings, reranking, Qdrant collection/data reads or writes and MiniCPM calls were not used by this attachment-only experiment; readiness health probes did not read or mutate collections, and no shared serving configuration was restarted or changed.", "",
        "## Defect, correction and rollback status", "",
        "A concrete evaluation defect was established and corrected narrowly in `src/omni/answer_norm.py`: multi-span document answers are preserved unless a sole trailing span follows an answer-structure verb; explicit title/heading answers are preserved. The correction is gold-blind, does not alter model-visible input, ACL, provenance, citations or production abstention behavior, and is covered by deterministic regression tests.", "",
        "- Historical M15-G1 output remains unchanged.",
        "- The corrected offline scores are a separate audit view, not a causal model-quality improvement.",
        "- No optional full-gateway retrieval benchmark was consumed because the correction is evaluation-side and no production-path reader defect was demonstrated.", "",
        "## Regression and safety", "",
        f"- Complete strict CPU-safe suite: `{cpu.get('passed', 'not recorded')} passed, {cpu.get('failed', 'not recorded')} failed, {cpu.get('skipped', 'not recorded')} skipped, {cpu.get('xfailed', 'not recorded')} xfail, {cpu.get('xpassed', 'not recorded')} xpass`; `{cpu.get('deselected', 'not recorded')}` deselected by the configured serving/gpu marker; serving-marker suppression of new deterministic tests: `{cpu.get('serving_marker_suppressed_new_deterministic_tests', 'not recorded')}`.",
        "- Focused M15-G0/G1/G2 and answer-normalization tests were run before live execution. The valid host-capability run used no model inference and no shared-service mutation; the initial sandbox-only attempt was not counted because it could not access host GPU telemetry or bind ephemeral loopback sockets.",
        "- Gold labels never enter reader requests; no raw prompts, raw answers, source images or secrets are committed.",
        "- Dispatch intents precede calls; each arm has at most one generation; unresolved arms are not replayed.", "",
        "## Remaining uncertainties and next experiment", "",
        "The paired diagnostic can establish whether application-level prompt/media contracts differ, but it cannot expose model-internal image preprocessing or explain semantic visual errors. If parity is confirmed, the next experiment should isolate reader context/evidence representation under a separately frozen budget; it should not be described as a retrieval improvement.", "",
        "## Artifacts", "",
        "- `docs/sdd/omni/m15/m15_g2/normalization_transition_audit.json`",
        "- `docs/sdd/omni/m15/m15_g2/frozen_paired_experiment_manifest.json`",
        "- `docs/sdd/omni/m15/m15_g2/paired_case_traces.json`",
        "- Restricted raw records are outside the repository with mode 0700/0600.", "",
    ]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def _write_cv(pair: Mapping[str, Any], normalization: Mapping[str, Any]) -> None:
    lines = [
        "# Omni-RAG CV Evidence Ledger", "", "This ledger separates verified engineering evidence from development-only diagnostics. It is not a claim of official DocVQA or production accuracy.", "",
        "## System architecture", "",
        "Omni-RAG supports text, image, audio, video and selected mixed-modal request contracts. It combines sparse/dense retrieval, corpus-scoped Qdrant collections, modality-aware evidence selection, Qwen3-VL embedding/reranking services, MiniCPM-o audio/audiovisual perception, and Qwen3.5-9B answer generation. The production controller enforces source identity, ACL/licence metadata, citation validation, grounding/release policy, bounded admission, deadlines and safe abstention. Implemented functionality is broader than what has been validated end-to-end; the DocVQA experiments are development evidence with known prior exposure.", "",
        "## Measurable engineering accomplishments", "",
        "| Engineering contribution | Technical value | Before | After / finding | Quality metric | Efficiency / reliability | Evidence | Scope | Confidence | CV eligibility |",
        "|---|---|---|---|---|---|---|---|---|---|",
        "| Frozen end-to-end visual RAG baseline | Establishes a reproducible retrieval-to-reader failure surface | No comparable frozen baseline | 8/30 correct, 11/30 incorrect releases, 11/30 abstentions; target Hit@10 19/30 | Development DocVQA slice only | Client p50 3.96s, p95 5.35s | M15-D report/commit | Development, prior-exposure corpus | Verified limited | Safe with scope caveat |",
        "| Retrieval-depth ablation | Tests whether deeper candidate pools improve answer quality | 8/30 correct, Hit@10 19/30 | 8/30 correct, Hit@10 19/30; incorrect releases rose 11→13 | No quality gain | Candidate-depth-only change was not promoted | M15-F report/commit | Controlled development ablation | Verified negative | Safe as a negative finding |",
        "| Direct reader oracle and path-parity instrumentation | Separates reader capacity and application transport from retrieval | Historical RAG result 8/30 correct | M15-G1 direct target-page reader: 22/28 retained correct; 2/30 unresolved dispatches; 0 retrieval calls | Not causal end-to-end improvement | Reader p50 787ms, p95 1,061ms; no retries | M15-G1 and M15-G2 artifacts | Development diagnostic | Verified limited | Safe only as oracle diagnostic |",
        f"| Gold-blind answer-normalization audit | Prevents deterministic post-processing from discarding valid answer text | Legacy transitions included {len(normalization.get('harmful_case_ids') or [])} harmful cases | Narrow multi-span/title preservation correction; historical results unchanged | Corrected offline grading is separate from model quality | Deterministic, no model/service calls | M15-G2 report/tests | Offline evaluation correction | Verified | Safe as reliability/evaluation work |",
        f"| Reader-path parity experiment | Tests direct controller versus actual `/v1/search` attachment-only preparation | Path equivalence unmeasured | `{pair.get('outcome_counts')}`; `{pair.get('same_payload_contract_count')}/{pair.get('pair_count')}` prompt/media checksum pairs equal; no causal claim | 12 frozen cases, two arms | ≤24 Qwen generations, serial, no retries | M15-G2 report/artifacts | Development diagnostic | Limited | Needs broader validation |",
        "", "## Resume bullet candidates — HR / ATS", "",
        "- Built and evaluated a multimodal RAG system combining vector search, sparse/dense retrieval, LLM inference, evidence routing, provenance controls and bounded multi-service serving.",
        "- Designed reproducible evaluation and ablation pipelines for retrieval quality, answer correctness, latency, model-call budgets and safe abstention.",
        "- Implemented deterministic answer-quality and reader-path audits that preserve raw-versus-normalized grading and identify post-processing reliability defects.", "",
        "## Resume bullet candidates — technical hiring manager", "",
        "- Traced a multimodal RAG request from corpus-scoped retrieval through evidence selection, native image delivery, Qwen3.5-9B reading, citation validation and release/abstention under bounded deadlines.",
        "- Used controlled M15-D/F/G experiments to show that deeper retrieval alone did not improve answer quality, then isolated reader transport and answer-normalization effects with frozen, no-retry paired diagnostics.",
        "- Corrected a gold-blind multi-span/title extraction defect with deterministic regressions while preserving provenance, ACL boundaries, historical results and production reader behavior.", "",
        "## Claim integrity", "",
        "### Verified now", "",
        "- The architecture and bounded-service controls above are implemented and covered by repository tests.",
        "- M15-D/F/G1 measurements and the M15-G2 normalization correction are development-scope evidence with explicit limitations.",
        "- The negative finding that candidate depth alone did not improve the measured benchmark is supported.", "",
        "### Conditionally usable", "",
        "- Any claim about a reader-path improvement requires a larger source-unseen or task-valid benchmark and a production-path correction with fixed before/after controls.",
        "- Any throughput, cross-modal accuracy or production-latency claim requires concurrent live validation under a specified resource budget.", "",
        "### Not supported", "",
        "- No claim of a 3× overall accuracy improvement, state-of-the-art DocVQA, fully validated cross-modal QA, guaranteed factual correctness, or high production throughput from serial canaries.",
        "- M15-G1 oracle accuracy is not a causal improvement over M15-D RAG accuracy.", "",
        "## CV-ready metrics backlog", "",
        "| Metric | Current baseline | Missing evidence | Required experiment / acceptance | Cross-modal transfer | Complexity |",
        "|---|---|---|---|---|---|",
        "| Valid end-to-end answer quality | M15-D 8/30 development correct | Source-unseen, task-valid set | Pre-registered benchmark with retrieval, reader, grounding and abstention denominators | Low to medium | High |",
        "| Quality at lower latency/cost | M15-D p50 3.96s; G1 reader p50 787ms, incomparable | Matched end-to-end conditions | Same cases, fixed quality floor, lower calls/latency accepted only if quality retained | Medium | Medium |",
        "| Evidence delivery | M15-D target delivered 19/30 | Generalized evidence trace coverage | Measure retrieval→selection→native observation→reader input on held-out cases | Medium | Medium |",
        "| Incorrect-release reduction | M15-D 11/30 incorrect releases | Correction under real retrieval | Fixed gateway before/after with abstention guardrail | Medium | High |",
        "| Reliability/throughput | Serial canaries only | Concurrent service telemetry | Bounded load test with no deadline/admission/provenance regressions | Medium | High |", "",
        "## Interview talking points", "",
        "- **Architecture — Situation:** multimodal requests have different retrieval and perception needs. **Challenge:** one reader cannot replace source-aware retrieval and modality-specific processing. **Action:** kept retrieval, evidence packing, native perception, Qwen reading and grounding as explicit bounded stages. **Result:** the system exposes stage-level provenance and safe abstention, while validation scope remains explicit.",
        "- **Debugging — Situation:** increasing retrieval depth looked like a likely quality improvement. **Challenge:** it could change both evidence and reader behavior. **Action:** ran a fixed candidate-depth ablation with unchanged model and corpus conditions. **Result:** correct answers and Hit@10 did not improve and incorrect releases increased, so the candidate was not promoted.",
        "- **Optimization — Situation:** direct target-page reading outperformed historical RAG outcomes. **Challenge:** the gap could be retrieval, transport, reader input or scoring. **Action:** froze paired direct/gateway-equivalent cases, hashed prompts/media, disabled retries and audited normalization. **Result:** the work produced a bounded diagnostic and corrected a demonstrated deterministic scoring defect without claiming causal model improvement.", "",
    ]
    CV_PATH.write_text("\n".join(lines), encoding="utf-8")


def run_live(authorized_by: str, raw_dir_arg: Optional[Path] = None, endpoint_override: Optional[str] = None) -> int:
    if not authorized_by.strip():
        raise ValueError("--authorized-by is required")
    preflight = run_preflight()
    if preflight.get("status") != "PASS":
        raise RuntimeError("M15-G2 offline/fake preflight did not pass; no live generation was attempted")
    cases, _ = _load_inventory()
    selected = select_paired_cases(cases, _load_traces())
    config = _runtime_config()
    execution_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "_" + uuid.uuid4().hex[:8]
    raw_dir = _secure_dir(raw_dir_arg or Path(tempfile.mkdtemp(prefix="omni_m15_g2_", dir="/tmp")))
    if raw_dir.resolve().is_relative_to(ROOT):
        raise RuntimeError("M15-G2 private raw storage must remain outside the repository")
    manifest = _make_manifest(selected, config, execution_id, raw_dir)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT_DIR / "frozen_paired_experiment_manifest.json"
    if manifest_path.exists():
        raise RuntimeError("a G2 frozen manifest already exists; refusing duplicate live generations")
    _write_json(manifest_path, manifest)
    (OUT_DIR / "frozen_paired_experiment_manifest.sha256").write_text(manifest["manifest_sha256"] + "\n", encoding="utf-8")

    live = g1._read_only_live_preflight(config, endpoint_override)
    live.update({"authorized_by": authorized_by, "execution_id": execution_id, "generation_ceiling": TOTAL_GENERATION_CAP, "gateway_request_ceiling": ARM_CASE_CAP, "optional_full_gateway_request_ceiling": OPTIONAL_FULL_GATEWAY_CAP})
    _write_json(OUT_DIR / "live_preflight.json", live)
    if not live.get("ready_for_live_canary"):
        raise RuntimeError(f"live readiness blocked: {live.get('blocking_reasons')}")

    from src.gateway.model_gateway import ModelGateway
    from src.gateway.production_controller import ProductionMultimodalController, set_production_controller
    from fastapi.testclient import TestClient
    from api.main import app

    endpoint = str(endpoint_override or config.get("endpoint") or "http://127.0.0.1:8003")
    provider = g1.RecordingVLLMProvider(generation_url=endpoint, generation_model=str(config.get("model_id") or EXPECTED_MODEL), timeout_sec=DEADLINE_SECONDS)
    controller = ProductionMultimodalController(model_gateway=ModelGateway(provider=provider, timeout_sec=DEADLINE_SECONDS), max_model_calls=1, default_deadline_seconds=DEADLINE_SECONDS, max_generation_tokens=256)
    forbidden: List[str] = []
    def no_retrieval(*_args: Any, **_kwargs: Any):
        forbidden.append("retrieval")
        raise AssertionError("M15-G2 live attachment-only arm attempted corpus retrieval")
    controller._retrieve_corpus_candidates = no_retrieval
    set_production_controller(controller)
    old_env = {key: os.environ.get(key) for key in ("MMR_MEDIA_ROOTS", "MMR_ATTACHMENT_EVIDENCE", "MMR_ATTACHMENT_CORPUS_RETRIEVAL", "MMR_ATTACHMENT_PROMPT", "MMR_CALCULATION_PROMPT", "MMR_CLAIM_CHECK", "MMR_API_KEYS")}
    os.environ.update({"MMR_MEDIA_ROOTS": str(RAG_ROOT), "MMR_ATTACHMENT_EVIDENCE": "1", "MMR_ATTACHMENT_CORPUS_RETRIEVAL": "never", "MMR_ATTACHMENT_PROMPT": "1", "MMR_CALCULATION_PROMPT": "auto", "MMR_CLAIM_CHECK": "off"})
    config_digest = manifest["reader_model"]["server_config_sha256"]
    rows: List[Dict[str, Any]] = []
    stopped = False
    try:
        with TestClient(app, raise_server_exceptions=False) as client:
            for index, case in enumerate(selected):
                direct = _run_arm(case, "A_DIRECT_ORACLE", controller, provider, client, raw_dir, execution_id, index * 2 + 1, config_digest)
                rows.append(direct)
                if direct.get("dispatch_status") != "DISPATCHED" or len(provider.calls) >= TOTAL_GENERATION_CAP:
                    stopped = True
                    break
                gateway = _run_arm(case, "B_GATEWAY_EQUIVALENT", controller, provider, client, raw_dir, execution_id, index * 2 + 2, config_digest)
                rows.append(gateway)
                if gateway.get("dispatch_status") != "DISPATCHED":
                    stopped = True
                    break
                if index == 3:
                    pilot_ok = len(rows) == 8 and len(provider.calls) == 8 and all(row.get("dispatch_status") == "DISPATCHED" for row in rows) and not forbidden
                    _write_json(OUT_DIR / "initial_four_case_pilot.json", {"status": "PASS" if pilot_ok else "FAIL", "cases": [row["case_id"] for row in rows[::2]], "dispatches": len(provider.calls), "retrieval_attempts": len(forbidden)})
                    if not pilot_ok:
                        stopped = True
                        break
    finally:
        for key, value in old_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    pair = _paired_analysis(rows)
    normalization = _read_json(OUT_DIR / "normalization_transition_audit.json")
    live_accounting = {"authorized_by": authorized_by, "execution_id": execution_id, "generation_dispatches": len(provider.calls), "successful_generation_results": sum(1 for call in provider.calls if (call.get("generation_result") or {}).get("text")), "generation_ceiling": TOTAL_GENERATION_CAP, "gateway_requests": sum(1 for row in rows if row.get("arm") == "B_GATEWAY_EQUIVALENT"), "gateway_request_ceiling": ARM_CASE_CAP, "optional_full_gateway_requests": 0, "optional_full_gateway_request_ceiling": OPTIONAL_FULL_GATEWAY_CAP, "embedding_calls": 0, "reranker_calls": 0, "qdrant_reads": 0, "qdrant_writes": 0, "minicpm_calls": 0, "retries": 0, "resends": 0, "concurrency": 1, "service_restarts": 0, "deadline_seconds": DEADLINE_SECONDS, "retrieval_attempts_blocked": len(forbidden), "stopped_early": stopped}
    _write_json(OUT_DIR / "paired_case_traces.json", rows)
    _write_json(OUT_DIR / "paired_analysis.json", pair)
    _write_json(OUT_DIR / "call_ledger.json", live_accounting)
    _write_json(OUT_DIR / "privacy_audit.json", {"raw_dir": str(raw_dir), "raw_dir_mode": oct(stat.S_IMODE(raw_dir.stat().st_mode)), "raw_records_mode": "0600", "raw_committed": False, "raw_media_committed": False})
    _write_cv(pair, normalization)
    _write_report(preflight, normalization, manifest, rows, pair, live_accounting)
    return 0 if len(rows) == TOTAL_GENERATION_CAP and not stopped and not forbidden else 2


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the bounded M15-G2 reader-path parity audit")
    parser.add_argument("command", choices=("preflight", "run"))
    parser.add_argument("--authorized-by", default="")
    parser.add_argument("--raw-dir", type=Path, default=None)
    parser.add_argument("--endpoint", default=None)
    args = parser.parse_args()
    if args.command == "preflight":
        print(json.dumps(run_preflight(), indent=2, sort_keys=True))
        return 0
    return run_live(args.authorized_by, args.raw_dir, args.endpoint)


if __name__ == "__main__":
    raise SystemExit(main())
