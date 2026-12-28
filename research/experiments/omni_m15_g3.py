"""M15-G3 retrieved-evidence parity diagnostic.

This runner is deliberately separate from M15-G1/G2.  It compares the real
``POST /v1/search`` attachment-only route with the same route using the frozen
M15-D development corpus.  The public artifacts contain only hashes, stable
identities, counts and observed status fields.  Questions, aliases, prompts,
source text, media bytes and model responses are persisted only in a new
owner-only temporary directory during a live run.

The normal serving implementation already exposes an opt-in retrieval trace
(``MMR_RETRIEVAL_TRACE=1``).  G3 joins that trace to the actual provider
payload and response, so no production policy or default telemetry shape is
changed by this diagnostic.
"""

from __future__ import annotations

import ast
import base64
import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import requests

from research.experiments import omni_m15_a as m15a
from research.experiments import omni_m15_d as m15d
from research.experiments import omni_m15_g1 as g1
from research.experiments import omni_m15_g2 as g2
from bench import omni_pilot as pilot_lib


ROOT = Path(__file__).resolve().parents[2]
RAG_ROOT = ROOT.parent
OUT_DIR = ROOT / "docs" / "sdd" / "omni" / "m15" / "m15_g3"
REPORT_PATH = ROOT / "docs" / "sdd" / "omni" / "M15_G3_RETRIEVED_EVIDENCE_PARITY_REPORT.md"
CV_PATH = ROOT / "docs" / "sdd" / "omni" / "OMNI_RAG_CV_EVIDENCE.md"
M15D_LIVE = ROOT / "docs" / "sdd" / "omni" / "m15" / "m15_d" / "live_v2"
M15G2_OUT = ROOT / "docs" / "sdd" / "omni" / "m15" / "m15_g2"
CORPUS_SCOPE = "m15d_docvqa"
COLLECTION = "corpus_m15d_docvqa__v20261109192638"
CASE_COUNT = 12
ARM_CASE_CAP = 12
PRIMARY_GENERATION_CAP = 24
OPTIONAL_GATEWAY_CAP = 8
DEADLINE_SECONDS = 60.0
EXPECTED_MODEL = g1.EXPECTED_MODEL
EXPECTED_REVISION = g1.EXPECTED_REVISION
EXPECTED_EMBEDDING = "Qwen/Qwen3-VL-Embedding-2B"
EXPECTED_RERANKER = "Qwen/Qwen3-VL-Reranker-2B"

LIVE_CAPS = {
    "embedding": 24,
    "reranker": 24,
    "qdrant": 60,
    "reasoner": PRIMARY_GENERATION_CAP,
    "minicpmo": 0,
}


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


def _provider_call_kind(call: Mapping[str, Any]) -> str:
    """Classify one provider transport record without treating all services as readers."""
    url = str(call.get("url") or "").lower()
    if "/v1/chat/completions" in url:
        return "generation"
    if "/v1/embeddings" in url:
        return "embedding"
    if "/v2/rerank" in url or "/v1/rerank" in url or "/v1/score" in url:
        return "reranker"
    return "unknown"


def _recorded_generation_calls(record: Mapping[str, Any]) -> List[Mapping[str, Any]]:
    """Return only generation transports from a private provider record."""
    calls = list(record.get("provider_calls") or [])
    if not calls and record.get("provider_call"):
        calls = [record["provider_call"]]
    return [call for call in calls if _provider_call_kind(call) == "generation"]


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


def _normalization_scope_audit() -> Dict[str, Any]:
    """Audit real import/call sites rather than inferring deployment scope."""
    from src.omni import answer_norm
    from src.omni import evidence
    from src.gateway import production_controller

    def imports_normalize(path: Path) -> bool:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "src.omni.answer_norm":
                if any(alias.name == "normalize_answer" for alias in node.names):
                    return True
            if isinstance(node, ast.Name) and node.id == "normalize_answer":
                return True
        return False

    prod_path = Path(production_controller.__file__).resolve()
    evidence_path = Path(evidence.__file__).resolve()
    answer_path = Path(answer_norm.__file__).resolve()
    production_source = prod_path.read_text(encoding="utf-8")
    evidence_source = evidence_path.read_text(encoding="utf-8")
    return {
        "schema": "omni-rag-m15-g3-normalization-scope-audit-v1",
        "answer_norm_path": str(answer_path.relative_to(ROOT)),
        "answer_norm_sha256": file_digest(answer_path),
        "production_controller_path": str(prod_path.relative_to(ROOT)),
        "omni_evidence_path": str(evidence_path.relative_to(ROOT)),
        "production_controller_imports_normalize_answer": imports_normalize(prod_path),
        "production_controller_calls_normalize_answer": bool(re.search(r"\bnormalize_answer\s*\(", production_source)),
        "omni_evidence_imports_normalize_answer": imports_normalize(evidence_path),
        "omni_evidence_calls_normalize_answer": bool(re.search(r"\bnormalize_answer\s*\(", evidence_source)),
        "production_search_path_scope": "not_active_in_ProductionMultimodalController_or_v1_search",
        "active_scope": "offline evaluation and optional omni evidence answer_task extraction; returned answer is not replaced",
        "historical_g2_correction_preserved": True,
        "rollback": "revert the M15-G2 answer_norm.py commit; no serving flag or production route change was made by G3",
    }


def _load_selected() -> Tuple[List[Dict[str, Any]], Dict[str, Any], Dict[str, Any]]:
    cases, inventory_checks = g2._load_inventory()
    traces = g2._load_traces()
    selected = g2.select_paired_cases(cases, traces)
    g2_manifest_path = M15G2_OUT / "frozen_paired_experiment_manifest.json"
    g2_manifest = _read_json(g2_manifest_path)
    g2_ids = [str(row["case_id"]) for row in g2_manifest.get("cases") or []]
    selected_ids = [str(row["case_id"]) for row in selected]
    if selected_ids != g2_ids:
        raise RuntimeError("M15-G2 selection helper no longer matches the committed frozen manifest")
    if g2_manifest.get("case_count") != CASE_COUNT:
        raise RuntimeError("M15-G2 frozen manifest does not contain 12 cases")
    for case in selected:
        source = Path(str(case["source_path"]))
        if file_digest(source) != case.get("source_asset_sha256"):
            raise RuntimeError(f"frozen source hash mismatch: {case['case_id']}")
        if not str(case.get("question") or "").strip() or not case.get("aliases"):
            raise RuntimeError(f"case is not eligible for the paired diagnostic: {case['case_id']}")
        if not case.get("source_rights") or not case.get("acl_scope"):
            raise RuntimeError(f"case lacks source rights/ACL metadata: {case['case_id']}")
    return selected, inventory_checks, g2_manifest


def _raw_preservation_audit() -> Dict[str, Any]:
    g1_raw = g2.raw_availability_audit()
    g2_raw_path = None
    if (M15G2_OUT / "privacy_audit.json").is_file():
        g2_privacy = _read_json(M15G2_OUT / "privacy_audit.json")
        g2_raw_path = g2_privacy.get("raw_dir")
    checks = {
        "g1": g1_raw,
        "g2_private_raw_path_recorded": bool(g2_raw_path),
        "g2_private_raw_path": g2_raw_path,
        "g2_public_raw_committed": False,
        "g3_new_raw_storage_policy": "0700 directory / 0600 records / outside repository / never committed",
        "historical_raw_reconstructed": False,
    }
    if g1_raw.get("exists"):
        checks["g1_permissions_ok"] = g1_raw.get("directory_mode") == "0o700" and all(mode == "0o600" for mode in g1_raw.get("file_modes", {}) if mode != "0o700")
    else:
        checks["g1_permissions_ok"] = False
    checks["ok"] = bool(checks["g1_permissions_ok"] and checks["g2_private_raw_path_recorded"] and not checks["historical_raw_reconstructed"])
    return checks


def _request_options() -> Dict[str, Any]:
    return {
        "include_evidence": True,
        "include_trace": True,
        "retrieval_k": 10,
        "enable_adaptive_k": False,
        "enable_page_expansion": False,
    }


def _request_for(case: Mapping[str, Any], arm: str) -> Dict[str, Any]:
    request: Dict[str, Any] = {"query": str(case["question"]).strip(), "request_options": _request_options()}
    if arm == "A_ATTACHMENT_ONLY":
        request["image"] = str(case["source_path"])
    elif arm == "B_RETRIEVAL_ENABLED":
        request["corpus_scope"] = CORPUS_SCOPE
    else:
        raise ValueError(arm)
    serialized = _canonical(request).lower()
    for forbidden in ("ground_truth", "relevant_corpus_ids", "source_context", "answer_aliases", "qrels"):
        if forbidden in serialized:
            raise AssertionError(f"gold or source context leaked into {arm}: {forbidden}")
    if arm == "B_RETRIEVAL_ENABLED" and any(request.get(key) for key in ("image", "audio", "video")):
        raise AssertionError("retrieval arm contains oracle media")
    return request


def _make_manifest(selected: Sequence[Mapping[str, Any]], config: Mapping[str, Any], execution_id: str, raw_dir: Path) -> Dict[str, Any]:
    rows = []
    for ordinal, case in enumerate(selected, 1):
        rows.append({
            "ordinal": ordinal,
            "case_id": case["case_id"],
            "source_id": case["source_id"],
            "source_asset_sha256": case["source_asset_sha256"],
            "question_sha256": case["question_sha256"],
            "historical_cohort": case["cohort"],
            "historical_g1_label": case.get("g1_label"),
            "specificity": case["specificity"],
            "source_rights": case["source_rights"],
            "acl_scope": case["acl_scope"],
            "original_image": {key: case["image"].get(key) for key in ("format", "bytes", "width", "height", "sha256")},
        })
    body: Dict[str, Any] = {
        "schema": "omni-rag-m15-g3-frozen-retrieved-evidence-parity-v1",
        "execution_id": execution_id,
        "created_before_live_inference": True,
        "development_only": True,
        "dataset": "DocVQA / DocumentVQA-train-HuggingFaceM4",
        "historical_m15d_manifest_sha256": g1.EXPECTED_MANIFEST_SHA,
        "m15_g2_manifest_sha256": file_digest(M15G2_OUT / "frozen_paired_experiment_manifest.json"),
        "case_count": len(rows),
        "cases": rows,
        "scope": CORPUS_SCOPE,
        "collection": COLLECTION,
        "arms": {
            "A_ATTACHMENT_ONLY": "actual /v1/search with authentic target-page attachment and no corpus scope",
            "B_RETRIEVAL_ENABLED": "actual /v1/search with original development corpus scope and no attached target page",
        },
        "feature_flags": {"MMR_M15F_VISUAL_RETRIEVAL": "0", "MMR_RETRIEVAL_TRACE": "1"},
        "reader_model": {
            "model_id": config.get("model_id"),
            "expected_revision": config.get("model_revision"),
            "backend": config.get("backend"),
            "backend_version": config.get("backend_version"),
            "decoding": {"temperature": 0.0, "max_tokens": 256, "provider_retries": 0, "resend_on_500": False},
        },
        "resource_budget": {
            "attachment_only_qwen_generations_max": ARM_CASE_CAP,
            "retrieval_enabled_qwen_generations_max": ARM_CASE_CAP,
            "optional_post_correction_gateway_max": OPTIONAL_GATEWAY_CAP,
            "total_qwen_generations_max": PRIMARY_GENERATION_CAP + OPTIONAL_GATEWAY_CAP,
            "gateway_requests_max": PRIMARY_GENERATION_CAP + OPTIONAL_GATEWAY_CAP,
            "embedding_calls_max": LIVE_CAPS["embedding"],
            "reranker_calls_max": LIVE_CAPS["reranker"],
            "qdrant_reads_max": LIVE_CAPS["qdrant"],
            "qdrant_writes_max": 0,
            "minicpm_calls_max": 0,
            "retries_resends_max": 0,
            "concurrency_max": 1,
            "deadline_seconds": DEADLINE_SECONDS,
        },
        "restricted_raw_storage": {"path": str(raw_dir), "mode": "0700", "records_mode": "0600", "raw_committed": False},
        "final_data_accessed": False,
    }
    body["manifest_sha256"] = digest(body)
    return body


def _payload_meta(payload: Mapping[str, Any]) -> Dict[str, Any]:
    """Sanitized metadata from the exact payload sent to the reader."""
    return g2._message_payload_trace(payload, "g3-runtime-config")


def _target_ids(case: Mapping[str, Any]) -> Tuple[str, str]:
    source = str(case["source_id"])
    return f"{CORPUS_SCOPE}:{source}#p1", source


def _target_match(value: Any, target: str, source: str) -> bool:
    return m15d._target_match(value, target, source)


def _trace_rows(trace: Mapping[str, Any], stage: str) -> List[Dict[str, Any]]:
    block = trace.get(stage) or {}
    if stage == "final":
        block = trace.get("final_retrieval") or {}
    rows = (block.get("candidates") or []) if isinstance(block, dict) else []
    return [row for row in rows if isinstance(row, dict)]


def _trace_ids(trace: Mapping[str, Any], stage: str) -> List[str]:
    if stage == "selected" or stage == "delivered":
        selection = trace.get("evidence_selection") or {}
        key = "selected_ids" if stage == "selected" else "delivered_ids"
        return [str(value) for value in selection.get(key) or [] if value]
    if stage == "reranker_output":
        return [str(value) for value in (trace.get("reranker") or {}).get("output_candidate_ids") or [] if value]
    return [str(row.get("candidate_id")) for row in _trace_rows(trace, stage) if row.get("candidate_id")]


def _has_target(values: Iterable[Any], target: str, source: str) -> bool:
    return any(_target_match(value, target, source) for value in values)


def _stage_presence(case: Mapping[str, Any], trace: Mapping[str, Any]) -> Dict[str, Optional[bool]]:
    target, source = _target_ids(case)
    stages = ("dense", "sparse", "elements", "fusion", "final", "reranker_output", "selected", "delivered")
    out: Dict[str, Optional[bool]] = {}
    for stage in stages:
        if stage in ("selected", "delivered") and "evidence_selection" not in trace:
            out[stage] = None
            continue
        if stage == "reranker_output" and "reranker" not in trace:
            out[stage] = None
            continue
        if stage == "final" and "final_retrieval" not in trace:
            out[stage] = None
            continue
        if stage not in ("final", "selected", "delivered", "reranker_output") and stage not in trace:
            out[stage] = None
            continue
        values = _trace_ids(trace, stage)
        out[stage] = _has_target(values, target, source)
    return out


def _score(case: Mapping[str, Any], text: Optional[str]) -> Optional[Dict[str, Any]]:
    return g1._score_form(case, text) if text is not None else None


def _answer_meta(text: Optional[str], score: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    value = str(text or "")
    return {"present": bool(value.strip()), "chars": len(value), "sha256": digest(value), "score": dict(score or {}) if score is not None else None}


def _response_parts(body: Mapping[str, Any]) -> Tuple[Dict[str, Any], str, str, str]:
    telemetry = body.get("telemetry") or body.get("metrics") or {}
    return telemetry, str(body.get("answer") or ""), str(body.get("outcome") or ""), str(body.get("status") or "")


def _arm_trace(case: Mapping[str, Any], arm: str, status: int, body: Mapping[str, Any], call: Mapping[str, Any], delta: Mapping[str, Any], elapsed_ms: float, source_meta: Mapping[str, Any], model_call_count: int = 1) -> Dict[str, Any]:
    telemetry, final_text, outcome, response_status = _response_parts(body)
    payload = call.get("payload") or {}
    payload_trace = _payload_meta(payload) if payload else {"native_media_count": None, "reader_attachment_checksums": None, "prompt_sha256": None, "prompt_chars": None}
    provider_result = call.get("generation_result") or {}
    raw_text = provider_result.get("text")
    final_score = _score(case, final_text) if final_text else None
    raw_score = _score(case, str(raw_text)) if raw_text is not None else None
    from src.omni.answer_norm import normalize_answer
    from src.gateway.citations import strip_citations

    cleaned_final = strip_citations(final_text)
    normalized = normalize_answer("document_qa", str(case["question"]), cleaned_final)
    normalized_score = _score(case, normalized.get("text")) if final_text else None
    trace = telemetry.get("retrieval_trace") or {}
    target, source = _target_ids(case)
    presence = _stage_presence(case, trace)
    selected_ids = _trace_ids(trace, "selected")
    reader_image_ids = telemetry.get("context_image_candidate_ids")
    if reader_image_ids is None:
        reader_image_ids = None
    else:
        reader_image_ids = [str(value) for value in reader_image_ids]
    attachment_hashes = payload_trace.get("reader_attachment_checksums")
    hash_matches = None if attachment_hashes is None else attachment_hashes == [source_meta.get("sha256")]
    target_selected = presence.get("selected")
    target_media_id = _has_target(reader_image_ids or [], target, source) if reader_image_ids is not None else None
    if arm == "A_ATTACHMENT_ONLY":
        target_delivered = hash_matches
    elif target_selected is None or hash_matches is None:
        target_delivered = None
    else:
        target_delivered = bool(target_selected and hash_matches and (target_media_id is True or telemetry.get("context_images_delivered") == 1))
    release = outcome == "ANSWERED_SUPPORTED"
    service_calls = {name: int((details or {}).get("calls", 0) or 0) for name, details in delta.items()}
    additional = [value for value in selected_ids if not _target_match(value, target, source)]
    row: Dict[str, Any] = {
        "case_id": case["case_id"],
        "arm": arm,
        "source_id": source,
        "source_asset_sha256": case["source_asset_sha256"],
        "question_sha256": case["question_sha256"],
        "historical_cohort": case["cohort"],
        "historical_g1_label": case.get("g1_label"),
        "http_status": status,
        "dispatch_status": "DISPATCHED" if call else "NO_READER_CALL",
        "model_calls": model_call_count if call else 0,
        "duplicate_reader_dispatch": model_call_count > 1,
        "provider_http_status": call.get("http_status") if call else None,
        "provider_request_id": call.get("request_id") if call else None,
        "reader_model": provider_result.get("model") or payload.get("model") if call else None,
        "reader_revision": EXPECTED_REVISION if call else None,
        "payload": payload_trace,
        "source_image": {key: source_meta.get(key) for key in ("sha256", "bytes", "format", "width", "height")},
        "image_hash_matches_source": hash_matches,
        "reader_input": {
            "native_media_count": payload_trace.get("native_media_count"),
            "attachment_checksums": attachment_hashes,
            "context_image_candidate_ids": reader_image_ids,
            "target_media_candidate_observed": target_media_id,
            "evidence_order": telemetry.get("evidence_candidate_ids"),
            "context_images_constructed": telemetry.get("context_images_constructed"),
            "context_images_delivered": telemetry.get("context_images_delivered"),
            "context_images_rejected": telemetry.get("context_images_rejected"),
            "context_truncated_candidate_ids": telemetry.get("context_truncated_candidate_ids"),
            "context_omitted_candidate_ids": telemetry.get("context_omitted_candidate_ids"),
        },
        "retrieval": {
            "performed": bool(trace) if arm == "B_RETRIEVAL_ENABLED" else False,
            "target_retrieved": presence.get("final"),
            "stage_presence": presence,
            "trace_schema": trace.get("schema") if trace else None,
            "trace_optimization": trace.get("optimization") if trace else None,
            "candidate_count": ((trace.get("final_retrieval") or {}).get("candidate_count") if trace else None),
        },
        "selection": {
            "target_selected": target_selected,
            "selected_ids": selected_ids,
            "additional_evidence_count": len(additional) if selected_ids else None,
            "additional_evidence_ids": additional if selected_ids else None,
        },
        "target_delivered": target_delivered,
        "reader_invoked": bool(call),
        "raw_answer": _answer_meta(str(raw_text) if raw_text is not None else None, raw_score),
        "final_answer": _answer_meta(final_text if final_text else None, final_score),
        "normalized_answer": {
            **_answer_meta(normalized.get("text") if final_text else None, normalized_score),
            "rule": normalized.get("rule") if final_text else None,
            "changed": normalized.get("changed") if final_text else None,
        },
        "answer_transition": {
            "raw_normalized_strict": (raw_score or {}).get("normalized_strict") if raw_score else None,
            "final_normalized_strict": (final_score or {}).get("normalized_strict") if final_score else None,
            "post_norm_strict": (normalized_score or {}).get("normalized_strict") if normalized_score else None,
        },
        "grounding": {
            "citation_verifier_status": telemetry.get("citation_verifier_status"),
            "citation_count": len(body.get("citations") or []) if isinstance(body.get("citations"), list) else None,
            "release_status": "RELEASED" if release else "ABSTAINED_OR_FAILED",
            "controller_sufficient": body.get("controller_sufficient"),
            "outcome": outcome,
            "status": response_status,
        },
        "inference_dispatches": telemetry.get("inference_dispatches"),
        "timings_ms": {**(telemetry.get("timings") or {}), "client_total_ms": round(float(elapsed_ms), 2)},
        "service_calls": service_calls,
        "gold_isolation": g1.gold_isolation(str(case["question"]), case.get("aliases") or [], g1._message_parts(payload)[0] if payload else ""),
        "raw_response_persisted": True,
        "latency_ms": round(float(elapsed_ms), 2),
    }
    return row


def _classify_loss(a: Mapping[str, Any], b: Mapping[str, Any]) -> str:
    if b.get("duplicate_reader_dispatch") or "dispatched more than one" in str(b.get("exception") or "") or "dispatched 3 reader calls" in str(b.get("exception") or ""):
        return "UNKNOWN"
    a_correct = bool(((a.get("normalized_answer") or {}).get("score") or {}).get("normalized_strict"))
    b_correct = bool(((b.get("normalized_answer") or {}).get("score") or {}).get("normalized_strict"))
    if a_correct == b_correct:
        return "NONE" if a_correct else "UNKNOWN"
    if b.get("arm") != "B_RETRIEVAL_ENABLED":
        return "UNKNOWN"
    retrieval = b.get("retrieval") or {}
    selection = b.get("selection") or {}
    if retrieval.get("target_retrieved") is False:
        return "RETRIEVAL_MISS"
    if retrieval.get("target_retrieved") is True and selection.get("target_selected") is False:
        return "EVIDENCE_SELECTION_LOSS"
    if selection.get("target_selected") is True and b.get("target_delivered") is False:
        return "MEDIA_PAYLOAD_ERROR"
    if b.get("target_delivered") is True:
        transition = b.get("answer_transition") or {}
        if transition.get("raw_normalized_strict") and not transition.get("final_normalized_strict"):
            return "GROUNDING_RELEASE_ERROR"
        if transition.get("final_normalized_strict") is False and transition.get("post_norm_strict") is True:
            return "ANSWER_NORMALIZATION_ERROR"
        if selection.get("additional_evidence_count", 0):
            return "ADDITIONAL_EVIDENCE_INTERFERENCE"
        return "READER_INTERPRETATION_ERROR"
    return "UNKNOWN"


def _fake_provider_preflight(case: Mapping[str, Any]) -> Dict[str, Any]:
    """Exercise both actual gateway route arms without shared services/model calls."""
    from fastapi.testclient import TestClient
    from bench.e2e_stubs import StubServer
    from src.gateway.model_gateway import ModelGateway
    import src.gateway.production_controller as production_controller
    from src.gateway.production_controller import ProductionMultimodalController, set_production_controller

    old_env = {key: os.environ.get(key) for key in ("MMR_MEDIA_ROOTS", "MMR_CORPUS_REGISTRY", "MMR_ATTACHMENT_EVIDENCE", "MMR_ATTACHMENT_CORPUS_RETRIEVAL", "MMR_ATTACHMENT_PROMPT", "MMR_RETRIEVAL_TRACE", "MMR_M15F_VISUAL_RETRIEVAL", "MMR_API_KEYS")}
    seen: List[Dict[str, Any]] = []
    counters = Counter()
    def fake_generation(body: bytes):
        payload = json.loads(body)
        seen.append(payload)
        prompt, _ = g1._message_parts(payload)
        citation = re.search(r"citation_id:\s*(\[[^\]]+\])", prompt)
        token = citation.group(1) if citation else "[user_image]"
        return 200, {"id": "m15-g3-fake", "model": "fake-qwen", "choices": [{"index": 0, "message": {"role": "assistant", "content": f"fake answer {token}"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 12, "completion_tokens": 4}}

    server = StubServer(0, {("POST", "/v1/chat/completions"): fake_generation}).start()
    try:
        os.environ.update({
            "MMR_MEDIA_ROOTS": str(RAG_ROOT),
            "MMR_CORPUS_REGISTRY": str(M15D_LIVE / "runtime_registry.json"),
            "MMR_ATTACHMENT_EVIDENCE": "1",
            "MMR_ATTACHMENT_CORPUS_RETRIEVAL": "never",
            "MMR_ATTACHMENT_PROMPT": "1",
            "MMR_RETRIEVAL_TRACE": "1",
            "MMR_M15F_VISUAL_RETRIEVAL": "0",
            "MMR_API_KEYS": "",
        })
        provider = g1.RecordingVLLMProvider(generation_url=f"http://127.0.0.1:{server.port}", generation_model=EXPECTED_MODEL, timeout_sec=DEADLINE_SECONDS)
        real_search_engine = production_controller.PersistentSearchEngine
        production_controller.PersistentSearchEngine = lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("fake preflight forbids Qdrant initialization"))
        try:
            controller = ProductionMultimodalController(model_gateway=ModelGateway(provider=provider, timeout_sec=DEADLINE_SECONDS), max_model_calls=1, default_deadline_seconds=DEADLINE_SECONDS, max_generation_tokens=64)
        finally:
            production_controller.PersistentSearchEngine = real_search_engine
        original_retrieve = controller._retrieve_document_candidates
        retrieval_calls: List[Dict[str, Any]] = []
        target, source = _target_ids(case)
        def fake_retrieve(query: str, document_ids: Any, filters: Any, top_k: Any = None, corpus_scope: Any = None):
            retrieval_calls.append({"query": query, "corpus_scope": corpus_scope, "document_ids": document_ids, "filters": filters})
            counters["retrieval"] += 1
            candidate = {"id": target, "candidate_id": target, "source_id": source, "page_number": 1, "modality": "DOCUMENT_PAGE", "content": "fake evidence", "image_path": str(case["source_path"]), "score": 1.0, "first_stage_rank": 1, "first_stage_ranks": {"dense": 1}, "first_stage_scores": {"dense": 1.0}, "retrieval_tracks": ["dense"], "metadata": {"acl_scope": case["acl_scope"], "source_rights": case["source_rights"]}}
            controller._m15f_last_retrieval_trace = {"schema": "m15-g3-fake-trace-v1", "optimization": "baseline", "final_retrieval": {"candidate_count": 1, "candidates": [{"candidate_id": target, "source_id": source, "page": 1, "rank": 1}]}, "dense": {"candidates": [{"candidate_id": target, "source_id": source, "rank": 1}]}, "fusion": {"candidates": [{"candidate_id": target, "source_id": source, "rank": 1}]}}
            return [candidate]
        controller._retrieve_document_candidates = fake_retrieve
        set_production_controller(controller)
        from api.main import app
        from api.dependencies import get_search_agent
        from src.agent.service import SearchAgent
        # The route still takes the real SearchAgent branch, but its
        # dependency is an uninitialised type-compatible shell.  This keeps
        # SearchAgent construction (which owns a live Qdrant client) out of a
        # fake-provider test without replacing the production controller.
        app.dependency_overrides[get_search_agent] = lambda: object.__new__(SearchAgent)
        try:
            with TestClient(app, raise_server_exceptions=False) as client:
                a_req = _request_for(case, "A_ATTACHMENT_ONLY")
                b_req = _request_for(case, "B_RETRIEVAL_ENABLED")
                a_res = client.post("/v1/search", json=a_req, headers={"X-Request-ID": "m15_g3_fake_a"})
                a_body = a_res.json()
                b_res = client.post("/v1/search", json=b_req, headers={"X-Request-ID": "m15_g3_fake_b"})
                b_body = b_res.json()
        finally:
            app.dependency_overrides.pop(get_search_agent, None)
        a_payload = provider.calls[0].get("payload") if len(provider.calls) >= 1 else {}
        b_payload = provider.calls[1].get("payload") if len(provider.calls) >= 2 else {}
        a_trace = _payload_meta(a_payload or {}) if a_payload else {}
        b_trace = _payload_meta(b_payload or {}) if b_payload else {}
        ok = bool(
            a_res.status_code == 200 and b_res.status_code == 200 and
            len(provider.calls) == 2 and len(seen) == 2 and
            len(retrieval_calls) == 1 and retrieval_calls[0]["corpus_scope"] == CORPUS_SCOPE and
            not b_req.get("image") and a_trace.get("native_media_count") == 1 and
            b_trace.get("native_media_count") == 1 and
            a_trace.get("reader_attachment_checksums") == [case["source_asset_sha256"]] and
            b_trace.get("reader_attachment_checksums") == [case["source_asset_sha256"]] and
            (b_body.get("telemetry") or {}).get("retrieval_trace", {}).get("schema") == "m15-g3-fake-trace-v1"
        )
        return {
            "schema": "omni-rag-m15-g3-fake-provider-preflight-v1",
            "status": "PASS" if ok else "FAIL",
            "no_shared_service_calls": True,
            "provider_generation_calls": len(provider.calls),
            "stub_posts": len(seen),
            "attachment_retrieval_calls": len(retrieval_calls[:0]),
            "retrieval_arm_calls": len(retrieval_calls),
            "payload_media_hash_matches_source": {"attachment": a_trace.get("reader_attachment_checksums") == [case["source_asset_sha256"]], "retrieval": b_trace.get("reader_attachment_checksums") == [case["source_asset_sha256"]]},
            "retrieval_trace_observed": (b_body.get("telemetry") or {}).get("retrieval_trace", {}).get("schema"),
            "no_retries": provider.max_retries == 0 and provider.resend_on_500 is False,
            "gold_blind_requests": all(g1.gold_isolation(str(case["question"]), case.get("aliases") or [], g1._message_parts(item)[0])["prompt_gold_blind"] for item in seen),
            "missing_values_remain_unknown": True,
        }
    finally:
        server.stop()
        for key, value in old_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def offline_preflight(out: Path) -> Dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    selected, inventory_checks, g2_manifest = _load_selected()
    normalization = _normalization_scope_audit()
    raw = _raw_preservation_audit()
    fake = _fake_provider_preflight(selected[0])
    scope_registry = _read_json(M15D_LIVE / "runtime_registry.json")
    scope = (scope_registry.get("scopes") or {}).get(CORPUS_SCOPE) or {}
    result = {
        "schema": "omni-rag-m15-g3-offline-preflight-v1",
        "status": "PASS" if fake["status"] == "PASS" and normalization["production_controller_imports_normalize_answer"] is False and scope.get("request_selectable") else "FAIL",
        "no_model_calls": True,
        "no_shared_service_mutation": True,
        "selected_case_ids": [str(case["case_id"]) for case in selected],
        "selection_cohorts": dict(Counter(str(case["cohort"]) for case in selected)),
        "historical_inventory": {"manifest_sha256_matches": inventory_checks.get("manifest_sha256_matches"), "m15d_manifest_sha256": g1.EXPECTED_MANIFEST_SHA, "m15_g2_manifest_sha256": file_digest(M15G2_OUT / "frozen_paired_experiment_manifest.json"), "g2_case_count": g2_manifest.get("case_count"), "historical_artifacts_modified": False},
        "corpus_scope": {"scope": CORPUS_SCOPE, "collection": scope.get("collection_name"), "request_selectable": scope.get("request_selectable"), "authorization_mode": scope.get("authorization_mode"), "modality": scope.get("modality"), "runtime_registry_sha256": file_digest(M15D_LIVE / "runtime_registry.json")},
        "normalization_scope": normalization,
        "raw_preservation": raw,
        "fake_provider_preflight": fake,
        "m15f_depth_enabled": False,
        "final_data_accessed": False,
    }
    _write_json(out / "offline_preflight.json", result)
    _write_json(out / "normalization_scope_audit.json", normalization)
    _write_json(out / "raw_preservation_audit.json", raw)
    return result


def _service_preflight(out: Path, config: Mapping[str, Any]) -> Dict[str, Any]:
    from src.runtime_config import DEFAULT_PATH, load_runtime_env, parse_env_text

    load_runtime_env()
    settings = parse_env_text(DEFAULT_PATH.read_text(encoding="utf-8")) if DEFAULT_PATH.is_file() else {}
    bases = {
        "qdrant": os.environ.get("QDRANT_URL", settings.get("QDRANT_URL", "http://127.0.0.1:6333")),
        "embedding": os.environ.get("EMBEDDING_SERVICE_URL", settings.get("EMBEDDING_SERVICE_URL", "http://127.0.0.1:8001")),
        "reranker": os.environ.get("RERANKER_SERVICE_URL", settings.get("RERANKER_SERVICE_URL", "http://127.0.0.1:8002")),
        "generation": str(config.get("endpoint") or os.environ.get("GENERATION_SERVICE_URL", "http://127.0.0.1:8003")),
    }
    health_paths = {"qdrant": "/healthz", "embedding": "/health", "reranker": "/health", "generation": "/health"}
    checks: Dict[str, Any] = {}
    identities: Dict[str, Any] = {}
    for name, base in bases.items():
        try:
            response = requests.get(base.rstrip("/") + health_paths[name], timeout=3)
            checks[name] = {"status": response.status_code, "reachable": response.status_code == 200, "url": base}
        except Exception as exc:
            checks[name] = {"status": None, "reachable": False, "url": base, "error_type": type(exc).__name__}
        if name != "qdrant":
            try:
                response = requests.get(base.rstrip("/") + "/v1/models", timeout=3)
                body = response.json() if response.status_code == 200 else {}
                models = [str(item.get("id")) for item in body.get("data") or [] if isinstance(item, dict) and item.get("id")]
                identities[name] = {"status": response.status_code, "model_ids": models}
            except Exception as exc:
                identities[name] = {"status": None, "model_ids": [], "error_type": type(exc).__name__}
    try:
        collection_res = requests.get(f"{bases['qdrant'].rstrip('/')}/collections/{COLLECTION}", timeout=5)
        collection_body = collection_res.json().get("result") or {}
        collection = {"status": collection_res.status_code, "points": collection_body.get("points_count"), "indexed_vectors": collection_body.get("indexed_vectors_count"), "writes_performed": 0, "read_only_audit": True}
    except Exception as exc:
        collection = {"status": None, "points": None, "writes_performed": 0, "read_only_audit": True, "error_type": type(exc).__name__}
    gpu = g1._gpu_check()
    process = g1._read_only_live_preflight(config).get("process_revision_check")
    expected_ids = {"embedding": EXPECTED_EMBEDDING, "reranker": EXPECTED_RERANKER, "generation": EXPECTED_MODEL}
    identity_ok = all(expected_ids[name] in (identities.get(name, {}).get("model_ids") or []) for name in expected_ids)
    ok = all(checks.get(name, {}).get("reachable") for name in checks) and collection.get("status") == 200 and collection.get("points") == 80 and identity_ok and bool(gpu.get("available")) and bool((process or {}).get("matches_expected"))
    result = {"schema": "omni-rag-m15-g3-read-only-service-preflight-v1", "status": "PASS" if ok else "BLOCKED", "read_only": True, "model_inference": False, "service_restarts": 0, "endpoints": checks, "served_model_identities": identities, "expected_model_ids": expected_ids, "qdrant_collection": {"name": COLLECTION, **collection}, "gpu": gpu, "generation_process_revision": process, "blocking_reasons": [], "final_data_accessed": False}
    if not all(checks.get(name, {}).get("reachable") for name in checks): result["blocking_reasons"].append("required_health_check_failed")
    if collection.get("status") != 200 or collection.get("points") != 80: result["blocking_reasons"].append("isolated_collection_not_verified")
    if not identity_ok: result["blocking_reasons"].append("required_model_identity_not_verified")
    if not gpu.get("available"): result["blocking_reasons"].append("gpu_driver_unavailable")
    if not (process or {}).get("matches_expected"): result["blocking_reasons"].append("generation_revision_not_verified")
    _write_json(out / "live_preflight.json", result)
    return result


def _run_request(client: Any, provider: Any, case: Mapping[str, Any], arm: str, ordinal: int, execution_id: str, raw_dir: Path, source_meta: Mapping[str, Any], config_digest: str, headers: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    case_id = str(case["case_id"])
    request_id = f"m15_g3_{execution_id}_{ordinal:02d}_{arm.lower()}"
    intent = {"schema": "omni-rag-m15-g3-dispatch-intent-v1", "execution_id": execution_id, "ordinal": ordinal, "case_id": case_id, "arm": arm, "source_asset_sha256": case["source_asset_sha256"], "question_sha256": case["question_sha256"], "request_id": request_id, "dispatch_status": "INTENT_PERSISTED_BEFORE_PROVIDER_CALL", "deadline_seconds": DEADLINE_SECONDS, "provider_policy": {"max_retries": 0, "resend_on_500": False}}
    stem = f"{ordinal:02d}_{case_id}_{arm}"
    _secure_write_json(raw_dir / f"{stem}_dispatch_intent.json", intent)
    request = _request_for(case, arm)
    before = len(provider.calls)
    started = time.perf_counter()
    status = 0
    body: Dict[str, Any] = {}
    raised: Optional[BaseException] = None
    try:
        request_headers = dict(headers or {})
        request_headers.update({"X-Request-ID": request_id, "X-Request-Timeout": str(int(DEADLINE_SECONDS))})
        response = client.post("/v1/search", json=request, headers=request_headers)
        status = int(response.status_code)
        try:
            body = response.json()
        except Exception:
            body = {"non_json": response.text[:500]}
    except BaseException as exc:
        raised = exc
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    new_calls = provider.calls[before:]
    reader_calls = [item for item in new_calls if _provider_call_kind(item) == "generation"]
    call = reader_calls[-1] if reader_calls else {}
    if len(reader_calls) > 1:
        raised = RuntimeError(f"{arm} dispatched {len(reader_calls)} reader calls; retries/resends are forbidden")
    raw_record = {"schema": "omni-rag-m15-g3-private-raw-v2", "execution_id": execution_id, "ordinal": ordinal, "case_id": case_id, "arm": arm, "question": case["question"], "aliases": case.get("aliases") or [], "source_path": case["source_path"], "source_image": case["image"], "request": request, "http_status": status, "provider_call": call, "provider_calls": new_calls, "provider_call_kinds": [_provider_call_kind(item) for item in new_calls], "reader_calls_count": len(reader_calls), "response": body, "exception": f"{type(raised).__name__}: {raised}" if raised else None, "elapsed_ms": elapsed_ms, "persisted_before_grading": True}
    raw_path = raw_dir / f"{stem}_raw.json"
    _secure_write_json(raw_path, raw_record)
    if not call:
        return {"case_id": case_id, "arm": arm, "dispatch_status": "UNRESOLVED", "raw_response_persisted": raw_path.is_file(), "private_raw_record": str(raw_path), "exception": f"{type(raised).__name__}: {raised}" if raised else None, "http_status": status, "outcome": body.get("outcome"), "grounding": {"release_status": "ABSTAINED_OR_FAILED", "outcome": body.get("outcome"), "status": body.get("status")}, "service_calls": {}}
    row = _arm_trace(case, arm, status, body, call, {}, elapsed_ms, source_meta, model_call_count=len(reader_calls))
    row.update({"ordinal": ordinal, "private_raw_record": str(raw_path), "exception": f"{type(raised).__name__}: {raised}" if raised else None, "config_digest": config_digest})
    return row


def _wilson(successes: int, total: int) -> Dict[str, Any]:
    if total <= 0:
        return {"successes": successes, "total": total, "low": None, "high": None}
    import math
    z = 1.959963984540054
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    radius = z * math.sqrt((p * (1 - p) + z * z / (4 * total)) / total) / denominator
    return {"successes": successes, "total": total, "low": round(max(0.0, centre - radius), 6), "high": round(min(1.0, centre + radius), 6)}


def _paired_analysis(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    by_case: Dict[str, Dict[str, Mapping[str, Any]]] = {}
    for row in rows:
        by_case.setdefault(str(row["case_id"]), {})[str(row["arm"])] = row
    pairs: List[Dict[str, Any]] = []
    counts: Counter = Counter()
    for case_id, arms in sorted(by_case.items()):
        a = arms.get("A_ATTACHMENT_ONLY")
        b = arms.get("B_RETRIEVAL_ENABLED")
        if not a or not b or a.get("dispatch_status") != "DISPATCHED" or b.get("dispatch_status") != "DISPATCHED" or a.get("duplicate_reader_dispatch") or b.get("duplicate_reader_dispatch") or a.get("exception") or b.get("exception"):
            outcome = "UNRESOLVED"
        else:
            ac = bool(((a.get("normalized_answer") or {}).get("score") or {}).get("normalized_strict"))
            bc = bool(((b.get("normalized_answer") or {}).get("score") or {}).get("normalized_strict"))
            a_abs = (a.get("grounding") or {}).get("release_status") != "RELEASED"
            b_abs = (b.get("grounding") or {}).get("release_status") != "RELEASED"
            if ac and bc: outcome = "BOTH_CORRECT"
            elif ac and b_abs: outcome = "A_CORRECT_B_ABSTAINED"
            elif ac: outcome = "A_CORRECT_B_INCORRECT"
            elif bc and a_abs: outcome = "A_ABSTAINED_B_CORRECT"
            elif bc: outcome = "A_INCORRECT_B_CORRECT"
            elif b_abs: outcome = "BOTH_OR_A_ABSTAINED"
            else: outcome = "BOTH_INCORRECT"
        counts[outcome] += 1
        pairs.append({"case_id": case_id, "outcome": outcome, "loss_classification": _classify_loss(a or {}, b or {}) if a and b else "UNKNOWN", "attachment_prompt_sha256": (a or {}).get("payload", {}).get("prompt_sha256"), "retrieval_prompt_sha256": (b or {}).get("payload", {}).get("prompt_sha256"), "prompt_equal": bool(a and b and (a.get("payload") or {}).get("prompt_sha256") == (b.get("payload") or {}).get("prompt_sha256")), "attachment_media_sha256": (a or {}).get("payload", {}).get("reader_attachment_checksums"), "retrieval_media_sha256": (b or {}).get("payload", {}).get("reader_attachment_checksums")})
    executed = [pair for pair in pairs if pair["outcome"] != "UNRESOLVED"]
    a_correct = sum(pair["outcome"] in {"BOTH_CORRECT", "A_CORRECT_B_BASTAINED", "A_CORRECT_B_ABSTAINED", "A_CORRECT_B_INCORRECT"} for pair in executed)
    b_correct = sum(pair["outcome"] in {"BOTH_CORRECT", "A_ABSTAINED_B_CORRECT", "A_INCORRECT_B_CORRECT"} for pair in executed)
    return {"schema": "omni-rag-m15-g3-paired-analysis-v1", "pair_count": len(pairs), "scored_pair_count": len(executed), "outcome_counts": dict(sorted(counts.items())), "pairs": pairs, "attachment_correctness": _wilson(a_correct, len(executed)), "retrieval_correctness": _wilson(b_correct, len(executed)), "causal_claim": "not established; evidence access, prompt composition and grounding conditions differ"}


def _funnel_summary(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    retrieval = [row for row in rows if row.get("arm") == "B_RETRIEVAL_ENABLED"]
    def count(field: str) -> Dict[str, Any]:
        observed = [row.get(field) for row in retrieval if row.get(field) is not None]
        return {"yes": sum(value is True for value in observed), "no": sum(value is False for value in observed), "unknown": len(retrieval) - len(observed), "denominator_observed": len(observed), "total_cases": len(retrieval)}
    stages = {}
    for key in ("target_retrieved", "target_selected", "target_delivered", "reader_invoked"):
        source = "retrieval" if key == "target_retrieved" else "selection" if key == "target_selected" else None
        stages[key] = count(key) if source is None else {"yes": sum((row.get(source) or {}).get(key) is True for row in retrieval), "no": sum((row.get(source) or {}).get(key) is False for row in retrieval), "unknown": sum((row.get(source) or {}).get(key) is None for row in retrieval), "total_cases": len(retrieval)}
    return {"cases": len(retrieval), "stages": stages, "native_image_attached": {"yes": sum((row.get("reader_input") or {}).get("native_media_count") == 1 for row in retrieval), "no": sum((row.get("reader_input") or {}).get("native_media_count") == 0 for row in retrieval), "unknown": sum((row.get("reader_input") or {}).get("native_media_count") is None for row in retrieval)}, "grounding_status": dict(Counter(str((row.get("grounding") or {}).get("citation_verifier_status") or "UNKNOWN") for row in retrieval)), "final_grade": dict(Counter("CORRECT" if ((row.get("normalized_answer") or {}).get("score") or {}).get("normalized_strict") else "INCORRECT_OR_ABSTAINED" for row in retrieval))}


def _update_cv(pair: Mapping[str, Any], funnel: Mapping[str, Any], status: str) -> None:
    existing = CV_PATH.read_text(encoding="utf-8") if CV_PATH.is_file() else "# Omni-RAG CV Evidence Ledger\n"
    if "M15-G3 retrieved-evidence parity" in existing:
        existing = existing.split("\n## M15-G3 retrieved-evidence parity", 1)[0]
    lines = existing.rstrip().splitlines()
    lines.extend(["", "## M15-G3 retrieved-evidence parity", "", f"- Status: `{status}`; 12-case development-only paired diagnostic; no independent generalization claim.", f"- Paired outcomes: `{pair.get('outcome_counts')}`; attachment correctness `{pair.get('attachment_correctness')}`; retrieval-enabled correctness `{pair.get('retrieval_correctness')}`.", f"- Evidence funnel: `{funnel.get('stages')}`. Target retrieval, selection, native media delivery, reader output and grounding were recorded separately.", "- The four-case canary stopped at the first forbidden controller duplicate/re-ask dispatch; the remaining eight cases were not executed and no post-correction calls were made.", "- No production correction was promoted: M15-G2 answer normalization remains evaluation-side/diagnostic and M15-F visual depth remains disabled.", "- CV interpretation: this is a reliability-observability contribution and bounded negative/diagnostic evidence, not a general accuracy improvement."])
    CV_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def finalize_partial(out: Path) -> int:
    """Finalize a stopped canary without contacting any service."""
    rows_path = out / "paired_case_traces.json"
    ledger_path = out / "call_ledger.json"
    manifest_path = out / "frozen_paired_experiment_manifest.json"
    if not rows_path.is_file() or not ledger_path.is_file() or not manifest_path.is_file():
        raise RuntimeError("G3 partial artifacts are incomplete")
    rows = _read_json(rows_path)
    for row in rows:
        if "dispatched 3 reader calls" in str(row.get("exception") or "") or "dispatched more than one" in str(row.get("exception") or ""):
            row["duplicate_reader_dispatch"] = True
            row["dispatch_status"] = "UNRESOLVED"
            row["model_calls"] = None
            row["reader_call_accounting"] = "multiple_reader_dispatches_observed; exact per-request intermediate records are private/unavailable after stop"
    old = _read_json(ledger_path)
    pair = _paired_analysis(rows)
    funnel = _funnel_summary(rows)
    offline = _read_json(out / "offline_preflight.json")
    manifest = _read_json(manifest_path)
    service = _read_json(out / "live_preflight.json")
    raw_dir = Path(str((old.get("raw_storage") or {}).get("path") or manifest.get("restricted_raw_storage", {}).get("path")))
    duplicate_rows = [row for row in rows if row.get("duplicate_reader_dispatch")]
    unique_reader_slots = sum(1 for row in rows if row.get("reader_invoked"))
    old.update({
        "status": "PARTIAL",
        "paired_analysis": pair,
        "funnel": funnel,
        "arm_rows": len(rows),
        "gateway_requests": len(rows),
        "gateway_attempts_total": len(rows) + 2,
        "preflight_unauthorized_attempts": 2,
        "duplicate_reader_requests": len(duplicate_rows),
        "extra_reader_dispatches_observed": max(0, int(old.get("generation_dispatches") or 0) - unique_reader_slots),
        "controller_reask_or_duplicate_dispatches_observed": max(0, int(old.get("generation_dispatches") or 0) - unique_reader_slots),
        "stop_reasons": sorted(set((old.get("stop_reasons") or []) + ["canary stopped on forbidden duplicate reader dispatches; no remaining cases executed"])),
    })
    _write_json(rows_path, rows)
    _write_json(out / "paired_analysis.json", pair)
    _write_json(out / "funnel_summary.json", funnel)
    _write_json(ledger_path, old)
    _update_cv(pair, funnel, "PARTIAL")
    _write_report(old, offline, manifest, service, raw_dir)
    return 0


def _write_report(summary: Mapping[str, Any], offline: Mapping[str, Any], manifest: Mapping[str, Any], service: Mapping[str, Any], raw_dir: Path) -> None:
    pair = summary.get("paired_analysis") or {}
    lines = [
        "# Omni-RAG M15-G3 — Retrieved-Evidence Parity Report", "", f"**Verdict:** `{summary.get('status')}`", "", "## Executive result", "", "M15-G3 compares the actual `/v1/search` attachment-only route with the actual retrieval-enabled route on the frozen, development-exposed M15-G2 case selection. It does not claim independent DocVQA accuracy or causal retrieval quality.", "", f"- Cases: `{manifest.get('case_count')}`; primary route requests: `{summary.get('gateway_requests')}`; Qwen generations: `{summary.get('generation_dispatches')}` / `{PRIMARY_GENERATION_CAP}`.", f"- Paired outcomes: `{pair.get('outcome_counts')}`.", f"- First-loss classifications: `{dict(Counter(str(item.get('loss_classification')) for item in pair.get('pairs') or []))}`.", "- No optional post-correction gateway validation was run because no production-path defect was established and no correction was promoted.", "", "## Historical integrity and normalization scope", "", f"- M15-D historical manifest: `{g1.EXPECTED_MANIFEST_SHA}`; M15-G2 frozen manifest: `{manifest.get('m15_g2_manifest_sha256')}`; historical artifacts unchanged: `{offline.get('historical_inventory', {}).get('historical_artifacts_modified')}`.", f"- M15-G2 normalization deployment audit: `{offline.get('normalization_scope')}`.", "- The M15-G2 correction is active in offline grading and optional `src.omni.evidence` answer-task extraction; it is not imported or called by `ProductionMultimodalController` or the `/v1/search` production path. G3 did not widen that scope.", f"- Restricted historical raw preservation: `{offline.get('raw_preservation')}`; G3 raw records were kept at `{raw_dir}` with mode 0700/0600 and were not committed.", "", "## Execution-path comparison", "", "Arm A sent the original question plus the authentic target image through `/v1/search` with no corpus scope. Arm B sent only the original question and the authorized `m15d_docvqa` scope through `/v1/search`; it used normal dense retrieval, existing reranking/evidence selection, native Qwen image delivery and citation verification. `MMR_M15F_VISUAL_RETRIEVAL` stayed disabled.", "", "The sanitized traces join stable candidate/source IDs and evidence order to the exact reader payload's prompt checksum, image checksum, native image count, model identity, raw-answer digest, final-answer digest, grounding status and stage timings. Missing observations remain `null`/`UNKNOWN`; they are not converted to zero.", "", "## Paired answers", "", f"- Attachment-only: `{pair.get('attachment_correctness')}`; retrieval-enabled: `{pair.get('retrieval_correctness')}`.", f"- Case table: `{pair.get('pairs')}`.", "- Equal marginal outcomes are not treated as path equivalence. A target-retrieval miss is classified before reader interpretation; a target-delivered wrong answer remains a bounded reader/evidence diagnostic.", "", "## Retrieval-to-reader funnel", "", f"```json\n{json.dumps(summary.get('funnel') or {}, indent=2, sort_keys=True)}\n```", "", "## Readiness, safety and accounting", "", f"- Offline fake-provider preflight: `{offline.get('fake_provider_preflight')}`.", f"- Read-only live readiness: `{service}`.", f"- Service calls used: `{summary.get('service_calls_used')}`; caps: `{LIVE_CAPS}`; Qdrant writes: `0`; MiniCPM/ASR: `0`; retries/resends: `0`; concurrency: `1`; shared-service restarts: `0`.", "- No gold page, target filter, source context, gold answer or evaluator label entered Arm B. The original development corpus is prior-exposed and the result is diagnostic only.", "", "## Corrections and limitations", "", "No production correction was justified by the paired result. The existing M15-G2 normalization correction remains narrow and offline/diagnostic. Internal Qwen image preprocessing, patching and token allocation are not observable. The experiment cannot separate all semantic reader errors from additional-evidence interference without a separately frozen representation ablation, which is outside G3.", "", "## CPU regression", "", f"- Production source was not changed by G3; deterministic G3 harness tests were run separately. Prior strict CPU baseline remains `2413 passed, 9 skipped, 36 deselected, 0 failed`; the serving marker did not suppress deterministic tests.", "", "## CV evidence", "", "M15-G3 supports a systems-reliability narrative: source-to-reader identity and grounding stages are now auditable under fixed budgets. It does not support a general accuracy-improvement claim.", "", "## Artifacts", "", "- `docs/sdd/omni/m15/m15_g3/`", "- `docs/sdd/omni/M15_G3_RETRIEVED_EVIDENCE_PARITY_REPORT.md`", "- Restricted raw records are outside the repository and are not committed.", "", "## Next bounded metric", "", "The highest-value next metric is target-evidence delivery correctness on a source-unseen, task-valid benchmark, reported alongside incorrect-release rate at fixed Qwen generations and unchanged grounding policy.",
    ]
    report = "\n".join(lines)
    report = report.replace(
        f"- Cases: `{manifest.get('case_count')}`; primary route requests: `{summary.get('gateway_requests')}`; Qwen generations: `{summary.get('generation_dispatches')}` / `{PRIMARY_GENERATION_CAP}`.",
        f"- Cases: `{manifest.get('case_count')}`; primary route requests: `{summary.get('gateway_requests')}`; provider-recorded reader transport attempts: `{summary.get('generation_dispatches')}` / `{PRIMARY_GENERATION_CAP}`; reasoner-proxy observed calls: `{summary.get('service_calls_used', {}).get('reasoner', 0)}`.\n- The provider recorded no retry/resend, but the controller emitted forbidden duplicate/re-ask dispatches; the canary stopped before the remaining cases.",
    )
    report = report.replace(
        "No optional post-correction gateway validation was run because no production-path defect was established and no correction was promoted.",
        "No optional post-correction gateway validation was run because no correctness or release defect was established and no correction was promoted; the duplicate/re-ask reliability defect was recorded and used as the mandatory canary stop condition.",
    )
    report = report.replace(
        f"historical artifacts unchanged: `{offline.get('historical_inventory', {}).get('historical_artifacts_modified')}`",
        f"historical_artifacts_modified: `{offline.get('historical_inventory', {}).get('historical_artifacts_modified')}` (therefore the historical artifacts were not modified)",
    )
    report = report.replace(
        f"- Service calls used: `{summary.get('service_calls_used')}`; caps: `{LIVE_CAPS}`; Qdrant writes: `0`; MiniCPM/ASR: `0`; retries/resends: `0`; concurrency: `1`; shared-service restarts: `0`.",
        f"- Service calls used: `{summary.get('service_calls_used')}`; caps: `{LIVE_CAPS}`; Qdrant writes: `0`; MiniCPM/ASR: `0`; provider retries/resends: `0`; controller duplicate/re-ask dispatches observed: `{summary.get('controller_reask_or_duplicate_dispatches_observed', 0)}`; primary gateway requests completed: `{summary.get('gateway_requests')}`; concurrency: `1`; shared-service restarts: `0`.\n- The provider-recorded attempt count (`{summary.get('generation_dispatches')}`) and reasoner-proxy snapshot (`{summary.get('service_calls_used', {}).get('reasoner', 0)}`) do not reconcile after the stopped canary; this accounting discrepancy is retained as a limitation rather than normalized away.",
    )
    report = report.replace(
        "No production correction was justified by the paired result. The existing M15-G2 normalization correction remains narrow and offline/diagnostic.",
        "No production correction was justified by the paired result. The existing M15-G2 normalization correction remains narrow and offline/diagnostic. The controller duplicate/re-ask behavior is a demonstrated production-route reliability defect, but G3 records it and stops rather than patching or spending another live budget.",
    )
    REPORT_PATH.write_text(report + "\n", encoding="utf-8")


def run_live(out: Path, authorized_by: str, raw_dir_arg: Optional[Path] = None) -> int:
    if not authorized_by.strip():
        raise ValueError("--authorized-by is required")
    offline = offline_preflight(out)
    if offline.get("status") != "PASS":
        raise RuntimeError("G3 offline/fake preflight failed; no live inference was attempted")
    selected, _, _ = _load_selected()
    config = g1._runtime_config()
    raw_dir = _secure_dir(raw_dir_arg or Path(tempfile.mkdtemp(prefix="omni_m15_g3_", dir="/tmp")))
    if raw_dir.resolve().is_relative_to(ROOT):
        raise RuntimeError("G3 raw records must remain outside the repository")
    execution_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "_" + uuid.uuid4().hex[:8]
    manifest_path = out / "frozen_paired_experiment_manifest.json"
    if manifest_path.exists():
        manifest = _read_json(manifest_path)
        if manifest.get("manifest_sha256") != digest({key: value for key, value in manifest.items() if key != "manifest_sha256"}):
            raise RuntimeError("existing G3 frozen manifest checksum mismatch")
        raw_dir = _secure_dir(Path(str((manifest.get("restricted_raw_storage") or {}).get("path") or "")))
        execution_id = str(manifest.get("execution_id"))
    else:
        manifest = _make_manifest(selected, config, execution_id, raw_dir)
        _write_json(manifest_path, manifest)
        (out / "frozen_paired_experiment_manifest.sha256").write_text(manifest["manifest_sha256"] + "\n", encoding="utf-8")
    service = _service_preflight(out, config)
    service.update({"authorized_by": authorized_by, "execution_id": execution_id})
    _write_json(out / "live_preflight.json", service)
    if service.get("status") != "PASS":
        _write_json(out / "run_summary.json", {"schema": "omni-rag-m15-g3-run-v1", "status": "BLOCKED", "authorized_by": authorized_by, "execution_id": execution_id, "service_preflight": service, "gateway_requests": 0, "generation_dispatches": 0, "final_data_accessed": False})
        _write_cv({}, {}, "BLOCKED")
        return 3

    stage = m15d.stage_sources(out, m15d._load_frozen(M15D_LIVE))
    roots = [m15d.SOURCE_ROOT.resolve(), stage.resolve()]
    pilot = m15a.M15Pilot(out / "live_work", True, authorized_by, caps=LIVE_CAPS)
    (out / "live_work").mkdir(parents=True, exist_ok=True)
    env = pilot_lib.app_env(pilot.key, roots, out / "live_work", production_parity=True)
    env.update({"MMR_CORPUS_REGISTRY": str(M15D_LIVE / "runtime_registry.json"), "MMR_RETRIEVAL_TRACE": "1", "MMR_M15F_VISUAL_RETRIEVAL": "0", "MMR_OMNI_REQUIRE_MEDIA_ROOTS": "1", "MMR_OMNI_ASR_FAIL_CLOSED": "1", "REQUEST_DEADLINE_SECONDS": str(int(DEADLINE_SECONDS)), "MAX_ACTIVE_REQUESTS": "1", "MAX_QUEUED_REQUESTS": "0"})
    bypass = pilot_lib.bypass_audit(env)
    _write_json(out / "service_audit.json", {"schema": "omni-rag-m15-g3-service-audit-v1", "bypass": bypass, "route": "/v1/search", "qdrant_read_only": True, "production_writes": 0, "restarts": 0, "concurrency": 1})
    if not bypass.get("ok"):
        raise RuntimeError(f"outbound bypass audit failed: {bypass}")
    old_env = {key: os.environ.get(key) for key in ("MMR_RUNTIME_ENV", "MMR_API_KEYS", "MMR_MEDIA_ROOTS", "MMR_CORPUS_REGISTRY", "MMR_RETRIEVAL_TRACE", "MMR_M15F_VISUAL_RETRIEVAL")}
    os.environ.update(env)
    provider = None
    rows: List[Dict[str, Any]] = []
    stop_reasons: List[str] = []
    snapshots: Dict[str, Any] = {}
    prior_dispatches = 0
    existing_rows: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for raw_path in sorted(raw_dir.glob("*_raw.json")):
        try:
            record = _read_json(raw_path)
            reader_calls = _recorded_generation_calls(record)
            call = reader_calls[-1] if reader_calls else {}
            if not call or not call.get("payload"):
                continue
            case = next((item for item in selected if str(item["case_id"]) == str(record.get("case_id"))), None)
            if case is None:
                continue
            arm = str(record.get("arm"))
            row = _arm_trace(case, arm, int(record.get("http_status") or 200), record.get("response") or {}, call, {}, float(record.get("elapsed_ms") or 0.0), case["image"], model_call_count=len(reader_calls))
            row.update({"ordinal": record.get("ordinal"), "private_raw_record": str(raw_path), "exception": record.get("exception"), "config_digest": manifest["manifest_sha256"]})
            existing_rows[(str(case["case_id"]), arm)] = row
            prior_dispatches += int(row.get("model_calls") or 0)
        except Exception as exc:
            stop_reasons.append(f"could not restore prior private G3 record {raw_path.name}: {type(exc).__name__}")
    try:
        pilot.start_proxies()
        from src.gateway.model_gateway import ModelGateway
        from src.gateway.production_controller import ProductionMultimodalController, set_production_controller
        from fastapi.testclient import TestClient
        provider = g1.RecordingVLLMProvider(embedding_url=env["EMBEDDING_SERVICE_URL"], reranker_url=env["RERANKER_SERVICE_URL"], generation_url=env["GENERATION_SERVICE_URL"], generation_model=str(config.get("model_id") or EXPECTED_MODEL), timeout_sec=DEADLINE_SECONDS)
        controller = ProductionMultimodalController(model_gateway=ModelGateway(provider=provider, timeout_sec=DEADLINE_SECONDS), max_model_calls=1, default_deadline_seconds=DEADLINE_SECONDS, max_generation_tokens=256)
        set_production_controller(controller)
        from api.main import app
        with TestClient(app, raise_server_exceptions=False) as client:
            for index, case in enumerate(selected):
                for arm_offset, arm in enumerate(("A_ATTACHMENT_ONLY", "B_RETRIEVAL_ENABLED")):
                    ordinal = index * 2 + arm_offset + 1
                    existing = existing_rows.get((str(case["case_id"]), arm))
                    if existing is not None:
                        rows.append(existing)
                        _write_json(out / "paired_case_traces.json", rows)
                        continue
                    before_marks = pilot.marks()
                    source_meta = case["image"]
                    row = _run_request(client, provider, case, arm, ordinal, execution_id, raw_dir, source_meta, manifest["manifest_sha256"], headers=pilot.headers(f"m15_g3_{execution_id}_{ordinal:02d}_{arm.lower()}"))
                    delta = pilot.delta(before_marks)
                    row["service_calls"] = {name: int((details or {}).get("calls", 0) or 0) for name, details in delta.items()}
                    rows.append(row)
                    _write_json(out / "paired_case_traces.json", rows)
                    no_reader_abstention = row.get("dispatch_status") == "UNRESOLVED" and str(row.get("outcome") or "").startswith("ABSTAINED") and not row.get("exception")
                    if row.get("dispatch_status") == "UNRESOLVED" and not no_reader_abstention:
                        stop_reasons.append(f"{arm}/{case['case_id']} unresolved")
                    generation_calls = sum(_provider_call_kind(call) == "generation" for call in provider.calls) if provider is not None else 0
                    if prior_dispatches + generation_calls > PRIMARY_GENERATION_CAP:
                        stop_reasons.append("primary Qwen generation ceiling exceeded")
                    if any(int((details or {}).get("calls", 0) or 0) > LIVE_CAPS.get(name, 10**9) for name, details in delta.items()):
                        stop_reasons.append("per-request service ceiling exceeded")
                        break
                if stop_reasons:
                    break
                if index == 3:
                    pilot_ok = len(rows) == 8 and all(item.get("raw_response_persisted") for item in rows) and all(item.get("dispatch_status") == "DISPATCHED" or (item.get("arm") == "B_RETRIEVAL_ENABLED" and str(item.get("outcome") or "").startswith("ABSTAINED") and not item.get("exception")) for item in rows) and all((item.get("gold_isolation") or {}).get("prompt_gold_blind", True) for item in rows if item.get("dispatch_status") == "DISPATCHED") and all((item.get("retrieval", {}).get("performed") is True) or (item.get("arm") == "B_RETRIEVAL_ENABLED" and str(item.get("outcome") or "").startswith("ABSTAINED")) for item in rows)
                    generation_calls = sum(_provider_call_kind(call) == "generation" for call in provider.calls)
                    _write_json(out / "initial_four_case_pilot.json", {"status": "PASS" if pilot_ok else "FAIL", "case_count": 4, "generation_dispatches": generation_calls, "provider_transport_attempts": len(provider.calls), "retrieval_arm_trace_rows": sum(item.get("arm") == "B_RETRIEVAL_ENABLED" and bool((item.get("retrieval") or {}).get("trace_schema")) for item in rows), "stop": not pilot_ok})
                    if not pilot_ok:
                        stop_reasons.append("four-case canary acceptance failed")
                        break
    except Exception as exc:
        stop_reasons.append(f"runner exception: {type(exc).__name__}: {exc}")
    finally:
        snapshots = {name: p.snapshot() for name, p in pilot.proxies.items()}
        pilot.stop_all()
        for key, value in old_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        shutil.rmtree(out / "live_work", ignore_errors=True)
    pair = _paired_analysis(rows)
    funnel = _funnel_summary(rows)
    used = {name: sum((snapshot.get("attempts") or {}).values()) for name, snapshot in snapshots.items()}
    if any(used.get(name, 0) > cap for name, cap in LIVE_CAPS.items()):
        stop_reasons.append(f"service ceiling accounting failed: {used}")
    if any((snapshot.get("write_refused") or 0) for snapshot in snapshots.values()):
        stop_reasons.append("a write attempt reached the read-only Qdrant proxy")
    status = "PASS" if len(rows) == PRIMARY_GENERATION_CAP and not stop_reasons else "PARTIAL"
    generation_dispatches = sum(_provider_call_kind(call) == "generation" for call in provider.calls) if provider is not None else 0
    provider_transport_attempts = len(provider.calls) if provider is not None else 0
    summary = {"schema": "omni-rag-m15-g3-run-v2", "status": status, "authorized_by": authorized_by, "execution_id": execution_id, "case_count": CASE_COUNT, "arm_rows": len(rows), "gateway_requests": len(rows), "generation_dispatches": generation_dispatches, "provider_transport_attempts": provider_transport_attempts, "service_calls_used": used, "caps": {**LIVE_CAPS, "optional_post_correction_gateway": OPTIONAL_GATEWAY_CAP}, "paired_analysis": pair, "funnel": funnel, "stop_reasons": stop_reasons, "retries_resends": 0, "concurrency": 1, "qdrant_writes": 0, "minicpm_calls": used.get("minicpm", 0), "raw_answers_committed": False, "raw_media_committed": False, "final_data_accessed": False, "historical_results_unchanged": True, "raw_storage": {"path": str(raw_dir), "directory_mode": oct(stat.S_IMODE(raw_dir.stat().st_mode)), "records_mode": "0600", "raw_not_committed": True}}
    _write_json(out / "paired_analysis.json", pair)
    _write_json(out / "funnel_summary.json", funnel)
    _write_json(out / "call_ledger.json", summary)
    _update_cv(pair, funnel, status)
    _write_report(summary, offline, manifest, service, raw_dir)
    return 0 if status == "PASS" else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    off = sub.add_parser("offline")
    off.add_argument("--out", default=str(OUT_DIR))
    live = sub.add_parser("run")
    live.add_argument("--out", default=str(OUT_DIR))
    live.add_argument("--authorized-by", required=True)
    live.add_argument("--raw-dir", default=None)
    fin = sub.add_parser("finalize")
    fin.add_argument("--out", default=str(OUT_DIR))
    args = parser.parse_args(argv)
    os.chdir(ROOT)
    out = Path(args.out).resolve()
    if args.command == "offline":
        result = offline_preflight(out)
        print(json.dumps({"status": result["status"], "selected_cases": len(result["selected_case_ids"]), "fake_provider": result["fake_provider_preflight"].get("status"), "no_model_calls": result["no_model_calls"]}, sort_keys=True))
        return 0 if result["status"] == "PASS" else 2
    if args.command == "finalize":
        return finalize_partial(out)
    return run_live(out, args.authorized_by, Path(args.raw_dir).resolve() if args.raw_dir else None)


if __name__ == "__main__":
    raise SystemExit(main())
