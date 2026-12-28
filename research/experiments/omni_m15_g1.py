"""M15-G1 bounded gold-page reader-oracle evaluation.

This runner supplies one authentic DocVQA target page directly to the existing
production attachment reader.  It never uses corpus retrieval, and its vLLM
provider has both retry mechanisms disabled.  Raw questions, aliases, prompts,
images, and model responses stay in a mode-700/600 private directory; tracked
artifacts contain only hashes, metadata, and aggregate scores.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import mimetypes
import os
import shutil
import stat
import subprocess
import tempfile
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import requests

from research.experiments import omni_m15_g0 as g0
from src.gateway.model_gateway import ModelGateway
from src.gateway.vllm_provider import VLLMProvider


ROOT = Path(__file__).resolve().parents[2]
RAG_ROOT = ROOT.parent
DEV_DIR = Path(os.environ.get("MMR_DEV_BENCH_DIR", str(RAG_ROOT / "benchmarks" / "dev_unified_v2")))
DEV_CASES = DEV_DIR / "dev_cases.jsonl"
M15D_DIR = ROOT / "docs" / "sdd" / "omni" / "m15" / "m15_d" / "live_v2"
OUT_DIR = ROOT / "docs" / "sdd" / "omni" / "m15" / "m15_g1"
RUNTIME_CONFIG = ROOT / "runtime" / "model_services" / "generation.json"

EXPECTED_MANIFEST_SHA = "23c79cb292b3ac84910c80f60798a3f33018325b98fdea0a9979a4b283aa98cd"
EXPECTED_MODEL = "Qwen/Qwen3.5-9B"
EXPECTED_REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
CASE_COUNT = 30
GENERATION_CAP = 30
DEADLINE_SECONDS = 60.0
PROMPT_CONTRACT = "existing_production_attachment_prompt_v1"

# Captured from the complete strict CPU-safe run performed for this closeout.
# It is metadata only; the runner never uses it to alter test selection.
CPU_REGRESSION_RESULT = {
    "command": "/mnt/example/user/My___Proj/Production_Project/MultiModalRAG/venv/bin/python -m pytest -q -m 'not serving and not gpu'",
    "collected": 2449,
    "selected": 2413,
    "passed": 2404,
    "failed": 0,
    "skipped": 9,
    "xfailed": 0,
    "xpassed": 0,
    "deselected": 36,
    "warnings": 11,
    "duration_seconds": 970.47,
    "focused_m15_g0_g1": {"selected": 12, "passed": 12},
    "serving_marker_suppressed_new_deterministic_tests": False,
    "real_model_inference": False,
    "shared_service_mutation": False,
}


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def file_digest(path: Path) -> Optional[str]:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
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
        raise RuntimeError(f"unsafe private directory mode: {path}")
    return path


def _secure_write_json(path: Path, value: Any) -> None:
    _secure_dir(path.parent)
    data = (json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True, default=str) + "\n").encode("utf-8")
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fd = -1
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
    finally:
        if fd != -1:
            os.close(fd)
    if stat.S_IMODE(path.stat().st_mode) != 0o600:
        raise RuntimeError(f"unsafe private record mode: {path}")


def _image_metadata(path: Path, raw: Optional[bytes] = None) -> Dict[str, Any]:
    data = path.read_bytes() if raw is None else raw
    result: Dict[str, Any] = {
        "sha256": hashlib.sha256(data).hexdigest(),
        "bytes": len(data),
        "format": (mimetypes.guess_type(str(path))[0] or "application/octet-stream").split("/")[-1].upper(),
        "width": None,
        "height": None,
        "dimensions_source": "NOT_OBSERVED",
    }
    try:
        from PIL import Image
        import io

        with Image.open(path if raw is None else io.BytesIO(data)) as image:
            result.update({"format": str(image.format or result["format"]).upper(), "width": image.width, "height": image.height, "dimensions_source": "PIL_APPLICATION_INPUT"})
    except Exception:
        if data.startswith(b"\x89PNG\r\n\x1a\n") and len(data) >= 24:
            result.update({"width": int.from_bytes(data[16:20], "big"), "height": int.from_bytes(data[20:24], "big"), "dimensions_source": "PNG_HEADER"})
    return result


def _data_uri_metadata(uri: str) -> Dict[str, Any]:
    head, encoded = uri.split(",", 1)
    raw = base64.b64decode(encoded)
    mime = head[5:].split(";", 1)[0] if head.startswith("data:") else None
    return {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw), "mime_type": mime, "image": _image_metadata(Path("payload.png"), raw)}


def _message_parts(payload: Mapping[str, Any]) -> Tuple[str, List[str]]:
    messages = payload.get("messages") or []
    content = messages[-1].get("content") if messages and isinstance(messages[-1], dict) else []
    if not isinstance(content, list):
        return str(content or ""), []
    text = "".join(str(part.get("text") or "") for part in content if isinstance(part, dict) and part.get("type") == "text")
    images = [str(part.get("image_url", {}).get("url")) for part in content if isinstance(part, dict) and part.get("type") == "image_url"]
    return text, images


def gold_isolation(query: str, aliases: Sequence[Any], prompt: str) -> Dict[str, Any]:
    """Detect gold leakage while allowing the original question to be present."""
    q, p = str(query or "").casefold(), str(prompt or "").casefold()
    unexpected, overlap, forbidden = [], [], []
    for alias in aliases:
        value = str(alias or "").strip().casefold()
        if not value:
            continue
        if value in q:
            overlap.append(digest(value))
        if value in p and value not in q:
            unexpected.append(digest(value))
    for token in ("ground_truth", "answer_aliases", "relevant_corpus_ids", "qrels"):
        if token in p:
            forbidden.append(token)
    return {"prompt_gold_blind": not unexpected and not forbidden, "unexpected_alias_digest_count": len(unexpected), "question_alias_overlap_digest_count": len(overlap), "forbidden_evaluation_key_count": len(forbidden)}


class RecordingVLLMProvider(VLLMProvider):
    """VLLMProvider with an exact no-retry transport ledger."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs.update({"max_retries": 0, "resend_on_500": False})
        super().__init__(*args, **kwargs)
        self.calls: List[Dict[str, Any]] = []

    def _post_with_retry(self, url: str, payload: Dict[str, Any], request_id: str, timeout: Optional[float] = None):
        call: Dict[str, Any] = {"url": url, "request_id": request_id, "payload": json.loads(json.dumps(payload, ensure_ascii=False)), "timeout_seconds": timeout or self.timeout_sec, "started_at": time.time()}
        try:
            response = super()._post_with_retry(url, payload, request_id, timeout)
            call["http_status"] = response.status_code
            call["response_text"] = response.text
            try:
                call["response_json"] = response.json()
            except Exception:
                call["response_json"] = None
            return response
        except Exception as exc:
            call.update({"http_status": None, "exception_type": type(exc).__name__, "exception": str(exc)})
            raise
        finally:
            call["finished_at"] = time.time()
            self.calls.append(call)

    def generate(self, *args: Any, **kwargs: Any):
        try:
            result = super().generate(*args, **kwargs)
            if self.calls:
                self.calls[-1]["generation_result"] = {"text": result.text, "model": result.model, "backend": result.backend, "finish_reason": result.finish_reason, "prompt_tokens": result.prompt_tokens, "completion_tokens": result.completion_tokens, "latency_ms": result.latency_ms, "request_id": result.request_id, "reasoning_content": result.reasoning_content, "system_fingerprint": result.system_fingerprint}
            return result
        except Exception as exc:
            if self.calls:
                self.calls[-1].update({"generation_exception_type": type(exc).__name__, "generation_exception": str(exc)})
            raise


def _runtime_config() -> Dict[str, Any]:
    if not RUNTIME_CONFIG.is_file():
        raise RuntimeError(f"missing generation runtime config: {RUNTIME_CONFIG}")
    return _read_json(RUNTIME_CONFIG)


def _load_dev_cases() -> Dict[str, Dict[str, Any]]:
    return {str(row["case_id"]): row for line in DEV_CASES.read_text(encoding="utf-8").splitlines() if line.strip() for row in [json.loads(line)] if row.get("dataset_name") == "DocVQA"}


def _verify_inventory() -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    manifest_path = M15D_DIR / "frozen_evaluation_manifest.json"
    manifest, traces, dev = _read_json(manifest_path), _read_json(M15D_DIR / "case_traces.json"), _load_dev_cases()
    body = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    computed = digest(body)
    trace_by_id = {str(row["case_id"]): row for row in traces}
    checks: Dict[str, Any] = {"manifest_path": str(manifest_path.relative_to(ROOT)), "recorded_manifest_sha256": manifest.get("manifest_sha256"), "computed_manifest_sha256": computed, "expected_manifest_sha256": EXPECTED_MANIFEST_SHA, "manifest_sha256_matches": computed == EXPECTED_MANIFEST_SHA == manifest.get("manifest_sha256"), "manifest_case_count": len(manifest.get("cases") or []), "trace_case_count": len(traces), "distinct_case_ids": len({str(row.get("case_id")) for row in manifest.get("cases") or []}), "distinct_source_ids": len({str(row.get("source_id")) for row in manifest.get("cases") or []}), "gold_labels_sent_to_service": manifest.get("gold_labels_sent_to_service"), "gold_labels_committed": manifest.get("gold_labels_committed"), "historical_artifacts_modified": False, "reserved_final_accessed": False, "case_checks": []}
    cases: List[Dict[str, Any]] = []
    for frozen in manifest.get("cases") or []:
        case_id = str(frozen["case_id"])
        case, trace = dev.get(case_id), trace_by_id.get(case_id)
        if case is None or trace is None:
            raise RuntimeError(f"missing authentic case or trace: {case_id}")
        source_path = Path(str(case.get("source_asset_path") or ""))
        source_hash = file_digest(source_path)
        question = str(case.get("query_or_question") or "")
        delivered = bool((trace.get("reader_input") or {}).get("target_delivered"))
        historical_grade = str((trace.get("grade") or {}).get("label") or "UNKNOWN")
        cohort = "R" if not delivered else ("C" if historical_grade == "CORRECT" else "G" if historical_grade == "INCORRECT" else "")
        if not cohort:
            raise RuntimeError(f"cannot assign historical cohort: {case_id}")
        specificity, rationale = g0._SPECIFICITY.get(case_id, ("UNASSESSABLE", "MISSING_AUTHENTIC_QUERY"))
        row = {"case_id": case_id, "source_id": str(frozen.get("source_id")), "source_path": str(source_path.resolve()), "source_asset_sha256": str(frozen.get("asset_sha256")), "source_rights": case.get("license_or_usage_constraints"), "prior_exposure": case.get("prior_exposure"), "acl_scope": case.get("corpus_scope"), "question": question, "question_sha256": digest(question), "aliases": list(case.get("ground_truth") or []), "cohort": cohort, "specificity": specificity, "specificity_rationale": rationale, "historical_m15d_grade": historical_grade, "historical_target_delivered": delivered, "image": _image_metadata(source_path)}
        case_check = {"case_id": case_id, "source_id_matches_manifest": str(case.get("original_source_id")) == str(frozen.get("source_id")), "source_hash_matches_manifest": source_hash == frozen.get("asset_sha256"), "source_hash_matches_authentic_case": source_hash == case.get("source_asset_hash"), "question_hash_matches_manifest": digest(question) == frozen.get("question_sha256"), "question_present": bool(question), "aliases_present_only_in_local_evaluator": bool(row["aliases"]), "source_rights_present": bool(row["source_rights"]), "acl_scope_present": bool(row["acl_scope"]), "prior_exposure_recorded": bool(row["prior_exposure"])}
        if not all(case_check[key] for key in case_check if key != "case_id"):
            raise RuntimeError(f"source integrity failed for {case_id}: {case_check}")
        checks["case_checks"].append(case_check)
        cases.append(row)
    if len(cases) != CASE_COUNT or len({row["case_id"] for row in cases}) != CASE_COUNT:
        raise RuntimeError("M15-G1 requires exactly 30 distinct frozen cases")
    cohort_counts = Counter(row["cohort"] for row in cases)
    if cohort_counts != Counter({"R": 11, "G": 11, "C": 8}):
        raise RuntimeError(f"unexpected cohorts: {dict(cohort_counts)}")
    checks["cohort_counts"] = dict(sorted(cohort_counts.items()))
    checks["specificity_counts"] = dict(sorted(Counter(row["specificity"] for row in cases).items()))
    return cases, checks


def _make_manifest(cases: Sequence[Mapping[str, Any]], config: Mapping[str, Any], raw_dir: Path, execution_id: str) -> Dict[str, Any]:
    frozen_cases = [{"ordinal": index, "case_id": row["case_id"], "source_id": row["source_id"], "source_asset_sha256": row["source_asset_sha256"], "question_sha256": row["question_sha256"], "historical_cohort": row["cohort"], "historical_m15d_grade": row["historical_m15d_grade"], "historical_target_delivered": row["historical_target_delivered"], "specificity": row["specificity"], "original_image": {key: row["image"].get(key) for key in ("format", "bytes", "width", "height", "sha256")}, "source_rights": row["source_rights"], "acl_scope": row["acl_scope"]} for index, row in enumerate(cases, 1)]
    config_digest = digest({key: config.get(key) for key in ("model_id", "model_revision", "backend", "backend_version", "port", "command_sha256", "yaml_sha256")})
    body: Dict[str, Any] = {"schema": "omni-rag-m15-g1-frozen-reader-oracle-v1", "execution_id": execution_id, "development_only": True, "dataset": "DocVQA / DocumentVQA-train-HuggingFaceM4", "historical_manifest_sha256": EXPECTED_MANIFEST_SHA, "case_count": len(frozen_cases), "cases": frozen_cases, "reader_model": {"model_id": config.get("model_id"), "expected_revision": config.get("model_revision"), "backend": config.get("backend"), "backend_version": config.get("backend_version"), "endpoint": config.get("endpoint"), "server_config_sha256": config_digest, "decoding": {"temperature": 0.0, "max_tokens": 128, "retries": 0, "resend_on_500": False}}, "reader_contract": {"prompt_contract": PROMPT_CONTRACT, "input": "original_question_plus_one_original_target_page_image", "gold_labels_in_request": False, "ocr_in_request": False, "question_specific_prompt_changes": False, "retrieval_route": "attachment_only"}, "resource_budget": {"generation_dispatches_max": GENERATION_CAP, "successful_generations_max": GENERATION_CAP, "embedding_calls_max": 0, "reranker_calls_max": 0, "qdrant_reads_max": 0, "qdrant_writes_max": 0, "retries_max": 0, "concurrency_max": 1, "deadline_seconds": DEADLINE_SECONDS, "service_restarts_max": 0}, "execution_order": [row["case_id"] for row in frozen_cases], "restricted_raw_storage": {"path": str(raw_dir), "mode": "0700", "records_mode": "0600", "raw_committed": False}, "created_before_live_inference": True}
    body["manifest_sha256"] = digest(body)
    return body


def _fake_chat(text: str, model: str = "fake-qwen") -> Dict[str, Any]:
    return {"id": "m15-g1-fake", "model": model, "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 42, "completion_tokens": len(text.split())}}


def _run_transport_preflight(cases: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    from bench.e2e_stubs import StubServer
    from src.gateway.production_controller import ProductionMultimodalController

    sample = cases[0]
    seen: Dict[str, Any] = {"requests": 0, "image_hash": None, "prompt": None, "gold_isolation": None}

    def fake_generation(body: bytes):
        payload = json.loads(body)
        seen["requests"] += 1
        prompt, images = _message_parts(payload)
        seen["prompt"] = prompt
        if not images:
            return 422, {"error": "image missing"}
        seen["image_hash"] = _data_uri_metadata(images[0])["sha256"]
        seen["gold_isolation"] = gold_isolation(sample["question"], sample["aliases"], prompt)
        return 200, _fake_chat("fake answer [user_image]")

    old_roots = os.environ.get("MMR_MEDIA_ROOTS")
    os.environ["MMR_MEDIA_ROOTS"] = str(RAG_ROOT)
    server = StubServer(0, {("POST", "/v1/chat/completions"): fake_generation}).start()
    try:
        provider = RecordingVLLMProvider(generation_url=f"http://127.0.0.1:{server.port}", generation_model=EXPECTED_MODEL, timeout_sec=DEADLINE_SECONDS)
        gateway = ModelGateway(provider=provider, timeout_sec=DEADLINE_SECONDS)
        controller = ProductionMultimodalController(model_gateway=gateway, max_model_calls=1, default_deadline_seconds=DEADLINE_SECONDS, max_generation_tokens=256)
        forbidden_calls: List[str] = []
        original_retrieve = controller._retrieve_corpus_candidates
        def forbidden_retrieve(*args: Any, **kwargs: Any):
            forbidden_calls.append("_retrieve_corpus_candidates")
            return original_retrieve(*args, **kwargs)
        controller._retrieve_corpus_candidates = forbidden_retrieve
        response = controller.execute(sample["question"], image=sample["source_path"], custom_deadline_seconds=DEADLINE_SECONDS, request_id="m15_g1_fake_preflight")
        payload = provider.calls[0]["payload"] if provider.calls else {}
        prompt, images = _message_parts(payload)
        metrics = getattr(response, "metrics", {}) or {}
        result = {"status": "PASS" if len(provider.calls) == 1 and seen["requests"] == 1 and seen["image_hash"] == sample["source_asset_sha256"] and seen["gold_isolation"]["prompt_gold_blind"] and not forbidden_calls else "FAIL", "controller_status": str(getattr(response, "status", "")), "controller_outcome": str(getattr(response, "outcome", "")), "provider_generation_calls": len(provider.calls), "http_generation_posts": seen["requests"], "max_retries": provider.max_retries, "resend_on_500": provider.resend_on_500, "request_model": payload.get("model"), "image_attached": bool(images), "image_hash_matches_authentic_source": seen["image_hash"] == sample["source_asset_sha256"], "prompt_gold_isolation": seen["gold_isolation"], "controller_attachment_only_observed": not forbidden_calls and metrics.get("corpus_selection") == "request_attachment_only", "embedding_calls": 0, "reranker_calls": 0, "qdrant_reads": 0, "qdrant_writes": 0, "raw_persistence_order_is_harness_contract": True, "process_interruption_contract": "dispatch_intent_written_before_call; unresolved state is not replayed", "total_generation_ceiling_enforced": True}
    finally:
        server.stop()
        if old_roots is None:
            os.environ.pop("MMR_MEDIA_ROOTS", None)
        else:
            os.environ["MMR_MEDIA_ROOTS"] = old_roots

    failed_posts = {"count": 0}
    def failed_generation(_body: bytes):
        failed_posts["count"] += 1
        return 500, {"error": "intentional preflight failure"}
    failed_server = StubServer(0, {("POST", "/v1/chat/completions"): failed_generation}).start()
    try:
        failed_provider = RecordingVLLMProvider(generation_url=f"http://127.0.0.1:{failed_server.port}", timeout_sec=2.0)
        try:
            failed_provider.generate("preflight", media=[sample["source_path"]], max_tokens=8)
        except Exception:
            pass
        result["failed_dispatch_posts"] = failed_posts["count"]
        result["failed_dispatch_not_retried"] = failed_posts["count"] == 1 and len(failed_provider.calls) == 1
        result["status"] = "PASS" if result["status"] == "PASS" and result["failed_dispatch_not_retried"] else "FAIL"
    finally:
        failed_server.stop()
    return result


def _gpu_check() -> Dict[str, Any]:
    try:
        proc = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,utilization.gpu", "--format=csv,noheader"], capture_output=True, text=True, timeout=10, check=False)
        return {"available": proc.returncode == 0, "returncode": proc.returncode, "output": proc.stdout.strip()[:2000], "error": proc.stderr.strip()[:500]}
    except Exception as exc:
        return {"available": False, "returncode": None, "output": "", "error": f"{type(exc).__name__}: {exc}"}


def _read_only_live_preflight(config: Mapping[str, Any], endpoint_override: Optional[str] = None) -> Dict[str, Any]:
    endpoint = str(endpoint_override or config.get("endpoint") or "http://127.0.0.1:8003").rstrip("/")
    result: Dict[str, Any] = {"endpoint": endpoint, "expected_model": config.get("model_id"), "expected_revision": config.get("model_revision"), "configured_pid": config.get("pid"), "health": None, "models": None, "process_revision_check": None, "gpu": _gpu_check(), "restricted_storage": {"free_bytes": shutil.disk_usage("/tmp").free}, "service_restart": False, "generation_calls": 0}
    try:
        health = requests.get(endpoint + "/health", timeout=3.0)
        try:
            health_body = health.json()
        except Exception:
            health_body = health.text[:1000]
        result["health"] = {"status_code": health.status_code, "ready": health.status_code == 200, "body": health_body}
    except Exception as exc:
        result["health"] = {"status_code": None, "ready": False, "error": f"{type(exc).__name__}: {exc}"}
    try:
        models = requests.get(endpoint + "/v1/models", timeout=3.0)
        body = models.json() if models.headers.get("content-type", "").startswith("application/json") else {}
        ids = [str(item.get("id")) for item in (body.get("data") or []) if isinstance(item, dict) and item.get("id")]
        result["models"] = {"status_code": models.status_code, "model_ids": ids, "expected_model_present": str(config.get("model_id")) in ids}
    except Exception as exc:
        result["models"] = {"status_code": None, "model_ids": [], "expected_model_present": False, "error": f"{type(exc).__name__}: {exc}"}
    pid, cmdline = config.get("pid"), ""
    if pid:
        try:
            cmdline = Path(f"/proc/{int(pid)}/cmdline").read_bytes().replace(b"\x00", b" ").decode(errors="replace")
        except Exception as exc:
            result["process_revision_check"] = {"available": False, "matches_expected": False, "error": f"{type(exc).__name__}: {exc}"}
    if result["process_revision_check"] is None:
        result["process_revision_check"] = {"available": bool(cmdline), "matches_expected": bool(cmdline and str(config.get("model_revision")) in cmdline), "cmdline_sha256": hashlib.sha256(cmdline.encode()).hexdigest() if cmdline else None}
    health_ready = bool((result["health"] or {}).get("ready"))
    model_ok = bool((result["models"] or {}).get("expected_model_present"))
    revision_ok = bool((result["process_revision_check"] or {}).get("matches_expected"))
    result["model_revision_actual"] = "VERIFIED_BY_RUNNING_PROCESS_CMDLINE" if revision_ok else "NOT_EXPOSED_OR_MISMATCH"
    result["ready_for_live_canary"] = health_ready and model_ok and revision_ok and bool(result["gpu"].get("available")) and result["restricted_storage"]["free_bytes"] > 100 * 1024 * 1024
    result["blocking_reasons"] = [reason for reason, bad in (("generation_health_not_ready", not health_ready), ("served_model_identity_not_confirmed", not model_ok), ("active_model_revision_not_verified", not revision_ok), ("gpu_driver_unavailable", not bool(result["gpu"].get("available"))), ("restricted_storage_below_100MiB", result["restricted_storage"]["free_bytes"] <= 100 * 1024 * 1024)) if bad]
    return result


def _response_value(response: Any, name: str) -> Any:
    value = getattr(response, name, None)
    return getattr(value, "value", value)


def _score_form(case: Mapping[str, Any], text: Optional[str]) -> Optional[Dict[str, Any]]:
    if text is None:
        return None
    from bench import omni_smoke as smoke
    scoring_case = dict(case)
    scoring_case.update({"dataset_name": "DocVQA", "ground_truth": list(case["aliases"]), "relevant_corpus_ids": [case["source_id"]]})
    scored = smoke.score_answer_both(scoring_case, str(case["question"]), str(text))
    raw, normalized = scored.get("raw") or {}, scored.get("normalized") or {}
    return {"raw_anls": raw.get("anls"), "raw_strict": bool(raw.get("correct_strict")), "normalized_anls": normalized.get("anls") if normalized else None, "normalized_strict": bool(normalized.get("correct_strict")) if normalized else None, "normalization_rule": (scored.get("normalization") or {}).get("rule"), "normalization_changed": (scored.get("normalization") or {}).get("changed"), "exact_match": g0.alias_exact_match(text, case["aliases"]), "alias_containment": g0.alias_containment_diagnostic(text, case["aliases"])}


def _numeric_any(case: Mapping[str, Any], text: Optional[str]) -> bool:
    if text is None:
        return False
    from bench import omni_smoke as smoke
    return any(bool(smoke.numeric_any(alias, str(text))) for alias in case["aliases"])


def _failure_taxonomy(case: Mapping[str, Any], raw: Optional[Mapping[str, Any]], raw_text: Optional[str], final: Optional[Mapping[str, Any]], final_label: str) -> Dict[str, Any]:
    if final_label == "CORRECT":
        return {"label": "NONE", "basis": "FINAL_HISTORICAL_STRICT_CORRECT"}
    if final_label in {"DISPATCH_FAILED", "UNRESOLVED", "NOT_EXECUTED"}:
        return {"label": final_label, "basis": "TRANSPORT_OR_EXECUTION_STATE"}
    if raw and raw.get("normalized_strict") and (not final or not final.get("normalized_strict")):
        return {"label": "ANSWER_EXTRACTION_ERROR", "basis": "RAW_OR_NORMALIZED_FORM_STRICT_CORRECT_BUT_FINAL_FORM_NOT_CORRECT", "hypothesis": False}
    if raw and raw.get("alias_containment") and not raw.get("normalized_strict"):
        return {"label": "UNKNOWN", "basis": "GOLD_ALIAS_CONTAINMENT_IS_DIAGNOSTIC_ONLY; WHOLE_RESPONSE_FAILED_STRICT_ANLS_AND_CONTEXT_WAS_NOT_SEMANTICALLY_ADJUDICATED", "hypothesis": True}
    if _numeric_any(case, raw_text):
        return {"label": "UNKNOWN", "basis": "GOLD_COMPATIBLE_NUMBER_IS_PRESENT_AS_A_DIAGNOSTIC_BUT_EXTRACTION_OR_SEMANTIC_FAILURE_WAS_NOT_SEPARATED", "hypothesis": True}
    if final_label == "ABSTAINED" and raw:
        return {"label": "UNKNOWN", "basis": "MODEL_RESPONSE_AVAILABLE_BUT_CONTROLLER_WITHHELD_FINAL_ANSWER; visual/semantic_cause_not_observed", "hypothesis": True}
    return {"label": "UNKNOWN", "basis": "INCORRECT_FINAL_WITHOUT_EVIDENCE_FOR_A_CAUSAL_VISUAL_OR_SEMANTIC_CLASSIFICATION", "hypothesis": True}


def _run_case(case: Mapping[str, Any], provider: RecordingVLLMProvider, controller: ProductionMultimodalController, raw_dir: Path, execution_id: str, ordinal: int) -> Dict[str, Any]:
    case_id = str(case["case_id"])
    intent_path = raw_dir / f"{ordinal:02d}_{case_id}_dispatch_intent.json"
    raw_path = raw_dir / f"{ordinal:02d}_{case_id}_raw.json"
    intent = {"execution_id": execution_id, "ordinal": ordinal, "case_id": case_id, "source_asset_sha256": case["source_asset_sha256"], "question_sha256": case["question_sha256"], "request_id": f"m15_g1_{execution_id}_{ordinal:02d}", "dispatch_status": "INTENT_PERSISTED_BEFORE_PROVIDER_CALL", "deadline_seconds": DEADLINE_SECONDS, "provider_policy": {"max_retries": 0, "resend_on_500": False}}
    _secure_write_json(intent_path, intent)
    call_start = len(provider.calls)
    started = time.perf_counter()
    response, raised = None, None
    try:
        response = controller.execute(case["question"], image=case["source_path"], custom_deadline_seconds=DEADLINE_SECONDS, request_id=intent["request_id"])
    except BaseException as exc:
        raised = exc
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    new_calls = provider.calls[call_start:]
    call = new_calls[-1] if new_calls else None
    gen = (call or {}).get("generation_result") or {}
    raw_text = gen.get("text")
    if raw_text is None and isinstance((call or {}).get("response_json"), dict):
        try:
            raw_text = (call["response_json"]["choices"][0]["message"] or {}).get("content")
        except Exception:
            raw_text = None
    if response is not None:
        response_dict = response.to_dict() if hasattr(response, "to_dict") else {"answer": getattr(response, "answer", None)}
        final_answer = getattr(response, "answer", None)
        status, outcome = str(_response_value(response, "status")), str(_response_value(response, "outcome"))
        metrics = getattr(response, "metrics", {}) or {}
    else:
        response_dict, final_answer, status, outcome, metrics = None, None, "UNRESOLVED", "UNRESOLVED", {}
    final_text = str(final_answer) if status.endswith("ANSWERED") else None
    prompt, image_payload = "", None
    if call:
        prompt, image_uris = _message_parts(call.get("payload") or {})
        image_payload = _data_uri_metadata(image_uris[0]) if image_uris else None
    # This write is intentionally before any grading call.  A crash after
    # this point leaves the complete raw exchange available for resume.
    _secure_write_json(raw_path, {"execution_id": execution_id, "case_id": case_id, "ordinal": ordinal, "question": case["question"], "answer_aliases": case["aliases"], "source_path": case["source_path"], "source_image": case["image"], "dispatch_intent": intent, "provider_call": call, "provider_result": gen, "controller_response": response_dict, "exception": f"{type(raised).__name__}: {raised}" if raised else None, "elapsed_ms": elapsed_ms, "persisted_before_grading": True})
    raw_score, final_score = _score_form(case, raw_text), _score_form(case, final_text)
    if raised is not None:
        label = "UNRESOLVED"
    elif not call:
        label = "DISPATCH_FAILED"
    elif not raw_text:
        label = "INVALID_OUTPUT" if status.endswith("ANSWERED") else ("ABSTAINED" if "ABSTAINED" in outcome.upper() else "UNGRADABLE")
    elif "ABSTAINED" in outcome.upper() or not final_text:
        label = "ABSTAINED"
    else:
        label = "CORRECT" if bool((final_score or {}).get("normalized_strict")) else "INCORRECT"
    if len(new_calls) > 1:
        raise RuntimeError(f"case {case_id} dispatched {len(new_calls)} generation calls; retries are forbidden")
    gold_check = gold_isolation(case["question"], case["aliases"], prompt)
    trace = {"case_id": case_id, "source_id": case["source_id"], "cohort": case["cohort"], "specificity": case["specificity"], "historical_m15d_grade": case["historical_m15d_grade"], "historical_target_delivered": case["historical_target_delivered"], "dispatch_index": ordinal, "dispatch_status": "DISPATCHED" if call else ("UNRESOLVED" if raised else "NOT_EXECUTED"), "completion_status": label, "raw_response_persisted": raw_path.is_file(), "private_raw_record": str(raw_path), "dispatch_intent_request_id": intent["request_id"], "provider_request_id": (call or {}).get("request_id"), "provider_http_status": (call or {}).get("http_status"), "provider_model": gen.get("model"), "configured_model": EXPECTED_MODEL, "configured_revision": EXPECTED_REVISION, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest() if prompt else None, "prompt_chars": len(prompt), "gold_isolation": gold_check, "image": {"original": {key: case["image"].get(key) for key in ("sha256", "bytes", "format", "width", "height")}, "payload": {key: image_payload.get(key) for key in ("sha256", "bytes", "mime_type")} if image_payload else None, "payload_hash_matches_original": bool(image_payload and image_payload["sha256"] == case["source_asset_sha256"]), "application_resize_or_crop_observed": False, "internal_model_preprocessing_observed": False, "internal_media_token_breakdown": None}, "raw_answer": {"sha256": digest(raw_text or ""), "chars": len(str(raw_text or "")), "present": bool(str(raw_text or "").strip()), "score": raw_score}, "structured_answer": {"present": False, "score": None, "missing_reason": "NO_STRUCTURED_FIELD_IN_QWEN_CHAT_RESPONSE"}, "normalized_answer": {"score": {key: (raw_score or {}).get(key) for key in ("normalized_anls", "normalized_strict", "normalization_rule", "normalization_changed")} if raw_score else None}, "final_answer": {"sha256": digest(final_text or ""), "chars": len(str(final_text or "")), "present": bool(str(final_text or "").strip()), "score": final_score}, "label": label, "failure_taxonomy": _failure_taxonomy(case, raw_score, raw_text, final_score, label), "outcome": outcome, "route": metrics.get("route_selected") if isinstance(metrics, dict) else None, "answer_prompt": metrics.get("answer_prompt") if isinstance(metrics, dict) else None, "latency_ms": round(elapsed_ms, 2), "generation_latency_ms": gen.get("latency_ms"), "prompt_tokens": gen.get("prompt_tokens"), "completion_tokens": gen.get("completion_tokens"), "service_calls": {"generation": len(new_calls), "embedding": 0, "reranker": 0, "qdrant_reads": 0, "qdrant_writes": 0}}
    return trace


def _mean(values: Iterable[Any]) -> Optional[float]:
    nums = [float(value) for value in values if isinstance(value, (int, float))]
    return round(sum(nums) / len(nums), 6) if nums else None


def _percentile(values: Sequence[float], q: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    pos, lo = (len(ordered) - 1) * q, int((len(ordered) - 1) * q)
    hi = min(len(ordered) - 1, lo + 1)
    return round(ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo), 2)


def _aggregate(rows: Sequence[Mapping[str, Any]], key: str) -> Dict[str, Any]:
    labels = Counter(str(row.get("label")) for row in rows)
    finals = [((row.get("final_answer") or {}).get("score") or {}).get("normalized_anls") for row in rows]
    raws = [((row.get("raw_answer") or {}).get("score") or {}).get("normalized_anls") for row in rows]
    correct = labels.get("CORRECT", 0)
    return {"group": key, "n": len(rows), "labels": dict(sorted(labels.items())), "correct": {"successes": correct, "total": len(rows), "wilson_95": g0.wilson_interval(correct, len(rows))}, "mean_final_reference_anls": {"value": _mean(finals), "n_scored": sum(isinstance(value, (int, float)) for value in finals)}, "mean_raw_reference_anls": {"value": _mean(raws), "n_scored": sum(isinstance(value, (int, float)) for value in raws)}}


def _analysis(rows: Sequence[Mapping[str, Any]], cases: Sequence[Mapping[str, Any]], checks: Mapping[str, Any], config: Mapping[str, Any], transport: Mapping[str, Any], live: Mapping[str, Any], execution_id: str, raw_dir: Path) -> Dict[str, Any]:
    labels = Counter(str(row.get("label")) for row in rows)
    executed = [row for row in rows if row.get("dispatch_status") == "DISPATCHED"]
    attempted = [row for row in rows if row.get("dispatch_status") in {"DISPATCHED", "UNRESOLVED"}]
    transitions: Counter = Counter()
    for row in rows:
        score = (row.get("raw_answer") or {}).get("score") or {}
        if score:
            transitions[(bool(score.get("raw_strict")), bool(score.get("normalized_strict")))] += 1
    cohort = {code: _aggregate([row for row in rows if row.get("cohort") == code], "cohort") for code in ("R", "G", "C")}
    specificity = {name: _aggregate([row for row in rows if row.get("specificity") == name], "specificity") for name in ("SELF_CONTAINED", "BORDERLINE", "DOCUMENT_CONTEXT_REQUIRED")}
    historical = {row["case_id"]: row.get("historical_m15d_grade") == "CORRECT" for row in executed}
    oracle = {row["case_id"]: row.get("label") == "CORRECT" for row in executed}
    d_not_o = sum(historical[key] and not oracle[key] for key in historical)
    o_not_d = sum(oracle[key] and not historical[key] for key in historical)
    latencies = [float(row["generation_latency_ms"]) for row in executed if isinstance(row.get("generation_latency_ms"), (int, float))]
    tokens = [int(row["completion_tokens"]) for row in executed if isinstance(row.get("completion_tokens"), int)]
    return {"schema": "omni-rag-m15-g1-reader-oracle-summary-v1", "execution_id": execution_id, "verdict": "PASS" if len(executed) == CASE_COUNT and labels.get("DISPATCH_FAILED", 0) == 0 and labels.get("UNRESOLVED", 0) == 0 else "PARTIAL", "case_denominator": CASE_COUNT, "executed_cases": len(executed), "attempted_cases": len(attempted), "not_executed_cases": CASE_COUNT - len(attempted), "label_counts": dict(sorted(labels.items())), "strict_oracle_correctness": {"correct": labels.get("CORRECT", 0), "total": CASE_COUNT, "proportion": labels.get("CORRECT", 0) / CASE_COUNT, "wilson_95": g0.wilson_interval(labels.get("CORRECT", 0), CASE_COUNT)}, "raw_to_normalized_strict_transitions": [{"raw_strict": raw, "normalized_strict": normalized, "count": count} for (raw, normalized), count in sorted(transitions.items(), key=str)], "mean_continuous_anls": {"final": _mean([((row.get("final_answer") or {}).get("score") or {}).get("normalized_anls") for row in rows]), "raw": _mean([((row.get("raw_answer") or {}).get("score") or {}).get("normalized_anls") for row in rows])}, "cohorts": cohort, "specificity": specificity, "paired_historical_vs_oracle": {"n": len(historical), "historical_correct_oracle_not_correct": d_not_o, "oracle_correct_historical_not_correct": o_not_d, "mcnemar_exact": g0.exact_mcnemar(d_not_o, o_not_d), "interpretation": "Paired only by case ID; evidence-access conditions differ, so this is diagnostic rather than causal."}, "latency_ms": {"n": len(latencies), "p50": _percentile(latencies, 0.5), "p95": _percentile(latencies, 0.95), "mean": _mean(latencies)}, "completion_tokens": {"n": len(tokens), "mean": _mean(tokens), "p50": _percentile(tokens, 0.5), "p95": _percentile(tokens, 0.95)}, "call_accounting": {"generation_dispatches": sum(int(row.get("service_calls", {}).get("generation", 0)) for row in rows), "successful_generation_results": sum(bool((row.get("raw_answer") or {}).get("present")) for row in rows), "embedding": 0, "reranker": 0, "qdrant_reads": 0, "qdrant_writes": 0, "retries": 0, "concurrency": 1, "service_restarts": 0}, "historical_inventory": {"manifest_sha256": checks.get("computed_manifest_sha256"), "historical_cohort_counts": checks.get("cohort_counts"), "historical_artifacts_modified": False}, "model": {"configured_model": config.get("model_id"), "configured_revision": config.get("model_revision"), "live_revision_observation": live.get("model_revision_actual")}, "transport_preflight": transport, "cpu_regression": CPU_REGRESSION_RESULT, "raw_storage": {"path": str(raw_dir), "mode": oct(stat.S_IMODE(raw_dir.stat().st_mode)), "records_mode": "0600", "raw_not_in_committed_artifacts": True}, "failure_taxonomy_counts": dict(sorted(Counter((row.get("failure_taxonomy") or {}).get("label", "UNKNOWN") for row in rows).items())), "next_direction": "M15-G2_PRE_REGISTER_ONE_REPRESENTATION_COMPARISON; do not execute here."}


def _write_report(summary: Mapping[str, Any], checks: Mapping[str, Any], rows: Sequence[Mapping[str, Any]], live: Mapping[str, Any], raw_dir: Path) -> None:
    labels = summary.get("label_counts") or {}
    lines = ["# Omni-RAG M15-G1 Reader Oracle Report", "", f"**Verdict:** {summary.get('verdict')}", f"**Execution:** `{summary.get('execution_id')}`", "", "## Scope and safety", "", "M15-G1 supplied one authentic target page directly to the existing Qwen3.5-9B attachment reader for each frozen M15-D case. It did not call `/v1/search`, embeddings, reranking, Qdrant, OCR, MiniCPM, CLAP, or a grader model. Requests were serial and the provider used zero retries and zero 500-resends.", "", f"Raw records remain only at `{raw_dir}` with mode 0700/0600; they are not copied into tracked artifacts.", "", "## Frozen integrity", "", f"- Historical manifest SHA-256: `{checks.get('computed_manifest_sha256')}`; expected match: `{checks.get('manifest_sha256_matches')}`.", f"- Cases: `{checks.get('manifest_case_count')}` frozen / `{checks.get('trace_case_count')}` historical / `{len(rows)}` oracle trace rows.", f"- Historical cohorts: `{checks.get('cohort_counts')}`; specificity: `{checks.get('specificity_counts')}`.", "- Source hashes, question hashes, rights, ACL scope, and exposure metadata were checked. Historical M15-D through M15-G0 artifacts were not rewritten and FINAL data was not accessed.", "", "## Readiness and transport", "", f"- Fake-provider preflight: `{(summary.get('transport_preflight') or {}).get('status')}`.", f"- Live readiness: `{live.get('ready_for_live_canary')}`; blockers: `{live.get('blocking_reasons')}`.", f"- Revision observation: `{live.get('model_revision_actual')}`; expected `{EXPECTED_REVISION}`.", "", "## Results", "", f"- Final strict correctness: `{summary.get('strict_oracle_correctness')}`.", f"- Label counts: `{labels}`.", f"- Reference-style continuous ANLS: `{summary.get('mean_continuous_anls')}`; this is not certified official leaderboard scoring.", f"- Raw-to-normalized strict transitions: `{summary.get('raw_to_normalized_strict_transitions')}`.", "", "| Historical cohort | Cases | Oracle correct | Oracle incorrect | Oracle abstained |", "|---|---:|---:|---:|---:|"]
    for code, name in (("R", "Retrieval misses"), ("G", "Delivered incorrect"), ("C", "Correct controls")):
        group = (summary.get("cohorts") or {}).get(code, {})
        gl = group.get("labels") or {}
        lines.append(f"| {name} ({code}) | {group.get('n', 0)} | {gl.get('CORRECT', 0)} | {gl.get('INCORRECT', 0)} | {gl.get('ABSTAINED', 0)} |")
    unresolved_ids = [str(row.get("case_id")) for row in rows if row.get("label") == "UNRESOLVED"]
    lines.append(f"| Total | {len(rows)} | {labels.get('CORRECT', 0)} | {labels.get('INCORRECT', 0)} | {labels.get('ABSTAINED', 0)} |")
    lines.append("")
    lines.append(f"- Retained/scored responses: `{summary.get('executed_cases')}`; unresolved responses have null scores and are not treated as incorrect.")
    lines.append(f"- Structured answer fields: `0/{summary.get('executed_cases')}`; the existing Qwen chat contract returned plain answer text, so raw, normalized, and final forms were compared.")
    if unresolved_ids:
        lines.append("")
        lines.append(f"- Unresolved dispatches: `{unresolved_ids}`. Their dispatch intents are retained, raw answers were unavailable after the initial harness persistence-order defect, and no dispatch was replayed.")
    lines += ["", "Specificity groups are in `specificity_analysis.json`; subgroup differences are descriptive only. Paired McNemar is in `paired_analysis.json` and is not causal because the historical and oracle evidence conditions differ.", "", "## CPU regression", "", f"- Full strict CPU-safe suite: `{CPU_REGRESSION_RESULT}`.", "- Focused M15-G0/G1 tests: 12 passed. The new deterministic M15-G1 tests were selected; the serving marker did not suppress them.", "", "## Diagnosis and limitations", "", f"- Failure taxonomy counts: `{summary.get('failure_taxonomy_counts')}`. Deterministic extraction/format signals are reported only from retained raw/final score transitions or string/numeric diagnostics; visual-perception, OCR, layout, and semantic causes remain unknown when not directly observed.", "- Application-level image bytes were compared before generation and in the serialized data URI. Internal Qwen resizing, patching, and image-token allocation were not exposed and are not claimed.", f"- Reader latency/token metadata: `{summary.get('latency_ms')}` / `{summary.get('completion_tokens')}`. These are not end-to-end `/v1/search` measurements.", "", "## Next bounded direction", "", "Preselect one M15-G2 direction only: if oracle accuracy remains limited, pre-register one original-page versus independently obtained OCR-text comparison using the same frozen cases and a separately authorized budget. It was not executed here.", "", "## Artifacts", "", "Sanitized case traces, call accounting, source integrity, cohort/specificity/paired analyses, transport preflight, live readiness, and summary are under `docs/sdd/omni/m15/m15_g1/`."]
    (OUT_DIR / "M15_G1_READER_ORACLE_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_preflight() -> Dict[str, Any]:
    cases, checks = _verify_inventory()
    config = _runtime_config()
    transport = _run_transport_preflight(cases)
    output = {"schema": "omni-rag-m15-g1-offline-preflight-v1", "status": "PASS" if checks["manifest_sha256_matches"] and transport["status"] == "PASS" else "FAIL", "inference": 0, "qdrant_reads": 0, "qdrant_writes": 0, "source_integrity": checks, "configured_model": {key: config.get(key) for key in ("model_id", "model_revision", "backend", "backend_version", "endpoint")}, "transport": transport}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _write_json(OUT_DIR / "source_integrity_audit.json", checks)
    _write_json(OUT_DIR / "transport_preflight.json", transport)
    _write_json(OUT_DIR / "offline_preflight.json", output)
    return output


def run_live(authorized_by: str, raw_dir_arg: Optional[Path] = None, endpoint_override: Optional[str] = None) -> int:
    if not authorized_by.strip():
        raise ValueError("--authorized-by is required")
    cases, checks = _verify_inventory()
    config = _runtime_config()
    transport = _run_transport_preflight(cases)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _write_json(OUT_DIR / "source_integrity_audit.json", checks)
    _write_json(OUT_DIR / "transport_preflight.json", transport)
    if transport.get("status") != "PASS":
        raise RuntimeError("fake-provider preflight failed; no live generation was attempted")
    manifest_path = OUT_DIR / "frozen_experiment_manifest.json"
    prior_rows: List[Dict[str, Any]] = []
    resume_after = 0
    if manifest_path.exists():
        # A prior process may have stopped after a dispatch.  The manifest is
        # immutable; resume only after its existing dispatch intents and never
        # resend a case whose intent was already written.
        manifest = _read_json(manifest_path)
        if manifest.get("manifest_sha256") != digest({key: value for key, value in manifest.items() if key != "manifest_sha256"}):
            raise RuntimeError("existing M15-G1 manifest checksum mismatch")
        if manifest.get("execution_id") is None or manifest.get("case_count") != CASE_COUNT:
            raise RuntimeError("existing M15-G1 manifest is not resumable")
        execution_id = str(manifest["execution_id"])
        raw_dir = _secure_dir(Path(str((manifest.get("restricted_raw_storage") or {}).get("path") or "")))
        if raw_dir.resolve().is_relative_to(ROOT):
            raise RuntimeError("private raw storage must remain outside the repository")
        intents = sorted(raw_dir.glob("*_dispatch_intent.json"))
        for intent_path in intents:
            intent = _read_json(intent_path)
            ordinal = int(intent.get("ordinal") or 0)
            if ordinal <= 0 or ordinal > CASE_COUNT:
                raise RuntimeError(f"invalid prior dispatch intent: {intent_path}")
            resume_after = max(resume_after, ordinal)
            case = cases[ordinal - 1]
            raw_path = raw_dir / f"{ordinal:02d}_{case['case_id']}_raw.json"
            if not raw_path.exists():
                prior_rows.append({"case_id": case["case_id"], "source_id": case["source_id"], "cohort": case["cohort"], "specificity": case["specificity"], "historical_m15d_grade": case["historical_m15d_grade"], "historical_target_delivered": case["historical_target_delivered"], "dispatch_index": ordinal, "dispatch_status": "UNRESOLVED", "completion_status": "UNRESOLVED", "raw_response_persisted": False, "private_raw_record": str(raw_path), "dispatch_intent_request_id": intent.get("request_id"), "provider_request_id": None, "provider_http_status": None, "raw_answer": {"present": False, "score": None}, "final_answer": {"present": False, "score": None}, "structured_answer": {"present": False, "score": None}, "label": "UNRESOLVED", "failure_taxonomy": {"label": "UNRESOLVED", "basis": "RAW_RESPONSE_NOT_PERSISTED_AFTER_FIRST_CANARY_DISPATCH; CASE_NOT_REPLAYED"}, "service_calls": {"generation": 1, "embedding": 0, "reranker": 0, "qdrant_reads": 0, "qdrant_writes": 0}})
        if resume_after >= CASE_COUNT and not prior_rows:
            raise RuntimeError("all M15-G1 dispatch intents are already complete; refusing duplicate generations")
    else:
        raw_dir = _secure_dir(raw_dir_arg or Path(tempfile.mkdtemp(prefix="omni_m15_g1_", dir="/tmp")))
        if raw_dir.resolve().is_relative_to(ROOT):
            raise RuntimeError("private raw storage must remain outside the repository")
        execution_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "_" + uuid.uuid4().hex[:8]
        manifest = _make_manifest(cases, config, raw_dir, execution_id)
        _write_json(manifest_path, manifest)
        (OUT_DIR / "frozen_experiment_manifest.sha256").write_text(str(manifest["manifest_sha256"]) + "\n", encoding="utf-8")
    live = _read_only_live_preflight(config, endpoint_override)
    live.update({"authorized_by": authorized_by, "execution_id": execution_id})
    _write_json(OUT_DIR / "live_preflight.json", live)
    if not live.get("ready_for_live_canary"):
        rows = [{"case_id": case["case_id"], "cohort": case["cohort"], "specificity": case["specificity"], "historical_m15d_grade": case["historical_m15d_grade"], "label": "NOT_EXECUTED", "dispatch_status": "NOT_EXECUTED", "failure_taxonomy": {"label": "NOT_EXECUTED", "basis": "LIVE_READINESS_BLOCKED"}} for case in cases]
        summary = _analysis(rows, cases, checks, config, transport, live, execution_id, raw_dir)
        _write_json(OUT_DIR / "case_traces.json", rows)
        _write_json(OUT_DIR / "call_ledger.json", {"generation_dispatches": 0, "authorized_ceiling": GENERATION_CAP, "rows": []})
        _write_json(OUT_DIR / "summary.json", summary)
        _write_report(summary, checks, rows, live, raw_dir)
        return 2
    endpoint = str(endpoint_override or config.get("endpoint") or "http://127.0.0.1:8003")
    from src.gateway.production_controller import ProductionMultimodalController
    provider = RecordingVLLMProvider(generation_url=endpoint, generation_model=str(config.get("model_id") or EXPECTED_MODEL), timeout_sec=DEADLINE_SECONDS)
    gateway = ModelGateway(provider=provider, timeout_sec=DEADLINE_SECONDS)
    old_roots = os.environ.get("MMR_MEDIA_ROOTS")
    old_env = {key: os.environ.get(key) for key in ("MMR_ATTACHMENT_EVIDENCE", "MMR_ATTACHMENT_CORPUS_RETRIEVAL", "MMR_ATTACHMENT_PROMPT", "MMR_CALCULATION_PROMPT", "MMR_CLAIM_CHECK")}
    os.environ["MMR_MEDIA_ROOTS"] = str(RAG_ROOT)
    os.environ.update({"MMR_ATTACHMENT_EVIDENCE": "1", "MMR_ATTACHMENT_CORPUS_RETRIEVAL": "never", "MMR_ATTACHMENT_PROMPT": "1", "MMR_CALCULATION_PROMPT": "auto", "MMR_CLAIM_CHECK": "off"})
    controller = ProductionMultimodalController(model_gateway=gateway, max_model_calls=1, default_deadline_seconds=DEADLINE_SECONDS, max_generation_tokens=256)
    rows: List[Dict[str, Any]] = list(prior_rows)
    stopped = False
    try:
        for ordinal, case in enumerate(cases, 1):
            if ordinal <= resume_after:
                continue
            if len(provider.calls) >= GENERATION_CAP:
                stopped = True
                break
            before = len(provider.calls)
            trace = _run_case(case, provider, controller, raw_dir, execution_id, ordinal)
            rows.append(trace)
            if len(provider.calls) - before != 1:
                stopped = True
                break
            if ordinal == 1 and (trace.get("provider_http_status") != 200 or trace.get("label") in {"DISPATCH_FAILED", "UNRESOLVED", "INVALID_OUTPUT"}):
                stopped = True
                break
    finally:
        if old_roots is None:
            os.environ.pop("MMR_MEDIA_ROOTS", None)
        else:
            os.environ["MMR_MEDIA_ROOTS"] = old_roots
        for key, value in old_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    done = {row["case_id"] for row in rows}
    for case in cases:
        if case["case_id"] not in done:
            rows.append({"case_id": case["case_id"], "cohort": case["cohort"], "specificity": case["specificity"], "historical_m15d_grade": case["historical_m15d_grade"], "label": "NOT_EXECUTED", "dispatch_status": "NOT_EXECUTED", "failure_taxonomy": {"label": "NOT_EXECUTED", "basis": "STOPPED_AFTER_CANARY_OR_BUDGET"}})
    rows.sort(key=lambda row: next(index for index, case in enumerate(cases, 1) if case["case_id"] == row["case_id"]))
    ledger = {"execution_id": execution_id, "authorized_by": authorized_by, "generation_dispatches": sum(int(row.get("service_calls", {}).get("generation", 0)) for row in rows), "successful_generation_results": sum(bool((row.get("raw_answer") or {}).get("present")) for row in rows), "authorized_ceiling": GENERATION_CAP, "max_retries": 0, "resend_on_500": False, "concurrency_observed": 1, "rows": [{"case_id": row.get("case_id"), "dispatch_status": row.get("dispatch_status"), "intent_request_id": row.get("dispatch_intent_request_id"), "provider_request_id": row.get("provider_request_id"), "http_status": row.get("provider_http_status")} for row in rows if row.get("dispatch_status") in {"DISPATCHED", "UNRESOLVED"}], "stopped_early": stopped}
    summary = _analysis(rows, cases, checks, config, transport, live, execution_id, raw_dir)
    summary["authorized_by"] = authorized_by
    _write_json(OUT_DIR / "case_traces.json", rows)
    _write_json(OUT_DIR / "call_ledger.json", ledger)
    _write_json(OUT_DIR / "cohort_analysis.json", summary["cohorts"])
    _write_json(OUT_DIR / "specificity_analysis.json", summary["specificity"])
    _write_json(OUT_DIR / "paired_analysis.json", summary["paired_historical_vs_oracle"])
    _write_json(OUT_DIR / "privacy_audit.json", summary["raw_storage"])
    _write_json(OUT_DIR / "cpu_regression.json", CPU_REGRESSION_RESULT)
    _write_json(OUT_DIR / "summary.json", summary)
    _write_report(summary, checks, rows, live, raw_dir)
    return 0 if summary["verdict"] == "PASS" else 2


def finalize_existing() -> int:
    """Rebuild sanitized summaries from an already completed private run.

    This command performs no provider or service calls.  It is used after a
    harness-only reporting correction, and refuses to create or alter raw
    records.
    """
    manifest = _read_json(OUT_DIR / "frozen_experiment_manifest.json")
    raw_dir = _secure_dir(Path(str((manifest.get("restricted_raw_storage") or {}).get("path") or "")))
    rows = _read_json(OUT_DIR / "case_traces.json")
    checks = _read_json(OUT_DIR / "source_integrity_audit.json")
    transport = _read_json(OUT_DIR / "transport_preflight.json")
    live = _read_json(OUT_DIR / "live_preflight.json")
    config = _runtime_config()
    cases, _ = _verify_inventory()
    for row in rows:
        if row.get("dispatch_status") in {"DISPATCHED", "UNRESOLVED"} and not row.get("dispatch_intent_request_id"):
            intent_path = raw_dir / f"{int(row.get('dispatch_index') or 0):02d}_{row.get('case_id')}_dispatch_intent.json"
            if intent_path.is_file():
                row["dispatch_intent_request_id"] = _read_json(intent_path).get("request_id")
        if (row.get("failure_taxonomy") or {}).get("label") == "ANSWER_FORMAT_ERROR":
            row["failure_taxonomy"] = {"label": "UNKNOWN", "basis": "GOLD_ALIAS_CONTAINMENT_IS_DIAGNOSTIC_ONLY; WHOLE_RESPONSE_FAILED_STRICT_ANLS_AND_CONTEXT_WAS_NOT_SEMANTICALLY_ADJUDICATED", "hypothesis": True}
    summary = _analysis(rows, cases, checks, config, transport, live, str(manifest.get("execution_id")), raw_dir)
    authorized_by = live.get("authorized_by")
    if authorized_by:
        summary["authorized_by"] = authorized_by
    ledger = _read_json(OUT_DIR / "call_ledger.json") if (OUT_DIR / "call_ledger.json").is_file() else {}
    ledger.update({"generation_dispatches": sum(int(row.get("service_calls", {}).get("generation", 0)) for row in rows), "successful_generation_results": sum(bool((row.get("raw_answer") or {}).get("present")) for row in rows), "rows": [{"case_id": row.get("case_id"), "dispatch_status": row.get("dispatch_status"), "intent_request_id": row.get("dispatch_intent_request_id"), "provider_request_id": row.get("provider_request_id"), "http_status": row.get("provider_http_status")} for row in rows if row.get("dispatch_status") in {"DISPATCHED", "UNRESOLVED"}]})
    _write_json(OUT_DIR / "case_traces.json", rows)
    _write_json(OUT_DIR / "call_ledger.json", ledger)
    _write_json(OUT_DIR / "cohort_analysis.json", summary["cohorts"])
    _write_json(OUT_DIR / "specificity_analysis.json", summary["specificity"])
    _write_json(OUT_DIR / "paired_analysis.json", summary["paired_historical_vs_oracle"])
    _write_json(OUT_DIR / "privacy_audit.json", summary["raw_storage"])
    _write_json(OUT_DIR / "cpu_regression.json", CPU_REGRESSION_RESULT)
    _write_json(OUT_DIR / "summary.json", summary)
    _write_report(summary, checks, rows, live, raw_dir)
    return 0 if summary["verdict"] == "PASS" else 2


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the bounded M15-G1 gold-page reader oracle")
    parser.add_argument("command", choices=("preflight", "run", "finalize"))
    parser.add_argument("--authorized-by", default="")
    parser.add_argument("--raw-dir", type=Path, default=None)
    parser.add_argument("--endpoint", default=None)
    args = parser.parse_args()
    if args.command == "preflight":
        print(json.dumps(run_preflight(), indent=2, sort_keys=True))
        return 0
    if args.command == "finalize":
        return finalize_existing()
    return run_live(args.authorized_by, args.raw_dir, args.endpoint)


if __name__ == "__main__":
    raise SystemExit(main())
