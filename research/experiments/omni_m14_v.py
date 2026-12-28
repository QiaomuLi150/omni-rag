"""Bounded M14-V source-unseen audio QA pilot.

The runner is intentionally separate from production wiring.  It loads the
committed VAL development manifest, extracts only its authenticated recordings
to a private temporary directory, and exercises the real ``/v1/omni/ask``
source-bound route.  The locked TEST manifest is never loaded by the live
path.

There are three model-backed pilot arms:

* native-direct: one MiniCPM-o observation, then the existing opt-in
  deterministic native-direct route; Qwen is blocked locally;
* guided Qwen: the same persisted observation replayed through the normal
  structured reader contract;
* question-only Qwen: one independent structured Qwen request containing only
  the question, with no media, evidence, source identifiers, or task label.

Every dispatch is recorded before the provider call.  The question-only arm
uses the additional checkpoint event without changing the production stage
ordering.  No retrieval, embedding, CLAP, reranker, grader, retry, or shared
index operation is permitted by this runner.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import hashlib
import json
import os
import shutil
import tempfile
import zipfile
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Optional

from research.experiments.m14_u_checkpoint import CheckpointStore, sha256_bytes
from research.experiments.omni_m14_u import (
    CaptureObserver,
    NoQwenFallbackReader,
    ReplayObserver,
    StopBeforeReader,
    _arm_result,
    _json,
    _load_observer,
    _probe,
)
from research.experiments.omni_m14_v_prepare import AQA_ARCHIVE


ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "docs/sdd/omni/m14/m14_v/development_manifest.json"
MANIFEST_SHA = Path(f"{MANIFEST}.sha256")
BASELINE = ROOT / "docs/sdd/omni/m14/m14_v/majority_baseline.json"
RAW_RUN_PREFIX = "m14_v_live_records_"

QUESTION_ONLY_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "omni_m14_v_question_only",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "status": {"type": "string", "enum": ["answered", "insufficient_evidence"]},
                "answer": {"type": ["string", "null"]},
                "explanation": {"type": ["string", "null"]},
            },
            "required": ["status", "answer", "explanation"],
        },
    },
}


def question_only_prompt(question: str) -> str:
    """Freeze the question-only input boundary in one testable helper."""
    return (
        "Answer the following question using only the question text. No audio, "
        "image, video, evidence, source metadata, task label, or external "
        "context is available. Do not claim that you heard or observed anything. "
        "If the question cannot be answered from its wording alone, return "
        "insufficient_evidence with answer null. Otherwise return the shortest "
        "answer you can infer from the wording alone. Return exactly one JSON "
        "object with status, answer, and explanation.\n\n"
        f"Question: {question.strip()}"
    )


def question_only_response_format() -> dict[str, Any]:
    return json.loads(json.dumps(QUESTION_ONLY_SCHEMA))


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"expected JSON object: {path}")
    return value


def _manifest_digest() -> str:
    digest = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    recorded = MANIFEST_SHA.read_text(encoding="utf-8").split()[0]
    if digest != recorded:
        raise RuntimeError("M14-V development manifest checksum mismatch")
    return digest


def _validate_live_manifest(manifest: Mapping[str, Any]) -> None:
    if manifest.get("partition") != "DEVELOPMENT_PILOT" or manifest.get("status") != "FROZEN_BEFORE_DISPATCH":
        raise RuntimeError("M14-V live runner requires the frozen development pilot manifest")
    cases = manifest.get("cases") or []
    if len(cases) != 24 or len({c.get("case_id") for c in cases}) != 24:
        raise RuntimeError("M14-V pilot must contain exactly 24 unique cases")
    if len({c.get("source_sha256") for c in cases}) != 24 or not all(c.get("source_unseen") for c in cases):
        raise RuntimeError("M14-V pilot source-unseen/unique-source invariant failed")
    expected_tasks = {"action", "binary_event", "sound_identification", "temporal"}
    if set(Counter(c.get("task_type") for c in cases)) != expected_tasks:
        raise RuntimeError("M14-V pilot task strata are not the frozen four-way design")
    ceilings = manifest.get("ceilings") or {}
    if ceilings.get("pilot_cases") != 24 or ceilings.get("minicpm_calls") != 24 or ceilings.get("qwen_calls") != 48:
        raise RuntimeError("M14-V live ceilings are not the approved bounded pilot")
    if any(ceilings.get(k) != 0 for k in ("direct_qwen_calls", "embedding_calls", "clap_operations", "qdrant_reads", "qdrant_writes", "reranker_calls", "grader_calls", "retries_or_resends")):
        raise RuntimeError("M14-V zero-call ceilings were weakened")


def _health_gate(manifest: Mapping[str, Any]) -> dict[str, Any]:
    services = manifest["services_at_freeze"]
    expected_qwen = services["generation"]
    expected_mini = services["native_observer"]
    qh = _probe(f"{expected_qwen['endpoint']}/health")
    qm = _probe(f"{expected_qwen['endpoint']}/v1/models")
    mh = _probe(f"{expected_mini['endpoint']}/health")
    if qh.get("http") != 200 or qm.get("http") != 200 or mh.get("http") != 200:
        raise RuntimeError("M14-V required model service readiness failed")
    models = (qm.get("body") or {}).get("data") or []
    if not any(x.get("id") == expected_qwen["model_id"] for x in models):
        raise RuntimeError("M14-V generation service model identity is not the frozen Qwen model")
    mini_body = mh.get("body") or {}
    if mini_body.get("revision") != expected_mini["revision"]:
        raise RuntimeError("M14-V native observer revision differs from the frozen manifest")
    if mini_body.get("model_id") and mini_body["model_id"] != expected_mini["model_id"]:
        raise RuntimeError("M14-V native observer model identity differs from the frozen manifest")
    return {
        "qwen_health_http": qh["http"],
        "qwen_models_http": qm["http"],
        "qwen_model_id": expected_qwen["model_id"],
        "qwen_revision": expected_qwen["revision"],
        "minicpm_health_http": mh["http"],
        "minicpm_model_id": mini_body.get("model_id"),
        "minicpm_revision": mini_body.get("revision"),
        "minicpm_device": mini_body.get("device"),
        "minicpm_physical_gpu": mini_body.get("physical_gpu_reported_by_service", mini_body.get("physical_gpu")),
    }


def _license_key(case: Mapping[str, Any]) -> str:
    url = str((case.get("rights") or {}).get("license_url") or "").lower()
    if "publicdomain/zero" in url or "cc0" in url:
        return "CC0-1.0"
    if "/by/3.0" in url:
        return "CC-BY-3.0"
    if "/by/4.0" in url:
        return "CC-BY-4.0"
    return "DATASET-TERMS-RESEARCH"


def _extract_and_build_overlay(cases: list[Mapping[str, Any]], root: Path) -> tuple[Path, Path]:
    """Extract exactly the pilot files and construct a source-bound catalogue."""
    from src.omni.av_contract import AUDIO_SEGMENT, AVAsset, AVSegment, AccessRecord
    from src.omni.av_store import AVCatalogue

    audio_root = root / "audio"
    overlay = root / "m6_audio"
    catalogue_dir = overlay / "catalogue"
    (overlay / "qdrant").mkdir(parents=True, exist_ok=True)
    (overlay / "work").mkdir(parents=True, exist_ok=True)
    audio_root.mkdir(parents=True, exist_ok=True)
    by_filename = {str(c["archive_member"]): c for c in cases}
    with zipfile.ZipFile(AQA_ARCHIVE) as archive:
        names = {Path(name).name: name for name in archive.namelist() if not name.endswith("/")}
        for filename, case in by_filename.items():
            member = names.get(filename)
            if member is None:
                raise RuntimeError(f"pilot archive member is missing: {filename}")
            destination = audio_root / filename
            with archive.open(member) as source, destination.open("wb") as target:
                shutil.copyfileobj(source, target, length=1024 * 1024)
            os.chmod(destination, 0o600)
            found = hashlib.sha256(destination.read_bytes()).hexdigest()
            if found != case["source_sha256"]:
                raise RuntimeError(f"pilot media hash mismatch: {filename}")

    catalogue = AVCatalogue(catalogue_dir, "m6_audio")
    for case in cases:
        path = audio_root / str(case["source_filename"])
        access = AccessRecord(
            acl_scope="corpus:m6_audio",
            licence_key=_license_key(case),
            rights_status="cleared",
            basis="M14-V official Clotho-AQA metadata records the per-recording licence; exact source hash was verified before model processing.",
            attribution=str((case.get("rights") or {}).get("sound_link") or (case.get("rights") or {}).get("license_url") or ""),
            recorded_by="M14-V bounded pilot",
            rights_source="M14-V source_provenance.json and the official Clotho-AQA metadata record",
            restrictions="Internal research processing only; no export or public serving.",
            allowed_uses=["model_processing", "fetch"],
        )
        asset = AVAsset(
            asset_id=str(case["asset_id"]),
            corpus="m6_audio",
            kind="audio",
            path=str(path),
            sha256=str(case["source_sha256"]),
            bytes=path.stat().st_size,
            duration_s=float(case["duration_s"]),
            has_video=False,
            has_audio=True,
            access=access,
            source={"dataset": "Clotho-AQA", "official_split": case["official_split"], "source_filename": case["source_filename"], "sound_link": (case.get("rights") or {}).get("sound_link")},
            shadows=[],
            streams={"audio_codec": "pcm_s16le", "sample_rate": None, "video_codec": None, "fps": None, "size": None},
        )
        segment = AVSegment(
            segment_id=str(case["segment_id"]),
            asset_id=str(case["asset_id"]),
            corpus="m6_audio",
            index=0,
            kind=AUDIO_SEGMENT,
            t0=0.0,
            t1=float(case["duration_s"]),
            has_audio=True,
            has_video=False,
            embeddings=[],
            lineage=[{"step": "source_bound_full_recording", "tool": "M14-V bounded pilot", "from": case["asset_id"], "params": {"registration": "exact source-bound segment; no retrieval vector added"}}],
            source_bound_only=True,
        )
        problems = asset.validate() + segment.validate()
        if problems:
            raise RuntimeError(f"invalid M14-V temporary catalogue for {case['case_id']}: {problems}")
        catalogue.put(asset, [segment])
    catalogue.save()
    return audio_root, overlay


def _source_bound_invariant(native: Mapping[str, Any], case: Mapping[str, Any]) -> None:
    expected = {"source_id": case["asset_id"], "segment_id": case["segment_id"], "corpus": "m6_audio", "no_retrieval": True}
    if native.get("source_binding") != expected:
        raise RuntimeError(f"source binding drift for {case['case_id']}")
    av = (native.get("channels") or {}).get("av") or {}
    if any(int(v or 0) != 0 for v in (av.get("calls") or {}).values()):
        raise RuntimeError(f"source-bound route performed a retrieval-side call for {case['case_id']}: {av.get('calls')}")


def _question_only_parse(text: Optional[str]) -> dict[str, Any]:
    try:
        obj = json.loads(str(text or "").strip())
    except (TypeError, json.JSONDecodeError):
        return {"valid": False, "status": "invalid", "answer": None, "reason": "malformed_json"}
    if not isinstance(obj, dict) or set(obj) != {"status", "answer", "explanation"}:
        return {"valid": False, "status": "invalid", "answer": None, "reason": "schema_shape"}
    status, answer, explanation = obj.get("status"), obj.get("answer"), obj.get("explanation")
    if status not in {"answered", "insufficient_evidence"}:
        return {"valid": False, "status": "invalid", "answer": None, "reason": "status"}
    if status == "answered" and (not isinstance(answer, str) or not answer.strip() or len(answer) > 160):
        return {"valid": False, "status": "invalid", "answer": None, "reason": "answered_answer_shape"}
    if status == "insufficient_evidence" and answer is not None:
        return {"valid": False, "status": "invalid", "answer": None, "reason": "contradictory_status"}
    if explanation is not None and (not isinstance(explanation, str) or len(explanation) > 600):
        return {"valid": False, "status": "invalid", "answer": None, "reason": "explanation_shape"}
    return {"valid": True, "status": status, "answer": answer.strip() if isinstance(answer, str) else None, "reason": "valid"}


def _safe_question_only(q_result: Mapping[str, Any], case_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    text = q_result.get("text") if isinstance(q_result, Mapping) else None
    parsed = _question_only_parse(text)
    answer = parsed.get("answer")
    safe = {
        "schema": "omni.m14_v_question_only_result/v1",
        "case_id": case_id,
        "valid": parsed["valid"],
        "status": parsed["status"],
        "answer_present": isinstance(answer, str),
        "answer_chars": len(answer or ""),
        "answer_sha256": sha256_bytes(str(answer or "").encode("utf-8")),
        "reason": parsed["reason"],
        "structured_output_requested": bool(q_result.get("structured_output_requested")),
        "finish_reason": q_result.get("finish_reason"),
        "prompt_tokens": q_result.get("prompt_tokens"),
        "completion_tokens": q_result.get("completion_tokens"),
    }
    return parsed, safe


def _grade_result(task_type: str, text: str, aliases: list[str]) -> dict[str, Any]:
    from src.omni.audio_qa_grading import grade_audio_answer

    grade = grade_audio_answer(task_type, text, aliases)
    return {"verdict": grade["verdict"], "reason": grade["reason"], "semantic_verification": grade["semantic_verification"]}


def _attach_grades(result: dict[str, Any], case: Mapping[str, Any]) -> dict[str, Any]:
    aliases = list(case["gold_aliases_for_grading_only"])
    task = str(case["task_type"])
    native_answer = result.get("native", {}).get("answer")
    native_text = f"Answer: {native_answer}" if native_answer is not None else "insufficient evidence"
    native_grade = _grade_result(task, native_text, aliases)
    result["native"]["grader"] = native_grade
    result["native"]["correct"] = native_grade["verdict"] == "CORRECT_EXPLICIT"
    contract = result.get("answer_contract") or {}
    answer = contract.get("answer") if contract.get("valid") and contract.get("status") == "answered" else None
    reader_text = f"Answer: {answer}" if answer is not None else "insufficient evidence"
    reader_grade = _grade_result(task, reader_text, aliases)
    result["answer_contract"]["grader"] = reader_grade
    result["answer_contract"]["correct"] = reader_grade["verdict"] == "CORRECT_EXPLICIT"
    return result


def _sanitize_ledger_case(result: Mapping[str, Any]) -> dict[str, Any]:
    """Remove model answer text while retaining auditable outcome metadata."""
    safe = copy.deepcopy(dict(result))
    for arm in ("native_direct", "qwen_guided"):
        value = safe.get(arm)
        if not isinstance(value, dict):
            continue
        native = value.get("native")
        if isinstance(native, dict):
            native.pop("answer", None)
        contract = value.get("answer_contract")
        if isinstance(contract, dict):
            contract.pop("answer", None)
        operational = value.get("operational")
        if isinstance(operational, dict):
            candidate = (operational.get("native_direct") or {}).get("candidate")
            if isinstance(candidate, dict):
                candidate.pop("answer", None)
    return safe


def _first_loss(direct: Mapping[str, Any], guided: Mapping[str, Any], question_only: Mapping[str, Any]) -> str:
    if direct.get("native", {}).get("grader", {}).get("verdict") != "CORRECT_EXPLICIT":
        return "native_observation"
    if not direct.get("answer_contract", {}).get("valid"):
        return "native_direct_contract"
    if direct.get("answer_contract", {}).get("grader", {}).get("verdict") != "CORRECT_EXPLICIT":
        return "native_direct_answer"
    if not guided.get("answer_contract", {}).get("valid"):
        return "guided_reader_contract"
    if guided.get("answer_contract", {}).get("grader", {}).get("verdict") != "CORRECT_EXPLICIT":
        return "guided_reader_answer"
    if question_only.get("grader", {}).get("verdict") not in {"CORRECT_EXPLICIT", "ABSTAINED"}:
        return "question_only_answer"
    return "none"


def _majority_result(case: Mapping[str, Any], baseline: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    from src.omni.audio_qa_grading import normalize_answer

    item = baseline[case["case_id"]]
    prediction = str(item["majority_answer"])
    aliases = {normalize_answer(x) for x in case["gold_aliases_for_grading_only"]}
    return {"prediction": prediction, "correct": normalize_answer(prediction) in aliases, "task_type": case["task_type"]}


def _summary(results: list[Mapping[str, Any]], arm: str) -> dict[str, Any]:
    rows = [r[arm] for r in results]
    if arm == "majority":
        verdicts = ["CORRECT_EXPLICIT" if r.get("correct") else "INCORRECT_EXPLICIT" for r in rows]
    elif arm == "question_only":
        verdicts = [r.get("grader", {}).get("verdict", "UNGRADABLE") for r in rows]
    else:
        verdicts = [r.get("answer_contract", {}).get("grader", {}).get("verdict", "UNGRADABLE") for r in rows]
    by_task: dict[str, Counter[str]] = {}
    for result, row, verdict in zip(results, rows, verdicts):
        task = str(result.get("task_type") or row.get("task_type") or "unknown")
        by_task.setdefault(task, Counter())[verdict] += 1
    return {
        "cases": len(rows),
        "correct": verdicts.count("CORRECT_EXPLICIT"),
        "answered_or_explicit": verdicts.count("CORRECT_EXPLICIT") + verdicts.count("INCORRECT_EXPLICIT"),
        "abstained": verdicts.count("ABSTAINED"),
        "ungradable": verdicts.count("UNGRADABLE"),
        "verdicts": dict(sorted(Counter(verdicts).items())),
        "by_task": {task: dict(sorted(counts.items())) for task, counts in sorted(by_task.items())},
    }


async def _post(client: Any, payload: Mapping[str, Any]) -> tuple[dict[str, Any], int, float]:
    import time

    started = time.perf_counter()
    response = await client.post("/v1/omni/ask", json=dict(payload))
    elapsed = (time.perf_counter() - started) * 1000.0
    try:
        body = response.json()
    except Exception:
        body = {"error": "non_json_response", "http_status": response.status_code}
    return body, response.status_code, elapsed


async def run_live(output: Path, checkpoint_root: Optional[Path] = None) -> dict[str, Any]:
    manifest = _read_json(MANIFEST)
    _validate_live_manifest(manifest)
    manifest_sha = _manifest_digest()
    baseline_doc = _read_json(BASELINE)
    baseline = {str(row["case_id"]): row for row in baseline_doc.get("pilot_predictions") or []}
    cases = list(manifest["cases"])
    if set(baseline) != {str(c["case_id"]) for c in cases}:
        raise RuntimeError("majority baseline does not cover exactly the frozen pilot")
    readiness = _health_gate(manifest)
    run_dir = Path(checkpoint_root or tempfile.mkdtemp(prefix=RAW_RUN_PREFIX))
    store = CheckpointStore(run_dir, "m14-v-live-pilot", manifest_sha)
    counts = {
        "minicpm": 0,
        "qwen": 0,
        "guided_qwen": 0,
        "question_only_qwen": 0,
        "embedding": 0,
        "clap": 0,
        "qdrant_reads": 0,
        "qdrant_writes": 0,
        "reranker": 0,
        "grader": 0,
        "retries_or_resends": 0,
    }
    qwen_shapes: list[dict[str, Any]] = []
    results: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="m14v_overlay_") as temporary:
        temporary_path = Path(temporary)
        audio_root, overlay = _extract_and_build_overlay(cases, temporary_path)
        os.environ.update({
            "MMR_OMNI_AV_CORPORA": f"m6_audio={overlay}",
            "MMR_OMNI_AV_SCOPES": "corpus:m6_audio",
            "MMR_OMNI_AV_AUDIO": "1",
            "MMR_OMNI_AV_REQUIRE_NATIVE": "1",
            "MMR_OMNI_AV_OBSERVATION_MODE": "question_aware",
            "MMR_OMNI_NATIVE_DIRECT": "0",
            "MMR_MEDIA_ROOTS": str(audio_root),
            "MMR_OMNI_REQUIRE_MEDIA_ROOTS": "1",
            "MMR_OMNI_QUERY_ASR": "0",
            "GENERATION_SERVICE_URL": manifest["services_at_freeze"]["generation"]["endpoint"],
            "MMR_MINICPMO_BASE_URL": manifest["services_at_freeze"]["native_observer"]["endpoint"],
            "MMR_API_KEYS": "",
            "MMR_API_KEYS_FILE": "",
            "MMR_OMNI_REQUIRE_AUTH": "0",
        })
        import httpx
        from api.admission import global_admission_controller
        from api.omni_app import create_app
        from api.routes.omni import MultiExecutor, OmniRuntime, build_multi_runner
        from src.minicpmo_client import MiniCPMOClient
        from src.omni import reader_contract
        from src.omni.multichannel import MultiChannelRunner
        from src.omni.qwen_reader import AuditedQwenReader

        global_admission_controller.reset()
        runtime = OmniRuntime({})
        base = build_multi_runner(runtime)
        if base is None or base.av_observer is None or not base.av_observer.readiness().get("ready"):
            raise RuntimeError("M14-V source-bound native observer is not ready")
        mini_original = MiniCPMOClient.generate_audio

        def counted_mini(self: Any, *args: Any, **kwargs: Any) -> Any:
            counts["minicpm"] += 1
            if counts["minicpm"] > manifest["ceilings"]["minicpm_calls"]:
                raise RuntimeError("M14-V MiniCPM ceiling exceeded before a provider call")
            return mini_original(self, *args, **kwargs)

        MiniCPMOClient.generate_audio = counted_mini
        provider = base.reader.provider
        qwen_original = provider.generate

        def counted_qwen(prompt: str, **kwargs: Any) -> Any:
            counts["qwen"] += 1
            if counts["qwen"] > manifest["ceilings"]["qwen_calls"]:
                raise RuntimeError("M14-V Qwen ceiling exceeded before a provider call")
            shapes = {"response_format": "response_format" in kwargs, "media": bool(kwargs.get("media")), "max_tokens": kwargs.get("max_tokens")}
            qwen_shapes.append(shapes)
            return qwen_original(prompt, **kwargs)

        provider.generate = counted_qwen
        current: dict[str, Any] = {"runner": None}
        app = create_app(executors={"multi": MultiExecutor(lambda: current["runner"])}, load_env=False)

        async def one_case(client: Any, case: Mapping[str, Any]) -> None:
            case_id = str(case["case_id"])
            store.init_case(case)
            payload = {"query": case["question"], "channels": [{"channel": "av", "corpus": "m6_audio"}], "source_id": case["asset_id"], "segment_id": case["segment_id"]}
            store.record_dispatch(case_id, "observer", manifest["services_at_freeze"]["native_observer"]["model_id"], manifest["services_at_freeze"]["native_observer"]["revision"], sha256_bytes(_json(payload)))
            capture = CaptureObserver(base.av_observer, store, case)
            observer_runner = MultiChannelRunner(base.channels, base.observer, StopBeforeReader(), base.cfg, av_observer=capture, query_encoder=base.encoder)
            current["runner"] = observer_runner
            app.state.omni.multi_runner = observer_runner
            before_qwen = counts["qwen"]
            _observer_body, _observer_http, _observer_ms = await _post(client, payload)
            if counts["qwen"] != before_qwen:
                raise RuntimeError(f"observer arm dispatched Qwen for {case_id}")
            if not Path(store.state(case_id)["raw_paths"]["observer"]).is_file():
                raise RuntimeError(f"observer response was not durably persisted for {case_id}")
            observed = _load_observer(store, case)
            if observed.model_calls > 1:
                raise RuntimeError(f"native observer made more than one model call for {case_id}")

            direct_reader = NoQwenFallbackReader()
            direct_runner = MultiChannelRunner(base.channels, base.observer, direct_reader, replace(base.cfg, native_direct_enabled=True), av_observer=ReplayObserver(base.av_observer, observed, case), query_encoder=base.encoder)
            current["runner"] = direct_runner
            app.state.omni.multi_runner = direct_runner
            qwen_before = counts["qwen"]
            direct_body, direct_http, direct_ms = await _post(client, payload)
            if direct_http != 200 or "native" not in direct_body:
                raise RuntimeError(f"native-direct route failed for {case_id}: HTTP {direct_http}")
            if counts["qwen"] != qwen_before:
                raise RuntimeError(f"native-direct arm unexpectedly dispatched Qwen for {case_id}")
            _source_bound_invariant(direct_body["native"], case)
            direct_safe = _attach_grades(_arm_result(direct_body["native"], case, "native_direct", direct_ms, observed, 0, direct_reader.calls), case)
            store.persist_direct_result(case_id, _json(direct_body), direct_safe)

            store.record_dispatch(case_id, "reader", manifest["services_at_freeze"]["generation"]["model_id"], manifest["services_at_freeze"]["generation"]["revision"], sha256_bytes(_json({"arm": "guided_qwen", **payload})))
            guided_reader = AuditedQwenReader(provider, int(manifest["application_freeze"]["guided_reader_max_tokens"]), getattr(base.reader, "deployment", {}), response_format=reader_contract.json_schema_response_format())
            guided_runner = MultiChannelRunner(base.channels, base.observer, guided_reader, replace(base.cfg, native_direct_enabled=False), av_observer=ReplayObserver(base.av_observer, observed, case), query_encoder=base.encoder)
            current["runner"] = guided_runner
            app.state.omni.multi_runner = guided_runner
            qwen_before = counts["qwen"]
            guided_body, guided_http, guided_ms = await _post(client, payload)
            guided_delta = counts["qwen"] - qwen_before
            if guided_http != 200 or "native" not in guided_body:
                raise RuntimeError(f"guided reader route failed for {case_id}: HTTP {guided_http}")
            if guided_delta > 1:
                raise RuntimeError(f"guided arm exceeded one Qwen call for {case_id}")
            _source_bound_invariant(guided_body["native"], case)
            guided_safe = _attach_grades(_arm_result(guided_body["native"], case, "qwen_guided", guided_ms, observed, guided_delta), case)
            guided_safe["operational"]["guided_schema_forwarded"] = bool(guided_delta and qwen_shapes[-1]["response_format"])
            store.persist_reader_response(case_id, _json(guided_body), guided_safe)
            counts["guided_qwen"] += guided_delta

            # The baseline gets a separate write-ahead record.  Its prompt is
            # intentionally built from the question alone and sends no media.
            store.record_dispatch(case_id, "question_only", manifest["services_at_freeze"]["generation"]["model_id"], manifest["services_at_freeze"]["generation"]["revision"], sha256_bytes(_json({"arm": "question_only", "question": case["question"]})))
            question_reader = AuditedQwenReader(provider, int(manifest["application_freeze"]["question_only_max_tokens"]), getattr(base.reader, "deployment", {}), response_format=question_only_response_format())
            question_result = question_reader.read(question_only_prompt(str(case["question"])), media=None)
            counts["question_only_qwen"] += 1
            parsed, question_safe = _safe_question_only(question_result, case_id)
            store.persist_question_only_result(case_id, _json({"schema": "omni.m14_v_question_only_raw/v1", "result": question_result}), question_safe)
            saved_direct = store.load_json_response(case_id, "direct")["native"]
            saved_guided = store.load_json_response(case_id, "reader")["native"]
            saved_q = store.load_json_response(case_id, "question_only")["result"]
            parsed_saved, q_safe_saved = _safe_question_only(saved_q, case_id)
            q_text = f"Answer: {parsed_saved['answer']}" if parsed_saved.get("valid") and parsed_saved.get("status") == "answered" else "insufficient evidence"
            q_grade = _grade_result(str(case["task_type"]), q_text, list(case["gold_aliases_for_grading_only"]))
            question_grade = {**q_safe_saved, "grader": q_grade}
            grade = {
                "case_id": case_id,
                "case_index": case["index"],
                "task_type": case["task_type"],
                "majority": _majority_result(case, baseline),
                "native_direct": _attach_grades(_arm_result(saved_direct, case, "native_direct", direct_ms, observed, 0, direct_reader.calls), case),
                "qwen_guided": _attach_grades(_arm_result(saved_guided, case, "qwen_guided", guided_ms, observed, guided_delta), case),
                "question_only": question_grade,
            }
            grade["first_loss"] = _first_loss(grade["native_direct"], grade["qwen_guided"], grade["question_only"])
            store.finalize(case_id, grade)
            results.append(grade)

        try:
            async with app.router.lifespan_context(app):
                transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
                async with httpx.AsyncClient(transport=transport, base_url="http://m14v.test", timeout=75.0) as client:
                    for case in cases:
                        await one_case(client, case)
                if global_admission_controller.requests_active != 0 or global_admission_controller.queued_requests != 0:
                    raise RuntimeError("admission permit leak after M14-V cases")
        finally:
            MiniCPMOClient.generate_audio = mini_original
            provider.generate = qwen_original
            global_admission_controller.reset()

    counts["grader"] = 0
    ledger = {
        "schema": "omni.m14_v_live_ledger/v1",
        "run": "M14-V",
        "status": "PASS",
        "manifest_sha256": manifest_sha,
        "checkpoint_root": str(run_dir),
        "raw_storage": {"directory_mode": "0700", "raw_file_mode": "0600", "raw_committed": False},
        "readiness": readiness,
        "counts": counts | {"qwen_request_shapes": qwen_shapes},
        "cases": [_sanitize_ledger_case(result) for result in results],
        "summaries": {arm: _summary(results, arm) for arm in ("majority", "native_direct", "qwen_guided", "question_only")},
        "invariants": {
            "case_count": len(results) == 24,
            "one_minicpm_per_case": counts["minicpm"] == 24,
            "guided_qwen_at_most_one_per_case": counts["guided_qwen"] <= 24,
            "question_only_qwen_exactly_one_per_case": counts["question_only_qwen"] == 24,
            "qwen_total_within_ceiling": counts["qwen"] <= 48,
            "native_direct_qwen_calls": 0,
            "retrieval_calls": 0,
            "embedding_calls": 0,
            "clap_operations": 0,
            "qdrant_reads": 0,
            "qdrant_writes": 0,
            "reranker_calls": 0,
            "grader_calls": 0,
            "retries_or_resends": 0,
            "admission_no_leak": True,
            "serial": True,
            "locked_test_executed": False,
            "manifest_unchanged": hashlib.sha256(MANIFEST.read_bytes()).hexdigest() == manifest_sha,
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return ledger


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--out", type=Path, default=ROOT / "docs/sdd/omni/m14/m14_v/live_ledger.json")
    parser.add_argument("--checkpoint-root", type=Path, default=None)
    args = parser.parse_args()
    if not args.live:
        parser.error("M14-V live dispatch requires explicit --live after offline preflight")
    ledger = asyncio.run(run_live(args.out, args.checkpoint_root))
    print(json.dumps({"status": ledger["status"], "minicpm": ledger["counts"]["minicpm"], "qwen": ledger["counts"]["qwen"], "cases": len(ledger["cases"]), "checkpoint_root": ledger["checkpoint_root"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
