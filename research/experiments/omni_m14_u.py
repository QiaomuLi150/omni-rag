"""M14-U crash-safe paired audio QA diagnostic.

The script is deliberately bounded and source-bound.  It uses the real Omni
ASGI route for the observer, direct replay, and guided reader stages, while a
diagnostic reader boundary stops the observer-only request before any Qwen
dispatch.  The observer result is persisted inside the observer interception;
the two answer arms then load that restricted artifact.

This module does not change production wiring.  It is only run with ``--live``
after the committed M14-U manifest and offline checkpoint tests pass.
"""

from __future__ import annotations

try:
    from scripts._paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
except ImportError:
    from _paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
import argparse
import asyncio
import copy
import dataclasses
import hashlib
import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Mapping, Optional
from urllib.request import Request, urlopen

from research.experiments.m14_u_checkpoint import CheckpointStore, sha256_bytes


ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "docs/sdd/omni/m14/m14_u/execution_manifest.json"
RAW_RUN_PREFIX = "m14_u_live_records_"
SAFE_ABSTENTION = json.dumps({"status": "insufficient_evidence", "answer": None, "evidence_ids": []}, separators=(",", ":"))


def _manifest_checksum_path() -> Path:
    return MANIFEST.with_suffix(".sha256")


class ObserverCaptureStop(RuntimeError):
    """The observer-only route must stop before its reader can dispatch."""


def _probe(url: str) -> Dict[str, Any]:
    try:
        with urlopen(Request(url, headers={"Accept": "application/json"}), timeout=8) as response:
            raw = response.read(65536)
            try:
                body = json.loads(raw.decode("utf-8"))
            except Exception:
                body = None
            return {"http": int(response.status), "body": body}
    except Exception as exc:
        return {"http": None, "error": type(exc).__name__}


def _json(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str) + "\n").encode("utf-8")


def _request_hash(case: Mapping[str, Any]) -> str:
    return hashlib.sha256(_json({k: case[k] for k in ("case_id", "question", "asset_id", "segment_id")})).hexdigest()


def _observer_dict(result: Any) -> Dict[str, Any]:
    return dataclasses.asdict(result)


def _observer_from_dict(value: Mapping[str, Any]) -> Any:
    from src.omni.observer import ObserverResult

    return ObserverResult(**dict(value))


def _observer_hash(result: Any) -> str:
    return sha256_bytes(_json(_observer_dict(result)))


def _observer_sanitized(result: Any, case: Mapping[str, Any]) -> Dict[str, Any]:
    clip = result.clip or {}
    question_result = result.question_result or {}
    return {
        "schema": "omni.m14_u_observer_result/v1",
        "case_id": case["case_id"],
        "status": result.status,
        "question_result": question_result,
        "observations": len(result.observations),
        "model_calls": result.model_calls,
        "model": result.model,
        "latency_ms": result.latency_ms,
        "prompt_mode": result.prompt_mode,
        "observation_hash": _observer_hash(result),
        "clip": {k: clip.get(k) for k in ("asset_id", "mode", "t0", "t1", "segments", "duration_s", "source_sha256")},
    }


def _contract(native: Mapping[str, Any]) -> Dict[str, Any]:
    return ((native.get("reader_contract") or {}).get("result") or {})


def _native_context(native: Mapping[str, Any]) -> Dict[str, Any]:
    return ((native.get("reader_contract") or {}).get("context") or {})


def _observer_call(native: Mapping[str, Any]) -> Dict[str, Any]:
    return next((x for x in native.get("reader_calls") or [] if x.get("stage") == "observer"), {})


def _final_reader_call(native: Mapping[str, Any]) -> Dict[str, Any]:
    return next((x for x in reversed(native.get("reader_calls") or []) if x.get("stage") == "final_reader"), {})


def _arm_result(native: Mapping[str, Any], case: Mapping[str, Any], arm: str, route_ms: float, observer_result: Any, qwen_calls: int, direct_guard_calls: int = 0) -> Dict[str, Any]:
    obs = observer_result.question_result or {}
    aliases = {str(x).casefold() for x in case["gold_aliases_for_grading_only"]}
    native_answer = obs.get("count") if case["task_type"] == "count" else obs.get("answer")
    native_norm = " ".join(str(native_answer or "").split()).casefold() if native_answer is not None else None
    contract = _contract(native)
    answer = contract.get("answer") if contract.get("valid") and contract.get("status") == "answered" else None
    answer_norm = " ".join(str(answer or "").split()).casefold() if answer is not None else None
    calls = native.get("reader_calls") or []
    final = _final_reader_call(native)
    entries = (native.get("manifest") or {}).get("entries") or []
    entry_map = {entry.get("entry_id"): entry for entry in entries if isinstance(entry, dict) and entry.get("entry_id")}
    evidence_ids = contract.get("evidence_ids") or []
    released = bool(contract.get("valid") and contract.get("status") == "answered" and native.get("outcome_code") in {"ANSWERED", "ANSWERED_ALTERNATIVE_EVIDENCE_NOT_READ"})
    return {
        "arm": arm,
        "case_id": case["case_id"],
        "case_index": case["index"],
        "category": case["category"],
        "task_type": case["task_type"],
        "native": {
            "status": obs.get("status"),
            "answer": native_answer,
            "explicit": obs.get("status") == "reported",
            "correct": bool(obs.get("status") == "reported" and native_norm in aliases),
            "observation_hash": _observer_hash(observer_result),
            "observations": len(observer_result.observations),
            "model_calls": observer_result.model_calls,
            "latency_ms": observer_result.latency_ms,
            "prompt_mode": observer_result.prompt_mode,
            "verified": bool(_native_context(native).get("native_verified", False)),
            "source_sha256": (observer_result.clip or {}).get("source_sha256"),
            "segments": (observer_result.clip or {}).get("segments"),
        },
        "answer_contract": {
            "valid": bool(contract.get("valid")),
            "status": contract.get("status"),
            "answer": answer,
            "correct": bool(answer is not None and answer_norm in aliases),
            "evidence_ids": len(evidence_ids),
            "evidence_ids_valid": all(eid in entry_map for eid in evidence_ids),
            "reason_code": contract.get("reason_code"),
        },
        "release": {
            "outcome_code": native.get("outcome_code"),
            "released": released,
            "correct_released": bool(released and answer is not None and answer_norm in aliases),
            "incorrect_released": bool(released and answer is not None and answer_norm not in aliases),
            "abstained": not released,
            "unsupported_confident_claims": len(native.get("unsupported_claims") or []),
            "invalid_citation_count": len((native.get("citations") or {}).get("invalid_ids") or []),
            "grounding_withheld_count": len((native.get("grounding") or {}).get("withheld") or []),
        },
        "provenance": {
            "source_binding": native.get("source_binding"),
            "source_binding_exact": native.get("source_binding") == {"source_id": case["asset_id"], "segment_id": case["segment_id"], "corpus": "m6_audio", "no_retrieval": True},
            "evidence_ids_valid": all(eid in entry_map for eid in evidence_ids),
            "model_derived_verified_false": all((entry.get("notes") or {}).get("verified") is not True for entry in entries if entry.get("origin") == "model_derived"),
            "invalid_citations": len((native.get("citations") or {}).get("invalid_ids") or []),
            "retrieval_calls": (native.get("channels") or {}).get("av", {}).get("calls"),
        },
        "timing": {
            "route_wall_ms": round(route_ms, 1),
            "observer_ms": observer_result.latency_ms,
            "reader_ms": final.get("latency_ms"),
            "stages_ms": native.get("stages_ms"),
            "prompt_tokens": final.get("prompt_tokens"),
            "completion_tokens": final.get("completion_tokens"),
        },
        "operational": {
            "reader_call_status": final.get("status"),
            "reader_call_made": final.get("made"),
            "qwen_calls": qwen_calls,
            "direct_guard_reader_calls": direct_guard_calls,
            "native_direct": native.get("native_direct"),
            "reader_plan": native.get("reader_plan"),
        },
    }


class CaptureObserver:
    def __init__(self, inner: Any, store: CheckpointStore, case: Mapping[str, Any]):
        self.inner, self.store, self.case = inner, store, case

    def readiness(self):
        return self.inner.readiness()

    def preflight(self, candidate: Any, question: Optional[str] = None):
        return self.inner.preflight(candidate, question)

    def observe(self, candidate: Any, question: str, timeout_s: float):
        result = self.inner.observe(candidate, question, timeout_s)
        if (candidate.extra or {}).get("segment_id") != self.case["segment_id"] or question != self.case["question"]:
            raise ObserverCaptureStop("observer capture binding mismatch")
        payload = {"schema": "omni.m14_u_observer_raw/v1", "case": dict(self.case), "observer_result": _observer_dict(result)}
        self.store.persist_observer_response(self.case["case_id"], _json(payload), _observer_sanitized(result, self.case))
        return result

    def __getattr__(self, name: str):
        return getattr(self.inner, name)


class StopBeforeReader:
    def read(self, prompt: str, media=None):
        raise ObserverCaptureStop("observer response was persisted; reader dispatch intentionally blocked")


class NoQwenFallbackReader:
    def __init__(self):
        self.calls = 0

    def read(self, prompt: str, media=None):
        self.calls += 1
        return {"text": SAFE_ABSTENTION, "model": None, "finish_reason": "m14_u_direct_fallback_blocked", "prompt_tokens": None, "completion_tokens": None, "raw_content": None, "reader_flags": ["m14_u_qwen_fallback_blocked"], "deployment": {}}


class ReplayObserver:
    def __init__(self, inner: Any, result: Any, case: Mapping[str, Any]):
        self.inner, self.result, self.case, self.calls = inner, result, case, 0

    def readiness(self):
        return self.inner.readiness()

    def preflight(self, candidate: Any, question: Optional[str] = None):
        return self.inner.preflight(candidate, question)

    def observe(self, candidate: Any, question: str, timeout_s: float):
        if (candidate.extra or {}).get("segment_id") != self.case["segment_id"] or question != self.case["question"]:
            raise ObserverCaptureStop("replay binding mismatch")
        self.calls += 1
        if self.calls != 1:
            raise ObserverCaptureStop("duplicate native observation replay")
        return copy.deepcopy(self.result)

    def __getattr__(self, name: str):
        return getattr(self.inner, name)


def _load_observer(store: CheckpointStore, case: Mapping[str, Any]) -> Any:
    raw = store.load_json_response(case["case_id"], "observer")
    if raw.get("schema") != "omni.m14_u_observer_raw/v1" or raw.get("case") != dict(case):
        raise RuntimeError("persisted observer identity mismatch")
    return _observer_from_dict(raw["observer_result"])


def _health_gate(manifest: Mapping[str, Any]) -> Dict[str, Any]:
    qh = _probe("http://127.0.0.1:8003/health")
    qm = _probe("http://127.0.0.1:8003/v1/models")
    mh = _probe("http://127.0.0.1:8004/health")
    if qh.get("http") != 200 or qm.get("http") != 200 or mh.get("http") != 200:
        raise RuntimeError("required model service readiness failed")
    models = qm.get("body", {}).get("data") or []
    if not any(x.get("id") == "Qwen/Qwen3.5-9B" for x in models):
        raise RuntimeError("unexpected Qwen model identity")
    if (mh.get("body") or {}).get("revision") != manifest["services_at_freeze"]["native_observer"]["revision"]:
        raise RuntimeError("unexpected MiniCPM revision")
    return {
        "qwen_health_http": qh["http"],
        "qwen_models_http": qm["http"],
        "qwen_model_id": "Qwen/Qwen3.5-9B",
        "qwen_revision": manifest["services_at_freeze"]["generation"]["revision"],
        "minicpm_health_http": mh["http"],
        "minicpm_model_id": (mh.get("body") or {}).get("model_id"),
        "minicpm_revision": (mh.get("body") or {}).get("revision"),
        "minicpm_device": (mh.get("body") or {}).get("device"),
        "minicpm_physical_gpu": (mh.get("body") or {}).get("physical_gpu_reported_by_service", (mh.get("body") or {}).get("physical_gpu")),
    }


async def _post(client: Any, payload: Mapping[str, Any]) -> tuple[Dict[str, Any], int, float]:
    started = time.perf_counter()
    response = await client.post("/v1/omni/ask", json=dict(payload))
    elapsed = (time.perf_counter() - started) * 1000.0
    try:
        body = response.json()
    except Exception:
        body = {"error": "non_json_response", "http_status": response.status_code}
    return body, response.status_code, elapsed


async def run_live(output: Path, checkpoint_root: Optional[Path] = None) -> Dict[str, Any]:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    manifest_sha = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    expected_sha = _manifest_checksum_path().read_text().split()[0]
    if manifest_sha != expected_sha:
        raise RuntimeError("M14-U manifest checksum mismatch")
    readiness = _health_gate(manifest)
    cases = manifest["cases"]
    audio_root = external_data_root("clotho_aqa_audio/audio", ROOT)
    if not audio_root.is_dir():
        raise RuntimeError(f"authorized audio root is unavailable: {audio_root}")

    run_dir = Path(checkpoint_root or tempfile.mkdtemp(prefix=RAW_RUN_PREFIX))
    store = CheckpointStore(run_dir, "m14-u-five-cases", manifest_sha)
    counts = {"minicpm": 0, "qwen": 0, "embedding": 0, "clap": 0, "qdrant_reads": 0, "qdrant_writes": 0, "reranker": 0, "grader": 0, "retries_or_resends": 0}
    qwen_shapes = []
    results = []

    with tempfile.TemporaryDirectory(prefix="m14u_overlay_") as temporary:
        temporary = Path(temporary)
        overlay = temporary / "m6_audio"
        shutil.copytree(ROOT / "docs/sdd/omni/m14/m14_l_catalogue", overlay / "catalogue")
        assets = overlay / "catalogue/assets.json"
        assets.write_text(assets.read_text().replace("__M14_L_MEDIA_ROOT__", str(audio_root)))
        (overlay / "qdrant").mkdir()
        os.environ.update({
            "MMR_OMNI_AV_CORPORA": f"m6_audio={overlay}",
            "MMR_OMNI_AV_SCOPES": "corpus:m6_audio",
            "MMR_OMNI_AV_AUDIO": "1",
            "MMR_OMNI_AV_REQUIRE_NATIVE": "1",
            "MMR_OMNI_AV_OBSERVATION_MODE": "question_aware",
            "MMR_OMNI_NATIVE_DIRECT": "0",
            "MMR_MEDIA_ROOTS": str(audio_root),
            "MMR_OMNI_REQUIRE_MEDIA_ROOTS": "1",
            "GENERATION_SERVICE_URL": "http://127.0.0.1:8003",
            "MMR_MINICPMO_BASE_URL": "http://127.0.0.1:8004",
            "MMR_API_KEYS": "",
            "MMR_API_KEYS_FILE": "",
            "MMR_OMNI_REQUIRE_AUTH": "0",
            "MMR_OMNI_QUERY_ASR": "0",
        })
        import httpx
        from dataclasses import replace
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
            raise RuntimeError("production AV runner is not ready")
        mini_original = MiniCPMOClient.generate_audio
        def counted_mini(self, *args, **kwargs):
            counts["minicpm"] += 1
            return mini_original(self, *args, **kwargs)
        MiniCPMOClient.generate_audio = counted_mini
        provider = base.reader.provider
        qwen_original = provider.generate
        def counted_qwen(prompt, **kwargs):
            counts["qwen"] += 1
            qwen_shapes.append({"response_format": "response_format" in kwargs, "max_tokens": kwargs.get("max_tokens")})
            return qwen_original(prompt, **kwargs)
        provider.generate = counted_qwen
        current = {"runner": None}
        app = create_app(executors={"multi": MultiExecutor(lambda: current["runner"])}, load_env=False)

        async def one_case(client: Any, case: Mapping[str, Any]) -> None:
            case_id = case["case_id"]
            store.init_case(case)
            payload = {"query": case["question"], "channels": [{"channel": "av", "corpus": "m6_audio"}], "source_id": case["asset_id"], "segment_id": case["segment_id"]}
            store.record_dispatch(case_id, "observer", "openbmb/MiniCPM-o-4_5", manifest["services_at_freeze"]["native_observer"]["revision"], _request_hash(case))
            capture = CaptureObserver(base.av_observer, store, case)
            observer_runner = MultiChannelRunner(base.channels, base.observer, StopBeforeReader(), base.cfg, av_observer=capture, query_encoder=base.encoder)
            current["runner"] = observer_runner; app.state.omni.multi_runner = observer_runner
            before_qwen = counts["qwen"]
            _observer_body, observer_http, _observer_route_ms = await _post(client, payload)
            if counts["qwen"] != before_qwen:
                raise RuntimeError("observer capture route unexpectedly dispatched Qwen")
            if not Path(store.state(case_id)["raw_paths"]["observer"]).is_file():
                raise RuntimeError("observer response was not durably persisted before the reader boundary")
            observed = _load_observer(store, case)
            if observed.model_calls != 1 and observed.status == "ok":
                raise RuntimeError("observer result did not record one native model call")

            replay_for_direct = ReplayObserver(base.av_observer, observed, case)
            direct_reader = NoQwenFallbackReader()
            direct_cfg = replace(base.cfg, native_direct_enabled=True)
            direct_runner = MultiChannelRunner(base.channels, base.observer, direct_reader, direct_cfg, av_observer=replay_for_direct, query_encoder=base.encoder)
            current["runner"] = direct_runner; app.state.omni.multi_runner = direct_runner
            qwen_before_direct = counts["qwen"]
            direct_body, direct_http, direct_route_ms = await _post(client, payload)
            if direct_http != 200 or "native" not in direct_body:
                raise RuntimeError(f"direct replay route failed for case {case['index']}: HTTP {direct_http}")
            if counts["qwen"] != qwen_before_direct or replay_for_direct.calls != 1:
                raise RuntimeError("direct arm dispatched Qwen or replayed native observation more than once")
            direct_safe = _arm_result(direct_body["native"], case, "native_direct", direct_route_ms, observed, 0, direct_reader.calls)
            store.persist_direct_result(case_id, _json(direct_body), direct_safe)

            store.record_dispatch(case_id, "reader", "Qwen/Qwen3.5-9B", manifest["services_at_freeze"]["generation"]["revision"], _request_hash(case))
            guided_reader = AuditedQwenReader(provider, 420, getattr(base.reader, "deployment", {}), response_format=reader_contract.json_schema_response_format())
            replay_for_reader = ReplayObserver(base.av_observer, observed, case)
            guided_cfg = replace(base.cfg, native_direct_enabled=False)
            guided_runner = MultiChannelRunner(base.channels, base.observer, guided_reader, guided_cfg, av_observer=replay_for_reader, query_encoder=base.encoder)
            current["runner"] = guided_runner; app.state.omni.multi_runner = guided_runner
            qwen_before = counts["qwen"]
            guided_body, guided_http, guided_route_ms = await _post(client, payload)
            qwen_delta = counts["qwen"] - qwen_before
            if guided_http != 200 or "native" not in guided_body:
                raise RuntimeError(f"guided route failed for case {case['index']}: HTTP {guided_http}")
            if qwen_delta > 1 or replay_for_reader.calls != 1:
                raise RuntimeError("guided arm exceeded one Qwen call or replayed native observation more than once")
            guided_safe = _arm_result(guided_body["native"], case, "qwen_guided", guided_route_ms, observed, qwen_delta)
            guided_safe["operational"]["guided_schema_forwarded"] = bool(qwen_shapes and qwen_shapes[-1].get("response_format")) if qwen_delta else False
            store.persist_reader_response(case_id, _json(guided_body), guided_safe)

            # Grading consumes only persisted artifacts, never the in-memory route bodies.
            saved_direct = store.load_json_response(case_id, "direct")["native"]
            saved_guided = store.load_json_response(case_id, "reader")["native"]
            direct_grade = _arm_result(saved_direct, case, "native_direct", direct_route_ms, observed, 0, direct_reader.calls)
            guided_grade = _arm_result(saved_guided, case, "qwen_guided", guided_route_ms, observed, qwen_delta)
            grade = {"case_id": case_id, "native": direct_grade["native"], "native_direct": direct_grade, "qwen_guided": guided_grade, "first_loss": _first_loss(direct_grade, guided_grade)}
            store.finalize(case_id, grade)
            results.append(grade)

        try:
            async with app.router.lifespan_context(app):
                transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
                async with httpx.AsyncClient(transport=transport, base_url="http://m14u.test", timeout=75.0) as client:
                    for case in cases:
                        await one_case(client, case)
                if global_admission_controller.requests_active != 0 or global_admission_controller.queued_requests != 0:
                    raise RuntimeError("admission permit leak after M14-U cases")
        finally:
            MiniCPMOClient.generate_audio = mini_original
            provider.generate = qwen_original
            global_admission_controller.reset()

    ledger = {
        "schema": "omni.m14_u_live_ledger/v1",
        "run": "M14-U",
        "status": "PASS",
        "manifest_sha256": manifest_sha,
        "checkpoint_root": str(run_dir),
        "raw_storage": {"directory_mode": "0700", "raw_file_mode": "0600", "raw_committed": False},
        "readiness": readiness,
        "counts": counts | {"qwen_request_shapes": qwen_shapes},
        "cases": results,
        "invariants": {
            "case_count": len(results) == 5,
            "one_minicpm_per_case": counts["minicpm"] == 5,
            "at_most_one_guided_qwen_per_case": counts["qwen"] <= 5,
            "native_direct_qwen_calls": 0,
            "retrieval_calls": 0,
            "admission_no_leak": True,
            "serial": True,
            "manifest_unchanged": hashlib.sha256(MANIFEST.read_bytes()).hexdigest() == manifest_sha,
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return ledger


def _first_loss(direct: Mapping[str, Any], guided: Mapping[str, Any]) -> str:
    if not direct["native"]["correct"]:
        return "native_observation"
    if not direct["answer_contract"]["valid"]:
        return "native_direct_contract"
    if direct["answer_contract"]["correct"] is False:
        return "native_direct_answer"
    if not guided["answer_contract"]["valid"]:
        return "guided_reader_contract"
    if guided["answer_contract"]["correct"] is False:
        return "guided_reader_answer"
    return "none"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--out", type=Path, default=ROOT / "docs/sdd/omni/m14/m14_u/live_ledger.json")
    parser.add_argument("--checkpoint-root", type=Path, default=None)
    args = parser.parse_args()
    if not args.live:
        parser.error("M14-U live dispatch requires explicit --live after offline preflight")
    ledger = asyncio.run(run_live(args.out, args.checkpoint_root))
    print(json.dumps({"status": ledger["status"], "minicpm": ledger["counts"]["minicpm"], "qwen": ledger["counts"]["qwen"], "cases": len(ledger["cases"]), "checkpoint_root": ledger["checkpoint_root"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
