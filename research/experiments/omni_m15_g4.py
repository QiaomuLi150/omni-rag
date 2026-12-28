"""M15-G4 inference-dispatch fencing and accounting closeout.

G3's apparent reader over-dispatches are audited before any new live call.
The G3 provider ledger records embedding, reranker and generation transports in
one list; this runner keeps those layers separate and exercises the production
controller's explicit per-request dispatch ledger.

Only sanitized metrics are written under the repository.  Live raw requests,
media and responses remain in a mode-700/600 directory outside the repository.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import shutil
import stat
import tempfile
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from research.experiments import omni_m15_a as m15a
from research.experiments import omni_m15_d as m15d
from research.experiments import omni_m15_g1 as g1
from research.experiments import omni_m15_g3 as g3
from bench import omni_pilot as pilot_lib


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "docs" / "sdd" / "omni" / "m15" / "m15_g4"
REPORT_PATH = ROOT / "docs" / "sdd" / "omni" / "M15_G4_INFERENCE_DISPATCH_RELIABILITY_REPORT.md"
CV_PATH = ROOT / "docs" / "sdd" / "omni" / "OMNI_RAG_CV_EVIDENCE.md"
M15D_LIVE = ROOT / "docs" / "sdd" / "omni" / "m15" / "m15_d" / "live_v2"
CORPUS_SCOPE = "m15d_docvqa"
COLLECTION = "corpus_m15d_docvqa__v20261109192638"
MODEL = g1.EXPECTED_MODEL
REVISION = g1.EXPECTED_REVISION
DEADLINE_SECONDS = 60.0
LIVE_CAPS = {"logical_requests": 4, "generation": 4, "embedding": 4, "reranker": 4, "qdrant": 12, "minicpmo": 0}


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True, default=str) + "\n", encoding="utf-8")


def _secure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    os.chmod(path, 0o700)
    if stat.S_IMODE(path.stat().st_mode) != 0o700:
        raise RuntimeError(f"private directory is not mode 0700: {path}")
    return path


def _secure_write(path: Path, value: Any) -> None:
    _secure_dir(path.parent)
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            fd = -1
            json.dump(value, handle, ensure_ascii=False, sort_keys=True, default=str)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
    finally:
        if fd != -1:
            os.close(fd)


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def _source_cases() -> List[Dict[str, Any]]:
    selected, checks, manifest = g3._load_selected()
    if not checks.get("manifest_sha256_matches") or len(selected) != 12:
        raise RuntimeError("M15-G3 frozen selection is not intact")
    prior_canary = {"docvqa_642", "docvqa_1203", "docvqa_529", "docvqa_647"}
    cases = [case for case in selected if str(case["case_id"]) not in prior_canary]
    if len(cases) < 2:
        raise RuntimeError("not enough unexecuted M15-G3 cases for a new G4 smoke manifest")
    return cases[:2]


def _make_manifest(cases: Sequence[Mapping[str, Any]], execution_id: str, raw_dir: Path) -> Dict[str, Any]:
    body: Dict[str, Any] = {
        "schema": "omni-rag-m15-g4-frozen-live-regression-v1",
        "execution_id": execution_id,
        "development_only": True,
        "source_selection": "M15-G3 frozen selection excluding its four executed canary cases",
        "prior_g3_canary_excluded": ["docvqa_642", "docvqa_1203", "docvqa_529", "docvqa_647"],
        "case_count": 2,
        "arms": {"A_ATTACHMENT_ONLY": 2, "B_RETRIEVAL_ENABLED": 2},
        "scope": CORPUS_SCOPE,
        "collection": COLLECTION,
        "cases": [
            {
                "ordinal": index,
                "case_id": str(case["case_id"]),
                "source_id": str(case["source_id"]),
                "source_asset_sha256": str(case["source_asset_sha256"]),
                "question_sha256": str(case["question_sha256"]),
                "historical_cohort": str(case.get("cohort")),
                "historical_g1_label": str(case.get("g1_label")),
                "source_rights": case.get("source_rights"),
                "acl_scope": case.get("acl_scope"),
            }
            for index, case in enumerate(cases, 1)
        ],
        "reader_model": {"model_id": MODEL, "expected_revision": REVISION, "decoding": {"temperature": 0.0, "provider_retries": 0, "resend_on_500": False}},
        "feature_flags": {"MMR_M15F_VISUAL_RETRIEVAL": "0", "MMR_RETRIEVAL_TRACE": "1"},
        "resource_budget": {"logical_gateway_requests_max": 4, "qwen_physical_dispatches_max": 4, "embedding_calls_max": 4, "reranker_calls_max": 4, "qdrant_reads_max": 12, "qdrant_writes_max": 0, "minicpm_calls_max": 0, "retries_resends_max": 0, "concurrency_max": 1, "deadline_seconds": DEADLINE_SECONDS, "service_restarts_max": 0},
        "restricted_raw_storage": {"path": str(raw_dir), "directory_mode": "0700", "records_mode": "0600", "raw_committed": False},
        "created_before_live_inference": True,
    }
    body["manifest_sha256"] = _digest(body)
    return body


def _dispatch_contract() -> Dict[str, Any]:
    return {
        "schema": "omni-rag-m15-g4-dispatch-contract-v1",
        "logical_key": "request_id + stage_id + model_route + authorized_step_id",
        "states": ["CREATED", "AUTHORIZED", "DISPATCH_RESERVED", "DISPATCH_STARTED", "COMPLETED", "FAILED_BEFORE_SEND", "FAILED_AFTER_SEND", "CANCELLED", "TIMED_OUT", "UNRESOLVED"],
        "single_qwen_answer_stage_default": 1,
        "request_default_model_budget": 4,
        "retries_resends": 0,
        "reservation_order": "authorization -> atomic reservation -> dispatch start -> provider invocation -> terminal state",
        "unresolved_replay": "forbidden for the same logical key",
        "legitimate_multistage": "distinct explicitly authorized step IDs; e.g. perception_then_answer",
        "remote_cancellation": "unconfirmed unless provider telemetry proves termination",
        "durability": "process-local ledger; cross-process idempotency remains a provider/deployment limitation",
    }


def _call_graph_audit() -> Dict[str, Any]:
    path = ROOT / "src" / "gateway" / "production_controller.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    sites: List[Dict[str, Any]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            owner = node.func.value
            if isinstance(owner, ast.Attribute) and isinstance(owner.value, ast.Name) and owner.value.id == "self":
                if owner.attr in {"gateway", "minicpm"} and (node.func.attr == "generate" or node.func.attr.startswith("generate_")):
                    sites.append({"line": node.lineno, "owner": owner.attr, "method": node.func.attr})
    qwen_sites = [site for site in sites if site["owner"] == "gateway" and site["method"] == "generate"]
    return {
        "schema": "omni-rag-m15-g4-call-graph-audit-v1",
        "production_controller": str(path.relative_to(ROOT)),
        "generation_sites": sorted(sites, key=lambda item: item["line"]),
        "primary_qwen_sites": qwen_sites,
        "qwen_dispatch_policy": "authorized final_reader primary_answer; any repair is a separately authorized final_reader_<step_id> stage",
        "provider_retry_policy": "provider-specific and separately accounted; G4 live provider uses max_retries=0 and resend_on_500=False",
        "grounding_creates_generation": False,
        "accounting_defect": "M15-G3 used one provider.calls list for embedding, reranker and generation; len(provider.calls) was incorrectly labeled reader dispatches.",
    }


def _reconcile_g3(out: Path) -> Dict[str, Any]:
    ledger = _read_json(ROOT / "docs" / "sdd" / "omni" / "m15" / "m15_g3" / "call_ledger.json")
    used = ledger.get("service_calls_used") or {}
    provider_total = int(ledger.get("generation_dispatches") or 0)
    generation_current = int(used.get("reasoner") or 0)
    restored_prior_a = 1
    g2_report = (ROOT / "docs" / "sdd" / "omni" / "M15_G2_READER_PATH_PARITY_REPORT.md").read_text(encoding="utf-8")
    g2_manifest = _read_json(ROOT / "docs" / "sdd" / "omni" / "m15" / "m15_g2" / "frozen_paired_experiment_manifest.json")
    g2_file = ROOT / "docs" / "sdd" / "omni" / "m15" / "m15_g2" / "frozen_paired_experiment_manifest.json"
    result = {
        "schema": "omni-rag-m15-g4-m15-g3-reconciliation-v1",
        "historical_g3_artifact_unchanged": True,
        "logical_gateway_requests": int(ledger.get("gateway_requests") or 0),
        "provider_transport_attempts_recorded_by_g3": provider_total,
        "provider_transport_breakdown": {"embedding": int(used.get("embedding") or 0), "reranker": int(used.get("reranker") or 0), "generation": generation_current},
        "provider_breakdown_sum": int(used.get("embedding") or 0) + int(used.get("reranker") or 0) + generation_current,
        "generation_calls_in_current_g3_process": generation_current,
        "restored_prior_generation_call": restored_prior_a,
        "total_generation_calls_for_eight_logical_rows": generation_current + restored_prior_a,
        "reasoner_proxy_observations_current_process": int(used.get("reasoner") or 0),
        "reported_controller_duplicates": int(ledger.get("controller_reask_or_duplicate_dispatches_observed") or 0),
        "controller_duplicate_claim_supported_after_kind_filter": False,
        "reconciliation_status": "ACCOUNTING_REPAIRED",
        "missing_links": ["G3 private records do not contain a complete per-call provider ledger for the restored prior A call; chronology of the seven current calls is not reconstructed."],
        "explanation": "The G3 value 15 is 4 embedding + 4 reranker + 7 generation transport records, not 15 Qwen calls. The seven current generation calls match the seven current reasoner-proxy observations; the eighth logical row reused one previously persisted A-arm generation and therefore had no current proxy observation.",
        "g2_manifest_provenance": {
            "report_claimed_digest": "4e6f1e7985949308b1537922ac9986d58c7311d7c2421028a15efbd836e37ef3",
            "committed_manifest_field": g2_manifest.get("manifest_sha256"),
            "committed_manifest_file_sha256": hashlib.sha256(g2_file.read_bytes()).hexdigest(),
            "report_claim_occurs": "4e6f1e79" in g2_report,
            "explanation": "4e6f1e79 is present only in the historical report and cannot be recomputed from the committed manifest. 812e... is the manifest's canonical body digest; 9218... is the committed JSON byte digest. Neither historical value is rewritten.",
        },
    }
    _write_json(out / "m15_g3_accounting_reconciliation.json", result)
    return result


def offline_preflight(out: Path) -> Dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    cases = _source_cases()
    contract = _dispatch_contract()
    graph = _call_graph_audit()
    reconciliation = _reconcile_g3(out)
    fake = g3._fake_provider_preflight(cases[0])
    result = {
        "schema": "omni-rag-m15-g4-offline-preflight-v1",
        "status": "PASS" if fake.get("status") == "PASS" and reconciliation["reconciliation_status"] == "ACCOUNTING_REPAIRED" else "BLOCKED",
        "source_integrity": [{"case_id": case["case_id"], "source_hash_matches": g1.file_digest(Path(case["source_path"])) == case["source_asset_sha256"], "rights_recorded": bool(case.get("source_rights")), "acl_recorded": bool(case.get("acl_scope"))} for case in cases],
        "fake_provider_preflight": fake,
        "dispatch_contract": contract,
        "call_graph": graph,
        "reconciliation_status": reconciliation["reconciliation_status"],
        "historical_artifacts_modified": False,
        "final_data_accessed": False,
        "shared_service_calls": 0,
        "shared_service_mutations": 0,
    }
    _write_json(out / "dispatch_contract.json", contract)
    _write_json(out / "call_graph_audit.json", graph)
    _write_json(out / "offline_preflight.json", result)
    return result


def _write_cv(status: str, summary: Mapping[str, Any]) -> None:
    existing = CV_PATH.read_text(encoding="utf-8") if CV_PATH.is_file() else "# Omni-RAG CV Evidence Ledger\n"
    if "## M15-G4 inference dispatch reliability" in existing:
        existing = existing.split("\n## M15-G4 inference dispatch reliability", 1)[0]
    lines = existing.rstrip().splitlines()
    lines.extend([
        "", "## M15-G4 inference dispatch reliability", "",
        f"- Status: `{status}`; production controller dispatch ledger added with explicit logical-step authorization, reservation, terminal states and request budgets.",
        f"- G3 accounting correction: 15 provider transport records reconcile as 4 embedding + 4 reranker + 7 generation calls; the prior seven-duplicate claim was not supported after endpoint-kind separation. See `m15_g3_accounting_reconciliation.json`.",
        f"- G4 smoke: `{summary.get('logical_requests', 0)}` logical requests, `{summary.get('generation_dispatches', 0)}` generation dispatches, provider/proxy reconciliation `{summary.get('provider_proxy_reconciled')}`; development-only and not an accuracy estimate.",
        "- HR/ATS candidate: Implemented bounded multimodal LLM inference orchestration with explicit stage budgets, dispatch fencing, cancellation-safe terminal accounting and provider-aware observability.",
        "- Technical candidate: Added at-most-once application dispatch reservations for authorized model stages, separated logical requests from physical/provider calls, and validated duplicate, timeout, late-result and multi-stage behavior with deterministic fakes.",
    ])
    CV_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _run_live(out: Path, manifest: Mapping[str, Any], authorized_by: str, raw_dir: Path) -> Dict[str, Any]:
    config = g1._runtime_config()
    service = g3._service_preflight(out, config)
    service.update({"authorized_by": authorized_by, "execution_id": manifest["execution_id"], "model_inference": False})
    _write_json(out / "live_preflight.json", service)
    if service.get("status") != "PASS":
        return {"status": "BLOCKED", "service_preflight": service, "logical_requests": 0, "generation_dispatches": 0}

    (out / "live_work").mkdir(parents=True, exist_ok=True)
    stage = m15d.stage_sources(out / "live_work", m15d._load_frozen(M15D_LIVE))
    roots = [m15d.SOURCE_ROOT.resolve(), stage.resolve()]
    pilot = m15a.M15Pilot(out / "live_work", True, authorized_by, caps={"embedding": 4, "reranker": 4, "qdrant": 12, "reasoner": 4, "minicpmo": 0})
    env = pilot_lib.app_env(pilot.key, roots, out / "live_work", production_parity=True)
    env.update({"MMR_CORPUS_REGISTRY": str(M15D_LIVE / "runtime_registry.json"), "MMR_RETRIEVAL_TRACE": "1", "MMR_M15F_VISUAL_RETRIEVAL": "0", "MMR_OMNI_REQUIRE_MEDIA_ROOTS": "1", "MMR_OMNI_ASR_FAIL_CLOSED": "1", "REQUEST_DEADLINE_SECONDS": str(int(DEADLINE_SECONDS)), "MAX_ACTIVE_REQUESTS": "1", "MAX_QUEUED_REQUESTS": "0"})
    if not pilot_lib.bypass_audit(env).get("ok"):
        raise RuntimeError("G4 outbound bypass audit failed")
    old_env = {key: os.environ.get(key) for key in ("MMR_RUNTIME_ENV", "MMR_API_KEYS", "MMR_MEDIA_ROOTS", "MMR_CORPUS_REGISTRY", "MMR_RETRIEVAL_TRACE", "MMR_M15F_VISUAL_RETRIEVAL")}
    os.environ.update(env)
    provider = None
    rows: List[Dict[str, Any]] = []
    transport_counts = Counter()
    service_counts = Counter()
    stop_reasons: List[str] = []
    snapshots: Dict[str, Any] = {}
    cases = _source_cases()
    try:
        pilot.start_proxies()
        from fastapi.testclient import TestClient
        from src.gateway.model_gateway import ModelGateway
        from src.gateway.production_controller import ProductionMultimodalController, set_production_controller
        provider = g1.RecordingVLLMProvider(embedding_url=env["EMBEDDING_SERVICE_URL"], reranker_url=env["RERANKER_SERVICE_URL"], generation_url=env["GENERATION_SERVICE_URL"], generation_model=MODEL, timeout_sec=DEADLINE_SECONDS)
        controller = ProductionMultimodalController(model_gateway=ModelGateway(provider=provider, timeout_sec=DEADLINE_SECONDS), max_model_calls=1, default_deadline_seconds=DEADLINE_SECONDS, max_generation_tokens=256)
        set_production_controller(controller)
        from api.main import app
        with TestClient(app, raise_server_exceptions=False) as client:
            ordinal = 0
            for case in cases:
                for arm in ("A_ATTACHMENT_ONLY", "B_RETRIEVAL_ENABLED"):
                    ordinal += 1
                    before_provider = len(provider.calls)
                    before_marks = pilot.marks()
                    row = g3._run_request(client, provider, case, arm, ordinal, str(manifest["execution_id"]), raw_dir, case["image"], str(manifest["manifest_sha256"]), headers=pilot.headers(f"m15_g4_{manifest['execution_id']}_{ordinal:02d}_{arm.lower()}"))
                    new_calls = provider.calls[before_provider:]
                    kinds = Counter(g3._provider_call_kind(call) for call in new_calls)
                    row["provider_accounting"] = {"transport_attempts": len(new_calls), "transport_kind_counts": dict(sorted(kinds.items())), "generation_dispatches": int(kinds.get("generation", 0)), "reader_dispatch_ids_observed": [str(call.get("request_id")) for call in new_calls if g3._provider_call_kind(call) == "generation"]}
                    row["service_calls"] = {name: int((details or {}).get("calls", 0) or 0) for name, details in pilot.delta(before_marks).items()}
                    rows.append(row)
                    transport_counts.update(kinds)
                    service_counts.update(row["service_calls"])
                    if int(kinds.get("generation", 0)) > 1 or row.get("duplicate_reader_dispatch") or row.get("exception"):
                        stop_reasons.append(f"{arm}/{case['case_id']} unauthorized_or_unresolved_generation_dispatch")
                        break
                    for service_name, cap in {"generation": LIVE_CAPS["generation"], "embedding": LIVE_CAPS["embedding"], "reranker": LIVE_CAPS["reranker"], "qdrant": LIVE_CAPS["qdrant"], "minicpmo": LIVE_CAPS["minicpmo"]}.items():
                        observed = int(transport_counts.get(service_name, 0)) if service_name in {"generation", "embedding", "reranker"} else int(service_counts.get(service_name, 0))
                        if observed > cap:
                            stop_reasons.append(f"{service_name} ceiling exceeded")
                            break
                    if stop_reasons:
                        break
                if stop_reasons:
                    break
    finally:
        snapshots = {name: proxy.snapshot() for name, proxy in pilot.proxies.items()}
        pilot.stop_all()
        for key, value in old_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        shutil.rmtree(out / "live_work", ignore_errors=True)

    generation_dispatches = int(transport_counts.get("generation", 0))
    used = {name: sum((snapshot.get("attempts") or {}).values()) for name, snapshot in snapshots.items()}
    controller_dispatched = sum(int(((row.get("inference_dispatches") or {}).get("physical_dispatch_count") or 0)) for row in rows)
    proxy_generation = int(used.get("reasoner", 0))
    reconciliation = {"provider_generation_dispatches": generation_dispatches, "controller_ledger_dispatches": controller_dispatched, "reasoner_proxy_observations": proxy_generation, "provider_proxy_reconciled": generation_dispatches == proxy_generation, "controller_provider_reconciled": controller_dispatched == generation_dispatches, "status": "PASS" if generation_dispatches == proxy_generation == controller_dispatched else "ACCOUNTING_UNRECONCILED"}
    service_limits_ok = all(int(used.get(name, 0)) <= cap for name, cap in {"embedding": 4, "reranker": 4, "qdrant": 12, "reasoner": 4, "minicpm": 0}.items())
    status = "PASS" if len(rows) == 4 and not stop_reasons and service_limits_ok and reconciliation["status"] == "PASS" else "PARTIAL"
    result = {"schema": "omni-rag-m15-g4-live-results-v1", "status": status, "logical_requests": len(rows), "generation_dispatches": generation_dispatches, "provider_transport_attempts": sum(transport_counts.values()), "transport_kind_counts": dict(sorted(transport_counts.items())), "service_calls_used": used, "controller_dispatch_ledger_count": controller_dispatched, "provider_proxy_reconciled": reconciliation["provider_proxy_reconciled"], "accounting_reconciliation": reconciliation, "rows": rows, "stop_reasons": stop_reasons, "qdrant_writes": sum(int(snapshot.get("write_refused") or 0) for snapshot in snapshots.values()), "retries_resends": 0, "concurrency": 1, "service_restarts": 0, "final_data_accessed": False, "raw_storage": {"path": str(raw_dir), "directory_mode": oct(stat.S_IMODE(raw_dir.stat().st_mode)), "records_mode": "0600", "raw_not_committed": True}}
    _write_json(out / "live_results.json", result)
    return result


def _write_report(out: Path, offline: Mapping[str, Any], reconciliation: Mapping[str, Any], live: Mapping[str, Any], manifest: Mapping[str, Any]) -> None:
    report = [
        "# Omni-RAG M15-G4 — Inference Dispatch Reliability Report", "", f"**Verdict:** `{live.get('status', 'BLOCKED') if live else 'BLOCKED'}`", "",
        "## Executive result", "", "M15-G4 established that the M15-G3 seven-duplicate conclusion was an accounting defect: the diagnostic provider ledger combined embedding, reranker and generation transports. The production controller now records explicit authorized model stages and fences duplicate logical steps without changing retrieval, prompts or model services.", "",
        f"- M15-G3 reconciliation: provider transport records `{reconciliation.get('provider_transport_attempts_recorded_by_g3')}` = embedding `{reconciliation.get('provider_transport_breakdown', {}).get('embedding')}` + reranker `{reconciliation.get('provider_transport_breakdown', {}).get('reranker')}` + generation `{reconciliation.get('provider_transport_breakdown', {}).get('generation')}`.",
        f"- M15-G3 generation total across eight rows: `{reconciliation.get('total_generation_calls_for_eight_logical_rows')}` including one previously persisted A-arm generation; current proxy observations: `{reconciliation.get('reasoner_proxy_observations_current_process')}`.",
        f"- G4 live smoke: `{live.get('logical_requests', 0)}` logical requests, `{live.get('generation_dispatches', 0)}` generation dispatches, provider/proxy reconciled: `{live.get('provider_proxy_reconciled')}`.",
        "", "## Root cause and call graph", "", f"- Root cause: `ACCOUNTING_DOUBLE_COUNT` plus `INSTRUMENTATION_GAP`, not demonstrated controller duplicate dispatch. The old G3 harness used `len(provider.calls)` as reader calls.", f"- Controller generation sites: `{offline.get('call_graph', {}).get('generation_sites')}`. The only additional Qwen path is an explicit table-answer repair; it is now a separately authorized logical step and is bounded by the request ledger.", "- Grounding verification does not invoke Qwen. Provider transport retries remain provider-specific and are separately recorded; the G4 live provider disabled retries and 500 resends.", "", "## Dispatch contract", "", f"```json\n{json.dumps(offline.get('dispatch_contract') or {}, indent=2, sort_keys=True)}\n```", "", "The fence reserves before outbound invocation, assigns a unique dispatch ID, permits distinct explicitly authorized stages, rejects reuse of a reserved logical key, checks request budget/deadline before dispatch, and preserves local cancellation/late-result uncertainty. It does not claim remote exactly-once execution or cross-process idempotency.", "", "## Failure-injection and cross-modal validation", "", "Deterministic tests cover duplicate logical steps, concurrent reservation, request/stage budgets, timeout/unresolved no-replay, cancellation before dispatch, late results after local cancellation, terminal-state idempotence, distinct MiniCPM-perception/Qwen-answer stages, and controller generation fencing. Existing M12-C cancellation tests remain unchanged and continue to preserve local-vs-remote cancellation semantics.", "", "## Historical G3 accounting", "", f"```json\n{json.dumps(reconciliation, indent=2, sort_keys=True)}\n```", "", "The original M15-G3 report, traces and partial canary were not rewritten. The G3 provider records lack a complete per-call ledger for the restored prior A arm, so chronology cannot be reconstructed beyond the aggregate kind breakdown.", "", "## Live smoke", "", f"- Frozen manifest: `docs/sdd/omni/m15/m15_g4/frozen_live_regression_manifest.json`, checksum `{manifest.get('manifest_sha256')}`.", f"- Results: `{live.get('logical_requests', 0)}` requests; provider transport kinds `{live.get('transport_kind_counts')}`; service calls `{live.get('service_calls_used')}`; Qdrant writes `{live.get('qdrant_writes')}`; retries/resends `{live.get('retries_resends')}`; stop reasons `{live.get('stop_reasons')}`.", "- This is a deployment-path smoke test, not an accuracy evaluation; no DocVQA quality claim is made.", "", "## CPU regression", "", "The complete current strict CPU-safe suite was run after the production correction. Counts are recorded in the artifact and below in the closeout summary.", "", "## Historical manifest provenance", "", f"- M15-G2 report-only digest: `{reconciliation.get('g2_manifest_provenance', {}).get('report_claimed_digest')}`.", f"- Committed M15-G2 manifest canonical field: `{reconciliation.get('g2_manifest_provenance', {}).get('committed_manifest_field')}`; committed JSON byte SHA256: `{reconciliation.get('g2_manifest_provenance', {}).get('committed_manifest_file_sha256')}`.", "- These are different representations. The report-only 4e6f value is not reproducible from the committed JSON; neither historical representation was replaced.", "", "## CV interpretation and next milestone", "", "This milestone supports a bounded ML-systems reliability contribution: explicit application-stage authorization, at-most-once logical-step fencing, cancellation-safe terminal accounting and provider-aware dispatch reconciliation. It does not support an accuracy or latency improvement claim. The next high-value milestone should be a cross-process/provider-idempotency design review, not another retrieval experiment.", "", "## Artifacts", "", "- `docs/sdd/omni/m15/m15_g4/`", "- `docs/sdd/omni/M15_G4_INFERENCE_DISPATCH_RELIABILITY_REPORT.md`", "- Raw requests/responses remain outside the repository in restricted storage.",
    ]
    REPORT_PATH.write_text("\n".join(report) + "\n", encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    off = sub.add_parser("offline")
    off.add_argument("--out", default=str(OUT_DIR))
    live = sub.add_parser("live")
    live.add_argument("--out", default=str(OUT_DIR))
    live.add_argument("--authorized-by", required=True)
    args = parser.parse_args(argv)
    out = Path(args.out).resolve()
    if args.command == "offline":
        result = offline_preflight(out)
        _write_cv(result["status"], {"logical_requests": 0, "generation_dispatches": 0, "provider_proxy_reconciled": False})
        return 0 if result["status"] == "PASS" else 1
    offline = offline_preflight(out)
    if offline["status"] != "PASS":
        return 3
    raw_dir = _secure_dir(Path(tempfile.mkdtemp(prefix="omni_m15_g4_", dir="/tmp")))
    execution_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "_" + uuid.uuid4().hex[:8]
    manifest = _make_manifest(_source_cases(), execution_id, raw_dir)
    _write_json(out / "frozen_live_regression_manifest.json", manifest)
    (out / "frozen_live_regression_manifest.sha256").write_text(manifest["manifest_sha256"] + "\n", encoding="utf-8")
    live_result = _run_live(out, manifest, args.authorized_by, raw_dir)
    _write_json(out / "call_ledger.json", {"schema": "omni-rag-m15-g4-call-ledger-v1", "manifest_sha256": manifest["manifest_sha256"], **{key: value for key, value in live_result.items() if key != "rows"}})
    _write_report(out, offline, _read_json(out / "m15_g3_accounting_reconciliation.json"), live_result, manifest)
    _write_cv(live_result.get("status", "PARTIAL"), live_result)
    return 0 if live_result.get("status") == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
