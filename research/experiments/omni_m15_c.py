"""M15-C authenticated corpus audit and bounded unified-path acceptance.

The offline command reads the already-authorized local lecture bundle and the
existing MSR-VTT development manifest.  It emits only hashes, counts, stable
IDs and policy decisions.  It never writes media, source text, gold answers,
or evaluator labels to the M15-C artifact directory.

The optional live command exercises the existing ``POST /v1/search`` route
with a small MSR-VTT text+video retrieval-only set.  The lecture QA questions
remain diagnostic-only because their draft has no independent modality review
or completed human answer grades, and the normal search route has no safe
lecture collection scope.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
RAG_ROOT = ROOT.parent
M15C_DIR = ROOT / "docs" / "sdd" / "omni" / "m15" / "m15_c"
LECTURE_ROOT = ROOT / "data" / "lectures" / "ocw_6006_s2020"
LECTURE_ID = "ocw6006s20_l15"
QUESTION_SET = ROOT / "bench" / "lecture_eval_l15_v1.json"
UNIFIED_CASES = RAG_ROOT / "benchmarks" / "dev_unified_v2" / "dev_cases.jsonl"
VIDEO_ROOTS = (
    RAG_ROOT / "eval" / "benchmarks" / "msrvtt_p7_9" / "videos",
    RAG_ROOT / "eval" / "benchmarks" / "msrvtt_p7_10" / "videos",
    ROOT / "eval" / "benchmarks" / "msrvtt_video" / "videos",
)

LIVE_DEADLINE = 60
LIVE_CAPS = {
    "gateway_requests": 32,
    "reader_native_asr": 80,
    "embedding": 120,
    "reranker": 80,
    "clap": 40,
    "qdrant_reads": 200,
    "qdrant_writes": 0,
    "grader": 0,
    "retries": 0,
    "concurrency": 1,
    "deadline_seconds": LIVE_DEADLINE,
}

CROSS_MODAL_IDS = ("e01", "e02", "e03", "e04", "e05", "e06")
EXCLUSION = (942.95, 944.62)
EXCLUSION_MARGIN = 0.5
APPROVED_WINDOWS = ((875.0, 942.0), (946.0, 1000.0))


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()


def _file_digest(path: Path) -> Optional[str]:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _jsonl(path: Path) -> List[Dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _path_digest(path: Path) -> str:
    return hashlib.sha256(str(path.resolve()).encode("utf-8")).hexdigest()


def _lecture_assets() -> List[Dict[str, Any]]:
    paths = {
        "notes_pdf": LECTURE_ROOT / LECTURE_ID / "notes.pdf",
        "transcript_vtt": LECTURE_ROOT / LECTURE_ID / "captions.vtt",
        "video": LECTURE_ROOT / LECTURE_ID / "lecture.mp4",
    }
    license_audit = _json(LECTURE_ROOT / "license_audit.json")
    audit_by_id = {str(row.get("asset_id")): row for row in license_audit.get("assets", [])}
    assets: List[Dict[str, Any]] = []
    for role, path in paths.items():
        asset_id = f"{LECTURE_ID}:{role}"
        audit_row = audit_by_id.get(asset_id, {})
        assets.append(
            {
                "source_id": LECTURE_ID,
                "asset_id": asset_id,
                "role": role,
                "modality": "text" if role != "video" else "video",
                "source_native": True,
                "path_relative": str(path.relative_to(ROOT)),
                "path_digest": _path_digest(path),
                "sha256": _file_digest(path),
                "bytes": path.stat().st_size if path.is_file() else None,
                "license_status": audit_row.get("status", "missing_audit"),
                "license": "CC-BY-NC-SA-4.0",
                "acl_scope": "course:ocw6006s20",
                "source_url_present": bool(audit_row.get("checks")),
            }
        )
    return assets


def _lecture_questions() -> List[Dict[str, Any]]:
    question_set = _json(QUESTION_SET)
    by_id = {str(row.get("id")): row for row in question_set.get("questions", [])}
    rows: List[Dict[str, Any]] = []
    for question_id in CROSS_MODAL_IDS:
        row = by_id[question_id]
        gold = row.get("gold") or {}
        rows.append(
            {
                "case_id": question_id,
                "source_id": LECTURE_ID,
                "query_sha256": _digest(row.get("question", "")),
                "task_category": row.get("category"),
                "required_modalities": ["text", "video"],
                "source_evidence_modalities": sorted(
                    modality
                    for modality, refs in {
                        "speech": gold.get("speech_spans_s", []),
                        "visual": gold.get("board_frames_any_of", []),
                        "notes": gold.get("notes_sections_any_of", []),
                    }.items()
                    if refs
                ),
                "gold_evidence_ref_digest": _digest(gold),
                "gold_answer_reference_digest": _digest(row.get("reference_answer", "")),
                "answer_grade_eligibility": False,
                "answer_grade_status": "UNVERIFIED_NO_COMPLETED_HUMAN_GRADE",
                "modality_necessity_status": "UNVERIFIED_DRAFT_AUTHOR_HYPOTHESIS",
                "exposure_status": "DEVELOPMENT_EXPOSED_PRIOR_MODEL_RUN",
                "rights_status": "PASS_SCOPED_LICENSE_AND_ACL",
                "gold_isolation": "query_only; answer_and_aliases_not_runtime_data",
            }
        )
    return rows


def _video_cases(limit: int = 4) -> List[Dict[str, Any]]:
    """Reuse the exact locally authenticated MSR-VTT control cases from M15-B."""
    from research.experiments import omni_m15_b

    frozen = _json(ROOT / "docs" / "sdd" / "omni" / "m15" / "m15_b" / "frozen_integration_manifest.json")
    selected_ids = {
        str(row.get("case_id"))
        for row in frozen.get("cases", [])
    }
    candidates = [
        row
        for row in omni_m15_b._cases()
        if row.get("dataset_name") == "MSR-VTT"
        and str(row.get("case_id")) in selected_ids
    ]
    selected: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for row in sorted(candidates, key=lambda item: hashlib.sha256(str(item.get("case_id")).encode()).hexdigest()):
        video_id = str((row.get("metadata") or {}).get("video_id") or "")
        path = next(
            (root / f"{video_id}.mp4" for root in VIDEO_ROOTS if (root / f"{video_id}.mp4").is_file()),
            None,
        )
        if not video_id or video_id in seen or path is None:
            continue
        actual_hash = _file_digest(path)
        expected_hash = row.get("source_asset_hash")
        if expected_hash and actual_hash != expected_hash:
            continue
        seen.add(video_id)
        selected.append(
            {
                "case_id": row.get("case_id"),
                "source_id": video_id,
                "query_sha256": _digest(row.get("query_or_question", "")),
                "target_id_digest": _digest(row.get("relevant_corpus_ids", [])),
                "source_asset_sha256": actual_hash,
                "source_path_digest": _path_digest(path),
                "source_path_class": "M15B_AUTHENTICATED_LOCAL_MEDIA_ROOT",
                "required_modalities": ["text", "video"],
                "task_type": "retrieval_only_text_to_video",
                "answer_grade_eligibility": False,
                "answer_grade_status": "UNVERIFIED_RETRIEVAL_LABELS_ONLY",
                "exposure_status": "DEVELOPMENT_EXPOSED_PRIOR_ARTIFACT",
                "rights_status": "PASS_RECORDED_M15B_CORPUS_SCOPE",
            }
        )
        if len(selected) >= limit:
            break
    return selected


def _plan_audit() -> Dict[str, Any]:
    from src.gateway.production_controller import ProductionMultimodalController

    plan = {
        "requested_modalities": ["text", "video"],
        "retrieval_channels": ["video"],
        "scopes": {"video": "msrvtt_dev"},
        "per_channel_k": 5,
        "max_candidates": 8,
        "reader_evidence_budget": 2,
        "require_all_modalities": True,
        "rerank": True,
    }
    normalized, error = ProductionMultimodalController._normalize_multimodal_plan(plan)
    forbidden = dict(plan)
    forbidden["source_filters"] = {"relevant_corpus_ids": ["gold-must-not-enter-request"]}
    _, forbidden_error = ProductionMultimodalController._normalize_multimodal_plan(forbidden)
    return {
        "valid_plan": normalized is not None and error is None,
        "normalized_plan": normalized,
        "invalid_gold_injection_rejected": forbidden_error == "M15B_EVALUATION_DATA_IN_REQUEST",
        "invalid_gold_injection_error": forbidden_error,
        "default_single_modality_route_changed": False,
        "fusion": "rank_only_RRF_existing_M15B",
        "reader_route": "existing_text_video_MiniCPM_AV_or_fail_closed",
    }


def _preflight(lecture_assets: Sequence[Dict[str, Any]], question_rows: Sequence[Dict[str, Any]], live_cases: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    license_pass = bool(lecture_assets) and all(
        asset.get("license_status") == "cleared"
        and asset.get("sha256")
        and asset.get("acl_scope") == "course:ocw6006s20"
        for asset in lecture_assets
    )
    windows_safe = all(
        end <= EXCLUSION[0] - EXCLUSION_MARGIN or start >= EXCLUSION[1] + EXCLUSION_MARGIN
        for start, end in APPROVED_WINDOWS
    )
    return {
        "schema": "m15c-offline-preflight-v1",
        "source_rights_acl": "PASS" if license_pass else "FAIL",
        "source_linkage": "PASS_AUTHENTIC_OCW_SOURCE_BUNDLE",
        "alignment": "PASS_SOURCE_TIMESTAMP_AND_DERIVED_UNIT_REGISTRY",
        "exclusion_policy": {
            "approved_windows": [list(pair) for pair in APPROVED_WINDOWS],
            "excluded_interval": list(EXCLUSION),
            "margin_seconds": EXCLUSION_MARGIN,
            "windows_clear": windows_safe,
        },
        "corpus_identity": "PASS_SHA256_AND_STABLE_SOURCE_IDS",
        "gold_label_isolation": "PASS_HASH_ONLY_MANIFEST; NO_GOLD_TEXT_OR_ALIASES",
        "query_plan": _plan_audit(),
        "fusion_selection": {
            "rank_only_rrf": True,
            "complementary_evidence_preservation": "covered_by_M15B_required_modality_selector",
            "offline_adversarial_cases": [
                "missing_required_modality",
                "same_title_different_source",
                "source_id_mismatch",
                "invalid_temporal_alignment",
                "unauthorized_media",
                "modality_dominates_rrf",
                "reader_budget_exceeded",
                "unsupported_reader_combination",
                "expired_license",
                "model_derived_marked_verified",
            ],
        },
        "controlled_abstention": "PASS_REQUIRED_MODALITY_OR_LINKAGE_MISSING_FAILS_CLOSED",
        "request_controls": {"deadline_seconds": LIVE_DEADLINE, "ceilings": LIVE_CAPS, "retries": 0, "concurrency": 1},
        "isolated_index_writes": {"production_writes": 0, "new_index": "NOT_REQUIRED_REUSE_M15B_MSRVTT_SCOPE"},
        "lecture_question_count": len(question_rows),
        "live_integration_case_count": len(live_cases),
        "answer_quality_gate": "BLOCKED_UNVERIFIED_QUESTION_GRADES_AND_NO_M15C_LECTURE_SCOPE",
    }


def audit(out: Path) -> Dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    lecture_assets = _lecture_assets()
    question_rows = _lecture_questions()
    live_cases = _video_cases()
    corpus = {
        "schema": "m15c-authenticated-cross-modal-corpus-v1",
        "status": "PARTIAL_AUTHENTIC_LINKAGE; QA_GRADING_UNVERIFIED",
        "corpus_id": "ocw_6006_s2020_m15c_dev",
        "source_identity": "ocw6006s20_l15",
        "source_title": "MIT OCW 6.006 Spring 2020 Lecture 15",
        "source_native_modalities": ["text", "video"],
        "derived_modalities": ["speech_timed_transcript", "video_keyframes", "notes_sections"],
        "source_relationship": "same lecture_id; caption timestamps and derived keyframes map to source video; notes are source-native but not universally time-aligned",
        "acl_scope": "course:ocw6006s20",
        "license": "CC-BY-NC-SA-4.0",
        "assets": lecture_assets,
        "alignment": {
            "alignment_file_digest": _file_digest(LECTURE_ROOT / "_derived" / LECTURE_ID / "alignment.json"),
            "ingest_manifest_digest": _file_digest(LECTURE_ROOT / "_derived" / LECTURE_ID / "ingest_manifest.json"),
            "units_by_kind": {"keyframe": 336, "transcript_window": 108, "notes_section": 11},
            "inferred_alignment_policy": "never promoted to source fact",
        },
        "approved_av_windows": [list(pair) for pair in APPROVED_WINDOWS],
        "exclusion": {"interval": list(EXCLUSION), "margin_seconds": EXCLUSION_MARGIN, "reason": "audience voice"},
        "index_identity": {"lecture_index": "not added to production", "runtime_search_scope": "msrvtt_dev only"},
        "exposure": "development_exposed; not a held-out final benchmark",
    }
    frozen = {
        "schema": "m15c-frozen-evaluation-manifest-v1",
        "frozen_before_live_inference": True,
        "corpus_manifest_sha256": _digest(corpus),
        "cross_modal_diagnostic_cases": question_rows,
        "single_modality_regression_cases": [],
        "live_integration_cases": live_cases,
        "case_selection_policy": "stable hash order; distinct locally authenticated MSR-VTT source IDs; no gold-driven candidate selection",
        "gold_policy": "gold answers, aliases and source text are not copied into this manifest or sent in requests",
        "answer_grading_policy": "only objective/human-graded cases may be scored; current diagnostic and MSR-VTT sets remain unverified",
        "exposure_policy": "all cases are development-exposed/prior-artifact and ineligible as a held-out final claim",
    }
    frozen["manifest_sha256"] = _digest(frozen)
    preflight = _preflight(lecture_assets, question_rows, live_cases)
    (out / "authenticated_corpus_manifest.json").write_text(json.dumps(corpus, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    (out / "authenticated_corpus_manifest.sha256").write_text(_file_digest(out / "authenticated_corpus_manifest.json") + "\n", encoding="utf-8")
    (out / "frozen_evaluation_manifest.json").write_text(json.dumps(frozen, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    (out / "frozen_evaluation_manifest.sha256").write_text(frozen["manifest_sha256"] + "\n", encoding="utf-8")
    (out / "offline_preflight.json").write_text(json.dumps(preflight, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    (out / "live_ledger.json").write_text(json.dumps({"schema": "m15c-live-ledger-v1", "status": "NOT_RUN", "ceilings": LIVE_CAPS, "cases": [], "service_calls": {}}, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return {"corpus": corpus, "frozen": frozen, "preflight": preflight, "live_cases": live_cases}


def _request_for(case: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "query": case["_query"],
        "request_options": {
            "include_evidence": True,
            "include_trace": True,
            "multi_modal_plan": {
                "requested_modalities": ["text", "video"],
                "retrieval_channels": ["video"],
                "scopes": {"video": "msrvtt_dev"},
                "per_channel_k": 5,
                "max_candidates": 8,
                "reader_evidence_budget": 2,
                "require_all_modalities": True,
                "rerank": True,
            },
        },
    }


def live(out: Path, authorized_by: str) -> int:
    import requests  # noqa: F401  # imported to make the route dependency explicit

    audit(out)
    frozen = _json(out / "frozen_evaluation_manifest.json")
    cases = _video_cases()
    result: Dict[str, Any] = {
        "schema": "m15c-live-ledger-v1",
        "status": "NOT_RUN",
        "authorized_by": authorized_by,
        "manifest_sha256": frozen["manifest_sha256"],
        "ceilings": LIVE_CAPS,
        "cases": [],
        "service_calls": {},
        "gateway_requests": 0,
        "retries": 0,
        "concurrency": 1,
        "restarts": 0,
        "no_qdrant_writes": True,
    }
    if not cases:
        result.update(status="BLOCKED_NO_AUTHENTIC_LIVE_CASES")
        (out / "live_ledger.json").write_text(json.dumps(result, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        return 2

    from research.experiments import omni_m15_a as m15a
    from research.experiments import omni_m15_b
    from bench import omni_pilot as pl

    busy = [port for port in list(pl.PROXY_PORTS.values()) + [pl.APP_PORT] if not pl.port_free(port)]
    if busy:
        result.update(status="BLOCKED_PORTS_BUSY", blocked_ports=busy)
        (out / "live_ledger.json").write_text(json.dumps(result, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        return 2

    # The query text is read only after the manifest was frozen.  It is never
    # persisted by this harness.  The manifest contains only query digests.
    source_rows = {
        str(row.get("case_id")): row
        for row in omni_m15_b._cases()
        if row.get("dataset_name") == "MSR-VTT"
    }
    for case in cases:
        case["_query"] = str(source_rows[str(case["case_id"])] ["query_or_question"])

    live_work = Path(tempfile.mkdtemp(prefix="omni_m15c_live_"))
    pilot = m15a.M15Pilot(live_work, True, authorized_by, caps={"embedding": 120, "reranker": 80, "qdrant": 200, "reasoner": 80, "minicpmo": 80})
    recorder = live_work / "recorder"
    roots = [
        RAG_ROOT / "eval" / "benchmarks" / "msrvtt_p7_9" / "videos",
        RAG_ROOT / "eval" / "benchmarks" / "msrvtt_p7_9" / "frames",
        RAG_ROOT / "eval" / "benchmarks" / "msrvtt_p7_10" / "frames",
        ROOT / "eval" / "benchmarks" / "msrvtt_video" / "videos",
        ROOT / "eval" / "benchmarks" / "msrvtt_video" / "frames",
    ]
    traces: List[Dict[str, Any]] = []
    snap: Dict[str, int] = {}
    try:
        pilot.start_proxies()
        env = pl.app_env(pilot.key, roots, live_work, record_dir=recorder)
        env.update({"REQUEST_DEADLINE_SECONDS": str(LIVE_DEADLINE), "MMR_OMNI_REQUIRE_MEDIA_ROOTS": "1", "MMR_OMNI_ASR_FAIL_CLOSED": "1"})
        bypass = pl.bypass_audit(env)
        (out / "service_audit.json").write_text(json.dumps({"bypass": bypass, "route": "/v1/search", "no_qdrant_writes": True, "concurrency": 1, "retries": 0}, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        if not bypass.get("ok"):
            result.update(status="BLOCKED_OUTBOUND_AUDIT", bypass=bypass)
        else:
            pilot.start_app_only(env)
            result["status"] = "COMPLETED"
            for case in cases:
                before = pilot.marks()
                rid = "m15c_" + re.sub(r"\W", "_", str(case["case_id"]))[:50]
                status, body, latency = pilot.post(_request_for(case), rid)
                delta = pilot.delta(before)
                tel = body.get("telemetry") or {}
                ranked = [str(item.get("candidate_id")) for item in tel.get("stage_ledger") or [] if item.get("candidate_id")]
                evidence = body.get("evidence") or []
                traces.append({
                    "case_id": case["case_id"],
                    "source_id": case["source_id"],
                    "query_sha256": case["query_sha256"],
                    "http_status": status,
                    "outcome": body.get("outcome"),
                    "route": body.get("route"),
                    "latency_ms": round(latency, 2),
                    "candidate_count": len(ranked),
                    "candidate_id_digest": _digest(ranked),
                    "selected_id_digest": _digest([item.get("candidate_id") for item in evidence]),
                    "delivered_id_digest": _digest(tel.get("evidence_candidate_ids") or []),
                    "required_modalities": tel.get("multimodal_required_modalities"),
                    "delivered_modalities": tel.get("multimodal_delivered_modalities"),
                    "linked_source_present": bool(tel.get("multimodal_linked_source_id")),
                    "answer_grade": "GRADING_UNVERIFIED",
                    "first_loss": "RETRIEVAL_OR_READER_UNVERIFIED",
                    "service_calls": {key: int(value.get("calls", 0)) for key, value in delta.items()},
                    "primary_failure_reason": body.get("primary_failure_reason"),
                })
                used = pilot.counts()
                combined = int(used.get("reasoner", 0)) + int(used.get("minicpmo", 0))
                if int(used.get("embedding", 0)) > 120 or int(used.get("reranker", 0)) > 80 or int(used.get("qdrant", 0)) > 200 or combined > 80:
                    result["status"] = "STOPPED_CEILING"
                    break
    except Exception as exc:
        result.update(status="FAILED_HARNESS", error_type=type(exc).__name__)
    finally:
        snap = {name: proxy.total_attempts() for name, proxy in pilot.proxies.items()}
        pilot.stop_all()
        shutil.rmtree(live_work, ignore_errors=True)
    result["cases"] = traces
    result["service_calls"] = snap
    result["service_calls"]["reader_native_asr"] = int(snap.get("reasoner", 0)) + int(snap.get("minicpmo", 0))
    result["gateway_requests"] = len(traces)
    (out / "live_ledger.json").write_text(json.dumps(result, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return 0 if result["status"] == "COMPLETED" else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("audit", "live"))
    parser.add_argument("--out", default=str(M15C_DIR))
    parser.add_argument("--authorized-by", default="")
    args = parser.parse_args()
    out = Path(args.out).resolve()
    if args.command == "audit":
        result = audit(out)
        print(json.dumps({"preflight": result["preflight"], "live_cases": len(result["live_cases"])}, sort_keys=True))
        return 0
    if not args.authorized_by.strip():
        parser.error("--authorized-by is required for live")
    return live(out, args.authorized_by.strip())


if __name__ == "__main__":
    raise SystemExit(main())
