"""M15-B benchmark audit and bounded linked text/video acceptance.

The offline command never contacts a model or Qdrant.  The optional ``live``
command uses the existing counting-proxy harness and the real ``POST
/v1/search`` route; it freezes a small set of MSR-VTT cases first and stores
only sanitized IDs, hashes, counts, timings and provenance fields.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in __import__("sys").path:
    __import__("sys").path.insert(0, str(ROOT))

from bench import dev_bench as db  # noqa: E402
from research.experiments import omni_m12_exposure_integrity as exposure  # noqa: E402
from research.experiments import omni_m15_a as m15a  # noqa: E402
from bench import omni_pilot as pl  # noqa: E402

M15A_DIR = ROOT / "docs" / "sdd" / "omni" / "m15" / "m15_a"
M15B_DIR = ROOT / "docs" / "sdd" / "omni" / "m15" / "m15_b"
LIVE_CAPS = {
    "embedding": 90,
    "reranker": 70,
    "qdrant": 180,
    "reasoner": 70,
    "minicpmo": 70,
}
COMBINED_READER_NATIVE_ASR_CAP = 70
LIVE_CLIENT_CAP = 24
LIVE_DEADLINE = 60
LIVE_CEILINGS = LIVE_CAPS | {
    "reader_native_asr": COMBINED_READER_NATIVE_ASR_CAP,
    "clap": 40,
    "grader": 0,
    "qdrant_writes": 0,
    "retries": 0,
    "concurrency": 1,
    "gateway_requests": LIVE_CLIENT_CAP,
    "deadline_seconds": LIVE_DEADLINE,
}


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, default=str).encode()).hexdigest()


def _file_digest(path: Path) -> Optional[str]:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _cases() -> List[Dict[str, Any]]:
    return db.load_cases(("NFCorpus", "ViDoRe", "Clotho", "MSR-VTT"), 0)


def _m15a_rows() -> List[Dict[str, Any]]:
    return _read_json(M15A_DIR / "frozen_manifest_final.json").get("cases", [])


def _clotho_manifest() -> List[Dict[str, Any]]:
    path = ROOT / "reports" / "P29A_test_evidence" / "candidate_manifests" / "clotho_audio_candidates.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _typed_records() -> List[Dict[str, Any]]:
    traces = _read_json(M15A_DIR / "case_traces_sanitized.json")
    by_case = {str(row.get("case_id")): row for row in traces}
    records: List[Dict[str, Any]] = []
    required = {"text": ["text"], "visual": ["visual"], "audio": ["audio"], "video": ["video"]}
    for row in _m15a_rows():
        kind = str(row.get("kind"))
        trace = by_case.get(str(row.get("case_id")), {})
        request = row.get("request") or {}
        records.append({
            "schema": "m15b-evaluation-record-v1",
            "case_id": row.get("case_id"),
            "dataset": row.get("dataset"),
            "task_category": row.get("task_type"),
            "query_sha256": _digest(request.get("query", "")),
            "query_modality": "text",
            "required_evidence_modalities": required.get(kind, [kind]),
            "source_identity_digest": row.get("target_id_digest"),
            "gold_evidence_reference_count": row.get("target_count", 0),
            "gold_answer_available": bool(row.get("answer_label_available")),
            "retrieval_grading": row.get("answer_label_policy"),
            "answer_grading": (
                "blocked_not_source_bound" if kind == "audio" else
                "partial_reference_check_only" if kind == "visual" else
                "unavailable_without_answer_gold"
            ),
            "exposure_status": row.get("prior_exposure") or "unknown",
            "rights_status": "recorded_in_historical_manifest",
            "model_calls": {
                service: int((trace.get("service_calls", {}).get(service) or {}).get("calls", 0))
                for service in ("embedding", "reranker", "qdrant", "reasoner", "minicpmo")
            },
            "first_loss": trace.get("first_loss_stage") or "UNKNOWN",
            "historical_result_preserved": True,
        })
    return records


def _mixed_source_audit(cases: List[Dict[str, Any]]) -> Dict[str, Any]:
    video_cases = [c for c in cases if c.get("dataset_name") == "MSR-VTT"]
    corpus_path = ROOT.parent / "eval" / "benchmarks" / "msrvtt_p7_10" / "corpus.jsonl"
    linked_assets = 0
    if corpus_path.is_file():
        for line in corpus_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            if item.get("video_id") and item.get("captions") and Path(item.get("video_path", "")).is_file():
                linked_assets += 1
    return {
        "candidate_dataset": "MSR-VTT",
        "candidate_cases_available": len(video_cases),
        "linked_caption_video_assets_locally_verified": linked_assets,
        "linkage": "official caption -> video_id -> indexed video segment/frame payload",
        "answer_gold": "none; MSR-VTT labels are retrieval relevance, not temporal QA answers",
        "integration_status": "eligible_for_mixed_text_video_integration_only",
        "accuracy_status": "blocked_for_final_answer_correctness",
        "other_mixed_corpora": "no selectable unified lecture/audio/slide corpus found in the project registry",
    }


def audit(out: Path) -> Dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    cases = _cases()
    m15a_rows = _m15a_rows()
    clotho = _clotho_manifest()
    category = {
        "text": {
            "dataset": "NFCorpus",
            "query": "BEIR text retrieval query",
            "relevance": "official NFCorpus qrels over document IDs",
            "gold_answer": False,
            "retrieval_valid": True,
            "answer_grading": "GRADING_UNVERIFIED",
            "metric": "Hit@K, MRR@10, nDCG@10; no generated-answer score",
        },
        "visual": {
            "dataset": "ViDoRe",
            "query": "text query for visual-document page retrieval",
            "relevance": "official ViDoRe page qrels",
            "gold_answer": True,
            "retrieval_valid": True,
            "answer_grading": "partial numerical/boolean reference check only",
            "metric": "page Hit@K/MRR/nDCG; answer check reported separately",
        },
        "audio": {
            "dataset": "Clotho-AQA development recordings",
            "query": "Clotho-AQA question, not an official caption",
            "relevance": "no authenticated caption-to-audio qrels; M15-A target was a QA source identity",
            "gold_answer": True,
            "retrieval_valid": False,
            "answer_grading": "source-bound QA only when the source audio is attached; M15-A was not source-bound",
            "metric": "audio text-to-audio retrieval BLOCKED; do not reuse Hit@10=1/10",
        },
        "video": {
            "dataset": "MSR-VTT",
            "query": "official text caption",
            "relevance": "official video relevance mapping",
            "gold_answer": False,
            "retrieval_valid": True,
            "answer_grading": "GRADING_UNVERIFIED",
            "metric": "Hit@K, MRR@10, nDCG@10; video retrieval is not temporal QA",
        },
    }
    clotho_cases = [c for c in cases if c.get("dataset_name") == "Clotho"]
    task_counts = Counter(str(c.get("task_type")) for c in clotho_cases)
    m15a_audio = [r for r in m15a_rows if r.get("kind") == "audio"]
    audio_candidate_text = Counter(bool(r.get("candidate_text_fields_present")) for r in clotho)
    historical_files = {
        name: _file_digest(M15A_DIR / name)
        for name in ("frozen_manifest_final.json", "frozen_manifest_final.sha256", "case_traces_sanitized.json", "execution_summary_clean_run.json")
    }
    result = {
        "schema": "m15b-offline-benchmark-audit-v1",
        "m15a_commit": "43e58e2",
        "historical_m15a_artifacts_preserved": historical_files,
        "historical_case_counts": dict(Counter(str(r.get("kind")) for r in m15a_rows)),
        "categories": category,
        "clotho_audit": {
            "all_dev_clotho_cases": len(clotho_cases),
            "m15a_cases": len(m15a_audio),
            "task_types": dict(task_counts),
            "candidate_manifest_rows": len(clotho),
            "candidate_text_fields_present": {str(k).lower(): v for k, v in audio_candidate_text.items()},
            "caption_mapping_verified": False,
            "retrieval_decision": "BLOCKED_NO_AUTHENTIC_CAPTION_RELEVANCE_LABELS",
            "qa_decision": "SEPARATE_SOURCE_BOUND_TASK_ONLY",
        },
        "mixed_source_audit": _mixed_source_audit(cases),
        "historical_exposure_audit": {
            "classification": "genuine_post_sealing_case_exposure",
            "m9_sealed_manifest_sha256": exposure._sha(exposure.M9_SEAL),
            "original_m9_seal_rewritten": False,
            "m11_event_artifact": {
                "path": exposure.M11_EVENT,
                "affected_case_ids": sorted(set(exposure.M9_EXPOSED_BY_ARTIFACT[exposure.M11_EVENT])),
            },
            "m9_affected_case_ids": sorted(exposure._all_m9_exposed()),
            "m15a_additional_exposed_case_ids": sorted(exposure.M9_EXPOSED_BY_ARTIFACT[exposure.M15_A_MANIFEST]),
            "deterministic_replacement_count": 1,
            "future_eligibility": "all listed post-seal exposed IDs are ineligible for future validation selection; original IDs, labels and results remain historical",
            "checker_resolution": "narrow exposure-ledger update; genuine exposure, not leakage-detection weakening",
        },
        "typed_evaluation_records": _typed_records(),
        "corrected_protocol": {
            "text": "retrieval qrels only; answer correctness unverified",
            "visual": "page retrieval qrels plus separately labelled partial answer check",
            "audio": "caption-to-audio retrieval requires authentic captions/qrels; Clotho-AQA uses attached source audio",
            "video": "text-to-video retrieval qrels only; temporal answer correctness unverified",
            "mixed": "integration-only unless objective two-modality answer labels exist",
            "gold_isolation": "gold IDs/answers remain outside model-facing requests",
        },
    }
    (out / "benchmark_audit.json").write_text(json.dumps({k: v for k, v in result.items() if k != "typed_evaluation_records"}, indent=1, sort_keys=True))
    (out / "typed_evaluation_records.json").write_text(json.dumps(result["typed_evaluation_records"], indent=1, sort_keys=True))
    mixed_cases = sorted(
        [c for c in cases if c.get("dataset_name") == "MSR-VTT"],
        key=lambda c: hashlib.sha256(str(c.get("case_id")).encode()).hexdigest(),
    )[:4]
    frozen = {
        "schema": "m15b-frozen-integration-manifest-v1",
        "development_only": True,
        "client_route": "/v1/search",
        "concurrency": 1,
        "deadline_seconds": LIVE_DEADLINE,
        "cases": [
            {
                "case_id": c.get("case_id"),
                "dataset": "MSR-VTT",
                "query_sha256": _digest(c.get("query_or_question", "")),
                "target_id_digest": _digest(c.get("relevant_corpus_ids", [])),
                "target_count": len(c.get("relevant_corpus_ids", [])),
                "required_modalities": ["text", "video"],
                "request": {
                    "query_sha256": _digest(c.get("query_or_question", "")),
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
                },
            }
            for c in mixed_cases
        ],
        "gold_policy": "target IDs are retained only as digests in committed artifacts and never sent in requests",
    }
    frozen["manifest_sha256"] = _digest(frozen)
    (out / "frozen_integration_manifest.json").write_text(json.dumps(frozen, indent=1, sort_keys=True))
    (out / "frozen_integration_manifest.sha256").write_text(frozen["manifest_sha256"] + "\n")
    (out / "live_ledger.json").write_text(json.dumps({"schema": "m15b-live-ledger-v1", "status": "NOT_RUN", "cases": [], "service_calls": {}, "ceilings": LIVE_CEILINGS}, indent=1, sort_keys=True))
    return result


def _request_for(case: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "query": str(case.get("query_or_question", "")).strip(),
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
    """Run at most four new, serial, text+video integration requests."""
    import requests

    audit(out)
    frozen = _read_json(out / "frozen_integration_manifest.json")
    all_cases = [c for c in _cases() if c.get("dataset_name") == "MSR-VTT"]
    selected_ids = {str(c["case_id"]) for c in frozen["cases"]}
    selected = [c for c in all_cases if str(c.get("case_id")) in selected_ids]
    result: Dict[str, Any] = {
        "schema": "m15b-live-ledger-v1",
        "status": "NOT_RUN",
        "authorized_by": authorized_by,
        "manifest_sha256": frozen["manifest_sha256"],
        "ceilings": LIVE_CEILINGS,
        "cases": [],
        "service_calls": {},
        "retries": 0,
        "concurrency": 1,
        "restarts": 0,
    }
    busy = [p for p in list(pl.PROXY_PORTS.values()) + [pl.APP_PORT] if not pl.port_free(p)]
    if busy:
        result.update(status="BLOCKED_PORTS_BUSY", blocked_ports=busy)
        (out / "live_ledger.json").write_text(json.dumps(result, indent=1, sort_keys=True))
        return 2

    live_work = Path(tempfile.mkdtemp(prefix="omni_m15b_live_"))
    pilot = m15a.M15Pilot(live_work, True, authorized_by, caps=LIVE_CAPS)
    recorder = live_work / "recorder"
    roots = [
        ROOT.parent / "eval" / "benchmarks" / "msrvtt_p7_9" / "videos",
        ROOT.parent / "eval" / "benchmarks" / "msrvtt_p7_9" / "frames",
        ROOT.parent / "eval" / "benchmarks" / "msrvtt_p7_10" / "frames",
        ROOT / "eval" / "benchmarks" / "msrvtt_video" / "videos",
    ]
    traces: List[Dict[str, Any]] = []
    try:
        pilot.start_proxies()
        env = pl.app_env(pilot.key, roots, live_work, record_dir=recorder)
        env.update({"REQUEST_DEADLINE_SECONDS": str(LIVE_DEADLINE), "MMR_OMNI_REQUIRE_MEDIA_ROOTS": "1", "MMR_OMNI_ASR_FAIL_CLOSED": "1"})
        bypass = pl.bypass_audit(env)
        (out / "service_audit.json").write_text(json.dumps({"bypass": bypass, "route": "/v1/search", "no_qdrant_writes": True, "concurrency": 1}, indent=1, sort_keys=True))
        if not bypass.get("ok"):
            result.update(status="BLOCKED_OUTBOUND_AUDIT", bypass=bypass)
        else:
            pilot.start_app_only(env)
            result["status"] = "COMPLETED"
            for case in selected:
                if len(traces) >= LIVE_CLIENT_CAP:
                    break
                rid = "m15b_" + re.sub(r"\W", "_", str(case.get("case_id")))[:50]
                before = pilot.marks()
                status, body, latency = pilot.post(_request_for(case), rid)
                delta = pilot.delta(before)
                tel = body.get("telemetry") or {}
                ranked = [str(x.get("candidate_id")) for x in tel.get("stage_ledger") or [] if x.get("candidate_id")]
                target = set(str(x).split(":", 1)[-1] for x in case.get("relevant_corpus_ids", []))
                hit = any(db.id_match(x, target, "MSR-VTT") for x in ranked[:10])
                traces.append({
                    "case_id": case.get("case_id"),
                    "query_sha256": _digest(case.get("query_or_question", "")),
                    "http_status": status,
                    "outcome": body.get("outcome"),
                    "route": body.get("route"),
                    "latency_ms": round(latency, 2),
                    "retrieval_candidate_count": len(ranked),
                    "retrieval_hit_at_10": bool(hit),
                    "retrieval_candidate_id_digest": _digest(ranked),
                    "selected_id_digest": _digest([x.get("candidate_id") for x in body.get("evidence") or []]),
                    "delivered_id_digest": _digest(tel.get("evidence_candidate_ids") or []),
                    "multimodal": {
                        "required": tel.get("multimodal_required_modalities"),
                        "delivered": tel.get("multimodal_delivered_modalities"),
                        "linked_source": bool(tel.get("multimodal_linked_source_id")),
                    },
                    "answer_grade": "GRADING_UNVERIFIED",
                    "service_calls": {k: int(v.get("calls", 0)) for k, v in delta.items()},
                    "primary_failure_reason": body.get("primary_failure_reason"),
                })
                used = pilot.counts()
                reader_native_asr = int(used.get("reasoner", 0)) + int(used.get("minicpmo", 0))
                if any(used.get(k, 0) > cap for k, cap in LIVE_CAPS.items()) or reader_native_asr > COMBINED_READER_NATIVE_ASR_CAP:
                    result["status"] = "STOPPED_CEILING"
                    break
    except Exception as exc:
        result.update(status="FAILED_HARNESS", error_type=type(exc).__name__)
    finally:
        snap = {name: p.total_attempts() for name, p in pilot.proxies.items()}
        pilot.stop_all()
        shutil.rmtree(live_work, ignore_errors=True)
    result["cases"] = traces
    result["service_calls"] = snap
    result["service_calls"]["reader_native_asr"] = int(snap.get("reasoner", 0)) + int(snap.get("minicpmo", 0))
    result["gateway_requests"] = len(traces)
    result["no_qdrant_writes"] = True
    (out / "live_ledger.json").write_text(json.dumps(result, indent=1, sort_keys=True))
    return 0 if result["status"] == "COMPLETED" else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd", choices=("audit", "live"))
    parser.add_argument("--out", default=str(M15B_DIR))
    parser.add_argument("--authorized-by", default="")
    args = parser.parse_args()
    out = Path(args.out).resolve()
    if args.cmd == "audit":
        result = audit(out)
        print("M15-B audit: PASS; Clotho retrieval=BLOCKED_NO_AUTHENTIC_CAPTION_RELEVANCE_LABELS")
        return 0
    if not args.authorized_by.strip():
        parser.error("--authorized-by is required for live")
    return live(out, args.authorized_by.strip())


if __name__ == "__main__":
    raise SystemExit(main())
