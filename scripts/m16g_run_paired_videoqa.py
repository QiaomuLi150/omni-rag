#!/usr/bin/env python3
"""Run the fixed, crash-safe paired NExT-GQA VideoQA evaluation.

The harness intentionally has no retry path.  An arm is marked ``started``
before its one HTTP request; if the process dies after that point, a future
resume records the arm as unresolved instead of replaying it.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temp.replace(path)


def _fixed_body(row: Dict[str, Any]) -> Dict[str, Any]:
    options = "\n".join(f"{chr(65 + index)}. {value}" for index, value in enumerate(row["options"]))
    return {
        "query": f"{row['question']}\n\nAnswer using one of these options:\n{options}",
        "filters": {"p30c_task": "video_retrieval", "video_id": str(row["video_id"])},
        "request_options": {
            "include_evidence": True,
            "include_trace": True,
            "retrieval_k": 20,
            "max_evidence_segments": 5,
            "reranker_bypass_mode": "off",
        },
    }


def _one_arm(endpoint: str, row: Dict[str, Any], arm: str, arm_path: Path, timeout_s: float, case_index: int) -> Dict[str, Any]:
    request_id = f"m16g_{arm}_case_{case_index:03d}"
    if arm_path.exists():
        prior = json.loads(arm_path.read_text(encoding="utf-8"))
        if prior.get("state") == "started":
            return {"state": "unresolved", "recovered_from_started": True, "arm": arm, "qid": row["qid"], "video_id": row["video_id"], "request_id": request_id}
        return prior
    started = {"state": "started", "arm": arm, "qid": row["qid"], "video_id": row["video_id"], "endpoint": endpoint, "request_id": request_id, "started_at_unix": time.time()}
    _write(arm_path, started)
    t0 = time.perf_counter()
    try:
        with httpx.Client(timeout=httpx.Timeout(timeout_s, connect=10.0), headers={"X-Request-ID": request_id}) as client:
            response = client.post(endpoint.rstrip("/") + "/v1/search", json=_fixed_body(row))
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        record = {
            "state": "completed",
            "arm": arm,
            "qid": row["qid"],
            "video_id": row["video_id"],
            "endpoint": endpoint,
            "request_id": request_id,
            "http_status": response.status_code,
            "elapsed_ms": elapsed_ms,
            "response": response.json() if response.content else None,
        }
    except Exception as exc:
        record = {
            "state": "unresolved",
            "arm": arm,
            "qid": row["qid"],
            "video_id": row["video_id"],
            "endpoint": endpoint,
            "request_id": request_id,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
    _write(arm_path, record)
    return record


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--baseline-url", default="http://127.0.0.1:7864")
    parser.add_argument("--handoff-url", default="http://127.0.0.1:7866")
    parser.add_argument("--timeout-s", type=float, default=180.0)
    args = parser.parse_args()
    data = json.loads(args.manifest.read_text(encoding="utf-8"))
    rows = [row for row in data.get("sources", []) if row.get("cohort") == "independent"]
    if not rows:
        raise SystemExit("independent cohort is empty")
    args.output_root.mkdir(parents=True, exist_ok=True)
    _write(args.output_root / "run_manifest.json", {
        "schema": "omni-rag-m16g-paired-run-v1",
        "baseline_url": args.baseline_url,
        "handoff_url": args.handoff_url,
        "cohort": "independent",
        "case_count": len(rows),
        "intended_gateway_requests": len(rows) * 2,
        "intended_minicpm_generations": len(rows) * 2,
        "retries": 0,
        "source_video_ids": [str(row["video_id"]) for row in rows],
        "qid_order": [str(row["qid"]) for row in rows],
    })
    pairs: List[Dict[str, Any]] = []
    request_ids = set()
    for index, row in enumerate(rows, start=1):
        case_dir = args.output_root / f"case_{index:03d}_{row['qid']}"
        baseline = _one_arm(args.baseline_url, row, "baseline", case_dir / "baseline.json", args.timeout_s, index)
        handoff = _one_arm(args.handoff_url, row, "handoff", case_dir / "handoff.json", args.timeout_s, index)
        for record in (baseline, handoff):
            request_id = record.get("request_id")
            if request_id:
                if request_id in request_ids:
                    raise SystemExit(f"duplicate durable request_id: {request_id}")
                request_ids.add(request_id)
        pair = {"index": index, "qid": row["qid"], "video_id": row["video_id"], "baseline": baseline, "handoff": handoff}
        _write(case_dir / "pair.json", pair)
        pairs.append(pair)
        print(json.dumps({"index": index, "qid": row["qid"], "video_id": row["video_id"], "baseline_state": baseline.get("state"), "handoff_state": handoff.get("state")}, sort_keys=True), flush=True)
    _write(args.output_root / "paired_results.json", {"schema": "omni-rag-m16g-paired-results-v1", "pairs": pairs})
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError) as exc:
        print(f"m16g paired run refused: {exc}", file=sys.stderr)
        raise SystemExit(2)
