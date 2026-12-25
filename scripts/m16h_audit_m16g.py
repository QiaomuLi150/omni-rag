#!/usr/bin/env python3
"""Audit M16-G durable records without re-running or rewriting the run."""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _cross_tab(rows: Iterable[Dict[str, Any]], arm: str) -> Dict[str, int]:
    counts = collections.Counter(
        (str(row[arm].get("outcome")), str(row[arm]["answer_grade"].get("grade")))
        for row in rows
    )
    return {f"{outcome} × {grade}": count for (outcome, grade), count in sorted(counts.items())}


def _ids(row: Dict[str, Any], arm: str, field: str) -> Tuple[str, ...]:
    item = row[arm]
    if field == "candidate":
        return tuple(str(x) for x in item.get("retrieval_candidate_ids") or [])
    return tuple(str(x) for x in item.get("selected_evidence_ids") or [])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scored", type=Path, required=True)
    parser.add_argument("--paired", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    scored = _read(args.scored)
    paired = _read(args.paired)
    rows = list(scored.get("cases") or [])
    if int(scored.get("case_count", -1)) != len(rows) or len(rows) != len(paired.get("pairs") or []):
        raise SystemExit("scored and paired durable case counts do not agree")
    if len({(str(row["qid"]), str(row["video_id"])) for row in rows}) != len(rows):
        raise SystemExit("duplicate durable qid/video pair")

    recomputed = collections.Counter(
        f"{row['baseline']['answer_grade']['grade']} -> {row['handoff']['answer_grade']['grade']}"
        for row in rows
    )
    published = {str(key): int(value) for key, value in (scored.get("paired_answer_grade_transitions") or {}).items()}
    upstream = {
        "candidate_ids_identical": sum(_ids(row, "baseline", "candidate") == _ids(row, "handoff", "candidate") for row in rows),
        "selected_ids_identical": sum(_ids(row, "baseline", "selected") == _ids(row, "handoff", "selected") for row in rows),
        "candidate_and_selected_identical": sum(
            _ids(row, "baseline", "candidate") == _ids(row, "handoff", "candidate")
            and _ids(row, "baseline", "selected") == _ids(row, "handoff", "selected")
            for row in rows
        ),
        "first_stage_score_summary_identical": 0,
        "selected_rank_score_time_tuples_identical": 0,
    }
    # Reconstruct first-stage equality from the paired public responses
    # when available; M16-G's scored rows do not retain those summaries.
    paired_rows = {(str(row["qid"]), str(row["video_id"])): row for row in paired["pairs"]}
    for row in rows:
        pair = paired_rows[(str(row["qid"]), str(row["video_id"]))]
        bt = (pair["baseline"].get("response") or {}).get("telemetry") or {}
        ht = (pair["handoff"].get("response") or {}).get("telemetry") or {}
        if bt.get("first_stage_score_summary") == ht.get("first_stage_score_summary"):
            upstream["first_stage_score_summary_identical"] += 1
        def selected_detail(arm: str):
            return tuple(
                (item.get("candidate_id") or item.get("evidence_id"), item.get("first_stage_rank"), item.get("reranker_score"), item.get("rrf_score"), item.get("start_timestamp"), item.get("end_timestamp"))
                for item in ((pair[arm].get("response") or {}).get("evidence") or [])
            )
        if selected_detail("baseline") == selected_detail("handoff"):
            upstream["selected_rank_score_time_tuples_identical"] += 1

    output = {
        "schema": "omni-rag-m16h-m16g-integrity-audit-v1",
        "case_count": len(rows),
        "http_200": {
            arm: sum(row[arm].get("http_status") == 200 for row in rows)
            for arm in ("baseline", "handoff")
        },
        "outcome_grade_cross_tab": {
            arm: _cross_tab(rows, arm) for arm in ("baseline", "handoff")
        },
        "recomputed_transitions": dict(sorted(recomputed.items())),
        "published_transitions": dict(sorted(published.items())),
        "published_transition_total": sum(published.values()),
        "recomputed_transition_total": sum(recomputed.values()),
        "published_matches_recomputed": dict(sorted(published.items())) == dict(sorted(recomputed.items())),
        "upstream_consistency": upstream,
        "historical_results_modified": False,
        "model_requests": 0,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"case_count": len(rows), "published_transition_total": sum(published.values()), "recomputed_transition_total": sum(recomputed.values()), "upstream_consistency": upstream}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
