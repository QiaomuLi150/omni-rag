#!/usr/bin/env python3
"""Freeze a small, gold-blind AVQA workload from official annotations."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--development", type=int, default=20)
    parser.add_argument("--independent", type=int, default=40)
    args = parser.parse_args()
    rows = json.loads(args.annotations.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise SystemExit("official AVQA annotation file must contain a JSON list")
    both = sorted(
        (row for row in rows if str(row.get("question_relation")) == "Both"),
        key=lambda row: (int(row["id"]), str(row["video_name"])),
    )
    selected: List[Dict[str, Any]] = []
    seen_sources = set()
    target = args.development + args.independent
    for row in both:
        source = str(row["video_name"])
        if source in seen_sources:
            continue
        selected.append({
            "official_id": int(row["id"]),
            "source_video_name": source,
            "source_video_id": int(row["video_id"]),
            "question": str(row["question_text"]),
            "options": list(row["multi_choice"]),
            "gold_answer_index": int(row["answer"]),
            "question_relation": "Both",
            "question_type": row.get("question_type"),
            "documented_timestamp_status": "NOT_PRESENT_IN_ANNOTATION_FILE",
        })
        seen_sources.add(source)
        if len(selected) >= target:
            break
    if len(selected) < target:
        raise SystemExit("official annotations do not contain enough source-distinct Both rows")
    development = selected[: args.development]
    independent = selected[args.development : target]
    dev_sources = {row["source_video_name"] for row in development}
    if dev_sources.intersection(row["source_video_name"] for row in independent):
        raise SystemExit("development and independent sources overlap")
    value = {
        "schema": "omni-rag-m16h-avqa-frozen-workload-v1",
        "annotation_sha256": hashlib.sha256(args.annotations.read_bytes()).hexdigest(),
        "annotation_source": "https://github.com/AlyssaYoung/AVQA/blob/main/data/annotation/val_qa.json",
        "official_dataset_page": "https://mn.cs.tsinghua.edu.cn/avqa/",
        "question_relation": "Both",
        "development": development,
        "independent": independent,
        "media_status": "NOT_ACQUIRED",
        "timestamp_status": "SOURCE_CSV_AND_MEDIA_REQUIRED",
        "live_evaluation": "NOT_RUN",
        "transfer_ceiling_bytes": 1073741824,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"development": len(development), "independent": len(independent), "annotation_sha256": value["annotation_sha256"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
