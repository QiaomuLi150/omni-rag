#!/usr/bin/env python3
"""Score the frozen M16-G paired run without changing its live outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _union(intervals: Iterable[Sequence[float]]) -> List[Tuple[float, float]]:
    ordered = sorted((float(a), float(b)) for a, b in intervals if float(b) > float(a))
    out: List[Tuple[float, float]] = []
    for start, end in ordered:
        if out and start <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], end))
        else:
            out.append((start, end))
    return out


def _length(intervals: Iterable[Sequence[float]]) -> float:
    return sum(end - start for start, end in _union(intervals))


def _intersection(left: Iterable[Sequence[float]], right: Iterable[Sequence[float]]) -> float:
    a, b = _union(left), _union(right)
    return sum(max(0.0, min(y2, x2) - max(y1, x1)) for x1, x2 in a for y1, y2 in b)


def _coverage(candidate_intervals: List[Sequence[float]], gold: List[Sequence[float]]) -> Dict[str, Optional[float]]:
    selected = _length(candidate_intervals)
    target = _length(gold)
    overlap = _intersection(candidate_intervals, gold)
    union = selected + target - overlap
    return {
        "selected_duration_s": round(selected, 6),
        "gold_duration_s": round(target, 6),
        "overlap_duration_s": round(overlap, 6),
        "precision": round(overlap / selected, 6) if selected else None,
        "recall": round(overlap / target, 6) if target else None,
        "iou": round(overlap / union, 6) if union else None,
    }


def _answer_grade(answer: str, options: Sequence[str], gold_index: int) -> Dict[str, Any]:
    text = str(answer or "").strip()
    lowered = text.casefold()
    if not text or any(marker in lowered for marker in ("unable to answer", "insufficient evidence", "cannot determine", "not enough evidence")):
        return {"grade": "abstained", "predicted_index": None, "match_method": "abstention_marker"}
    letter_matches = re.findall(r"(?:^|[\s(\[])([A-E])(?:[.):\],]|\s|$)", text.upper())
    option_matches = [index for index, option in enumerate(options) if str(option).strip().casefold() and str(option).strip().casefold() in lowered]
    predicted: Optional[int] = None
    method = "none"
    if len(option_matches) == 1:
        predicted, method = option_matches[0], "exact_option_substring"
    elif len(option_matches) > 1:
        # Prefer an explicit answer letter when it selects one of the options;
        # otherwise keep the grade ambiguous rather than guessing.
        explicit = [ord(letter) - ord("A") for letter in letter_matches if ord(letter) - ord("A") < len(options)]
        if len(set(explicit)) == 1:
            predicted, method = explicit[0], "explicit_letter_with_option_text"
        else:
            return {"grade": "invalid_or_ambiguous", "predicted_index": None, "match_method": "multiple_option_substrings"}
    elif len(set(ord(letter) - ord("A") for letter in letter_matches if ord(letter) - ord("A") < len(options))) == 1:
        predicted, method = next(iter(set(ord(letter) - ord("A") for letter in letter_matches if ord(letter) - ord("A") < len(options))), None), "explicit_letter"
    if predicted is None:
        return {"grade": "invalid_or_ambiguous", "predicted_index": None, "match_method": method}
    return {"grade": "correct" if predicted == gold_index else "incorrect", "predicted_index": predicted, "match_method": method}


def _candidate_ids(response: Dict[str, Any]) -> List[str]:
    telemetry = response.get("telemetry") or {}
    return [str(value) for value in telemetry.get("evidence_candidate_ids") or []]


def _evidence_ids(response: Dict[str, Any]) -> List[str]:
    return [str(item.get("evidence_id") or item.get("candidate_id") or item.get("id")) for item in response.get("evidence") or []]


def _dispatch(response: Dict[str, Any]) -> Dict[str, Any]:
    return (response.get("telemetry") or {}).get("inference_dispatches") or {}


def _decode_clip(path: Path) -> Dict[str, Any]:
    import cv2

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        return {"decode_status": "FAILED", "path": str(path)}
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    frames = 0
    try:
        while True:
            ok, _ = capture.read()
            if not ok:
                break
            frames += 1
    finally:
        capture.release()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"decode_status": "VALID" if frames else "FAILED", "path": str(path), "sha256": digest, "bytes": path.stat().st_size, "frames": frames, "fps": fps, "duration_s": frames / fps if fps else None}


def _frame_times(intervals: List[Sequence[float]], max_frames: int = 16) -> List[float]:
    normalized = _union(intervals)
    lengths = [max(1e-9, end - start) for start, end in normalized]
    counts = [1] * len(normalized)
    remaining = max_frames - len(counts)
    if remaining > 0 and lengths:
        total = sum(lengths)
        raw = [remaining * value / total for value in lengths]
        extras = [int(value) for value in raw]
        counts = [1 + value for value in extras]
        for index in sorted(range(len(raw)), key=lambda i: (raw[i] - extras[i], lengths[i]), reverse=True)[: remaining - sum(extras)]:
            counts[index] += 1
    return [start + (end - start) * (index + 0.5) / count for (start, end), count in zip(normalized, counts) for index in range(count)]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluator-manifest", type=Path, required=True)
    parser.add_argument("--index-manifest", type=Path, required=True)
    parser.add_argument("--paired-results", type=Path, required=True)
    parser.add_argument("--handoff-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    evaluator_rows = {(str(row["qid"]), str(row["video_id"])): row for row in _read(args.evaluator_manifest)["sources"]}
    index = _read(args.index_manifest)
    segments = {str(row["item_id"]): row for row in index["segments"]}
    pairs = _read(args.paired_results)["pairs"]
    rows: List[Dict[str, Any]] = []
    expected_video_arms: List[Tuple[int, str, str]] = []
    for pair in pairs:
        key = (str(pair["qid"]), str(pair["video_id"]))
        source = evaluator_rows[key]
        case: Dict[str, Any] = {"index": pair["index"], "qid": pair["qid"], "video_id": pair["video_id"], "gold_intervals_s": source["gold_intervals_s"], "question_type": source["question_type"]}
        for arm in ("baseline", "handoff"):
            record = pair[arm]
            response = record.get("response") or {}
            grade = _answer_grade(response.get("answer", ""), source["options"], int(source["gold_answer_index"])) if response else {"grade": "unresolved", "predicted_index": None, "match_method": "no_response"}
            candidates = _candidate_ids(response)
            selected = _evidence_ids(response)
            candidate_intervals = [[segments[cid]["start_timestamp"], segments[cid]["end_timestamp"]] for cid in candidates if cid in segments]
            selected_intervals = [[segments[cid]["start_timestamp"], segments[cid]["end_timestamp"]] for cid in selected if cid in segments]
            citations = response.get("citations") or []
            citation_ids = [str(item.get("evidence_id") or item.get("candidate_id") or "") for item in citations]
            citation_source_ok = all((cid.split("_seg_", 1)[0] == str(pair["video_id"])) for cid in citation_ids if cid)
            dispatch = _dispatch(response)
            physical = dispatch.get("physical_dispatches") or []
            reader_kind = str(physical[-1].get("authorized_step_id")) if physical else None
            case[arm] = {
                "state": record.get("state"),
                "http_status": record.get("http_status"),
                "elapsed_ms": record.get("elapsed_ms"),
                "outcome": response.get("outcome"),
                "answer": response.get("answer", ""),
                "answer_grade": grade,
                "retrieval_candidate_ids": candidates,
                "selected_evidence_ids": selected,
                "retrieval_temporal_coverage": _coverage(candidate_intervals, source["gold_intervals_s"]),
                "selected_temporal_coverage": _coverage(selected_intervals, source["gold_intervals_s"]),
                "citation_ids": citation_ids,
                "citation_source_parent_ok": citation_source_ok,
                "reader_dispatch_kind": reader_kind,
                "reader_physical_dispatch_count": len(physical),
                "reader_frame_count_reported": (response.get("telemetry") or {}).get("video_frames"),
                "actual_source_frame_times_observable": False,
            }
            if arm == "handoff" and reader_kind == "minicpm_video":
                expected_video_arms.append((int(pair["index"]), str(pair["video_id"]), arm))
        rows.append(case)

    clips = sorted((path for path in args.handoff_root.glob("handoff_*/selected_temporal_evidence.mp4") if path.is_file()), key=lambda p: p.stat().st_mtime_ns)
    clip_records = [_decode_clip(path) for path in clips]
    # The run is serial and the handoff arm is invoked in fixed case order;
    # pairing the creation order to the completed minicpm_video dispatches is
    # the only available route-level mapping because public telemetry omits the
    # handoff object. The count itself is checked before applying it.
    if len(clip_records) == len(expected_video_arms):
        for (case_index, _video_id, _), clip in zip(expected_video_arms, clip_records):
            row = next(item for item in rows if int(item["index"]) == case_index)
            selected = row["handoff"]["selected_evidence_ids"]
            if selected:
                intervals = [[segments[cid]["start_timestamp"], segments[cid]["end_timestamp"]] for cid in selected if cid in segments]
                frame_times = _frame_times(intervals, 16)
                hits = sum(any(float(a) <= timestamp <= float(b) for a, b in row["gold_intervals_s"]) for timestamp in frame_times)
                row["handoff"]["actual_clip"] = {**clip, "source_time_intervals": _union(intervals), "source_frame_times_s": [round(t, 6) for t in frame_times], "gold_frame_hit_count": hits, "gold_frame_hit_rate": round(hits / len(frame_times), 6) if frame_times else None, "mapping_basis": "serial_handoff_creation_order_plus_public_selected_segment_ids"}
            else:
                row["handoff"]["actual_clip"] = {**clip, "mapping_status": "DECODED_BUT_SOURCE_TIMES_UNOBSERVABLE", "mapping_basis": "public_response_omitted_selected_evidence_ids"}
    else:
        for row in rows:
            row["handoff"]["actual_clip"] = {"decode_status": "UNMAPPED", "mapping_error": f"clip_count={len(clip_records)} expected_video_dispatches={len(expected_video_arms)}"}

    def aggregate(arm: str) -> Dict[str, Any]:
        arm_rows = [row[arm] for row in rows]
        grades = [item["answer_grade"]["grade"] for item in arm_rows]
        latencies = [float(item["elapsed_ms"]) for item in arm_rows if item.get("elapsed_ms") is not None]
        return {
            "cases": len(arm_rows),
            "completed_http_200": sum(item.get("http_status") == 200 for item in arm_rows),
            "correct": grades.count("correct"),
            "incorrect": grades.count("incorrect"),
            "abstained": grades.count("abstained"),
            "invalid_or_ambiguous": grades.count("invalid_or_ambiguous"),
            "unresolved": grades.count("unresolved"),
            "accuracy_over_all_cases": round(grades.count("correct") / len(arm_rows), 6) if arm_rows else None,
            "accuracy_among_non_abstained_valid": round(grades.count("correct") / max(1, grades.count("correct") + grades.count("incorrect")), 6),
            "latency_ms_median": round(statistics.median(latencies), 2) if latencies else None,
            "latency_ms_p95_inclusive": round(sorted(latencies)[min(len(latencies) - 1, math.ceil(0.95 * len(latencies)) - 1)], 2) if latencies else None,
            "citation_parent_ok": all(item["citation_source_parent_ok"] for item in arm_rows),
            "reader_dispatches": sum(item["reader_physical_dispatch_count"] for item in arm_rows),
            "minicpm_video_dispatches": sum(item["reader_dispatch_kind"] == "minicpm_video" for item in arm_rows),
            "minicpm_text_fallback_dispatches": sum(item["reader_dispatch_kind"] == "minicpm_text" for item in arm_rows),
        }

    transitions: Dict[str, int] = {}
    for row in rows:
        key = f"{row['baseline']['answer_grade']['grade']} -> {row['handoff']['answer_grade']['grade']}"
        transitions[key] = transitions.get(key, 0) + 1
    retrieval_cov = {arm: {metric: round(statistics.mean([float(row[arm]["retrieval_temporal_coverage"][metric]) for row in rows if row[arm]["retrieval_temporal_coverage"][metric] is not None]), 6) if any(row[arm]["retrieval_temporal_coverage"][metric] is not None for row in rows) else None for metric in ("precision", "recall", "iou")} for arm in ("baseline", "handoff")}
    selected_cov = {arm: {metric: round(statistics.mean([float(row[arm]["selected_temporal_coverage"][metric]) for row in rows if row[arm]["selected_temporal_coverage"][metric] is not None]), 6) if any(row[arm]["selected_temporal_coverage"][metric] is not None for row in rows) else None for metric in ("precision", "recall", "iou")} for arm in ("baseline", "handoff")}
    output = {"schema": "omni-rag-m16g-scored-results-v1", "case_count": len(rows), "aggregates": {"baseline": aggregate("baseline"), "handoff": aggregate("handoff")}, "paired_answer_grade_transitions": transitions, "mean_retrieval_temporal_coverage": retrieval_cov, "mean_selected_temporal_coverage": selected_cov, "actual_handoff_clip_count": len(clip_records), "expected_handoff_video_dispatch_count": len(expected_video_arms), "cases": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"case_count": len(rows), "aggregates": output["aggregates"], "paired_answer_grade_transitions": transitions, "actual_handoff_clip_count": len(clip_records), "expected_handoff_video_dispatch_count": len(expected_video_arms)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
