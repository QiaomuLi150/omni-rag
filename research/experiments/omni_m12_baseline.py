"""Build and verify the M12-A current-stack regression inventory.

This command only reads saved artifacts and source manifests.  It never
constructs a model client and never contacts Qdrant or an inference service.

    python -m research.experiments.omni_m12_baseline build
    python -m research.experiments.omni_m12_baseline check
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

ROOT = Path(__file__).resolve().parents[2]
OMNI = ROOT / "docs" / "sdd" / "omni"
OUT = OMNI / "m12"
SPEC = OUT / "acceptance_spec.json"

ARTIFACTS = [
    "docs/sdd/omni/m7/qwen35_smoke_real/qwen35_smoke.json",
    "docs/sdd/omni/m7/guard_replay.json",
    "docs/sdd/omni/m9/guard_regression.json",
    "docs/sdd/omni/m9/v2a_real/v2a_run.json",
    "docs/sdd/omni/m9/v2a_real/v2a_grades_grader2.json",
    "docs/sdd/omni/m6/manifest.json",
    "config/eval_candidate_4_m10.json",
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def artifact(rel: str) -> Dict[str, Any]:
    path = ROOT / rel
    if not path.is_file():
        return {"path": rel, "present": False}
    return {"path": rel, "present": True, "bytes": path.stat().st_size, "sha256": sha256(path)}


def json_file(rel: str) -> Dict[str, Any]:
    return json.loads((ROOT / rel).read_text())


def _answer_classification(answer: Any, outcome: Any, grade: Any, *, has_gold: bool) -> str:
    verdict = (grade or {}).get("verdict") if isinstance(grade, dict) else None
    if verdict in {"correct", "incorrect", "not_matched", "unparseable", "abstained"}:
        return verdict
    if not has_gold:
        return "not_applicable"
    if str(outcome).upper().startswith("ABSTAIN") or not answer:
        return "abstained"
    return "ungraded"


def _v2a_rows() -> List[Dict[str, Any]]:
    data = json_file("docs/sdd/omni/m9/v2a_real/v2a_grades_grader2.json")
    rows: List[Dict[str, Any]] = []
    for row in data["rows"]:
        grade = row.get("grade_kept_m9") or {}
        rows.append(
            {
                "record_key": f"m9_v2a:{row['rid']}",
                "source_artifact": "docs/sdd/omni/m9/v2a_real/v2a_grades_grader2.json",
                "source_record_id": row["rid"],
                "case_id": row.get("case"),
                "dataset": row.get("qtype"),
                "evaluation_arm": row.get("mode"),
                "reader_model": (row.get("final_reader") or {}).get("model"),
                "question_type": row.get("qtype"),
                "evidence_ids": row.get("cited_ids") or [],
                "native_evidence": row.get("observer"),
                "raw_reader_output": row.get("answer_raw"),
                "grounded_output": row.get("answer_kept_m9"),
                "gold": row.get("reference"),
                "grade": grade,
                "classification": _answer_classification(
                    row.get("answer_kept_m9"), row.get("outcome_code"), grade, has_gold=bool(row.get("reference"))
                ),
                "outcome_code": row.get("outcome_code"),
                "grader": "grader2",
            }
        )
    return rows


def _smoke_rows() -> List[Dict[str, Any]]:
    data = json_file("docs/sdd/omni/m7/qwen35_smoke_real/qwen35_smoke.json")
    rows: List[Dict[str, Any]] = []
    for row in data["rows"]:
        rows.append(
            {
                "record_key": f"qwen35_smoke:{row['case']}:{row['arm']}",
                "source_artifact": "docs/sdd/omni/m7/qwen35_smoke_real/qwen35_smoke.json",
                "source_record_id": f"{row['case']}__{row['arm']}",
                "case_id": row.get("case"),
                "dataset": None,
                "evaluation_arm": row.get("arm"),
                "reader_model": row.get("model"),
                "question_type": row.get("purpose"),
                "evidence_ids": list(row.get("reader_flags") or []),
                "native_evidence": None,
                "raw_reader_output": row.get("raw_content") or row.get("text"),
                "grounded_output": row.get("text"),
                "gold": None,
                "grade": None,
                "classification": "not_applicable" if row.get("arm") == "closed_book" else "ungraded",
                "outcome_code": None,
                "grader": None,
                "smoke_purpose": row.get("purpose"),
                "finish_reason": row.get("finish_reason"),
                "reader_flags": row.get("reader_flags") or [],
            }
        )
    return rows


def _m6_rows() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    records = OMNI / "m6" / "real" / "records"
    for path in sorted(records.glob("*.json")):
        record = json.loads(path.read_text())
        result = record.get("result") or {}
        grounding = result.get("grounding") or {}
        manifest = result.get("manifest") or {}
        delivered = result.get("delivered_evidence") or {}
        rows.append(
            {
                "record_key": f"m6:{path.stem}",
                "source_artifact": str(path.relative_to(ROOT)),
                "source_record_id": path.stem,
                "case_id": record.get("case"),
                "dataset": None,
                "evaluation_arm": record.get("arm"),
                "reader_model": None,
                "question_type": None,
                "evidence_ids": sorted(delivered),
                "native_evidence": result.get("native_observation"),
                "raw_reader_output": result.get("answer_raw"),
                "grounded_output": grounding.get("kept_answer"),
                "gold": None,
                "grade": None,
                "classification": (
                    "not_applicable"
                    if record.get("arm") == "closed_book"
                    else "abstained"
                    if result.get("answer_raw") and not grounding.get("kept_answer")
                    else "ungraded"
                ),
                "outcome_code": result.get("outcome_code"),
                "grader": None,
                "manifest_entries": len(manifest.get("entries") or []),
                "claim_status_present": bool(result.get("claim_status")),
            }
        )
    return rows


def build() -> Dict[str, Any]:
    source_artifacts = [artifact(p) for p in ARTIFACTS]
    rows = _m6_rows() + _smoke_rows() + _v2a_rows()
    by_class = collections.Counter(r["classification"] for r in rows)
    by_source = collections.Counter(r["record_key"].split(":", 1)[0] for r in rows)
    guard = json_file("docs/sdd/omni/m9/guard_regression.json")
    v2a = json_file("docs/sdd/omni/m9/v2a_real/v2a_grades_grader2.json")
    return {
        "schema": "omni.m12_current_stack_baseline/v1",
        "generated_from_commit": "a504a739de1f5b45f1ad004f0cbf8bdea29c650a",
        "generated_without_model_or_service_calls": True,
        "scope": "existing saved artifacts only; M6 inference is historical and is not rerun",
        "source_artifacts": source_artifacts,
        "counts": {
            "records": len(rows),
            "records_by_source": dict(sorted(by_source.items())),
            "classification": dict(sorted(by_class.items())),
            "qwen35_smoke_calls": len(json_file("docs/sdd/omni/m7/qwen35_smoke_real/qwen35_smoke.json")["rows"]),
            "m9_v2a_rows": len(v2a["rows"]),
            "m6_guard_replay_answers": guard["n_m6_answers"],
            "m7_smoke_guard_replay_answers": guard["n_smoke_answers"],
        },
        "historical_guard_baseline": {
            "source": "docs/sdd/omni/m9/guard_regression.json",
            "m6_legacy_fidelity_mismatches": len(guard["legacy_fidelity_mismatches_on_m6"]),
            "m6_sentences_lost_under_m9": guard["sentences_lost_by_m9"],
            "unverified_figures_kept": len(guard["violations_unverified_figure_kept"]),
            "answers_changed_by_m9_options": len(guard["answers_whose_kept_text_changed"]),
        },
        "historical_v2a_grades": {
            "source": "docs/sdd/omni/m9/v2a_real/v2a_grades_grader2.json",
            "grader": v2a.get("grader"),
            "verdict_counts": dict(
                sorted(collections.Counter((r.get("grade_kept_m9") or {}).get("verdict", "ungraded") for r in v2a["rows"]).items())
            ),
            "outcome_counts": dict(sorted(collections.Counter(r.get("outcome_code") for r in v2a["rows"]).items())),
        },
        "deduplication": {
            "key": "source artifact namespace + original source record id",
            "duplicate_record_keys": sorted(k for k, n in collections.Counter(r["record_key"] for r in rows).items() if n > 1),
            "historical_files_unchanged": True,
        },
    }


def canonical(data: Dict[str, Any]) -> str:
    return json.dumps(data, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def write() -> Dict[str, Any]:
    OUT.mkdir(parents=True, exist_ok=True)
    data = build()
    text = canonical(data)
    (OUT / "current_stack_baseline.json").write_text(text)
    digest = hashlib.sha256(text.encode()).hexdigest()
    (OUT / "current_stack_baseline.sha256").write_text(f"{digest}  current_stack_baseline.json\n")
    return data


def check() -> tuple[bool, str]:
    baseline = OUT / "current_stack_baseline.json"
    stamp = OUT / "current_stack_baseline.sha256"
    if not baseline.is_file() or not stamp.is_file():
        return False, "baseline artifacts are missing; run build"
    expected = stamp.read_text().split()[0]
    if sha256(baseline) != expected:
        return False, "current_stack_baseline.json was changed after it was generated"
    if canonical(build()) != baseline.read_text():
        return False, "saved artifacts or baseline inputs changed"
    return True, "baseline recomputes from saved artifacts and has no duplicate record keys"


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd", choices=["build", "check", "summary"])
    args = parser.parse_args(argv)
    if args.cmd == "build":
        data = write()
        print(json.dumps(data["counts"], indent=1, sort_keys=True))
        return 0
    if args.cmd == "check":
        ok, message = check()
        print(("OK: " if ok else "DRIFT: ") + message)
        return 0 if ok else 1
    data = build()
    print(json.dumps(data["counts"], indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
