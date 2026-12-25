"""Summarise what the saved M9 V2a artifacts can and cannot say about abstention.

The V2a grading export does not contain the complete retrieval/evidence-packing
funnel for every row.  This report therefore records observable stages and
explicitly labels unobservable first-loss stages instead of inferring them.
"""

from __future__ import annotations

import collections
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs/sdd/omni/m9/v2a_real/v2a_grades_grader2.json"
OUT = ROOT / "docs/sdd/omni/m12/evidence_funnel.json"


def build() -> Dict[str, Any]:
    data = json.loads(SOURCE.read_text())
    rows: List[Dict[str, Any]] = []
    for r in data["rows"]:
        raw = r.get("answer_raw") or ""
        kept = r.get("answer_kept_m9") or ""
        outcome = r.get("outcome_code")
        if outcome == "ABSTAINED_NO_SUPPORT":
            classification = "reader_or_guard_abstention_stage_not_distinguishable"
            first_loss = "unobservable: saved export has no complete retrieved/selected/prompt evidence funnel"
        elif raw and kept != raw:
            classification = "guard_changed_reader_text"
            first_loss = "guard" if not kept else "guard_changed_or_qualified_text"
        elif outcome == "ANSWERED":
            classification = "answered; funnel first-loss not applicable"
            first_loss = None
        else:
            classification = "ungraded_or_unobservable"
            first_loss = "unobservable"
        obs = r.get("observer") or {}
        rows.append(
            {
                "record_id": r.get("rid"),
                "case_id": r.get("case"),
                "dataset": r.get("qtype"),
                "outcome_code": outcome,
                "classification": classification,
                "first_loss": first_loss,
                "gold_or_reference_present": bool(r.get("reference")),
                "retrieved_evidence_preserved": False,
                "selected_evidence_preserved": False,
                "observer_status": obs.get("status"),
                "native_text_preserved": bool(obs.get("raw_text")),
                "raw_reader_present": bool(raw),
                "grounded_reader_present": bool(kept),
                "guard_changed_text": bool(raw and kept != raw),
                "grade": r.get("grade_kept_m9"),
            }
        )
    counts = collections.Counter(r["classification"] for r in rows)
    return {
        "schema": "omni.m12_evidence_funnel/v1",
        "source": str(SOURCE.relative_to(ROOT)),
        "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "model_or_service_calls": 0,
        "rows": rows,
        "counts": dict(sorted(counts.items())),
        "limitation": "The saved V2a grading export lacks complete gold availability, retrieval, selection, packed prompt, and per-stage guard payloads. Abstention first-loss attribution is therefore not claimed where those stages are absent.",
    }


def main() -> int:
    report = build()
    OUT.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(report["counts"], indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
