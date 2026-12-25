"""Delivery assertions added after protocol v4, without changing its inputs or expected outcomes.

    python delivery_checks.py check RUN_DIR             over the responses of a finished v4 run; no model call
    python delivery_checks.py protocol BASE_PROTOCOL OUT    one supplemental case for shortened evidence
"""

import json
import sys
from pathlib import Path

COUNTS = ("reader_partial_count", "reader_truncated_count", "reader_withheld_count")
# What each v4 response must report; a case not named must report none of them.
EXPECTED = {
    "C2_expanded_page": {"reader_partial_count": 2},
    "C3_restricted_neighbour": {"reader_partial_count": 1},
    "C4_unapproved_neighbour_image": {"reader_partial_count": 1},
    "C5_approved_neighbour_image": {"reader_partial_count": 1, "reader_withheld_count": 1},
}


def check(run: Path) -> int:
    summary = json.loads((run / "summary.json").read_text())
    wrong = 0
    for result in summary["results"]:
        telemetry = json.loads((run / f"response_{result['id']}.json").read_text()).get("telemetry") or {}
        reported = {key: telemetry[key] for key in COUNTS if telemetry.get(key)}
        expected = EXPECTED.get(result["id"], {})
        wrong += reported != expected
        print(f"{result['id']:32} {'PASS' if reported == expected else 'FAIL'} expected={expected} reported={reported}")
    missing = sorted(set(EXPECTED) - {r["id"] for r in summary["results"]})
    print(f"{len(summary['results']) - wrong}/{len(summary['results'])} as expected; not run: {missing or 'none'}")
    return 1 if wrong or missing else 0


def make_protocol(base: dict) -> dict:
    filler = "The yard ledger records routine deliveries and collections. " * 230
    case = {"id": "T1_shortened_evidence", "phase": "B", "query": "What is the depot code for the South region?",
            "context": {"text": "The depot code for the South region is 3175. " + filler}, "route": "QWEN_TEXT",
            "ceilings": {"reader": 1}, "answer": "3,?175", "abstain": False,
            "public_counts": {"reader_truncated_count": 1, "reader_partial_count": 0, "reader_withheld_count": 0}}
    return {**base, "protocol": "omni-rag-delivery-supplement/v1", "cases": [case],
            "index": {"corpora": [], "build_ceilings": {}, "changes": []}}


def main() -> int:
    if len(sys.argv) == 3 and sys.argv[1] == "check":
        return check(Path(sys.argv[2]))
    if len(sys.argv) == 4 and sys.argv[1] == "protocol":
        base = json.loads(Path(sys.argv[2]).read_text())
        Path(sys.argv[3]).write_text(json.dumps(make_protocol(base), indent=1) + "\n")
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
