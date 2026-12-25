"""Dataset partitions for the reader diagnosis, with every intersection written out.

The 194 ViDoRe DEV questions are split by source report into ``tune`` (124) and
``holdout`` (70) by ``bench.page_qa``.  The reader-diagnosis set ("dx", 62) was
selected on a baseline failure and cuts across both.  A third list, the exposure
register, holds the DEV questions somebody read individually while the system
was being developed.  Nothing here reads a label, an outcome or a model.

Roles (each question is in exactly one):

* ``rules``   tune, outside dx and the register  - free to read while writing renderer rules
* ``clean``   holdout, outside dx and the register - never read individually; the least-exposed set
* ``dx``      the 62 reader-diagnosis cases (38 tune + 24 holdout) - exposed, exploratory only
* ``seen``    the rest of the register (read in earlier milestones) - exposed, exploratory only

No DEV question is unexposed in the strict sense: every version's aggregate results on
all 194 informed a keep/drop decision.  ``clean`` is the set with no individual reading,
and that is all it claims.  A confirmatory claim needs questions from outside DEV.

    python -m bench.partitions            # print the table
    python -m bench.partitions --write    # docs/sdd/partitions.json
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT = ROOT / "docs" / "sdd" / "partitions.json"
DX_SHEET = ROOT / "docs" / "sdd" / "review" / "package" / "review_cases.csv"

# DEV questions that were read one by one outside the 62: Milestone report 10 (relevance-floor and
# model declines).  A lower bound; the register cannot list what was only skimmed in a terminal.
SEEN_ELSEWHERE = {
    "vidore_1128": "report 10: floor decline",
    "vidore_1184": "report 10: floor decline",
    "vidore_1427": "report 10: floor decline",
    "vidore_1135": "report 10: floor decline",
    "vidore_1210": "report 10: model decline",
    "vidore_1229": "report 10: model decline",
}


def dx_ids(sheet: Path = DX_SHEET) -> List[str]:
    with sheet.open(newline="") as fh:
        return [r["case_id"] for r in csv.DictReader(fh)]


def partition(split: Dict[str, str], dx: Iterable[str], seen: Iterable[str]) -> Dict[str, Any]:
    """split: case_id -> tune|holdout.  Returns the roles, the crosstab and every pairwise intersection."""
    dx, seen = set(dx), set(seen)
    unknown = (dx | seen) - set(split)
    if unknown:
        raise ValueError(f"not DEV questions: {sorted(unknown)}")
    roles: Dict[str, List[str]] = {"rules": [], "clean": [], "dx": [], "seen": []}
    for cid in sorted(split):
        if cid in dx:
            roles["dx"].append(cid)
        elif cid in seen:
            roles["seen"].append(cid)
        elif split[cid] == "tune":
            roles["rules"].append(cid)
        else:
            roles["clean"].append(cid)
    sets = {
        "tune": {c for c, s in split.items() if s == "tune"},
        "holdout": {c for c, s in split.items() if s == "holdout"},
        "dx": dx, "seen": seen,
        "evaluation": set(roles["dx"]) | {c for c in split if split[c] == "holdout"},  # the protocol's "62 + 70"
    }
    inter = {f"{a} & {b}": len(sets[a] & sets[b]) for a, b in combinations(sets, 2)}
    return {
        "counts": {k: len(v) for k, v in sets.items()},
        "role_counts": {k: len(v) for k, v in roles.items()},
        "role_by_split": {k: {s: sum(split[c] == s for c in v) for s in ("tune", "holdout")} for k, v in roles.items()},
        "intersections": inter,
        "roles": roles,
    }


def build() -> Dict[str, Any]:
    import bench.page_qa as pq

    split = {q["case_id"]: q["split"] for q in pq.questions()}
    data = partition(split, dx_ids(), SEEN_ELSEWHERE)
    data["seen_register"] = SEEN_ELSEWHERE
    data["dx_sheet_sha256"] = hashlib.sha256(DX_SHEET.read_bytes()).hexdigest()
    return data


def summary(data: Dict[str, Any]) -> str:
    rc, rs = data["role_counts"], data["role_by_split"]
    lines = ["role      questions  tune  holdout"]
    for role in ("rules", "clean", "dx", "seen"):
        lines.append(f"{role:<9} {rc[role]:>9} {rs[role]['tune']:>5} {rs[role]['holdout']:>8}")
    lines.append(f"{'total':<9} {sum(rc.values()):>9}")
    lines.append("")
    lines += [f"{k:<22} {v}" for k, v in data["intersections"].items()]
    lines.append(f"{'evaluation (dx + holdout)':<22} {data['counts']['evaluation']}")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    data = build()
    print(summary(data))
    if a.write:
        OUT.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
        print(f"-> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
