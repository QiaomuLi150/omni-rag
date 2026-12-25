"""Recording how annotator disagreements were resolved (alignment items, relevance judgements, necessity judgements, licence concerns).

Two blind, independent annotators will disagree.  What matters for a claim is that the disagreement is **kept** (it is the floor under any accuracy claim), that the resolution is
made by a named person with a stated reason, and that the original answers stay on record.  This module turns disagreements into a sheet, validates the filled sheet and appends
the accepted resolutions to an append-only log with the hash of the sheet; it never decides anything.

    python -m bench.lecturebench.adjudication sheet --disagreements d.json --out adjudication.csv      # d.json: [{"item_id", "set", "values": {"A": ..., "B": ...}}]
    python -m bench.lecturebench.adjudication check --sheet adjudication.csv --log adjudication_log.jsonl
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.lectures.licensecheck import NOT_A_PERSON_RE  # noqa: E402

COLUMNS = ["item_id", "set", "annotator_values", "resolved_value", "resolved_by", "date", "rationale"]


def disagreements(items: Dict[str, Dict[str, Any]], set_name: str) -> List[Dict[str, Any]]:
    """``items[item_id] = {annotator: value}``: the items on which two or more annotators differ (an annotator who skipped an item is not a disagreement)."""
    out = []
    for item_id, values in sorted(items.items()):
        given = {a: v for a, v in values.items() if v not in (None, "")}
        if len({json.dumps(v, sort_keys=True) for v in given.values()}) > 1:
            out.append({"item_id": item_id, "set": set_name, "values": given})
    return out


def write_sheet(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    with open(path, "w", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({"item_id": r["item_id"], "set": r["set"], "annotator_values": json.dumps(r["values"], sort_keys=True), "resolved_value": "", "resolved_by": "", "date": "", "rationale": ""})


def check_sheet(path: Path, log: Optional[Path] = None) -> Dict[str, Any]:
    """Validate a filled sheet.  A row counts only with a resolved value, a person's name, a date and a rationale; counted rows are appended to ``log`` (once each)."""
    rows = list(csv.DictReader(open(path, newline="")))
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    done: List[Dict[str, Any]] = []
    open_items: List[Dict[str, Any]] = []
    for r in rows:
        why = []
        if not r["resolved_value"].strip():
            why.append("no resolved value")
        who = r["resolved_by"].strip()
        if not who:
            why.append("no resolver")
        elif NOT_A_PERSON_RE.search(who):
            why.append(f"resolver {who!r} is not a person's name")
        if not r["date"].strip():
            why.append("no date")
        if not r["rationale"].strip():
            why.append("no rationale")
        (open_items if why else done).append({"item_id": r["item_id"], "set": r["set"], **({"problems": why} if why else {"resolved_value": r["resolved_value"].strip(), "resolved_by": who, "date": r["date"].strip(),
                                                                                                                            "rationale": r["rationale"].strip(), "annotator_values": json.loads(r["annotator_values"])})})
    if log and done:
        have = {(json.loads(l)["set"], json.loads(l)["item_id"]) for l in Path(log).read_text().splitlines() if l.strip()} if Path(log).exists() else set()
        with open(log, "a") as handle:
            for d in done:
                if (d["set"], d["item_id"]) not in have:
                    handle.write(json.dumps({**d, "sheet_sha256": digest}, sort_keys=True) + "\n")
    return {"rows": len(rows), "resolved": len(done), "unresolved": open_items, "all_resolved": not open_items, "sheet_sha256": digest}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["sheet", "check"])
    ap.add_argument("--disagreements", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--sheet", type=Path)
    ap.add_argument("--log", type=Path)
    a = ap.parse_args(argv)
    if a.command == "sheet":
        write_sheet(a.out, json.loads(a.disagreements.read_text()))
        return 0
    rep = check_sheet(a.sheet, a.log)
    print(json.dumps({k: v for k, v in rep.items() if k != "unresolved"} | {"unresolved": len(rep["unresolved"])}, indent=1))
    return 0 if rep["all_resolved"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
