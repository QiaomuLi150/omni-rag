"""Disagreements are kept, resolved by a named person with a reason, and logged append-only."""

import json

from bench.lecturebench import adjudication as adj


def test_only_real_disagreements_are_listed():
    items = {"i1": {"A": "yes", "B": "no"}, "i2": {"A": "yes", "B": "yes"}, "i3": {"A": "yes", "B": ""}, "i4": {"A": {"s": 1}, "B": {"s": 2}}}
    d = adj.disagreements(items, "relevance")
    assert [x["item_id"] for x in d] == ["i1", "i4"] and d[0]["values"] == {"A": "yes", "B": "no"}


def test_a_row_counts_only_with_value_person_date_and_rationale_and_is_logged_once(tmp_path):
    sheet, log = tmp_path / "s.csv", tmp_path / "log.jsonl"
    adj.write_sheet(sheet, adj.disagreements({"i1": {"A": "yes", "B": "no"}, "i2": {"A": "5", "B": "9"}, "i3": {"A": "x", "B": "y"}}, "alignment"))
    rep = adj.check_sheet(sheet, log)
    assert rep["resolved"] == 0 and len(rep["unresolved"]) == 3 and not rep["all_resolved"] and not log.exists()
    rows = sheet.read_text().splitlines()
    header, body = rows[0], rows[1:]
    import csv

    parsed = list(csv.DictReader(open(sheet)))
    parsed[0].update({"resolved_value": "yes", "resolved_by": "R. Eviewer", "date": "2026-11-05", "rationale": "the lecturer starts at 5:10"})
    parsed[1].update({"resolved_value": "5", "resolved_by": "Claude", "date": "2026-11-05", "rationale": "x"})
    parsed[2].update({"resolved_value": "x", "resolved_by": "R. Eviewer", "date": "", "rationale": "x"})
    with open(sheet, "w", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=adj.COLUMNS)
        w.writeheader()
        w.writerows(parsed)
    rep = adj.check_sheet(sheet, log)
    assert rep["resolved"] == 1 and len(rep["unresolved"]) == 2
    problems = {u["item_id"]: u["problems"] for u in rep["unresolved"]}
    assert any("not a person" in p for p in problems["i2"]) and problems["i3"] == ["no date"]
    adj.check_sheet(sheet, log)
    entries = [json.loads(l) for l in log.read_text().splitlines()]
    assert len(entries) == 1 and entries[0]["annotator_values"] == {"A": "yes", "B": "no"} and entries[0]["resolved_by"] == "R. Eviewer" and len(entries[0]["sheet_sha256"]) == 64, \
        "the original answers stay on record next to the resolution, and a re-check does not log twice"
