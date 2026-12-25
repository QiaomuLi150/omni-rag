"""Load, validate and freeze the reviewer's sheets (schema in docs/sdd/review/package/schema.json).

    python -m bench.review_labels check  PACKAGE_DIR       # report problems, change nothing
    python -m bench.review_labels freeze PACKAGE_DIR       # check, then write labels_frozen.json with sha256 of both sheets
    python -m bench.review_labels agree  DIR_A DIR_B        # two reviewers' sheets: agreement on the cases both filled
    python -m bench.review_labels grader PACKAGE_DIR RUN_1_PER_QUERY RUN_2_PER_QUERY   # reviewer against the provisional LLM grader

Experiment arms read labels only through ``load``; the frozen hash is recorded in the
pre-registration before the first arm runs, so labels cannot drift afterwards.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

NUMBER = re.compile(r"^-?\d+(\.\d+)?$")


def _read(path: Path) -> List[Dict[str, str]]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def parse_cells(text: str) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Oracle cells: lines 'row | column/period | printed | normalised | unit'.  Returns (cells, problems)."""
    cells, problems = [], []
    for n, line in enumerate((text or "").splitlines(), 1):
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) == 2 and parts[0].lower() == "scale":
            cells.append({"scale": parts[1]})
            continue
        if len(parts) != 5:
            problems.append(f"cell line {n}: expected 5 fields, found {len(parts)}")
            continue
        row, col, printed, norm, unit = parts
        if not NUMBER.match(norm.replace("−", "-")):
            problems.append(f"cell line {n}: normalised value {norm!r} is not plain digits")
            continue
        cells.append({"row": row, "column": col, "printed": printed, "value": float(norm.replace("−", "-")), "unit": unit})
    return cells, problems


def load(package: Path, strict: bool = True) -> Dict[str, Any]:
    schema = json.loads((package / "schema.json").read_text())
    answers, cases = _read(package / "review_answers.csv"), _read(package / "review_cases.csv")
    problems: List[str] = []

    def check(row, fields, where):
        for name, allowed in fields.items():
            value = (row.get(name) or "").strip()
            if allowed and value and value not in allowed:
                problems.append(f"{where}: {name}={value!r} not in {allowed}")

    by_run: Dict[Tuple[str, str], Dict[str, str]] = {}
    for row in answers:
        by_run[(row["case_id"], row["run_id"])] = row
    out_answers: Dict[Tuple[str, str], Dict[str, str]] = {}
    for (case, run), row in by_run.items():
        src = by_run[(case, "run_1")] if row.get("same_answer_as_run_1") == "yes" else row
        check(src, schema["answer_fields"], f"{case}/{run}")
        out_answers[(case, run)] = {k: (src.get(k) or "").strip() for k in schema["answer_fields"]}
        if strict and not out_answers[(case, run)]["answer_verdict"]:
            problems.append(f"{case}/{run}: answer_verdict is empty")
    out_cases: Dict[str, Dict[str, Any]] = {}
    for row in cases:
        case = row["case_id"]
        check(row, schema["case_fields"], case)
        cells, bad = parse_cells(row.get("oracle_cells", ""))
        problems += [f"{case}: {p}" for p in bad]
        value = (row.get("expected_value") or "").strip()
        if value and not NUMBER.match(value):
            problems.append(f"{case}: expected_value {value!r} is not plain digits")
        answerable = (row.get("question_answerable") or "").strip()
        if strict and not answerable:
            problems.append(f"{case}: question_answerable is empty")
        if strict and answerable == "yes" and not cells:
            problems.append(f"{case}: answerable but no oracle_cells")
        if strict and not (row.get("reviewer_id") or "").strip():
            problems.append(f"{case}: reviewer_id is empty")
        out_cases[case] = {**{k: (row.get(k) or "").strip() for k in schema["case_fields"]}, "cells": cells,
                           "expected_value": float(value) if value and NUMBER.match(value) else None}
    return {"answers": out_answers, "cases": out_cases, "problems": problems}


def freeze(package: Path) -> Dict[str, Any]:
    result = load(package)
    if result["problems"]:
        raise SystemExit("not frozen; fix first:\n  " + "\n  ".join(result["problems"][:40]))
    digest = {name: hashlib.sha256((package / name).read_bytes()).hexdigest() for name in ("review_answers.csv", "review_cases.csv", "schema.json")}
    (package / "labels_frozen.json").write_text(json.dumps({"sha256": digest, "cases": len(result["cases"])}, indent=1))
    return digest


GRADER_LABEL = "provisional: same-family LLM grader (Qwen3-VL-8B grading Qwen3-VL-8B); not an independent judgement"


def cohen_kappa(a: List[str], b: List[str]) -> Any:
    """Chance-corrected agreement of two label lists; None when it is undefined (no pairs, or one label throughout)."""
    n = len(a)
    if n == 0 or n != len(b):
        return None
    labels = sorted(set(a) | set(b))
    observed = sum(x == y for x, y in zip(a, b)) / n
    expected = sum((a.count(l) / n) * (b.count(l) / n) for l in labels)
    return None if expected == 1 else round((observed - expected) / (1 - expected), 4)


def agreement(package_a: Path, package_b: Path) -> Dict[str, Any]:
    """Two independent reviewers on the cases both filled: verdicts, answerability, and the oracle values they chose."""
    a, b = load(package_a, strict=False), load(package_b, strict=False)
    keys = sorted(k for k in a["answers"] if k in b["answers"] and a["answers"][k]["answer_verdict"] and b["answers"][k]["answer_verdict"])
    cases = sorted(c for c in a["cases"] if c in b["cases"] and a["cases"][c]["question_answerable"] and b["cases"][c]["question_answerable"])
    va, vb = [a["answers"][k]["answer_verdict"] for k in keys], [b["answers"][k]["answer_verdict"] for k in keys]
    qa, qb = [a["cases"][c]["question_answerable"] for c in cases], [b["cases"][c]["question_answerable"] for c in cases]
    values = lambda r, c: sorted(x["value"] for x in r["cases"][c]["cells"] if "value" in x)
    both_answerable = [c for c in cases if a["cases"][c]["question_answerable"] == b["cases"][c]["question_answerable"] == "yes"]
    return {
        "answers_compared": len(keys), "verdict_agreement": round(sum(x == y for x, y in zip(va, vb)) / len(keys), 4) if keys else None, "verdict_kappa": cohen_kappa(va, vb),
        "cases_compared": len(cases), "answerability_agreement": round(sum(x == y for x, y in zip(qa, qb)) / len(cases), 4) if cases else None, "answerability_kappa": cohen_kappa(qa, qb),
        "oracle_values_identical": f"{sum(values(a, c) == values(b, c) for c in both_answerable)}/{len(both_answerable)}",
        "disagreements": [k for k, x, y in zip(keys, va, vb) if x != y],
    }


def grader_vs_reviewer(package: Path, grades: Dict[Tuple[str, str], bool]) -> Dict[str, Any]:
    """After the labels are frozen: how well the provisional LLM grader matches the independent reviewer (partly counts as not correct)."""
    labels = load(package, strict=False)["answers"]
    keys = sorted(k for k in labels if labels[k]["answer_verdict"] in ("correct", "partly", "wrong") and k in grades)
    rev = [labels[k]["answer_verdict"] == "correct" for k in keys]
    gr = [bool(grades[k]) for k in keys]
    tp, tn = sum(r and g for r, g in zip(rev, gr)), sum(not r and not g for r, g in zip(rev, gr))
    return {
        "grader": GRADER_LABEL, "answers": len(keys), "agreement": round((tp + tn) / len(keys), 4) if keys else None,
        "kappa": cohen_kappa([str(r) for r in rev], [str(g) for g in gr]),
        "reviewer_correct_grader_wrong": sum(r and not g for r, g in zip(rev, gr)), "reviewer_wrong_grader_correct": sum(g and not r for r, g in zip(rev, gr)),
        "grader_correct_total": sum(gr), "reviewer_correct_total": sum(rev),
    }


if __name__ == "__main__":
    cmd, path = sys.argv[1], Path(sys.argv[2])
    if cmd == "check":
        res = load(path)
        print(f"{len(res['cases'])} cases, {len(res['answers'])} answers, {len(res['problems'])} problems")
        for p in res["problems"][:60]:
            print(" ", p)
    elif cmd == "freeze":
        print(json.dumps(freeze(path), indent=1))
    elif cmd == "agree":
        print(json.dumps(agreement(path, Path(sys.argv[3])), indent=1))
    elif cmd == "grader":
        g: Dict[Tuple[str, str], bool] = {}
        for run, f in (("run_1", sys.argv[3]), ("run_2", sys.argv[4])):
            for line in open(f):
                r = json.loads(line)
                g[(r["case_id"], run)] = bool(r["correct"])
        print(json.dumps(grader_vs_reviewer(path, g), indent=1))
