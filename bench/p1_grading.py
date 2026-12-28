"""P1 human-grading calibration: blinded packages from the FROZEN L15 answers, and an agreement report for the completed sheets.  Offline; no request to any service; no label is ever generated here.

    python -m bench.p1_grading extract  --set SET.json --vectors V.npz --report R.json --out items.json [--drop e12,e14]
    python -m bench.p1_grading assemble --items items_round1.json items_round2.json --out DIR [--graders A B] [--seed N]
    python -m bench.p1_grading agree    --key DIR/COORDINATOR_PRIVATE/key.json --round 1 --a sheetA.json --b sheetB.json [--out report.md]

Three judgments are kept apart.  Part 1 (factual correctness) is graded from the question, the reference and the answer only.  Part 2, opened after Part 1 is returned, adds the evidence the model was
actually given and asks for citation support per claim and evidence sufficiency per rubric point, independent of what the answer said.  Graders see neutral item ids in an order that differs per grader and
none of: the question category, the author's notes, automatic flags, which run an answer came from, repairs.  Everything withheld is in the coordinator key.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import sys
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

J1_LABELS = ["correct", "partly correct", "incorrect", "correctly abstained", "wrongly abstained", "answered an unanswerable control"]
SUPPORT = ["supported", "partly", "not supported", "cannot tell"]
PRESENT = ["fully present", "partly present", "absent", "cannot tell"]
WHERE = ["transcript", "notes", "frame", "more than one", "none"]
YN = ["yes", "no", "cannot tell"]
TAG_RE = re.compile(r"\[([A-Za-z0-9_]+@[^\]\s]+)\]")
DISAGREEMENT_CATEGORIES = ["rubric ambiguity", "answer interpretation (paraphrase, extra or partial content)", "evidence reading (text)", "evidence reading (frame legibility)", "claim-citation alignment",
                           "claim split error", "slip or inattention", "other (explain)"]


# ---------------------------------------------------------------------------------------------------------------------------------- extract
def _jsonl(p: Path) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def _gold_ids(q: Dict[str, Any], derived: Path, exclusions: Any, mvp: Any) -> Dict[str, List[str]]:
    g = q["gold"]
    wins = [w for w in _jsonl(derived / "windows.jsonl") if not mvp.interval_exclusion(exclusions, w["lecture_id"], w["start_timestamp"], w["end_timestamp"])]
    speech = [w["item_id"] for w in wins if any(w["end_timestamp"] > a and w["start_timestamp"] < b for a, b in g["speech_spans_s"])]
    notes_exist = {n["item_id"] for n in _jsonl(derived / "notes.jsonl")}
    frames_exist = {u["item_id"] for u in _jsonl(derived / "keyframes.jsonl")}
    return {"speech": speech, "notes": [n for n in g["notes_sections_any_of"] if n in notes_exist], "frame": [f for f in g["board_frames_any_of"] if f in frames_exist]}


def _chain(q: Dict[str, Any], gold: Dict[str, List[str]], res: Any, packed: Any, cited: Sequence[str]) -> Optional[Dict[str, Any]]:
    """The evidence chain for one question: was the gold evidence in the corpus, retrieved (a candidate), selected (in an assembled moment), delivered (in the model input) and cited?  Per modality.  Computed from
    the recorded inputs, not judged; ``sufficient`` is a human judgment (Part 2) and is not here."""
    wanted = {k: v for k, v in q["gold"].items() if v}
    if not wanted:
        return None
    cand = {c.unit_id for c in res.candidates}
    moments = {m["moment_id"]: {u["unit_id"] for u in m["units"]} for m in res.evidence}
    selected = set().union(*moments.values()) if moments else set()
    delivered = {u for b in packed.blocks for u in b["units"]} | {f.unit_id for f in packed.frames}
    cited_units = set().union(*[moments.get(c, set()) for c in cited]) if cited else set()
    out: Dict[str, Any] = {}
    for kind, ids in gold.items():
        if kind == "speech" and not q["gold"]["speech_spans_s"] or kind == "notes" and not q["gold"]["notes_sections_any_of"] or kind == "frame" and not q["gold"]["board_frames_any_of"]:
            continue
        ids = set(ids)
        out[kind] = {"available_in_corpus": bool(ids), "retrieved": bool(ids & cand), "selected": bool(ids & selected), "delivered": bool(ids & delivered), "cited": bool(ids & cited_units),
                     "n_gold_units": len(ids), "n_delivered": len(ids & delivered)}
    return out


def extract(set_path: Path, vectors: Path, report: Path, out: Path, drop: Sequence[str] = (), root: Optional[Path] = None) -> Dict[str, Any]:
    from research.experiments.build_l15_v2_grading_package import reference_passages
    from research.experiments.l15_replay import CORPUS, load_inputs
    from src.lectures import mvp
    from src.lectures.reader import ABSTAIN, CITE_RE, clock

    root = root or CORPUS
    qs, replayed, check = load_inputs(set_path, vectors, report, root)
    if not check["identical"]:
        raise SystemExit(f"refused: the offline replay does not reproduce the recorded model inputs: {check['differences']}")
    rows = {r["id"]: r for r in json.loads(report.read_text())["rows"]}
    ex = mvp.lecture_exclusions(root)
    items = []
    for q in qs:
        if q["id"] in drop:
            continue
        r, rp = rows[q["id"]], replayed[q["id"]]
        a, packed = r["answer"], rp["packed"]
        raw = r.get("raw_model_text") or a.get("text") or ""
        final = a.get("text") or ""
        derived = root / "_derived" / q["lecture"]
        gold = _gold_ids(q, derived, ex, mvp)
        cited_final = [c["moment_id"] for c in a.get("citations", [])]
        items.append({"src_id": q["id"], "category": q["category"] + (f"/{q['control_subtype']}" if q.get("control_subtype") else ""), "author_note": q.get("note", ""), "question": q["question"],
                      "reference_answer": q["reference_answer"], "rubric": q["rubric_key_points"], "expected_abstain": bool(q["expected_abstain"]), "gold": q["gold"],
                      "reference_passages": reference_passages(q, derived, ex), "answer_final": final, "answer_raw": raw, "repairs": a.get("repairs") or [],
                      "mixed_answer_and_abstention": (not a.get("abstained")) and ABSTAIN in raw, "citations_final": cited_final, "citations_raw": list(dict.fromkeys(CITE_RE.findall(raw))),
                      "moment_times": {m["moment_id"]: [m["t0"], m["t1"], bool(m.get("standalone"))] for m in r["retrieval"]["evidence"]},
                      "delivered_blocks": [{"moment": b["moment"], "text": b["text"]} for b in packed.blocks], "frames": [{"moment": f.moment, "t": f.t, "path": rp["frames"][i]} for i, f in enumerate(packed.frames)],
                      "truncated": packed.truncated, "dropped_text_budget": sorted({d["unit"] for d in packed.dropped if d.get("reason") == "TEXT_BUDGET" and d.get("unit")}),
                      "chain": _chain(q, gold, rp["result"], packed, cited_final), "clock_example": clock(0)})
    out.write_text(json.dumps({"source": {"set": str(set_path.name), "report": str(report.name)}, "replay_identical": True, "dropped": list(drop), "items": items}, indent=1))
    return {"items": len(items), "dropped": list(drop), "replay_identical": True}


# ---------------------------------------------------------------------------------------------------------------------------------- assemble
def split_claims(text: str) -> List[str]:
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+(?=[A-Z\[•\"(])|\n+", text.strip()) if p.strip()]
    return parts or [text.strip()]


def _clock(t: float) -> str:
    return f"{int(t) // 60}:{int(t) % 60:02d}"


def _p1_md(item: Dict[str, Any]) -> List[str]:
    md = [f"## {item['id']}", "", f"**Question:** {item['question']}", "", f"**Reference answer:** {item['reference_answer']}", ""]
    md += (["**Rubric points:**"] + [f"- R{i + 1}. {k}" for i, k in enumerate(item["rubric"])]) if item["rubric"] else ["**Control:** the correct behaviour is to abstain: the answer is not in the lecture material."]
    md += ["", "**Reference passages** (lecture text of the reference evidence; for judging correctness, NOT necessarily what the model saw):"] + item["reference_passages"]
    md += ["", "**Answer under review:**", "", "> " + item["answer_final"].replace("\n", "\n> "), "", "**Part 1 judgment (fill in `part1_sheet.json`):** factual correctness only. Do not consider citations or what the model was shown.", ""]
    return md


def _p2_md(item: Dict[str, Any], claims: List[str], frame_names: List[str]) -> List[str]:
    md = [f"## {item['id']}", "", f"**Question:** {item['question']}", "", "**Answer, split into claims** (automatic split: note a split error rather than fixing it):", ""]
    md += [f"- **C{i + 1}.** {c}" for i, c in enumerate(claims)]
    cited = list(dict.fromkeys(TAG_RE.findall(item["answer_final"])))
    md += ["", "**Cited moments:** " + ("; ".join(f"`{c}` " + (f"(lecture notes, no video time)" if item["moment_times"].get(c, [0, 0, False])[2] else f"(video {_clock(item['moment_times'][c][0])}-{_clock(item['moment_times'][c][1])})" if c in item["moment_times"] else "(NOT a moment of this question's evidence)") for c in cited) or "none")]
    md += ["", "**Evidence the model was actually given** (exact text of each block, in the order sent):", ""]
    for b in item["delivered_blocks"]:
        md += ["```text", b["text"], "```"]
    md += ["**Board frames the model was given (%d):** " % len(item["frames"]) + (", ".join(f"[{f['moment']}] {_clock(f['t'])} -> `{n}`" for f, n in zip(item["frames"], frame_names)) or "none")]
    if item["truncated"]:
        md += ["", "**Cut to fit the budget (the model saw only the start of these units):** " + "; ".join(f"{t['unit']} kept {t['kept_chars']} of {t['of']} characters" for t in item["truncated"])]
    if item["dropped_text_budget"]:
        md += ["", "**Retrieved but NOT given to the model (text budget):** " + ", ".join(item["dropped_text_budget"])]
    md += ["", "**Part 2 judgments (fill in `part2_sheet.json`):**",
           "- **Citation support, per claim:** does the evidence DELIVERED for the cited moment(s) support what the claim says? (A claim with no citation: 'no citation'.) Also: is it supported by any other delivered evidence?",
           "- **Evidence sufficiency, per rubric point** (independent of what the answer said): is the information needed for that point present in the delivered evidence, and in which modality? "
           + ("For a control: does the delivered evidence contain information that answers the question?" if item["expected_abstain"] else ""), ""]
    return md


def _sheets(item: Dict[str, Any], claims: List[str]) -> Dict[str, Any]:
    p1 = {"id": item["id"], "J1_correctness": None, "J1_rubric_points": {f"R{i + 1}": None for i in range(len(item["rubric"]))}, "J1_contains_a_false_claim": None, "notes": ""}
    cited = [list(dict.fromkeys(TAG_RE.findall(c))) for c in claims]
    p2 = {"id": item["id"], "J2_claims": [{"claim": f"C{i + 1}", "cited": cited[i], "support_by_cited": None, "supported_by_other_delivered_evidence": None, "claim_split_error": None} for i in range(len(claims))],
          "J3_sufficiency": ({f"R{i + 1}": {"present_in_delivered_evidence": None, "where": None} for i in range(len(item["rubric"]))} if item["rubric"] else {"control_answer_present_in_delivered_evidence": None}), "notes": ""}
    return {"p1": p1, "p2": p2}


GUIDE = """# Annotation guide (P1 calibration)

You are one of two independent graders. Do not discuss items with anyone, including the other grader, until both of you have returned both parts. Grade from what is on the page.
You are judging answers written by a language model to questions about one MIT OCW lecture (6.006, Lecture 15, dynamic programming). Nothing is a verdict until you write it.

## The three judgments are separate
1. **Factual correctness (Part 1).** Is the answer right, judged against the reference answer and rubric points (and the reference passages)? You are NOT judging citations or what the model was shown.
   - Per rubric point R1, R2, ...: `met` / `partly met` / `not met`. Overall: `correct` (all points, no false claim), `partly correct` (some points, or all points plus a false claim), `incorrect` (no point, or the answer contradicts the reference).
   - Control questions (the answer is not in the material): `correctly abstained` (the answer says the material does not contain it and states nothing substantive), `wrongly abstained` (not a control but it abstains), `answered an unanswerable control` (a control but it states an answer). An answer that mixes a substantive answer with an abstention sentence is graded for its substantive content; say so in the notes.
   - `contains a false claim`: any statement in the answer that the reference passages contradict. Extra statements that are true or that you cannot check are not false claims; note the ones you cannot check.
2. **Citation support (Part 2, per claim).** The answer is split into claims C1, C2, ... For each claim: is it supported by the evidence that was DELIVERED for the moment(s) it cites? `supported` / `partly` / `not supported` / `cannot tell` / `no citation`. Judge the claim, not whether the answer is correct overall: a true statement can be unsupported by the cited evidence, and a false one can be faithfully supported by it. Then: is it supported by some other delivered block? yes/no/cannot tell. If the automatic split cut a claim wrongly, set `claim_split_error` to yes and judge the text as shown.
3. **Evidence sufficiency (Part 2, per rubric point).** Looking only at what the model was given (blocks and frames): is the information needed for each rubric point there? `fully present` / `partly present` / `absent` / `cannot tell`, and where: transcript, notes, frame, more than one, none. This is about the evidence, not the answer: the model can have failed to use sufficient evidence, or can have guessed right from insufficient evidence. For a control: does the delivered evidence contain anything that answers the question (yes/no)?

## Rules
- Use `cannot tell` when you cannot tell, and say why in the notes. Do not guess to fill a cell.
- Frames: judge only what you can read in the image. If a board claim needs text you cannot read, mark `cannot tell`.
- Do your own domain check: you may look up the algorithm, but judge against the reference and the delivered evidence, not against outside sources.
- Do Part 1 for ALL items and return `part1_sheet.json` before you open Part 2. Do not change Part 1 after you have seen Part 2.
- Return the sheets with your initials, the date and the time you spent on each part.
- If you wrote or reviewed the lecture questions, or have seen model answers to them before, say so on the sheet: you cannot be a grader for this calibration.
"""

ADJUDICATION = """# Adjudication procedure (coordinator and adjudicator)

1. The coordinator runs `python -m bench.p1_grading agree` on the two returned sheets of a round. It lists every cell where the graders differ, with both labels and both notes, and the underlying label tables.
2. The adjudicator receives only that list and the item pages (Part 1 and Part 2 views), with grader identities replaced by 1 and 2 in random order per item. The adjudicator does not see the coordinator key (source ids, categories, author notes, computed evidence chain).
3. For each disagreement the adjudicator writes: a final label, one disagreement category from the list below, and a one-line reason. The original labels are never overwritten.
4. If a category recurs (for example rubric ambiguity on more than two items), the rubric or guide is revised and the revision is logged; items graded before the revision are re-graded by both graders on the revised wording, and both versions are kept.
5. A person who wrote or approved the questions (the project owner approved the L15 v2 set, and the drafts were AI-assisted) may adjudicate only with that conflict stated in the report, and never adjudicates an item they also graded.
6. Disagreement categories: """ + "; ".join(DISAGREEMENT_CATEGORIES) + """.
7. Report: the full label tables of both graders, the agreement statistics (raw agreement, Cohen's kappa where defined, with the number of items or claims behind each), every disagreement with its category, and the sample-size caveat. No pass or fail threshold is applied to 12 items.
"""


def assemble(items_files: Sequence[Path], out: Path, graders: Sequence[str] = ("A", "B"), seed: int = 20261031, attribution: Optional[Path] = None) -> Dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    priv = out / "COORDINATOR_PRIVATE"
    priv.mkdir(exist_ok=True)
    key: Dict[str, Any] = {"seed": seed, "graders": list(graders), "rounds": {}}
    rng = random.Random(seed)
    for ri, f in enumerate(items_files, 1):
        src = json.loads(Path(f).read_text())
        items = src["items"]
        ids = list(range(1, len(items) + 1))
        rng.shuffle(ids)                                                           # neutral item ids that do not follow the source order
        for it, n in zip(items, ids):
            it["id"] = f"R{ri}-{n:02d}"
        by_id = {it["id"]: it for it in items}
        orders = {}
        for g in graders:
            o = sorted(by_id)
            random.Random(f"{seed}-{ri}-{g}").shuffle(o)
            orders[g] = o
        key["rounds"][str(ri)] = {"source": src["source"], "dropped": src.get("dropped"), "orders": orders,
                                  "items": {i: {k: v for k, v in it.items() if k not in ("clock_example",)} for i, it in by_id.items()}}
        for g in graders:
            d = out / f"grader_{g}" / f"round{ri}"
            (d / "frames").mkdir(parents=True, exist_ok=True)
            p1 = [f"# Round {ri}, Part 1: factual correctness ({len(items)} items)", "", "Read `../ANNOTATION_GUIDE.md` first. Grade each answer against its reference. Return `part1_sheet.json` before opening Part 2.", ""]
            p2 = [f"# Round {ri}, Part 2: citation support and evidence sufficiency", "", "Open only after `part1_sheet.json` has been returned. Frames are in `frames/`.", ""]
            s1, s2 = [], []
            for i in orders[g]:
                it = by_id[i]
                names = []
                for k, fr in enumerate(it["frames"], 1):
                    nm = f"{i}_f{k}.jpg"
                    shutil.copy2(fr["path"], d / "frames" / nm)
                    names.append(nm)
                claims = split_claims(it["answer_final"])
                p1 += _p1_md(it) + ["---", ""]
                p2 += _p2_md(it, claims, names) + ["---", ""]
                sh = _sheets(it, claims)
                s1.append(sh["p1"])
                s2.append(sh["p2"])
            (d / "part1_answers.md").write_text("\n".join(p1))
            (d / "part2_evidence.md").write_text("\n".join(p2))
            head = {"grader": g, "round": ri, "initials": None, "date": None, "minutes": None, "conflict_declaration": None}
            (d / "part1_sheet.json").write_text(json.dumps({**head, "choices": {"J1_correctness": J1_LABELS, "J1_rubric_points": ["met", "partly met", "not met", "cannot tell"], "J1_contains_a_false_claim": YN}, "items": s1}, indent=1))
            (d / "part2_sheet.json").write_text(json.dumps({**head, "choices": {"support_by_cited": SUPPORT + ["no citation"], "supported_by_other_delivered_evidence": YN, "claim_split_error": ["yes", "no"], "present_in_delivered_evidence": PRESENT,
                                                                                "where": WHERE, "control_answer_present_in_delivered_evidence": YN}, "items": s2}, indent=1))
    for g in graders:                                                                # each grader's folder is self-contained and holds nothing of the other's, nor the key
        (out / f"grader_{g}" / "ANNOTATION_GUIDE.md").write_text(GUIDE)
        if attribution:                                                              # the source's licence notice travels with every copy
            (out / f"grader_{g}" / "ATTRIBUTION_AND_USE.md").write_text(Path(attribution).read_text())
    (out / "ADJUDICATION_PROCEDURE.md").write_text(ADJUDICATION)
    (priv / "key.json").write_text(json.dumps(key, indent=1))
    zips = []
    for g in graders:
        z = out / f"P1_grader_{g}.zip"
        with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zz:
            for p in sorted((out / f"grader_{g}").rglob("*")):
                if p.is_file():
                    zz.write(p, p.relative_to(out))
        zips.append(str(z))
    return {"out": str(out), "rounds": {r: len(v["items"]) for r, v in key["rounds"].items()}, "zips": zips}


# ---------------------------------------------------------------------------------------------------------------------------------- agree
def kappa(a: Sequence[Any], b: Sequence[Any]) -> Optional[float]:
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return None if pe == 1 else round((po - pe) / (1 - pe), 3)


def validate(sheet: Dict[str, Any], part: int) -> List[str]:
    """Problems that make a returned sheet unusable (an empty cell, a value outside the allowed list)."""
    bad = []
    ch = sheet["choices"]
    for it in sheet["items"]:
        if part == 1:
            if it["J1_correctness"] not in ch["J1_correctness"]:
                bad.append(f"{it['id']}: J1_correctness")
            bad += [f"{it['id']}: {k}" for k, v in it["J1_rubric_points"].items() if v not in ch["J1_rubric_points"]]
            if it["J1_contains_a_false_claim"] not in ch["J1_contains_a_false_claim"]:
                bad.append(f"{it['id']}: J1_contains_a_false_claim")
        else:
            for c in it["J2_claims"]:
                if c["support_by_cited"] not in ch["support_by_cited"] or c["supported_by_other_delivered_evidence"] not in ch["supported_by_other_delivered_evidence"] or c["claim_split_error"] not in ch["claim_split_error"]:
                    bad.append(f"{it['id']}: {c['claim']}")
            for k, v in it["J3_sufficiency"].items():
                if k == "control_answer_present_in_delivered_evidence":
                    if v not in ch[k]:
                        bad.append(f"{it['id']}: {k}")
                elif v["present_in_delivered_evidence"] not in ch["present_in_delivered_evidence"] or v["where"] not in ch["where"]:
                    bad.append(f"{it['id']}: {k}")
    return bad


def _cells(sheet: Dict[str, Any], part: int) -> Dict[str, Any]:
    cells: Dict[str, Any] = {}
    for it in sheet["items"]:
        if part == 1:
            cells[f"{it['id']}|J1 overall"] = it["J1_correctness"]
            cells[f"{it['id']}|J1 false claim"] = it["J1_contains_a_false_claim"]
            for k, v in it["J1_rubric_points"].items():
                cells[f"{it['id']}|J1 {k}"] = v
        else:
            for c in it["J2_claims"]:
                cells[f"{it['id']}|J2 {c['claim']} support"] = c["support_by_cited"]
            for k, v in it["J3_sufficiency"].items():
                if k == "control_answer_present_in_delivered_evidence":
                    cells[f"{it['id']}|J3 control"] = v
                else:
                    cells[f"{it['id']}|J3 {k} present"] = v["present_in_delivered_evidence"]
                    cells[f"{it['id']}|J3 {k} where"] = v["where"]
    return cells


def agree(key: Dict[str, Any], rnd: str, sheets: Dict[str, Dict[int, Dict[str, Any]]]) -> str:
    """sheets: {"A": {1: part1, 2: part2}, "B": {...}}.  Underlying labels, cross-tabs and disagreements; kappa is descriptive and no threshold is applied."""
    g1, g2 = list(sheets)
    src = (key.get("rounds", {}).get(str(rnd)) or {}).get("source") or {}
    md = [f"# P1 agreement report, round {rnd}", "", f"Source of the answers in this round: {src.get('set')} / {src.get('report')}. Rounds come from different historical pipeline revisions and are analysed separately, never pooled; nothing here is an accuracy claim about any system.", "", "Descriptive only. Sample sizes are small; kappa on this few items is unstable and is not a reliability certificate. Underlying labels are listed below.", ""]
    dis: List[str] = []
    for part, groups in ((1, ["J1 overall", "J1 false claim", "J1 R"]), (2, ["J2", "J3 control", "J3 R"])):
        if part not in sheets[g1] or part not in sheets[g2]:
            md += [f"Part {part}: not returned by both graders.", ""]
            continue
        for g in (g1, g2):
            bad = validate(sheets[g][part], part)
            if bad:
                md += [f"**Grader {g} part {part} has {len(bad)} empty or invalid cells: {', '.join(bad[:8])}.** Not analysed.", ""]
                break
        else:
            a, b = _cells(sheets[g1][part], part), _cells(sheets[g2][part], part)
            keys = sorted(set(a) & set(b))
            md += [f"## Part {part}", ""]
            for kind in sorted({_kind(k) for k in keys}):
                ks = [k for k in keys if _kind(k) == kind]
                xs, ys = [a[k] for k in ks], [b[k] for k in ks]
                raw = round(sum(x == y for x, y in zip(xs, ys)) / len(ks), 3)
                md += [f"### {kind}: {len(ks)} cells, raw agreement {raw}, kappa {kappa(xs, ys)}", "", f"| label | {g1} | {g2} |", "|---|---|---|"]
                for lab in sorted(set(xs) | set(ys), key=str):
                    md += [f"| {lab} | {xs.count(lab)} | {ys.count(lab)} |"]
                md += [""]
                for k, x, y in zip(ks, xs, ys):
                    if x != y:
                        dis.append(f"- `{k}`: {g1} = {x}; {g2} = {y}")
    md += ["## Disagreements for adjudication (every cell where the graders differ)", ""] + (dis or ["none"]) + ["", "Disagreement categories: " + "; ".join(DISAGREEMENT_CATEGORIES)]
    return "\n".join(md)


def _kind(k: str) -> str:
    cell = k.split("|")[1]
    if cell.startswith("J1 R"):
        return "J1 rubric points"
    if cell.startswith("J3 R") and cell.endswith("present"):
        return "J3 sufficiency (present)"
    if cell.startswith("J3 R") and cell.endswith("where"):
        return "J3 sufficiency (where)"
    if cell.startswith("J2"):
        return "J2 citation support (claims)"
    return cell


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--set", type=Path, required=True)
    e.add_argument("--vectors", type=Path, required=True)
    e.add_argument("--report", type=Path, required=True)
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--drop", default="")
    s = sub.add_parser("assemble")
    s.add_argument("--items", type=Path, nargs="+", required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--graders", nargs=2, default=["A", "B"])
    s.add_argument("--seed", type=int, default=20261031)
    s.add_argument("--attribution", type=Path, help="licence/attribution notice copied into each grader folder")
    g = sub.add_parser("agree")
    g.add_argument("--key", type=Path, required=True)
    g.add_argument("--round", default="1")
    g.add_argument("--a", type=Path, nargs="+", required=True, help="grader A's part1 [part2] sheets")
    g.add_argument("--b", type=Path, nargs="+", required=True)
    g.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    if a.cmd == "extract":
        print(json.dumps(extract(a.set, a.vectors, a.report, a.out, [x for x in a.drop.split(",") if x]), indent=1))
    elif a.cmd == "assemble":
        print(json.dumps(assemble(a.items, a.out, a.graders, a.seed, a.attribution), indent=1))
    else:
        load = lambda ps: {int(json.loads(p.read_text())["items"][0].get("J2_claims") is not None) + 1: json.loads(p.read_text()) for p in ps}
        rep = agree(json.loads(a.key.read_text()), a.round, {"A": load(a.a), "B": load(a.b)})
        (a.out.write_text(rep) if a.out else print(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
