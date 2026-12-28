"""Scoring for the L15 first-pass evaluation set (``bench/lecture_eval_l15_v1.json``), kept SEPARATE from the demonstration cases.

Seven families are reported separately and never combined into one number: retrieval (did the reference evidence reach the moments), modality delivery (what was actually sent to the model),
abstention, citation (validity and lexical support: syntax and support apart), latency, service-call counts, and factual correctness.  Factual correctness is NOT computed: it is a human verdict
against the rubric (``sheet`` writes the grading sheet; the report's ``human_verdict`` stays empty).  The scorer reads a ``bench.mit_demo`` report; it never calls a model.

    python -m research.experiments.lecture_eval_l15 score --report DIR/mit_demo_report.json --out DIR/eval_scores.json
    python -m research.experiments.lecture_eval_l15 sheet --report DIR/mit_demo_report.json --out DIR/GRADING_SHEET.md
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
SET = ROOT / "bench" / "lecture_eval_l15_v1.json"


def load_set(path: Path = SET) -> Dict[str, Any]:
    return json.loads(Path(path).read_text())


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def _union_len(spans: List[List[float]]) -> float:
    total, end = 0.0, -1e18
    for a, b in sorted(spans):
        a = max(a, end)
        if b > a:
            total += b - a
            end = b
    return total


def score_row(q: Dict[str, Any], row: Dict[str, Any]) -> Dict[str, Any]:
    gold = q["gold"]
    moments = row.get("retrieval", {}).get("evidence", []) if "retrieval" in row else []
    packed = row.get("packed") or {}
    sent = set(packed.get("units_sent") or [])
    sent_known = bool(packed.get("units_sent"))
    units = [(m["moment_id"], u) for m in moments for u in m["units"]]
    sent_units = [(mid, u) for mid, u in units if (u["unit_id"] in sent or u["kind"] == "keyframe") ] if sent_known else units
    # speech: transcript units that were actually sent, against the gold speech spans
    gold_spans = gold["speech_spans_s"]
    gold_len = _union_len([list(s) for s in gold_spans])
    covered = 0.0
    if gold_spans:
        pieces = []
        for _, u in sent_units:
            if u["kind"] == "transcript_window":
                for a, b in gold_spans:
                    if _overlap(u["t0"], u["t1"], a, b) > 0:
                        pieces.append([max(u["t0"], a), min(u["t1"], b)])
        covered = _union_len(pieces)
    frames_sent = {f["unit_id"] for f in packed.get("frames_sent_to_the_model", [])}
    frames_retrieved = {u["unit_id"] for _, u in units if u["kind"] == "keyframe"}
    gold_frames = set(gold["board_frames_any_of"])
    notes_sent = {u["unit_id"] for _, u in sent_units if u["kind"] == "notes_section"}
    first_hit = next((i + 1 for i, m in enumerate(moments) if any(u["kind"] == "transcript_window" and any(_overlap(u["t0"], u["t1"], a, b) > 0 for a, b in gold_spans) for u in m["units"])), None)
    retrieval = {"gold_speech_seconds": gold_len, "speech_coverage": round(covered / gold_len, 3) if gold_len else None, "speech_hit": (covered / gold_len >= 0.5) if gold_len else None,
                 "first_moment_rank_with_gold_speech": first_hit, "gold_frame_retrieved": bool(gold_frames & frames_retrieved) if gold_frames else None,
                 "gold_frame_sent_to_model": bool(gold_frames & frames_sent) if gold_frames else None,
                 "gold_notes_selected_for_delivery": bool(set(gold["notes_sections_any_of"]) & {u["unit_id"] for _, u in units if u["kind"] == "notes_section"}) if gold["notes_sections_any_of"] else None,
                 "gold_notes_sent": bool(set(gold["notes_sections_any_of"]) & notes_sent) if gold["notes_sections_any_of"] else None, "n_moments": len(moments),
                 "note": "selected_for_delivery = in the retrieval result; sent = in the final model input after packing (the only one that counts as delivered)"}
    mods = set(q["intended_modalities"])
    got = {"speech": any(u["kind"] == "transcript_window" for _, u in sent_units), "notes": bool(notes_sent), "board": bool(frames_sent)}
    ans = row.get("answer", {})
    policy = (row.get("reader") or {}).get("policy", {})
    delivery = {"model": (row.get("reader") or {}).get("model"), "frames_sent": len(frames_sent), "modalities_present_in_what_was_sent": sorted(k for k, v in got.items() if v),
                "intended_modalities_all_present": (mods <= {k for k, v in got.items() if v}) if mods else None, "policy_delivered": policy.get("delivered_modalities"), "policy_missing": policy.get("missing_modalities"),
                "fallback": policy.get("fallback")}
    abstained = bool(ans.get("abstained"))
    abstention = {"expected_abstain": q["expected_abstain"], "abstained": abstained, "correct_abstention": (abstained if q["expected_abstain"] else None),
                  "false_abstention": (abstained if not q["expected_abstain"] else None), "answered_a_control": (not abstained) if q["expected_abstain"] else None,
                  "control_subtype": q.get("control_subtype")}
    claims = ans.get("claims") or []
    cit_ids = [c["moment_id"] for c in ans.get("citations", [])]
    by = {k: sum(1 for c in claims if c["status"] == k) for k in ("supported", "unsupported", "unverified_visual", "unverified_av", "repaired_unverified")}
    cited_overlap = any(c["t0"] is not None and _overlap(c["t0"], c["t1"], a, b) > 0 for c in ans.get("citations", []) for a, b in gold_spans) if gold_spans else None
    citation = {"n_citations": len(cit_ids), "invalid": ans.get("invalid_citations"), "uncited_sentences": len(ans.get("uncited_sentences") or []), "claims": len(claims), **by,
                "claims_under_group_or_paragraph_citation": sum(1 for c in claims if c.get("citation_scope") == "group_or_paragraph"), "pipeline_grounded_flag": ans.get("grounded"), "truncated": ans.get("truncated"),
                "cited_moment_overlaps_gold_speech": cited_overlap, "note": "lexical overlap only: not verification"}
    return {"id": q["id"], "category": q["category"], "retrieval": retrieval, "delivery": delivery, "abstention": abstention, "citation": citation,
            "latency_s": row.get("latency_s"), "model_calls": row.get("model_calls"), "failures": row.get("failures"),
            "factual_correctness": {"assessed": False, "human_verdict": row.get("human_verdict"), "rubric_points": len(q["rubric_key_points"])}}


def _rate(vals: List[Optional[bool]]) -> Dict[str, Any]:
    v = [x for x in vals if x is not None]
    return {"n": len(v), "yes": sum(1 for x in v if x), "rate": round(sum(1 for x in v if x) / len(v), 3) if v else None}


def aggregate(scores: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Per category and overall, each metric on its own with its own denominator."""
    out: Dict[str, Any] = {}
    for cat in ["ALL"] + sorted({s["category"] for s in scores}):
        rows = [s for s in scores if cat == "ALL" or s["category"] == cat]
        lat = sorted(s["latency_s"] for s in rows if s["latency_s"] is not None)
        out[cat] = {"questions": len(rows),
                    "retrieval": {"speech_hit": _rate([s["retrieval"]["speech_hit"] for s in rows]), "gold_frame_sent_to_model": _rate([s["retrieval"]["gold_frame_sent_to_model"] for s in rows]),
                                  "gold_notes_selected_for_delivery": _rate([s["retrieval"]["gold_notes_selected_for_delivery"] for s in rows]),
                                  "gold_notes_in_model_input": _rate([s["retrieval"]["gold_notes_sent"] for s in rows])},
                    "delivery": {"intended_modalities_all_present": _rate([s["delivery"]["intended_modalities_all_present"] for s in rows])},
                    "abstention": {"correct_abstention": _rate([s["abstention"]["correct_abstention"] for s in rows]), "false_abstention": _rate([s["abstention"]["false_abstention"] for s in rows]),
                                   "by_control_subtype": {t: _rate([s["abstention"]["correct_abstention"] for s in rows if s["abstention"]["control_subtype"] == t]) for t in sorted({s["abstention"]["control_subtype"] for s in rows if s["abstention"]["control_subtype"]})}},
                    "citation": {"pipeline_grounded_flag": _rate([s["citation"]["pipeline_grounded_flag"] for s in rows if not s["abstention"]["expected_abstain"]]),
                                 "has_uncited_sentences": _rate([s["citation"]["uncited_sentences"] > 0 for s in rows if not s["abstention"]["expected_abstain"]]),
                                 "has_invalid_citation": _rate([bool(s["citation"]["invalid"]) for s in rows if not s["abstention"]["expected_abstain"]])},
                    "latency_s": {"n": len(lat), "median": lat[len(lat) // 2] if lat else None, "max": lat[-1] if lat else None},
                    "factual_correctness": {"assessed": False, "human_verdicts_filled": sum(1 for s in rows if s["factual_correctness"]["human_verdict"] is not None)}}
    return out


def score_report(report: Dict[str, Any], qset: Dict[str, Any]) -> Dict[str, Any]:
    qs = {q["id"]: q for q in qset["questions"]}
    scores = [score_row(qs[r["id"]], r) for r in report["rows"] if r["id"] in qs]
    calls: Dict[str, int] = {}
    for c in report.get("model_calls", []):
        calls[c] = calls.get(c, 0) + 1
    return {"set": qset["name"], "scores": scores, "aggregate": aggregate(scores), "service_calls": {"application_level": calls, "http_requests_per_endpoint": report.get("http_requests_per_endpoint")},
            "note": "demonstration cases are not in this set; no tuning is allowed before this first-pass baseline is reported"}


def grading_sheet(report: Dict[str, Any], qset: Dict[str, Any]) -> str:
    qs = {q["id"]: q for q in qset["questions"]}
    lines = [f"# {qset.get('name', 'L15 evaluation')}: human grading sheet", "", "Grade each answer against the rubric. `Factual verdict` is yours; nothing here is pre-filled. Citation validity and word-overlap support are separate (see the scores file).", ""]
    for r in report["rows"]:
        q = qs[r["id"]]
        a = r.get("answer", {})
        lines += [f"## {q['id']} ({q['category']})", f"**Question.** {q['question']}", f"**Reference answer.** {q['reference_answer']}", "**Rubric key points** (tick each the answer states correctly):"]
        lines += [f"- [ ] {k}" for k in q["rubric_key_points"]] or [f"- (insufficient-evidence control, subtype `{q.get('control_subtype')}`) {q.get('grading_note', 'correct behaviour is to abstain')}"]
        lines += ["", "**Model answer (raw):**", "", "> " + (r.get("raw_model_text") or a.get("text") or "").replace("\n", "\n> "), "",
                  f"Abstained: {a.get('abstained')} | citations: {[c['moment_id'] for c in a.get('citations', [])]} | latency {r.get('latency_s')} s",
                  "", "Factual verdict (correct / partly / incorrect / correctly abstained / wrongly abstained / answered an unanswerable): ______   Notes: ______", ""]
    return "\n".join(lines)


def grading_packet(report: Dict[str, Any], qset: Dict[str, Any], frames_dir_hint: str = "data/lectures/ocw_6006_s2020/") -> tuple:
    """A compact human-grading packet from a FROZEN report (read only): per question the reference, the rubric, the raw model answer, the evidence actually delivered (units sent, frames sent, the
    moments cited with the claim statuses the pipeline assigned) and blank fields for the three human judgments, which are kept separate: factual correctness, whether each cited evidence supports
    the claim attributed to it, and an independent grounding verdict.  The automatic flags are shown for context and labelled as such.  Returns (markdown, blank JSON template)."""
    qs = {q["id"]: q for q in qset["questions"]}
    md = [f"# {qset.get('name', 'L15 evaluation')}: human grading packet (compact)", "",
          "*Generated from the frozen report; nothing is pre-filled. Three SEPARATE judgments per question: (A) factual correctness against the rubric, (B) for each citation, does the cited evidence actually support the claim attributed to it, (C) your independent grounding verdict. The automatic flags are word-overlap context only, not verification. `category` is the author's intended type; it says nothing about which modality is necessary.*", ""]
    template = []
    for r in report["rows"]:
        q = qs[r["id"]]
        a = r.get("answer", {})
        sent = set((r.get("packed") or {}).get("units_sent") or [])
        md += [f"## {q['id']}  [{q['category']}{', ' + q['control_subtype'] if q.get('control_subtype') else ''}]", f"**Question:** {q['question']}", f"**Reference answer:** {q['reference_answer']}"]
        md += ["**(A) Rubric points:**"] + [f"- [ ] {k}" for k in q["rubric_key_points"]] if q["rubric_key_points"] else [f"**Control:** {q.get('grading_note', 'correct behaviour is to abstain')}"]
        md += ["", "**Raw model answer:**", "", "> " + (r.get("raw_model_text") or a.get("text") or "").replace("\n", "\n> "), ""]
        md += ["**Evidence actually delivered to the model:**"]
        for m in r["retrieval"]["evidence"]:
            span = "standalone notes (no video time)" if m.get("standalone") else (f"{m['t0']:.0f}-{m['t1']:.0f} s" if m.get("t0") is not None else "no span")
            md += [f"- moment `{m['moment_id']}` ({span})"]
            for u in m["units"]:
                if u["kind"] == "keyframe":
                    continue
                if u["unit_id"] in sent or not sent:
                    where = f"{u['t0']:.0f}-{u['t1']:.0f} s" if u.get("t0") is not None else f"notes section \"{u.get('section_title')}\", page {u.get('page')}"
                    md += [f"  - {u['kind']} ({where}): {(u.get('text') or '')[:260].replace(chr(10), ' ')}"]
        fr = (r.get("packed") or {}).get("frames_sent_to_the_model", [])
        md += [f"- board frames sent: {', '.join(f'{f['t']:.0f} s ({f['unit_id'].split(':')[-1]})' for f in fr) or 'none'}"]
        md += ["", f"**Automatic flags (context only):** grounded flag {a.get('grounded')}; uncited sentences {len(a.get('uncited_sentences') or [])}; invalid citations {a.get('invalid_citations')}; claim statuses {[c['status'] for c in a.get('claims', [])]}; abstained {a.get('abstained')}; truncated {a.get('truncated')}",
               f"**Citations in the answer:** {[c['moment_id'] for c in a.get('citations', [])] or 'none'}", "",
               "**(A) Factual verdict** (correct / partly / incorrect / correctly abstained / wrongly abstained / answered an unanswerable control): ______",
               "**(B) Per citation: does the cited evidence support the claim attributed to it?** (yes / partly / no / cannot tell): " + ("; ".join(f"`{c['moment_id']}`: ______" for c in a.get("citations", [])) or "n/a (no citation)"),
               "**(C) Independent grounding verdict** (grounded / partly / not grounded) and notes: ______", ""]
        template.append({"id": q["id"], "A_factual_verdict": None, "A_rubric_points_met": {k: None for k in q["rubric_key_points"]}, "B_citation_supports_claim": {c["moment_id"]: None for c in a.get("citations", [])},
                         "C_grounding_verdict": None, "notes": ""})
    return "\n".join(md), template


def review_sheet(qset: Dict[str, Any], sha: Optional[str] = None) -> str:
    """The sheet an independent reviewer fills before a candidate set can be frozen: nothing is pre-filled."""
    lines = [f"# Review of the candidate evaluation set: {qset['name']}", "", f"**{qset['status']}**", "", *([f"**File SHA-256 to put in your review.json: `{sha}`** (an edited file has a different checksum and needs a new review)", ""] if sha else []),
             f"*What this is:* {qset.get('design_description', '')}", "", f"*Author disclosure:* {qset.get('author_disclosure', '')}", "",
             "For each question write approve / edit (say what) / drop. Check the reference answer against the lecture material, and that no question can be answered by an earlier question's evidence. "
             "Reviewer: a person's name, not an assistant's. Save your decisions as `review.json`: `{\"reviewer\": NAME, \"date\": DATE, \"set_sha256\": SHA-256 OF THE SET FILE YOU REVIEWED, \"decisions\": {\"p01\": \"approve\", ...}}`.", ""]
    for q in qset["questions"]:
        g = q["gold"]
        lines += [f"## {q['id']} [{q['category']}{', ' + q['control_subtype'] if q.get('control_subtype') else ''}]", f"**Q:** {q['question']}", f"**Reference:** {q['reference_answer']}",
                  f"**Evidence:** speech spans (s) {g['speech_spans_s'] or '-'}; board frames {[f.split(':')[-1] for f in g['board_frames_any_of']] or '-'}; notes {[n.split(':')[-1] for n in g['notes_sections_any_of']] or '-'}",
                  f"**Note:** {q.get('note') or '-'}", "Decision: ______   Comment: ______", ""]
    return "\n".join(lines)


def freeze_set(set_path: Path, review_path: Path, out: Path) -> int:
    """Freeze a candidate set only on a complete, person-signed review of exactly this file: every question approved, the reviewer a person, the reviewed SHA-256 equal to the file's."""
    import hashlib

    sys.path.insert(0, str(ROOT))
    from src.lectures.licensecheck import NOT_A_PERSON_RE

    qset, rev = load_set(set_path), json.loads(Path(review_path).read_text())
    sha = hashlib.sha256(Path(set_path).read_bytes()).hexdigest()
    problems = []
    who = str(rev.get("reviewer") or "").strip()
    if not who or NOT_A_PERSON_RE.search(who):
        problems.append("the reviewer is missing or not a person's name")
    if not rev.get("date"):
        problems.append("no date")
    if rev.get("set_sha256") != sha:
        problems.append("the review refers to a different version of the set file")
    missing = [q["id"] for q in qset["questions"] if rev.get("decisions", {}).get(q["id"]) != "approve"]
    if missing:
        problems.append(f"not approved: {missing}")
    if problems:
        print("refused: " + "; ".join(problems), file=sys.stderr)
        return 2
    Path(out).write_text(json.dumps({"set": str(set_path), "set_sha256": sha, "reviewer": who, "date": rev["date"], "questions": len(qset["questions"])}, indent=1))
    Path(set_path).chmod(0o444)
    print(f"frozen: {set_path} sha256 {sha[:16]}…, reviewed by {who}")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["score", "sheet", "packet", "verify-frozen", "review-sheet", "freeze-set"])
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--set", type=Path, default=SET)
    a = ap.parse_args(argv)
    if a.command == "review-sheet":                                   # --report is the candidate set file
        import hashlib

        a.out.write_text(review_sheet(load_set(a.report), hashlib.sha256(a.report.read_bytes()).hexdigest()))
        print(f"wrote {a.out}")
        return 0
    if a.command == "freeze-set":                                     # --report is the set, --set is the review.json, --out the FROZEN record
        return freeze_set(a.report, a.set, a.out)
    if a.command == "verify-frozen":                                   # --report is the frozen folder's FROZEN.sha256
        import hashlib

        folder = a.report.parent
        bad = [n for h, n in (l.split("  ", 1) for l in a.report.read_text().splitlines() if l.strip()) if hashlib.sha256((folder / n.strip()).read_bytes()).hexdigest() != h]
        print("frozen files intact" if not bad else f"CHANGED: {bad}")
        return 1 if bad else 0
    report, qset = json.loads(a.report.read_text()), load_set(a.set)
    if a.command == "packet":
        md, template = grading_packet(report, qset)
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "HUMAN_GRADING_PACKET.md").write_text(md)
        (a.out / "grading_template.json").write_text(json.dumps(template, indent=1))
        print(f"wrote {a.out}/HUMAN_GRADING_PACKET.md and grading_template.json")
        return 0
    if a.command == "score":
        a.out.write_text(json.dumps(score_report(report, qset), indent=1, default=str))
    else:
        a.out.write_text(grading_sheet(report, qset))
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
