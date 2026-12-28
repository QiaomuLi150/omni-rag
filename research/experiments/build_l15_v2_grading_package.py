"""Build the compact, self-contained human-grading package for the frozen L15 v2 Stage C answers.

Offline only: no request to any service.  Per question it shows the question, the reference answer and rubric, the model's raw answer (verbatim), the citations (those in the model's own text, those
after the pipeline's automatic repair, and each repair), the evidence ACTUALLY delivered (the exact blocks the reader saw, rebuilt by an offline replay that is checked against the recorded run),
what was retrieved but not sent, the board frames sent (copied into ``frames/``), the reference passages, and BLANK fields for three separate judgments.  Nothing is pre-filled and no automatic
flag is presented as a verdict.  Answers that mix a substantive answer with the abstention sentence are marked as substantive answers requiring review.

    python -m research.experiments.build_l15_v2_grading_package --set SET.json --vectors question_vectors.npz --report mit_demo_report.json --out DIR
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.experiments.l15_replay import CORPUS, load_inputs  # noqa: E402
from src.lectures import mvp  # noqa: E402
from src.lectures.reader import ABSTAIN, CITE_RE, clock  # noqa: E402

VOCAB = {
    "A": "correct / partly correct / incorrect / correctly abstained / wrongly abstained / answered an unanswerable control",
    "B": "valid / invalid / cannot tell",
    "C": "supported / partly / not supported / cannot tell",
    "C_overall": "grounded / partly / not grounded",
}


def _jsonl(p: Path) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def reference_passages(q: Dict[str, Any], derived: Path, exclusions) -> List[str]:
    """The lecture text of the question's reference evidence: the notes sections and the transcript windows overlapping the reference speech spans (never a window overlapping a confirmed exclusion)."""
    g = q["gold"]
    notes = {n["item_id"]: n for n in _jsonl(derived / "notes.jsonl")}
    wins = _jsonl(derived / "windows.jsonl")
    out = []
    for nid in g["notes_sections_any_of"]:
        n = notes.get(nid)
        if n:
            out.append(f"- notes section \"{n.get('section_title')}\", page {n.get('page_number')}: {(n.get('text') or '').strip()}")
    for a, b in g["speech_spans_s"]:
        for w in sorted(wins, key=lambda w: w["start_timestamp"]):
            if w["end_timestamp"] > a and w["start_timestamp"] < b and not mvp.interval_exclusion(exclusions, w["lecture_id"], w["start_timestamp"], w["end_timestamp"]):
                out.append(f"- speech {clock(w['start_timestamp'])}-{clock(w['end_timestamp'])} ({w['start_timestamp']:.0f}-{w['end_timestamp']:.0f} s): {(w.get('text') or '').strip()}")
    return out or ["- (none: this question is a control; the answer is not in the lecture material)"]


def build(set_path: Path, vectors: Path, report: Path, out: Path, root: Path = CORPUS) -> Dict[str, Any]:
    qs, replayed, check = load_inputs(set_path, vectors, report, root)
    if not check["identical"]:
        raise SystemExit(f"refused: the offline replay does not reproduce the recorded model inputs: {check['differences']}")
    rows = {r["id"]: r for r in json.loads(report.read_text())["rows"]}
    qmap = {q["id"]: q for q in qs}
    ex = mvp.lecture_exclusions(root)
    out.mkdir(parents=True, exist_ok=True)
    (out / "frames").mkdir(exist_ok=True)
    md: List[str] = [
        "# L15 v2 Stage C: human grading package (self-contained)",
        "",
        f"*Question set:* `{set_path.name}` SHA-256 `{hashlib.sha256(set_path.read_bytes()).hexdigest()}` (frozen; reviewed and approved by user, 2026-10-30). *Run:* Stage C, Qwen3-VL-8B text + frames, one run per question, new evidence-selection pipeline.",
        "",
        "**Nothing here is a verdict.** Three SEPARATE judgments per question, in your own words or the listed choices:",
        f"- **(A) Factual correctness** against the reference and rubric: {VOCAB['A']}.",
        f"- **(B) Citation validity**, per cited tag: does the tag name a moment that was actually delivered, and are its time or document location the ones the sentence intends? {VOCAB['B']}. Also list sentences that carry no citation.",
        f"- **(C) Evidence support**, per cited tag: does the delivered evidence (text, and the board frames where the claim is about the board) support what the sentence says? {VOCAB['C']}; then an overall independent grounding verdict: {VOCAB['C_overall']}.",
        "",
        "Automatic flags below are word-overlap or syntax checks, labelled *context only*. `unverified_visual` means only a person looking at the frame can confirm the claim. Categories are the author's intended types and do not establish that any modality is necessary. These researcher-designed questions are not a representative benchmark.",
        "",
        "**Three answers mix a substantive answer with the sentence \"The retrieved lecture material does not contain the answer.\" (p01, p03, p06). They are kept as substantive answers requiring review; the abstention sentence is part of what you grade.**",
        "",
    ]
    template: List[Dict[str, Any]] = []
    answers: List[Dict[str, Any]] = []
    copied: Dict[str, str] = {}
    for q in qs:
        r, rp = rows[q["id"]], replayed[q["id"]]
        a = r["answer"]
        packed = rp["packed"]
        raw = r.get("raw_model_text") or a.get("text") or ""
        final = a.get("text") or ""
        mixed = (not a.get("abstained")) and ABSTAIN in raw
        raw_cites = list(dict.fromkeys(CITE_RE.findall(raw)))
        final_cites = [c["moment_id"] for c in a.get("citations", [])]
        sent_ids = {m for m in (b["moment"] for b in packed.blocks)}
        sub = f"{q['category']}" + (f", {q['control_subtype']}" if q.get("control_subtype") else "")
        md += [f"---", f"## {q['id']}  [{sub}]" + ("   **MIXED: substantive answer + abstention sentence; grade as a substantive answer**" if mixed else ""), "",
               f"**Question:** {q['question']}", f"**Reference answer:** {q['reference_answer']}", ""]
        md += (["**Rubric points:**"] + [f"- [ ] {k}" for k in q["rubric_key_points"]]) if q["rubric_key_points"] else [f"**Control:** {q.get('grading_note') or 'correct behaviour is to abstain (the answer is not in the lecture material)'}"]
        if q.get("note"):
            md += ["", f"*Author's note on this question:* {q['note']}"]
        md += ["", "**Raw model answer (verbatim):**", "", "> " + raw.replace("\n", "\n> "), ""]
        if final.strip() != raw.strip():
            md += ["**Answer text after the pipeline's automatic citation repair** (a citation was moved to a different delivered moment by a word-overlap rule; moved citations are NOT verified):", "", "> " + final.replace("\n", "\n> "), ""]
        md += [f"**Citations in the model's own text:** {raw_cites or 'none'}", f"**Citations after automatic repair:** {final_cites or 'none'}"]
        for rep in a.get("repairs") or []:
            md += [f"- repair: {rep.get('action')} for the claim \"{(rep.get('claim') or '')[:140]}\": {rep.get('from')} -> {rep.get('to')} (word-overlap support {rep.get('support_before')} -> {rep.get('support_after')}; automatic, unverified)"]
        md += [""]
        cites = list(dict.fromkeys(raw_cites + final_cites))
        for c in cites:
            m = next((m for m in r["retrieval"]["evidence"] if m["moment_id"] == c), None)
            if m is None:
                md += [f"- `{c}`: NOT a delivered moment of this question (it is not in the evidence)"]
            elif m.get("standalone"):
                u = m["units"][0]
                md += [f"- `{c}`: lecture notes, section \"{u.get('section_title')}\", page {u.get('page')} (no video time)"]
            else:
                md += [f"- `{c}`: video {clock(m['t0'])}-{clock(m['t1'])} ({m['t0']:.0f}-{m['t1']:.0f} s)"]
        md += ["", "**Evidence actually delivered to the model (exact text of each block, in the order sent):**", ""]
        for b in packed.blocks:
            md += ["```text", b["text"], "```"]
        fr = packed.frames
        md += [f"**Board frames sent to the model ({len(fr)}):** " + (", ".join(f"[{f.moment}] {clock(f.t)} -> `frames/{Path(f.path).name}`" for f in fr) or "none")]
        for f in fr:
            src = Path(rp["frames"][fr.index(f)])
            if src.name not in copied:
                shutil.copy2(src, out / "frames" / src.name)
                copied[src.name] = str(src)
        if packed.truncated:
            md += ["", "**Cut to fit the budget (the model saw only the start of these units; the block text above is what it saw):** " + "; ".join(f"{t['unit']} kept {t['kept_chars']} of {t['of']} characters" for t in packed.truncated)]
        not_sent = [d for d in packed.dropped if d.get("reason") == "TEXT_BUDGET"]
        if not_sent:
            md += ["", "**Retrieved but NOT sent to the model (text budget):** " + ", ".join(sorted({d['unit'] for d in not_sent if d.get("unit")}) or ["whole moment(s)"])]
        md += ["", "**Reference passages** (lecture text of the reference evidence; for judging correctness, not what the model saw):"] + reference_passages(q, CORPUS / "_derived" / q["lecture"], ex) + [""]
        flags = f"grounded flag {a.get('grounded')}; invalid citations {a.get('invalid_citations') or 'none'}; claim statuses {[c['status'] for c in a.get('claims', [])] or 'none'}; unverified_visual claims {len(a.get('unverified_visual_claims') or [])}"
        md += [f"**Automatic flags (context only, not verdicts):** {flags}"]
        unc = a.get("uncited_sentences") or []
        md += (["**Sentences with no citation (automatic):**"] + [f"- {s}" for s in unc]) if unc else ["**Sentences with no citation (automatic):** none"]
        md += ["", "**(A) Factual correctness:** ______", "**(B) Citation validity, per cited tag:** " + ("; ".join(f"`{c}`: ______" for c in cites) or "n/a (no citation)"),
               "**(C) Evidence support, per cited tag:** " + ("; ".join(f"`{c}`: ______" for c in cites) or "n/a (no citation)") + "   **Overall grounding:** ______", "**Notes:** ______", ""]
        template.append({"id": q["id"], "mixed_answer_and_abstention": mixed, "A_factual_correctness": None, "A_rubric_points_met": {k: None for k in q["rubric_key_points"]},
                         "B_citation_validity": {c: None for c in cites}, "B_uncited_sentences_noted": None, "C_evidence_support": {c: None for c in cites}, "C_overall_grounding": None, "notes": ""})
        answers.append({"id": q["id"], "raw_model_text": raw, "final_text": final, "citations_in_raw_text": raw_cites, "citations_after_repair": final_cites, "repairs": a.get("repairs"),
                        "delivered_block_ids": sorted(sent_ids), "frames_sent": [Path(f.path).name for f in fr], "mixed_answer_and_abstention": mixed})
    (out / "GRADING_PACKAGE.md").write_text("\n".join(md))
    (out / "grading_template.json").write_text(json.dumps({"reviewer": None, "date": None, "choices": VOCAB, "questions": template}, indent=1))
    (out / "answers.json").write_text(json.dumps(answers, indent=1))
    shutil.copy2(set_path, out / "question_set_frozen.json")
    (out / "README_START_HERE.md").write_text(
        "# Start here\n\n1. Open `GRADING_PACKAGE.md` (text) with the images in `frames/` next to it.\n2. For each of the 12 questions, fill the three separate judgments (A factual correctness, B citation validity, C evidence support) in `grading_template.json` "
        "(or on paper). Nothing is pre-filled; no automatic flag is a verdict.\n3. `answers.json` has the raw and repaired answer text and the citations; `question_set_frozen.json` is the frozen question set.\n\n"
        "The block text shown for each question is the exact text of the model input, rebuilt offline from the saved question vectors and checked to be identical to the recorded Stage C input (same units in the same order, same frames, same token budget, same cut and dropped units). "
        "No service was contacted to build this package.\n")
    zpath = out.parent / (out.name + ".zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(out.parent))
    return {"out": str(out), "zip": str(zpath), "questions": len(qs), "frames_copied": len(copied), "replay_identical": check["identical"], "mixed": [t["id"] for t in template if t["mixed_answer_and_abstention"]]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", type=Path, required=True)
    ap.add_argument("--vectors", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    print(json.dumps(build(a.set, a.vectors, a.report, a.out), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
