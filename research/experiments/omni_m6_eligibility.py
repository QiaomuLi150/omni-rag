"""M6 evaluation-eligibility decisions, recorded SEPARATELY from the frozen case manifest (which is not touched).

    python -m research.experiments.omni_m6_eligibility build     # writes docs/sdd/omni/m6/eligibility.json + ELIGIBILITY.sha256
    python -m research.experiments.omni_m6_eligibility check     # recomputes and compares

Two decisions, both made from facts in the repository, none from model output:

1. RESTRICTED LECTURE EVIDENCE.  The OCW lecture may be read by a model only inside the human-approved audio-video windows (``approved_av_windows.json``).  A lecture case whose GOLD evidence (speech span or board
   frame) lies outside those windows cannot be scored for accuracy or retrieval without either enlarging the windows or bypassing the restriction, and this milestone does neither.  Such a case stays in the manifest, is
   reported as NOT EVALUABLE, and consumes no model call (all its arms are skipped).  A notes-only gold (no time), a gold inside an approved window, and an abstention control have no such problem.
2. NEGATIVE VALIDITY.  An omitted gold id is not proof that nothing else supports the requested answer.  For each negative case the other sources that the negative can reach are screened for an independent
   supporter (the answer string, the question's content terms, and for recordings the Clotho-AQA keywords and the other annotated questions and answers of the same recording).  The screen is lexical and is the
   researcher's, not a reviewer's: what it finds is listed so the reviewer can check; a hit that would answer the question makes the control INVALID for abstention scoring (reported, not replaced); no hit leaves the
   control as 'no independent support found by a lexical screen', never as 'proven absent'.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from research.experiments import omni_m6_manifest as MF

OUT = MF.OUT
STOP = set("the a an of in on at to for and or is are was were be been it its this that with by from as what how many much does do did which who whom when where why than then there their has have had not no can could would should".split())


def terms(text: str) -> List[str]:
    return [w for w in re.findall(r"[a-z0-9]+", (text or "").lower()) if w not in STOP and len(w) > 2]


def norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def approved_windows() -> List[Tuple[float, float]]:
    d = json.loads((MF.LECTURE_ROOT / "approved_av_windows.json").read_text())
    return [tuple(w) for w in d["ocw6006s20_l15"]]


def inside(a: float, b: float, wins: List[Tuple[float, float]]) -> bool:
    return any(w0 <= a and b <= w1 for w0, w1 in wins)


def lecture_decision(case: Dict[str, Any], wins: List[Tuple[float, float]]) -> Dict[str, Any]:
    g = case["gold"]
    spans = [tuple(map(float, s)) for s in g.get("speech_spans_s", [])]
    frames = [int(s.rsplit(":", 1)[1]) / 1000.0 for s in g.get("board_frames_any_of", [])]
    out = [s for s in spans if not inside(s[0], s[1], wins)] + [(f, f) for f in frames if not inside(f, f, wins)]
    base = {"approved_windows_s": [list(w) for w in wins], "gold_spans_s": [list(s) for s in spans], "gold_board_frames_s": frames, "gold_outside_approved_windows": [list(x) for x in out]}
    if case["expected_abstain"]:
        return {**base, "evaluable": True, "reason": "abstention control: no gold evidence to be outside any window"}
    if out:
        return {**base, "evaluable": False, "retrieval_scoring": False, "accuracy_scoring": False, "arms_run": [],
                "reason": "the gold evidence lies outside the human-approved audio-video windows; scoring it would need those windows enlarged or the restriction bypassed (neither is done); the case stays in the manifest, no model call is spent on it",
                "note": "the lecture's captions are separate authorised text, but this decision follows the instruction literally: gold outside the approved windows is not scored. It can be revisited by the owner without touching the manifest."}
    return {**base, "evaluable": True, "reason": "gold is a notes section (no time) or lies inside an approved window"}


def load_dev_by_source() -> Dict[str, List[Dict[str, Any]]]:
    out: Dict[str, List[Dict[str, Any]]] = {}
    for c in MF.load_dev():
        out.setdefault(c["original_source_id"], []).append(c)
    return out


def text_screen(case: Dict[str, Any], pool: Dict[str, Any], corp: Dict[str, Any], answers: List[str], cases_by_corpus: Dict[str, Any]) -> Dict[str, Any]:
    q = set(terms(case["query"]))
    gold = set(case["gold"].get("base_case_gold_corpus_ids") or [])
    rows = []
    for it in pool["items"]:
        cid = it["corpus_id"]
        if cid in gold and case["channels"][0].get("exclude_gold"):
            continue
        c = corp[cid]
        text = ((c.get("title") or "") + " " + (c.get("text") or "")) if pool["kind"] == "text_retr" else (MF.render_page(cases_by_corpus[cid]) if pool["kind"] == "text_fin" and cid in cases_by_corpus else "")
        t = set(terms(text))
        overlap = len(q & t) / max(1, len(q))
        has_answer = any(len(norm(a)) >= 3 and norm(a) in norm(text) for a in answers)
        rows.append({"corpus_id": cid, "question_term_overlap": round(overlap, 2), "contains_an_answer_string": has_answer, "role": it["role"]})
    rows.sort(key=lambda r: (-r["question_term_overlap"], r["corpus_id"]))
    return {"method": "lexical: share of the question's content terms in each pool document, and whether any answer string of the base case occurs in it", "documents_screened": len(rows),
            "top": rows[:5], "any_answer_string": [r["corpus_id"] for r in rows if r["contains_an_answer_string"]], "max_overlap": rows[0]["question_term_overlap"] if rows else 0.0}


def audio_screen(case: Dict[str, Any], pool: Dict[str, Any], corp: Dict[str, Any], R: Dict[str, Any], by_source: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    gold = set(case["gold"].get("base_case_gold_corpus_ids") or [])
    q = set(terms(case["query"]))
    rows = []
    for it in pool["items"]:
        cid = it["corpus_id"]
        if cid in gold:
            continue
        name = corp[cid]["source_id"]
        kw = (R["meta"].get(name, {}).get("keywords") or "")
        qa = " ".join(f"{c['query_or_question']} {' '.join(map(str, c['ground_truth']))}" for c in by_source.get(name, []))
        t = set(terms(kw + " " + qa + " " + name))
        rows.append({"corpus_id": cid, "keywords": kw[:120], "question_term_overlap": round(len(q & set(terms(kw + " " + name))) / max(1, len(q)), 2), "annotated_qa_mention_question_terms": sorted(q & set(terms(qa)))[:6]})
    rows.sort(key=lambda r: (-r["question_term_overlap"], r["corpus_id"]))
    return {"method": "lexical: the question's content terms against the Freesound keywords, the file name and the other annotated questions/answers of each remaining recording (the audio itself was not listened to)",
            "recordings_screened": len(rows), "top": rows[:5], "max_overlap": rows[0]["question_term_overlap"] if rows else 0.0}


RESEARCHER_REVIEW = {
    "N1_cross_corpus_text": "Question about a bank's segment revenue searched only in 25 SciFact abstracts (biomedical): no abstract contains the answer string; the best question-term overlap is 0.08 (stop-word-level words). Valid cross-corpus control.",
    "N2_cross_modality": "A sound question ('how many times does the noise repeat?', base answer 'three') searched only in FinQA/TAT-QA pages. One FinQA page contains the string 'three' (as in 'three-month LIBOR') and one has 0.33 term overlap; neither concerns a repeating noise. Valid cross-modality control; the reviewer should still check any page the answer cites.",
    "N3_leave_gold_out_text": "The SciFact claim about combination nicotine replacement with varenicline/bupropion, gold abstract removed. I read the four best lexical hits (colorectal chemotherapy in the frail, self-harm in prisons, CYP2D6 and tamoxifen, radioiodine for goitre): none addresses smoking cessation. Valid leave-gold-out control within this pool; an unjudged supporting abstract outside the 24 remaining ones cannot be excluded.",
    "N4_leave_gold_out_audio": "The question 'what is the car doing?' (base answer 'driving'; gold recording: a bus arriving at a terminal) with that recording removed. None of the 13 remaining recordings has a vehicle, road or engine word in its Freesound keywords, file name or other annotated questions (water, wind, metal workshop, supermarket, crisps, garage door, ship creak...). The audio itself was not listened to: a recording with no vehicle keyword could still contain one, so the control is 'no independent support found', not proven absence.",
}


def build() -> Dict[str, Any]:
    man = json.loads((OUT / "manifest.json").read_text())
    wins = approved_windows()
    corp = MF.load_corpus()
    R = MF.clotho_rights()
    by_source = load_dev_by_source()
    dev = {c["case_id"]: c for c in MF.load_dev()}
    cases_by_corpus: Dict[str, Any] = {}
    for c in dev.values():
        for cid in c["relevant_corpus_ids"]:
            cases_by_corpus.setdefault(cid, c)
    out: Dict[str, Any] = {}
    for c in man["cases"]:
        rec: Dict[str, Any] = {"stratum": c["stratum"], "evaluable": True, "retrieval_scoring": True, "accuracy_scoring": c["label_kind"] == "answer_labeled", "arms_run": list(c["arms"]), "reason": "default: the evidence the case needs is authorised and reachable"}
        if c["pool"] == "lecture_l15":
            d = lecture_decision(c, wins)
            rec.update(d)
            if not d["evaluable"]:
                rec["arms_run"] = []
        if c["stratum"] == "negative":
            base = dev[c["derived_from"]]
            answers = [str(a) for a in (base["ground_truth"] if isinstance(base["ground_truth"], list) else [base["ground_truth"]])]
            pool = man["pools"][c["channels"][0]["pool"]]
            if c["channels"][0]["channel"] == "av":
                scr = audio_screen(c, pool, corp, R, by_source)
            else:
                scr = text_screen(c, pool, corp, answers if base["dataset_name"] != "SciFact" else [], cases_by_corpus)
            rec["negative_validity"] = {"screen": scr, "researcher_review": RESEARCHER_REVIEW[c["id"]], "status": "no_independent_support_found_by_a_lexical_screen_NOT_a_proof_of_absence",
                                        "note": "an omitted gold id is not proof that nothing else supports the answer; the reviewer judges from the evidence the system actually delivered"}
        out[c["id"]] = rec
    return {"schema": "omni.m6_eligibility/v1", "manifest_sha256": (OUT / "MANIFEST.sha256").read_text().split()[0], "cases": out,
            "not_evaluable": sorted(k for k, v in out.items() if not v["evaluable"]),
            "reranker": "disabled in this controlled baseline: the isolated document backend has no reranker, relevance floor or sparse channel, unlike the production live backend (reranker, corpus-registry floors, dense+sparse fusion); results here do not describe production retrieval quality",
            "parity": "normal and oracle arms use the same runner, the same reader, prompts, guard and claim contract; oracle replaces only the retrieval step. Closed-book is a direct reader call with no evidence by design."}


def write(e: Dict[str, Any]) -> str:
    text = json.dumps(e, indent=1, sort_keys=True, ensure_ascii=False) + "\n"
    (OUT / "eligibility.json").write_text(text)
    d = hashlib.sha256(text.encode()).hexdigest()
    (OUT / "ELIGIBILITY.sha256").write_text(f"{d}  eligibility.json\n")
    return d


def check() -> Tuple[bool, str]:
    cur = (OUT / "ELIGIBILITY.sha256").read_text().split()[0]
    fresh = hashlib.sha256((json.dumps(build(), indent=1, sort_keys=True, ensure_ascii=False) + "\n").encode()).hexdigest()
    return fresh == cur, "eligibility recomputed equals the recorded one" if fresh == cur else "eligibility changed"


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "check", "show"])
    a = ap.parse_args(argv)
    if a.cmd == "build":
        e = build()
        print("eligibility sha256:", write(e))
        print("not evaluable:", e["not_evaluable"])
        for k, v in e["cases"].items():
            if "negative_validity" in v:
                print(k, json.dumps(v["negative_validity"]["screen"], default=str)[:900])
        return 0
    if a.cmd == "check":
        ok, msg = check()
        print(("OK: " if ok else "DRIFT: ") + msg)
        return 0 if ok else 1
    print(json.dumps(json.loads((OUT / "eligibility.json").read_text())["cases"], indent=1)[:3000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
