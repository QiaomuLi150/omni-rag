"""Minimum viable evaluation of the staging MVP (E5): a small question set, ablation arms, and four things reported **separately** -- moment retrieval, grounding, temporal localization,
answer correctness.

Two sets, each labelled for what it is:

* **synthetic** (12 questions on the original synthetic lecture): the answers are known *by construction* (each fact is drawn on the board only, said only, or in the notes only), so they
  are checkable by anyone from ``synth_course.SEGMENTS``.  The vectors, the reader and any "board reading" are **simulated**; the numbers show what the pipeline and the ablation
  logic do, **not** how good the real embedder or model is.  Not independently reviewed (no human has done it).
* **real** (8 questions on the real lectures, AI-drafted, ``human_review: pending``): retrieval is **lexical only** (no question embedding is available offline) and **answer
  correctness is not measured**; gold moments were read from the transcript by the drafter and must be checked by a person before any number is quoted.

Arms (where supported): ``B0_lexical`` (BM25 only), ``B1_transcript``, ``B2_notes``, ``B4_visual``, ``B3_transcript_notes``, ``B5_unaligned`` (all kinds, no moments) and ``full`` (linked moments).

    python -m bench.lecturebench.mvp_eval --out mvp_eval.json
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.lecturebench import metrics as mt  # noqa: E402
from bench.lecturebench.labels import GoldMoment  # noqa: E402
from bench.lecturebench.staging import ARM_KINDS, StagingIndex  # noqa: E402
from src.lectures import mvp, reader as rd, retriever as rt, synth_course as sc  # noqa: E402
from src.lectures.packer import pack  # noqa: E402
from src.lectures.moments import Assembly  # noqa: E402

SYN_ARMS = ("B0_lexical", "B1_transcript", "B2_notes", "B4_visual", "B3_transcript_notes", "B5_unaligned", "full")


@dataclass
class Q:
    qid: str
    question: str
    lecture_id: str
    gold: Optional[Sequence[float]]            # (t0, t1) or None for unanswerable
    needs: str                                 # T, N, V, TV or "" (unanswerable)
    facts: Sequence[str] = ()                  # substrings a correct answer contains
    note: str = ""


def synthetic_questions() -> List[Q]:
    S = sc.SEGMENTS
    seg = lambda i: (10.0 * i, 10.0 * i + 10.0)
    return [
        Q("s-speech-hash", "What does the lecturer say keeps every chain short?", "SYN1", seg(1), "T", (S[1].speech_fact,)),
        Q("s-speech-bst", "How does a binary search tree make a lookup faster, according to the speaker?", "SYN1", seg(0), "T", (S[0].speech_fact,)),
        Q("s-speech-stack", "Why do push and pop on a stack take constant time?", "SYN1", seg(3), "T", (S[3].speech_fact,)),
        Q("s-board-hash", "How many slots does the hash table in the diagram have?", "SYN1", seg(1), "V", (S[1].board_fact,)),
        Q("s-board-bst", "How many nodes does the tree drawn on the board have?", "SYN1", seg(0), "V", (S[0].board_fact,)),
        Q("s-board-stack", "What is top equal to in the stack diagram on the board?", "SYN1", seg(3), "V", (S[3].board_fact,)),
        Q("s-joint-merge", "How many levels does the merge sort diagram on the board show, and why does merging cost linear time at every level?", "SYN1", seg(2), "TV", (S[2].board_fact, S[2].speech_fact)),
        Q("s-joint-hash", "How many slots does the hash table drawn on the board have, and why do the chains stay short?", "SYN1", seg(1), "TV", (S[1].board_fact, S[1].speech_fact)),
        Q("s-joint-stack", "What is top in the stack diagram on the board, and why do push and pop take constant time?", "SYN1", seg(3), "TV", (S[3].board_fact, S[3].speech_fact)),
        Q("s-notes-stack", "What do the typed notes say a stack is?", "SYN1", seg(3), "N", ("last in, first out",)),
        Q("s-unans-1", "What is the time complexity of quicksort?", "SYN1", None, ""),
        Q("s-unans-2", "Who is the author of the textbook for this course?", "SYN1", None, ""),
    ]


def real_questions() -> List[Q]:
    note = "AI-drafted; gold read from the transcript by the drafter; human_review: pending"
    return [
        Q("r-l04-leaves", "Why must a correct comparison search algorithm's decision tree have at least n plus 1 leaves?", "ocw6006s20_l04", (579.0, 650.0), "T", note=note),
        Q("r-l04-python", "What does Python use as its hash function and what does it add to the division method?", "ocw6006s20_l04", (2138.0, 2205.0), "T", note=note),
        Q("r-l04-division", "What is the division method hash function?", "ocw6006s20_l04", (2068.0, 2138.0), "T", note=note),
        Q("r-l15-pairs", "In the bowling problem what score do you get for hitting two neighbouring pins?", "ocw6006s20_l15", (2359.0, 2417.0), "T", note=note),
        Q("r-l15-substrings", "How many substrings are there compared with prefixes as subproblems for a sequence?", "ocw6006s20_l15", (2593.0, 2693.0), "T", note=note),
        Q("r-l01-base", "What base case does the lecturer use for the induction proof of correctness?", "ocw6006s20_l01", (1268.0, 1330.0), "T", note=note),
        Q("r-l01-word", "How many bits is a word on a modern computer?", "ocw6006s20_l01", (2376.0, 2416.0), "T", note=note),
        Q("r-unans", "What is the date of the final exam announced in this lecture?", "ocw6006s20_l04", None, "", note=note),
    ]


def hit_of(index: StagingIndex, item_id: str, score: float = 0.0) -> mt.Hit:
    return index._hit(item_id, score)


def evidence_from_units(index: StagingIndex, hits: Sequence[mt.Hit], dense_image_ranks: Dict[str, int]) -> rt.RetrievalResult:
    """What a unit-level arm hands the reader: each of its top hits as a one-unit 'moment' (no linking), in the shape the reader and the grounding check expect."""
    ev = []
    for h in hits[:5]:
        u = index.units[h.unit_id]
        t0, t1 = (h.t0, h.t1) if h.t0 is not None else (h.covered_spans[0] if h.covered_spans else (0.0, 0.0))
        mid = f"{u.lecture_id}@{int(t0)}-{int(-(-t1 // 1))}"
        if any(e["moment_id"] == mid for e in ev):
            e = next(e for e in ev if e["moment_id"] == mid)
        else:
            e = {"moment_id": mid, "lecture_id": u.lecture_id, "t0": t0, "t1": t1, "score": h.score, "kinds": [], "completeness": None, "links_used": [], "units": []}
            ev.append(e)
        e["kinds"] = sorted(set(e["kinds"]) | {u.kind.value})
        e["units"].append({"unit_id": u.item_id, "kind": u.kind.value, "lecture_id": u.lecture_id, "t0": u.start_timestamp, "t1": u.end_timestamp, "section_title": u.section_title, "page": u.page_number,
                           "covered_spans": [], "assets": [{"asset_id": a, "role": None, "source_page": "synthetic", "license": None, "attribution": None} for a in u.asset_ids],
                           "found_by": {"dense_image": dense_image_ranks[u.item_id]} if u.item_id in dense_image_ranks else {}, "text": (u.text or "")[:600]})
    return rt.RetrievalResult("ablation", "", [], [], Assembly([], {}), ev, [], [])


def score(q: Q, res: rt.RetrievalResult, answer_text: Optional[str], hits_for_metrics: Sequence[mt.Hit], required: Sequence[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"qid": q.qid, "needs": q.needs}
    cited = rd.ground(answer_text, res, True, "x", images_delivered=any(u["kind"] == "keyframe" for e in res.evidence for u in e["units"])) if answer_text is not None else None
    if q.gold is None:
        out["abstained"] = bool(cited and cited.abstained)
        out["grounded"] = bool(cited and cited.grounded)
        return out
    gold = [GoldMoment(q.lecture_id, q.gold[0], q.gold[1])]
    m = mt.moment_metrics(hits_for_metrics, gold)
    out["retrieval"] = {k: m[k] for k in ("precision@1", "precision@3", "recall@3", "hit@3", "duplicate_rate@10")}
    got = {k for e in res.evidence for k in e["kinds"]}
    out["delivered_required_kinds"] = (len(got & set(required)) / len(required)) if required else None
    top = res.evidence[0] if res.evidence else None
    out["temporal"] = ({"iou": round(mt.iou(top["t0"], top["t1"], q.gold[0], q.gold[1]), 3), "start_error_s": round(abs(top["t0"] - q.gold[0]), 1)} if top else {"iou": 0.0, "start_error_s": None})
    out["grounded"] = bool(cited and cited.grounded)
    out["cites_gold"] = bool(cited and any(c["t0"] < q.gold[1] and c["t1"] > q.gold[0] for c in cited.citations))
    out["answer_correct_simulated"] = bool(answer_text and all(f.lower() in answer_text.lower() for f in q.facts)) if q.facts else None
    return out


def run_synthetic(workdir: Path) -> Dict[str, Any]:
    pipe, embed, idx = mvp.build_synthetic_omni(workdir)
    by_id = idx.units
    oracle = lambda uid: sc.SEGMENTS[min(int(by_id[uid].start_timestamp // sc.SEG_S), 3)].board_fact
    reader = rd.SimulatedReader(oracle)
    from src.security.principals import Principal

    principal = Principal("eval", frozenset({sc.ACL_SCOPE}))
    req_kinds = {"T": ["transcript_window"], "N": ["notes_section"], "V": ["keyframe"], "TV": ["transcript_window", "keyframe"], "": []}
    rows: Dict[str, List[Dict[str, Any]]] = {a: [] for a in SYN_ARMS}
    for q in synthetic_questions():
        qvec = embed(q.question)
        for arm in SYN_ARMS:
            if arm == "full":
                res = pipe.retriever.search(q.question, qvec, principal)
                hits = [mt.Hit(e["moment_id"], "moment", e["lecture_id"], e["t0"], e["t1"]) for e in res.evidence]
            else:
                hits, _ = idx.retrieve(arm, q.question, None if arm == "B0_lexical" else qvec, principal, k=10)
                ranks = {}
                if "keyframe" in ARM_KINDS[arm]:
                    frames = [h.unit_id for h in hits if h.kind == "keyframe"]
                    ranks = {u: r + 1 for r, u in enumerate(frames)}
                res = evidence_from_units(idx, hits, ranks)
            qn = qvec / np.linalg.norm(qvec)
            best = max((float(np.dot(qn, idx.vec[h.unit_id])) for h in hits if h.kind != "moment" and h.kind != "keyframe"), default=1.0) if arm not in ("full", "B0_lexical") else (
                max((c.cosine for c in res.candidates if c.kind != "keyframe"), default=1.0) if arm == "full" else 1.0)
            if not res.evidence or best < pipe.min_cosine:                 # same abstention rule as the MVP (lexical-only B0 has no cosine and cannot abstain)
                text = rd.ABSTAIN
            else:
                text = reader.read(q.question, res, pack(res.assembly)).text
            rows[arm].append(score(q, res, text, hits, req_kinds[q.needs]))
    idx.close()
    return summarise(rows, {q.qid: q.needs for q in synthetic_questions()})


def summarise(rows: Dict[str, List[Dict[str, Any]]], needs: Dict[str, str]) -> Dict[str, Any]:
    mean = lambda v: round(sum(v) / len(v), 3) if v else None
    out: Dict[str, Any] = {}
    for arm, rs in rows.items():
        ans = [r for r in rs if "retrieval" in r]
        per_need = {}
        for n in ("T", "V", "TV", "N"):
            sub = [r for r in ans if r["needs"] == n]
            if sub:
                per_need[n] = {"n": len(sub), "moment_hit@3": mean([float(r["retrieval"]["hit@3"]) for r in sub]), "precision@1": mean([r["retrieval"]["precision@1"] for r in sub]),
                               "answer_correct_simulated": mean([float(r["answer_correct_simulated"]) for r in sub if r["answer_correct_simulated"] is not None]),
                               "required_kinds_delivered": mean([r["delivered_required_kinds"] for r in sub if r["delivered_required_kinds"] is not None])}
        un = [r for r in rs if "abstained" in r]
        out[arm] = {"moment_retrieval": {"hit@3": mean([float(r["retrieval"]["hit@3"]) for r in ans]), "precision@1": mean([r["retrieval"]["precision@1"] for r in ans]),
                                         "recall@3": mean([r["retrieval"]["recall@3"] for r in ans]), "duplicate_rate@10": mean([r["retrieval"]["duplicate_rate@10"] for r in ans if r["retrieval"]["duplicate_rate@10"] is not None])},
                    "grounding": {"grounded": mean([float(r["grounded"]) for r in rs]), "cites_gold_moment": mean([float(r["cites_gold"]) for r in ans])},
                    "temporal_localization": {"mean_iou": mean([r["temporal"]["iou"] for r in ans]), "start_within_5s": mean([float(r["temporal"]["start_error_s"] is not None and r["temporal"]["start_error_s"] <= 5) for r in ans])},
                    "answer_correctness_SIMULATED_reader": mean([float(r["answer_correct_simulated"]) for r in ans if r["answer_correct_simulated"] is not None]),
                    "abstains_on_unanswerable": mean([float(r["abstained"]) for r in un]), "by_need": per_need}
    return out


def run_real(root: Path, e1_out: Path, workdir: Path) -> Dict[str, Any]:
    """Real lectures, lexical retrieval only; no answer correctness."""
    from bench.lecturebench.staging import StagingIndex as SI
    from src.security.principals import Principal

    idx = SI.build(root, e1_out, workdir / "real_idx")
    principal = Principal("eval", frozenset({"course:ocw6006s20"}))
    res_rows = []
    for q in real_questions():
        hits, _ = idx.retrieve("B0_lexical", q.question, None, principal, k=10, lecture_ids=[q.lecture_id])
        if q.gold is None:
            res_rows.append({"qid": q.qid, "top_hit_score": hits[0].score if hits else None, "note": "unanswerable: lexical retrieval cannot abstain; the reader would have to"})
            continue
        m = mt.moment_metrics(hits, [GoldMoment(q.lecture_id, q.gold[0], q.gold[1])])
        res_rows.append({"qid": q.qid, "hit@3": m["hit@3"], "precision@3": m["precision@3"], "first_hit_t": hits[0].t0 if hits and hits[0].t0 is not None else None})
    idx.close()
    ans = [r for r in res_rows if "hit@3" in r]
    return {"arm": "B0_lexical (BM25 only)", "questions": len(ans), "moment_hit@3": round(sum(float(r["hit@3"]) for r in ans) / len(ans), 3), "per_question": res_rows,
            "answer_correctness": "not measured (no reader, no human review yet)", "human_review": "pending: gold moments must be checked by a person"}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path)
    ap.add_argument("--root", type=Path, default=ROOT / "data/lectures/ocw_6006_s2020")
    a = ap.parse_args(argv)
    work = Path(tempfile.mkdtemp(prefix="mvp_eval_"))
    report: Dict[str, Any] = {"synthetic": {"label": "SIMULATED vectors, reader and board reading; answers known by construction; not independently reviewed", "note": "a 4-segment course: moment hit@3 is trivially 1.0 for every arm; the informative columns are answer correctness by need, required kinds delivered and abstention", "arms": run_synthetic(work)}}
    if (a.root / "_e1" / "vectors_text.npz").exists():
        report["real"] = run_real(a.root, a.root / "_e1", work)
    text = json.dumps(report, indent=1)
    if a.out:
        a.out.write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
