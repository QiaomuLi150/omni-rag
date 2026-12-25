"""Where does first-stage retrieval fail, and which failures could a reranker fix?  (Offline: reads rankings, calls nothing.)

A reranking experiment costs requests to a shared model server, so it is proposed only after the first stage has been looked at.  For each question and arm this module
classifies the outcome from the ranked candidates (depth ``DEPTH``, default 50) and the evidence the arm delivered:

* ``success``: a relevant distinct moment is among the first five **and** every evidence kind the question requires was delivered;
* ``recall_failure``: no candidate within the depth overlaps a gold moment: the evidence is not retrieved at all.  A reranker reorders what it is given, so it **cannot** help;
  the remedy is upstream (the query, the embedding, text for frames such as OCR, the index);
* ``ranking_failure``: a relevant candidate is within the depth but not among the first five distinct moments: a reranker **could** help; the rank of the first relevant candidate
  says how deep it would have to look;
* ``composition_failure``: a relevant moment is found but a required kind is not delivered; ``kind_present_in_candidates`` says whether a relevant unit of that kind was
  retrieved (then moment assembly or linking is at fault, not the first stage) or not (a recall failure of that modality).

``rerank_proposal`` turns the counts into the smaller, targeted experiment: only the ranking failures (and, for kinds that were retrieved but not delivered, only those
questions), with the exact number of requests at the production cost per question (one text rerank of the top 30, and one request per candidate frame judged, at most six),
capped by a budget the owner sets.  Nothing here is run.
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.lecturebench import labels as lb  # noqa: E402
from bench.lecturebench import metrics as mt  # noqa: E402

DEPTH = 50
TOP_MOMENTS = 5
TEXT_RERANK_TOP = 30
MAX_IMAGE_JUDGEMENTS = 6
CATEGORIES = ("success", "recall_failure", "ranking_failure", "composition_failure")


def classify(question: lb.Question, ranked: Sequence[mt.Hit], delivered_kinds: Iterable[str], depth: int = DEPTH) -> Dict[str, Any]:
    """One question under one arm.  ``ranked`` is the arm's candidates, best first (the first ``depth`` are looked at)."""
    cands = list(ranked[:depth])
    gold = question.gold_moments
    ms = mt.distinct_moments(cands)
    relevant_rank = next((r for r, h in enumerate(cands, start=1) if mt.matched_gold(h, gold)), None)
    moment_rank = next((r for r, m in enumerate(ms, start=1) if mt.matched_gold(m.as_hit(), gold)), None)
    required = list(question.required_kinds)
    delivered = set(delivered_kinds)
    missing = [k for k in required if k not in delivered]
    out: Dict[str, Any] = {"qid": question.qid, "klass": question.klass, "stratum": lb.stratum(question), "first_relevant_candidate_rank": relevant_rank,
                           "first_relevant_moment_rank": moment_rank, "required_kinds": required, "missing_kinds": missing}
    if relevant_rank is None:
        out["category"] = "recall_failure"
    elif moment_rank is None or moment_rank > TOP_MOMENTS:
        out["category"] = "ranking_failure"
    elif missing:
        out["category"] = "composition_failure"
        out["kind_present_in_candidates"] = {k: any(h.kind == k and mt.matched_gold(h, gold) for h in cands) for k in missing}
    else:
        out["category"] = "success"
    if out["category"] == "ranking_failure":
        out["relevant_candidate_kinds"] = sorted({h.kind for h in cands if mt.matched_gold(h, gold)})
    return out


def analyse(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Counts per category overall, by stratum and by class, the rank histogram of the ranking failures and the composition breakdown."""
    by: Dict[str, Counter] = {"all": Counter(), **{}}
    for r in rows:
        by["all"][r["category"]] += 1
        by.setdefault(f"stratum:{r['stratum']}", Counter())[r["category"]] += 1
        by.setdefault(f"class:{r['klass']}", Counter())[r["category"]] += 1
    ranks = [r["first_relevant_candidate_rank"] for r in rows if r["category"] == "ranking_failure"]
    buckets = {"6-10": 0, "11-20": 0, "21-30": 0, "31-50": 0}
    for k in ranks:
        buckets["6-10" if k <= 10 else "11-20" if k <= 20 else "21-30" if k <= 30 else "31-50"] += 1
    comp = [r for r in rows if r["category"] == "composition_failure"]
    return {"questions": len(rows), "counts": {k: {c: v[c] for c in CATEGORIES} for k, v in sorted(by.items())},
            "ranking_failure_rank_of_first_relevant": buckets,
            "composition_failures": {"required_kind_retrieved_but_not_delivered": sum(1 for r in comp if any(r["kind_present_in_candidates"].values())),
                                     "required_kind_never_retrieved": sum(1 for r in comp if not any(r["kind_present_in_candidates"].values()))},
            "reading": {"recall_failure": "not retrievable by this first stage; a reranker cannot help (change the query, the embedding, add text for frames, fix the index)",
                        "ranking_failure": "retrieved but ranked low; the only failures a reranker could fix",
                        "composition_failure": "found but a required kind was not delivered; moment assembly or linking, not the first stage"}}


def rerank_proposal(rows: Sequence[Dict[str, Any]], budget: int = 150, text_top: int = TEXT_RERANK_TOP, image_cap: int = MAX_IMAGE_JUDGEMENTS) -> Dict[str, Any]:
    """The targeted reranking experiment the failures justify: the ranking failures only, deepest-first excluded when the budget runs out.

    Cost per question at the production design: one text rerank of the top ``text_top`` when a relevant candidate is text, plus one request per candidate frame judged (at most
    ``image_cap``) when it is a frame.  ``requests`` is exact for the questions listed; ``deferred`` are addressable questions the budget does not cover."""
    addressable = [r for r in rows if r["category"] == "ranking_failure"]
    addressable.sort(key=lambda r: (r["first_relevant_candidate_rank"], r["qid"]))                  # the shallowest first: the reranker is most likely to help and cheapest
    chosen: List[Dict[str, Any]] = []
    spent = 0
    for r in addressable:
        kinds = set(r.get("relevant_candidate_kinds", []))
        cost = (1 if kinds & {"transcript_window", "notes_section"} else 0) + (image_cap if "keyframe" in kinds else 0)
        cost = max(cost, 1)
        if spent + cost > budget:
            continue
        chosen.append({"qid": r["qid"], "relevant_kinds": sorted(kinds), "first_relevant_candidate_rank": r["first_relevant_candidate_rank"], "requests": cost})
        spent += cost
    return {"addressable_questions": len(addressable), "proposed_questions": len(chosen), "requests": spent, "budget": budget, "questions": chosen,
            "deferred": [r["qid"] for r in addressable if r["qid"] not in {c["qid"] for c in chosen}],
            "not_addressable": {"recall_failures": sum(1 for r in rows if r["category"] == "recall_failure"), "composition_failures": sum(1 for r in rows if r["category"] == "composition_failure")},
            "note": "a proposal, not a request: the owner authorises a number of requests; the experiment asks only whether reranking moves these questions from ranking_failure to success"}


def collect(index: Any, questions: Sequence[lb.Question], embed_query: Any, principal: Any, arms: Sequence[str] = ("B1_transcript", "B4_visual", "B5_unaligned", "full"), depth: int = DEPTH,
            relevance: Optional[Any] = None, floor: float = 0.0) -> Dict[str, List[Dict[str, Any]]]:
    """The classified rows per arm for the questions (answerable ones), using a ``staging.StagingIndex``."""
    out: Dict[str, List[Dict[str, Any]]] = {a: [] for a in arms}
    for q in questions:
        if q.klass == "U":
            continue
        qvec = embed_query(q.question)
        for arm in arms:
            hits, delivered = index.retrieve(arm, q.question, qvec, principal, k=depth, lecture_ids=q.lecture_ids, relevance=relevance, floor=floor)
            out[arm].append(classify(q, hits, delivered, depth))
    return out
