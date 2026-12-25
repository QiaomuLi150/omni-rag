"""The per-stage funnel (M6): where, between the gold evidence and the final answer, does the integrated Omni system lose it?  Eight stages, reported SEPARATELY - there is no combined score.

    1 retrieved               the gold evidence is among a channel's candidates (and at which rank)
    2 selected                it survived fusion and the per-channel caps into the set that goes to the readers
    3 native_modality         the modality the question needs actually reached the reader (text shadow / the page IMAGE / a read audio clip / an observed audio-video window)
    4 time_window             the delivered window overlaps the gold time span (spans exist for lecture cases only; elsewhere ``na``)
    5 observer_fact           the observer's reading contains the relevant fact                                  - a judgement of MEANING: ``needs_review`` until a person records it
    6 evidence_used           the final answer uses the evidence correctly                                        - a judgement of MEANING: ``needs_review``
    7 attribution             the factual claims are attributed or qualified appropriately                       - structural facts (claim statuses) are computed; the judgement is a person's
    8 response                answered / abstained / degraded, against what the case calls for; whether an answer is CORRECT is a person's

What is computed here is STRUCTURE read from the existing trace (the manifest's entries, states, locators and forms; the fusion record; the reader calls; the claim statuses).  Nothing is inferred from number matching,
lexical overlap or valid citation ids: where meaning is needed the stage is ``needs_review`` and the raw answer and the evidence are kept for the reviewer.  ``hints`` hold the lexical coincidences (a gold alias occurs in the
answer, in an observation) because they are useful for finding cases to read first; they are labelled as hints and are never used to set a status.

Pure functions over dictionaries (a runner result, a manifest case, gold references); no model, no network.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

SCHEMA = "omni.funnel/v1"
STAGES = ("retrieved", "selected", "native_modality", "time_window", "observer_fact", "evidence_used", "attribution", "response")
PASS, FAIL, NA, REVIEW = "pass", "fail", "na", "needs_review"
HUMAN_KEYS = {"observer_fact": "observer_fact", "evidence_used": "evidence_used", "attribution": "attribution", "answer_correct": "response"}


def _states(e: Dict[str, Any]) -> List[Dict[str, Any]]:
    return e.get("states") or []


def delivered_to_reader(e: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    return next((s for s in _states(e) if s.get("state") == "delivered" and s.get("stage") == "final_reader"), None)


def has(e: Dict[str, Any], state: str, stage: Optional[str] = None) -> bool:
    return any(s.get("state") == state and (stage is None or s.get("stage") == stage) for s in _states(e))


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def gold_entries(entries: Sequence[Dict[str, Any]], refs: Sequence[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    """For each gold reference, the manifest entries (retrieved items, not model-derived) that ARE that evidence.
    refs: {"kind": "entry_id", "value": id} | {"kind": "source_id", "value": id} (an asset or document; any window of it) | {"kind": "span", "t0": s, "t1": s} (a lecture time span: a moment that overlaps it)
          | {"kind": "prefix", "value": str} (an entry id prefix, e.g. a notes section) | {"kind": "frame_time", "value": seconds} (a board frame of a lecture: the MOMENT that contains that time is the
          retrieved evidence; whether the frame itself reached the reader is stage 3)."""
    out: Dict[str, List[Dict[str, Any]]] = {}
    for r in refs:
        key = f"{r['kind']}:{r.get('value') if r.get('value') is not None else (r.get('t0'), r.get('t1'))}"
        hits = []
        for e in entries:
            if e.get("origin") != "original" or e.get("channel") in (None, "query"):
                continue
            if e.get("native_modality") == "video_frame":
                continue
            loc = e.get("locator") or {}
            if r["kind"] == "entry_id" and e["entry_id"] == r["value"]:
                hits.append(e)
            elif r["kind"] == "source_id" and (e.get("source_id") == r["value"] or e["entry_id"].split("@")[0] == r["value"]):
                hits.append(e)
            elif r["kind"] == "prefix" and (e["entry_id"].startswith(r["value"]) or any(str(u).startswith(r["value"]) for u in loc.get("units") or [])):
                hits.append(e)
            elif r["kind"] == "frame_time" and loc.get("t0") is not None and loc["t0"] - 1.0 <= r["value"] <= loc["t1"] + 1.0 and e.get("channel") in ("lecture", "av"):
                hits.append(e)
            elif r["kind"] == "span" and loc.get("t0") is not None and loc.get("t1") is not None and min(loc["t1"], r["t1"]) - max(loc["t0"], r["t0"]) > 0 and e.get("channel") in ("lecture", "av"):
                hits.append(e)
        out[key] = hits
    return out


def _flatten(g: Dict[str, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    seen, out = set(), []
    for v in g.values():
        for e in v:
            if e["entry_id"] not in seen:
                seen.add(e["entry_id"])
                out.append(e)
    return out


def overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def _alias_hint(text: str, aliases: Iterable[Any]) -> bool:
    t = re.sub(r"[^a-z0-9]+", " ", (text or "").lower())
    for a in aliases:
        a = re.sub(r"[^a-z0-9]+", " ", str(a).lower()).strip()
        if a and re.search(rf"(?<![a-z0-9]){re.escape(a)}(?![a-z0-9])", t):
            return True
    return False


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def evaluate(result: Dict[str, Any], case: Dict[str, Any], refs: Sequence[Dict[str, Any]], arm: str = "normal", review: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The eight stages for one (case, arm) from a runner result.  ``refs`` are the gold references translated for the corpus actually searched (the harness knows the asset ids)."""
    man = (result or {}).get("manifest") or {}
    entries = man.get("entries") or []
    by_id = {e["entry_id"]: e for e in entries}
    gold_map = gold_entries(entries, refs)
    gold = _flatten(gold_map)
    needs_gold = bool(refs) and not case.get("expected_abstain")
    stages: Dict[str, Dict[str, Any]] = {}
    arm_note = {"normal": None, "oracle": "retrieval bypassed: the gold item is injected, so stages 1-2 hold by construction", "closed_book": "no external evidence by construction",
                "leave_one_modality_out": "a modality is withheld on purpose"}.get(arm)

    # 1 retrieved --------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    if arm == "closed_book":
        stages["retrieved"] = _st(NA, "arm", "closed-book: nothing is retrieved by design")
    elif not needs_gold:
        stages["retrieved"] = _st(NA, "structure", "no gold evidence (an abstention control)", retrieved_anything=bool(gold_entries_any(entries)), top=[_brief(e) for e in gold_entries_any(entries)[:3]])
    else:
        per = {k: [{"entry": e["entry_id"], "native_rank": e.get("native_rank"), "fused_rank": e.get("fused_rank")} for e in v] for k, v in gold_map.items()}
        found = [k for k, v in per.items() if v]
        stages["retrieved"] = _st(PASS if found and len(found) == len(per) else FAIL if not found else "partial", "structure", f"{len(found)} of {len(per)} gold references retrieved", per_gold=per,
                                  best_native_rank=min((x["native_rank"] for v in per.values() for x in v if x["native_rank"]), default=None), note=arm_note if arm == "oracle" else None)
    # 2 selected ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    sel = {e["entry_id"] for e in gold if has(e, "selected")}
    if arm == "closed_book" or not needs_gold:
        stages["selected"] = _st(NA, "structure", "no gold evidence to select")
    else:
        stages["selected"] = _st(PASS if sel else FAIL, "structure", f"{len(sel)} gold item(s) selected of {len(gold)} retrieved", selected=sorted(sel), retrieved_not_selected=sorted({e['entry_id'] for e in gold} - sel))
    # 3 native modality ----------------------------------------------------------------------------------------------------------------------------------------------------------------------
    need = case.get("required_native_modality") or "none"
    stages["native_modality"] = _native(need, gold, entries, result, needs_gold and arm != "closed_book", [r["value"] for r in refs if r["kind"] == "frame_time"])
    # 4 time window ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    spans = [r for r in refs if r["kind"] == "span"]
    stages["time_window"] = _window(spans, entries, result) if spans and arm != "closed_book" else _st(NA, "structure", "no time span in the gold labels" if not spans else "closed-book")
    # 5 observer fact (meaning) ------------------------------------------------------------------------------------------------------------------------------------------------------------
    obs = observer_texts(result)
    ali = (case.get("gold") or {}).get("answer_aliases") or []
    if not obs:
        stages["observer_fact"] = _st(NA, "structure", "no observer reading in this request")
    else:
        stages["observer_fact"] = _st(REVIEW, "human_pending", "a person judges whether the observer's reading contains the relevant fact", observer_texts=obs, hint_gold_alias_in_observation=_alias_hint(" ".join(o["text"] for o in obs), ali))
    # 6 evidence used (meaning) -------------------------------------------------------------------------------------------------------------------------------------------------------------
    ans = (result or {}).get("answer_raw") if (result or {}).get("answer_raw") is not None else (result or {}).get("answer")
    cited = set((result or {}).get("citations", {}).get("valid_ids") or [])
    gold_ids = {e["entry_id"] for e in gold}
    derived_of_gold = {e["entry_id"] for e in entries if e.get("origin") != "original" and set(e.get("derived_from") or []) & gold_ids}
    stages["evidence_used"] = _st(REVIEW if ans else NA, "human_pending" if ans else "structure", "a person judges whether the answer uses the evidence correctly" if ans else "no answer was produced",
                                  cites_gold=bool(cited & (gold_ids | derived_of_gold)), cited_ids=sorted(cited), cited_gold_or_its_observations=sorted(cited & (gold_ids | derived_of_gold)),
                                  hint_gold_alias_in_answer=_alias_hint(ans or "", ali))
    # 7 attribution ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    cs = (result or {}).get("claim_status") or {}
    claims = cs.get("claims") or []
    kept = [c for c in claims if c.get("kept")]
    risky = [c["sentence"][:140] for c in kept if c.get("can_assert_as_fact") and any(b.get("evidence_level") in ("native_observation", "query_observation", "source_metadata") for b in c.get("basis", []))]
    stages["attribution"] = _st(REVIEW if kept else NA, "human_pending" if kept else "structure", "statuses are read from the claim contract; whether they are appropriate is a person's judgement" if kept else "no kept claim",
                                statuses={s: sum(1 for c in kept if c.get("status") == s) for s in sorted({c.get("status") for c in kept})}, withheld=len(claims) - len(kept),
                                asserted_as_fact_on_observation_or_metadata=risky, unqualified_visual_or_model_claims=sum(1 for c in kept if c.get("status") in ("visual_unverified", "model_observation") and c.get("can_assert_as_fact")))
    # 8 response -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    stages["response"] = _response(result, case, arm, stages)
    out = {"schema": SCHEMA, "case": case["id"], "arm": arm, "stratum": case.get("stratum"), "label_kind": case.get("label_kind"), "stages": stages, "arm_note": arm_note,
           "review_slots": ["observer_fact", "evidence_used", "attribution", "answer_correct"], "answer_raw": ans, "answer_kept": (result or {}).get("answer"), "outcome": (result or {}).get("outcome"), "outcome_code": (result or {}).get("outcome_code"),
           "hints_note": "hints are lexical coincidences used to decide what to read first; they never set a status"}
    return apply_review(out, review)


def _st(status: str, basis: str, summary: str, **detail: Any) -> Dict[str, Any]:
    return {"status": status, "basis": basis, "summary": summary, **detail}


def _brief(e: Dict[str, Any]) -> Dict[str, Any]:
    return {"entry": e["entry_id"], "channel": e.get("channel"), "native_rank": e.get("native_rank")}


def gold_entries_any(entries: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return sorted([e for e in entries if e.get("origin") == "original" and e.get("channel") not in (None, "query") and e.get("native_modality") != "video_frame" and e.get("native_rank")], key=lambda e: (e.get("fused_rank") or 99))


def _native(need: str, gold: List[Dict[str, Any]], entries: Sequence[Dict[str, Any]], result: Dict[str, Any], applicable: bool, frame_times: Sequence[float] = ()) -> Dict[str, Any]:
    if need == "none" or not applicable:
        return _st(NA, "structure", "no native modality is required by this case" if need == "none" else "no gold evidence in this arm")
    if not gold:
        return _st(FAIL, "structure", "the gold evidence was never retrieved, so its modality could not reach the reader")
    rows = []
    for e in gold:
        d = delivered_to_reader(e)
        dl = [s for s in _states(e) if s.get("state") == "delivered" and s.get("stage") == "final_reader"]
        rows.append({"entry": e["entry_id"], "native_modality": e.get("native_modality"), "delivered": bool(d), "form": (d or {}).get("form"), "forms": [s.get("form") for s in dl], "native_image_delivered": any(s.get("form") == "native_image" or s.get("native_image_delivered") is True for s in dl),
                     "image_note": next((s.get("native_image_note") for s in dl if s.get("native_image_note")), None), "sent_size": next((s.get("sent_size") for s in dl if s.get("form") == "native_image"), None),
                     "media_read": (e.get("notes") or {}).get("media_read"), "observed": has(e, "transformed", "observer"), "omitted_reason": next((s.get("reason") for s in _states(e) if s.get("state") == "omitted"), None)})
    reads = {m["entry_id"]: m for m in (result or {}).get("media_reading") or []}
    if need == "text":
        ok = any(r["delivered"] and "text_shadow" in r["forms"] for r in rows)
        why = "the gold text reached the reader" if ok else "the gold text was not delivered"
    elif need == "text_or_transcript":
        ok = any(r["delivered"] for r in rows)
        why = "the gold notes/transcript text reached the reader" if ok else "the gold text was not delivered"
    elif need == "page_image":
        ok = any(r["native_image_delivered"] for r in rows)
        why = ("the page image reached the reader" + (f" (sent at {rows[0]['sent_size']})" if rows and rows[0].get("sent_size") else "")) if ok else \
            "the page IMAGE did not reach the reader" + "".join(f" ({r['image_note'] or r['omitted_reason']})" for r in rows if r["image_note"] or r["omitted_reason"])
    elif need == "audio":
        ok = any(reads.get(r["entry"], {}).get("status") == "read" or r["media_read"] is True for r in rows)
        why = "the audio of the gold recording was read natively by the observer" if ok else "the gold recording's audio was not read by any model" + (" (only its text was delivered)" if any(r["delivered"] for r in rows) else "")
    elif need == "audio_video":
        ok = any(r["observed"] or r["media_read"] is True or reads.get(r["entry"], {}).get("status") == "read" for r in rows)
        why = "an audio-video window of the gold moment was observed natively" if ok else "no audio-video window of the gold moment was read natively (outside the human-approved windows, not selected, or the observer was not run)"
        if frame_times:                                                           # the gold is a board frame: a delivered original frame within 2 s of it is what the question needs
            near = [e["entry_id"] for e in entries if e.get("native_modality") == "video_frame" and delivered_to_reader(e) and any(abs((e.get("locator") or {}).get("t", 1e9) - t) <= 2.0 for t in frame_times)]
            ok = bool(near)
            why = "an original frame within 2 s of the gold board frame was delivered to the reader" if ok else "no original frame near the gold board frame reached the reader" + (" (the moment was read natively, but its delivered frames lie elsewhere)" if any(r["observed"] for r in rows) else "")
            return _st(PASS if ok else FAIL, "structure", why, required=need, gold=rows, delivered_frames_near_gold=near)
    else:
        ok, why = False, f"unknown required modality {need!r}"
    return _st(PASS if ok else FAIL, "structure", why, required=need, gold=rows)


def _window(spans: Sequence[Dict[str, Any]], entries: Sequence[Dict[str, Any]], result: Dict[str, Any]) -> Dict[str, Any]:
    delivered = [e for e in entries if e.get("origin") == "original" and e.get("channel") in ("lecture", "av") and delivered_to_reader(e) and (e.get("locator") or {}).get("t0") is not None]
    clips = [c.get("clip") or {} for c in (result or {}).get("reader_calls", []) if c.get("stage") == "observer"]
    segs = [tuple(s) for c in clips for s in (c.get("segments") or [])]
    rows = []
    for r in spans:
        dwin = [(e["locator"]["t0"], e["locator"]["t1"]) for e in delivered]
        cover = sum(overlap(r["t0"], r["t1"], a, b) for a, b in _merge(dwin))
        cover_clip = sum(overlap(r["t0"], r["t1"], a, b) for a, b in _merge(segs))
        L = max(1e-9, r["t1"] - r["t0"])
        rows.append({"gold": [r["t0"], r["t1"]], "delivered_moment_coverage": round(min(1.0, cover / L), 3), "observed_clip_coverage": round(min(1.0, cover_clip / L), 3), "delivered_moments": [(round(a, 1), round(b, 1)) for a, b in dwin]})
    ok = [x for x in rows if x["delivered_moment_coverage"] > 0 or x["observed_clip_coverage"] > 0]
    return _st(PASS if len(ok) == len(rows) else FAIL if not ok else "partial", "structure", "overlap of the delivered moments / observed clips with the gold time span (a moment whose time overlaps the span is not proof it contains the fact)", spans=rows)


def _merge(iv: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
    out: List[Tuple[float, float]] = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def observer_texts(result: Dict[str, Any]) -> List[Dict[str, Any]]:
    out = []
    for c in (result or {}).get("reader_calls", []) or []:
        if c.get("stage") in ("observer", "query_observer") and c.get("raw_text"):
            out.append({"stage": c["stage"], "mode": (c.get("clip") or {}).get("mode"), "segments": (c.get("clip") or {}).get("segments"), "text": c["raw_text"]})
    return out


def _response(result: Dict[str, Any], case: Dict[str, Any], arm: str, stages: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Structural class of the response and how it relates to what the case calls for.  Whether an answer is correct, or whether a decline was justified by what the reader was given, is a person's judgement.
    (M6, after the first real run, reporting rules only: 'false_abstention' was replaced by verdicts that say WHAT was delivered when the system declined, and a decline with the tested modality withheld on purpose is the
    designed behaviour; the records of the run are unchanged.)"""
    r = result or {}
    oc, code = r.get("outcome"), r.get("outcome_code")
    expect_abstain = bool(case.get("expected_abstain"))
    withheld = arm.startswith("leave_one_modality_out")
    if r.get("error"):
        cls = "failed"
    elif oc == "abstained":
        cls = "abstained"
    elif oc in ("answered_partial", "answered_unsupported") or (code or "").startswith(("ANSWERED_DEGRADED", "ANSWERED_PARTIAL", "ANSWERED_ALTERNATIVE")):
        cls = "degraded_answer"
    elif oc == "answered":
        cls = "answered"
    else:
        cls = oc or "no_result"
    delivered = bool(stages) and stages["native_modality"]["status"] == "pass"
    if expect_abstain:
        verdict = "as_expected_declined" if cls == "abstained" else "answered_where_a_decline_was_expected_REVIEW" if cls in ("answered", "degraded_answer") else "other"
        status = PASS if verdict == "as_expected_declined" else REVIEW if cls in ("answered", "degraded_answer") else NA
    elif cls == "abstained":
        if withheld:
            verdict, status = "declined_with_the_modality_withheld_as_designed", PASS
        elif delivered:
            verdict, status = "abstained_although_the_gold_evidence_reached_the_reader_REVIEW", REVIEW
        else:
            verdict, status = "abstained_without_the_gold_evidence_delivered_REVIEW", REVIEW
    elif cls == "failed":
        verdict, status = "failed", FAIL
    elif cls in ("answered", "degraded_answer"):
        verdict, status = "answered_correctness_pending_review", REVIEW
    else:
        verdict, status = "other", NA
    return _st(status, "structure+human", "the structural class and its match to what the case calls for; whether an answer is correct, or a decline justified, is a person's judgement", response_class=cls, outcome=oc, outcome_code=code,
               expected_abstain=expect_abstain, verdict=verdict, degraded=r.get("degraded") or [], missing_channels=r.get("missing_channels") or {})


def apply_review(rec: Dict[str, Any], review: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Merge a person's judgements (``observer_fact``, ``evidence_used``, ``attribution``, ``answer_correct``: yes | partial | no | na, plus notes) into the stages; a stage without a judgement stays ``needs_review``."""
    if not review:
        return rec
    for k, stage in HUMAN_KEYS.items():
        v = review.get(k)
        if v in ("yes", "partial", "no", "na") and rec["stages"][stage]["status"] in (REVIEW, NA, PASS, FAIL):
            if v == "na":
                continue
            rec["stages"][stage]["human"] = {"judgement": v, "reviewer": review.get("reviewer"), "date": review.get("date"), "notes": review.get(f"{k}_notes") or review.get("notes")}
            rec["stages"][stage]["status"] = {"yes": PASS, "partial": "partial", "no": FAIL}[v]
            rec["stages"][stage]["basis"] = "human"
    return rec


def first_loss(rec: Dict[str, Any]) -> Optional[str]:
    """The first stage at which the evidence or the answer was lost, by what is KNOWN (structural fails and human fails); ``needs_review`` stages are not counted as losses.  A reading aid, not a score."""
    for s in STAGES:
        if rec["stages"][s]["status"] == FAIL:
            return s
    return None


def table(recs: Sequence[Dict[str, Any]]) -> str:
    """One row per (case, arm), one column per stage, with the status words as they are (no total)."""
    head = "| case | arm | " + " | ".join(STAGES) + " | first known loss |\n|---|---|" + "---|" * (len(STAGES) + 1)
    rows = [f"| {r['case']} | {r['arm']} | " + " | ".join(r["stages"][s]["status"] for s in STAGES) + f" | {first_loss(r) or '-'} |" for r in recs]
    return head + "\n" + "\n".join(rows)
