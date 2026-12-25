"""The minimal claim-status contract (M5-A, Part 4): what an answer sentence IS, as data, so that no consumer has to guess from wording how far to trust it.

Every sentence of a grounded answer gets exactly one ``status``:

    text_attributed      the sentence rests only on ORIGINAL text that was delivered (a document page, a caption track, a title or curator description) and the guard found lexical support.  It is attributed to
                         that text ("the runbook states ..."); whether the text is true, and whether the sentence means what the text means, is not checked.
    model_observation    the sentence rests (at least partly) on what a MODEL reported about audio or text it processed (a heard/seen observation, an ASR transcript, a model description).  It may be
                         presented as "the recording was observed to ...", never as established fact.
    visual_unverified    the sentence makes a claim about what is SEEN and rests on pictures or on a model's picture note.  Pixels are not checked by this system, so a visual claim is never better than this.
    contradicted         a source the sentence CITES, in that source's own ORIGINAL words, disagrees with it on a value (a figure with its unit, a labelled identifier such as ``box C``, a coloured object).  This is
                         the only status that rests on primary evidence; the guard withholds such a sentence and lists the source.
    conflicting_observations  MODEL readings disagree with the sentence on such a value (M5-B: renamed from "contradicted" for this case).  Two models, or one model twice, disagreeing is NOT a primary-source
                         contradiction: neither side is known to be right, the sentence stays, flagged, with both sides listed and nothing resolved.
    insufficient_evidence the evidence does not establish it: the guard withheld it (uncited, mismatched source or modality, unbound time relation, unsupported figure), it is a statement that evidence is missing,
                         or it cites delivered evidence but shares almost none of its words (kept by the guard, flagged).  A withheld sentence is "not established", NOT "false": the guard's wording rules are
                         not a perception check (the M4.2 F0 claim and the correct F1 claim were both withheld by the same wording rule).

Fixed policies (tests assert them):
  * ``verification`` is ``"lexical"`` at best and ``"none"`` for everything model-derived or visual; no status means "verified" and the word does not appear.
  * A citation never upgrades a status, and neither does an uncertainty label ("may", "appears", "possibly"): the status comes from WHAT is cited (origin, kind), not from how the sentence is phrased.
  * Agreement among model readings is reported as ``corroboration`` (how many distinct model-derived items say the same) and counts for nothing: two observations from one model are not independent evidence, and
    a model agreeing with itself is not proof.
  * ``can_assert_as_fact`` is True only for ``text_attributed``, and then only as an attribution to the cited text.

Pure functions: no model, no network.  ``find_conflicts`` is a small, conservative, lexical detector (labelled identifiers, numbers with units, coloured objects); it finds disagreement, it does not decide who is right.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from src.omni import clip_select as cs

SCHEMA = "omni.claim_status/v1"
TEXT_ATTRIBUTED, MODEL_OBSERVATION, VISUAL_UNVERIFIED, CONTRADICTED, CONFLICTING, INSUFFICIENT = ("text_attributed", "model_observation", "visual_unverified", "contradicted", "conflicting_observations",
                                                                                                "insufficient_evidence")
STATUSES = (TEXT_ATTRIBUTED, MODEL_OBSERVATION, VISUAL_UNVERIFIED, CONTRADICTED, CONFLICTING, INSUFFICIENT)
WITHHELD_BY_GUARD = {"uncited", "invalid_citation", "source_mismatch", "modality_mismatch", "temporal_binding_unproven", "figure_not_in_cited", "contradicted_by_source", "query_asset_unestablished", "absence_not_established", "unread_media_claim", "attribution_mismatch"}
WORDING_RULES = {"modality_mismatch", "temporal_binding_unproven", "source_mismatch", "attribution_mismatch"}          # rules that read WORDS of the sentence; a withhold by one of them says nothing about whether the claim is true
MIN_SHARED_TERMS = 3

_CITE = re.compile(r"\[([^\]\s]{3,})\]")
_TIME = re.compile(r"\[t=[^\]]*\]")
_HEADS = r"box|boxes|label|labels|section|step|stage|item|figure|slide|option|button|line|row|column|panel|tab|block|node|chart|tile"
IDENT = re.compile(rf"\b({_HEADS})\s+(?:labell?ed\s+)?[\"']?([A-Z]|\d{{1,3}})\b[\"']?")
NUMUNIT = re.compile(r"\b(\d+(?:[.,]\d+)?)\s*(seconds?|secs?|minutes?|mins?|hours?|days?|milliseconds?|ms|entries|items|requests|percent|%|degrees?|metres?|meters?|km|kg|dollars?|usd|eur|people|times|bytes|mb|gb)\b", re.I)
COLOUR = "red|green|blue|orange|yellow|white|black|purple|pink|grey|gray|brown"
COLOUR_NOUN = re.compile(rf"\b({COLOUR})\s+([a-z]{{3,}})\b", re.I)
_UNIT_NORM = {"second": "s", "seconds": "s", "sec": "s", "secs": "s", "minute": "min", "minutes": "min", "mins": "min", "min": "min", "hour": "h", "hours": "h", "day": "d", "days": "d",
              "millisecond": "ms", "milliseconds": "ms", "ms": "ms", "percent": "%", "%": "%", "metre": "m", "metres": "m", "meter": "m", "meters": "m", "dollar": "usd", "dollars": "usd", "usd": "usd"}


SOURCE_METADATA, SOURCE_TRANSCRIPT, NATIVE_OBSERVATION, QUERY_OBSERVATION, DOCUMENT_TEXT, QUERY_ASSET, SOURCE_FRAME = ("source_metadata", "source_transcript", "native_observation", "query_observation", "document_text", "query_asset", "source_frame")
TEXT_LEVELS = frozenset({SOURCE_METADATA, SOURCE_TRANSCRIPT, DOCUMENT_TEXT})                                  # somebody's WORDS (original text)
OBSERVATION_LEVELS = frozenset({NATIVE_OBSERVATION, QUERY_OBSERVATION})                                           # a model's reading of media


def evidence_level(info: Dict[str, Any]) -> str:
    """What KIND of evidence a delivered item is, from the manifest facts (channel, origin, kind) only:

        source_metadata      an av asset's title, curator description or uploader keywords: searchable text ABOUT the recording; not a reading of its audio or video
        source_transcript    a caption track or lecture transcript: somebody's words for the speech of the recording
        native_observation   what a model reported after reading the source's own audio/video (heard/seen lines, an ASR shadow)
        query_observation    the same for the REQUESTER's attachment
        document_text        original text of a document page
        query_asset / source_frame   the requester's own item / an original frame cut by the application
    Metadata is never an observation: a sentence that says something was heard needs a native_observation (or the query's own)."""
    ch, origin, kind = info.get("channel"), info.get("origin"), info.get("kind")
    if ch == "query":
        return QUERY_ASSET if origin == "original" else QUERY_OBSERVATION
    if kind in ("frame", "query_image", "query_video_frame", "page_image"):
        return SOURCE_FRAME
    if origin != "original":
        return NATIVE_OBSERVATION
    if ch == "av" and kind == "description":
        return SOURCE_METADATA
    if ch in ("av", "lecture"):
        return SOURCE_TRANSCRIPT
    return DOCUMENT_TEXT


HEARING = re.compile(r"\b(hear|heard|hears|hearing|audible|sound|sounds|beep|beeps|noise|tone|rumble|hum|siren|voice|music|chirp\w*)\b", re.I)


def _plain(text: str) -> str:
    return re.sub(r"\s+", " ", _CITE.sub(" ", _TIME.sub(" ", text or ""))).strip()


def _head(word: str) -> str:
    w = word.lower()
    return "box" if w == "boxes" else w[:-1] if w.endswith("s") else w


def values_of(text: str) -> Dict[str, Dict[str, set]]:
    """Closed-class values in a text, grouped by their context: ``ident``: head word -> identifiers ("box" -> {"C"}); ``num``: normalised unit -> numbers; ``colour``: noun -> colours."""
    t = _plain(text)
    out: Dict[str, Dict[str, set]] = {"ident": {}, "num": {}, "colour": {}}
    for m in IDENT.finditer(t):
        head = _head(m.group(1))
        out["ident"].setdefault(head, set()).add(m.group(2).upper())
    for m in NUMUNIT.finditer(t):
        n = m.group(1).replace(",", "")
        n = n.rstrip("0").rstrip(".") if "." in n else n
        out["num"].setdefault(_UNIT_NORM.get(m.group(2).lower(), m.group(2).lower()), set()).add(n)
    for m in COLOUR_NOUN.finditer(t):
        out["colour"].setdefault(m.group(2).lower().rstrip("s"), set()).add(m.group(1).lower().replace("gray", "grey"))
    return out


def _value_terms(text: str) -> set:
    """The VALUE tokens of a text (the identifier, the number, the colour word), as words and as stems: they are what may differ between two texts, so they do not count as shared context."""
    t = _plain(text)
    vals = [m.group(2) for m in IDENT.finditer(t)] + [m.group(1) for m in NUMUNIT.finditer(t)] + [m.group(1) for m in COLOUR_NOUN.finditer(t)]
    words = {v.lower().replace(",", "") for v in vals}
    return words | {cs.stem(w) for w in words}


def _sentences(text: str) -> List[str]:
    return [x for x in re.split(r"(?<=[.!?])\s+|\n+", _plain(text)) if x.strip()]


def _sentence_verdict(claim: str, sentence: str) -> Tuple[str, List[Dict[str, Any]]]:
    """``("conflict", [...])`` | ``("consistent", [])`` | ``("unrelated", [])`` for the claim against ONE sentence."""
    a, b = values_of(claim), values_of(sentence)
    skip = _value_terms(claim) | _value_terms(sentence)
    ta = {t for t in cs.terms_of(claim) if t not in skip}
    tb = {t for t in cs.terms_of(sentence) if t not in skip}
    if len(ta & tb) < MIN_SHARED_TERMS:
        return "unrelated", []
    out: List[Dict[str, Any]] = []
    same = False
    for kind, label in (("ident", "identifier"), ("num", "figure"), ("colour", "colour")):
        for ctx in sorted(set(a[kind]) & set(b[kind])):
            va, vb = a[kind][ctx], b[kind][ctx]
            if not (va and vb):
                continue
            if va <= vb or vb <= va:
                same = True
            else:
                out.append({"kind": label, "context": ctx, "claim_values": sorted(va), "item_values": sorted(vb)})
    return ("conflict", out) if out and not same else ("consistent", []) if same else ("unrelated", [])


def find_conflicts(claim: str, item_text: str) -> List[Dict[str, Any]]:
    """Disagreements between a sentence and ONE other text (compared sentence by sentence), or [].  A pair of sentences is comparable only if they share >= ``MIN_SHARED_TERMS`` content words outside the value
    tokens themselves; for a context both mention (the same head word, unit or noun) the two sides' value sets must DISAGREE in both directions (a claim that says "box C" next to a note that lists "C and D" is
    consistent).  If ANY sentence of the item is consistent with the claim, the item supports it and reports no conflict (the item may state other, different figures elsewhere)."""
    verdicts = [_sentence_verdict(_plain(claim), s) for s in _sentences(item_text)]
    if any(v == "consistent" for v, _ in verdicts):
        return []
    return [c for v, cs_ in verdicts if v == "conflict" for c in cs_]


def _kind_of(info: Dict[str, Any]) -> Optional[str]:
    return info.get("kind")


def assess(grounding: Optional[Dict[str, Any]], delivered: Dict[str, Dict[str, Any]], reference: Optional[Dict[str, Dict[str, Any]]] = None, producers: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """Claim statuses for one grounded answer.

    ``grounding``  the result of ``src.omni.grounding.ground_answer`` (its per-sentence rows);
    ``delivered``  id -> {"text", "channel", "origin", "kind"} for what the final reader received (the same map the guard used);
    ``reference``  id -> {"text", "origin", "kind"} for readings that were produced but NOT delivered (a picture note replaced by the original frames): they take part in conflict detection only;
    ``producers``  id -> producing model of a model-derived item.
    """
    producers = producers or {}
    reference = reference or {}
    rows: List[Dict[str, Any]] = []
    if not grounding or not grounding.get("claims"):
        return {"schema": SCHEMA, "claims": [], "summary": {s: 0 for s in STATUSES}, "policy": POLICY}
    for r in grounding["claims"]:
        ids = list(r.get("valid_ids") or [])
        basis = [{"id": i, "origin": delivered[i]["origin"], "kind": delivered[i].get("kind"), "channel": delivered[i].get("channel"), "producer": producers.get(i),
                  "provenance": "query_asset" if delivered[i].get("channel") == "query" else "source_evidence", "evidence_level": evidence_level(delivered[i])} for i in ids if i in delivered]
        kinds = {b["kind"] for b in basis}
        visual = bool(r.get("visual")) or bool({"frame", "seen", "query_image", "query_video_frame", "page_image"} & kinds)
        model_based = any(b["origin"] != "original" for b in basis)
        gstat = r.get("status")
        sentence = r["sentence"]
        conflicts: List[Dict[str, Any]] = []
        for iid, info in {**{k: v for k, v in reference.items()}, **{k: v for k, v in delivered.items() if k not in ids}}.items():          # every other MODEL reading, delivered or only produced
            if info.get("origin") == "original":
                continue                                                      # original text is compared only through the citations of the sentence itself (the guard); another page's different year is not a contradiction
            for c in find_conflicts(sentence, info.get("text") or ""):
                conflicts.append({**c, "against": iid, "against_origin": info.get("origin"), "against_kind": info.get("kind"), "delivered": iid in delivered})
        provs = {b["provenance"] for b in basis}
        about = "both" if provs == {"query_asset", "source_evidence"} else "user_attachment" if provs == {"query_asset"} else "retrieved_source" if provs == {"source_evidence"} else "none"       # whose facts the sentence rests on
        row: Dict[str, Any] = {"sentence": sentence, "about": about, "guard_status": gstat, "kept": bool(r.get("keep")), "basis": basis, "verification": "none", "can_assert_as_fact": False, "conflicts": conflicts, "flags": []}
        if gstat in WITHHELD_BY_GUARD or not r.get("keep"):                      # 1. withheld by the guard
            row.update(status=INSUFFICIENT, withheld_by=gstat, reason=r.get("reason"))
            if gstat in WORDING_RULES:
                row["flags"].append("withheld_by_a_wording_rule: not a check of whether the claim is true or false (not a perception check)")
            if gstat == "contradicted_by_source":
                row.update(status=CONTRADICTED)
            if gstat in ("absence_not_established", "unread_media_claim"):
                row["flags"].append("media_content_not_established: a sentence about what a recording contains or lacks, resting on a title, an unread file or a model's report of nothing; withheld, not judged false")
            if gstat == "query_asset_unestablished":
                row["flags"].append("query_asset_attribution: a retrieved source's words cannot establish what the user's attached item is or shows (the user's item and the retrieved evidence are different provenance)")
        elif gstat == "abstention":                                                # 2. the sentence says the evidence does not establish something
            row.update(status=INSUFFICIENT, reason="the sentence itself states that the evidence does not establish something", flags=["is_an_abstention"])
        elif gstat == "uncited_overlap":
            row.update(status=INSUFFICIENT, reason=r.get("reason"), flags=["uncited_but_overlaps_delivered_text: kept by the guard, attributable to no particular item"])
        elif conflicts:                                                            # 3. model readings disagree: reported, never resolved, never a primary-source contradiction
            row.update(status=CONFLICTING, reason="model readings disagree with this sentence on a value; neither side is established and the disagreement is not resolved", verification="none")
            if visual:
                row["flags"].append("visual_claim")
        elif visual:                                                               # 4. a picture-based claim: always unverified, whatever a lexical check can or cannot see of pixels
            row.update(status=VISUAL_UNVERIFIED, reason="a claim about what is seen resting on pictures or a model's picture note; pixels are not verified by this system")
            if gstat == "weak_lexical_support":
                row["flags"].append("lexical_support_not_applicable: a picture has no text to share words with")
        elif gstat == "weak_lexical_support":                                      # 5. cites delivered TEXT that shares almost none of its words
            row.update(status=INSUFFICIENT, reason=r.get("reason"), flags=["kept_by_the_guard_but_unsupported: cites delivered evidence that shares almost none of its words"])
        elif model_based:
            row.update(status=MODEL_OBSERVATION, reason="rests on what a model reported about audio or text it processed", verification="none")
        elif basis and all(b["provenance"] == "query_asset" for b in basis):
            row.update(status=INSUFFICIENT, reason="rests only on the requester's own attached item, which no text or model reading describes: nothing is established about it", flags=["describes_the_users_own_item"])
        elif basis and all(b["origin"] == "original" for b in basis):
            row.update(status=TEXT_ATTRIBUTED, reason="attributed to delivered original text (lexical support only)", verification="lexical", can_assert_as_fact=True)
        else:
            row.update(status=INSUFFICIENT, reason="no delivered evidence is attached to this sentence")
        if any(b["provenance"] == "query_asset" for b in basis):
            row["flags"].append("describes_the_users_own_item: the basis is what the requester supplied with the request, not retrieved source evidence")
        quiet = [b["id"] for b in basis if delivered.get(b["id"], {}).get("heard_nothing") and b["kind"] != "heard"]
        if quiet and HEARING.search(sentence) and not any(b["kind"] == "heard" for b in basis):
            row["flags"].append(f"observer_reported_no_sound: the audio observer reported hearing nothing in some seconds of {quiet[:2]}; this sound claim rests on text or pictures, not on a reading of the audio")
        loud = [b["id"] for b in basis if delivered.get(b["id"], {}).get("nothing_despite_measured_sound")]
        if loud:
            row["flags"].append(f"observer_report_contradicted_by_measurement: the application measured sound in the audio it sent for {loud[:2]} although the model reported hearing nothing; neither 'silent' nor any specific sound is established")
        if r.get("metadata_as_perception") and row["kept"]:
            row.update(status=INSUFFICIENT, verification="none", can_assert_as_fact=False, reason="the sentence presents a title / description / keywords as confirming or showing what is heard or seen; metadata is somebody's words about the recording, not an observation of it")
            row["flags"].append("source_metadata_not_observation: rests only on a title, description or uploader keywords; nothing in the audio or video was observed for this statement")
        if row["kept"] and r.get("time_claims"):
            row["time_claims"] = r["time_claims"]
            for t in r["time_claims"]:
                row["flags"].append(("time_label_is_the_cited_item's_own_application_time: " if t["basis"] == "application_time_of_cited_item" else "reader_time_estimate: ") + f"'{t['text']}' " +
                                    ("is the time of a cited frame/segment as the application recorded it; what happens at that time is still the reader's reading" if t["basis"] == "application_time_of_cited_item" else
                                     "is not the time of any cited item: the reader estimated it, nothing establishes it"))
        if r.get("derived_figures") and row["kept"]:
            row["derived_figures"] = r["derived_figures"]
            row["can_assert_as_fact"] = False
            row["flags"].append("computed_figure: " + "; ".join(f"{k} = {v['derivation']['operation']} of {[o['raw'] for o in v['derivation']['operands']]} (arithmetic and rounding verified; the choice of operands is not)" for k, v in r["derived_figures"].items()))
        if r.get("absent_names") and row["kept"]:
            row["flags"].append(f"name_absent_from_cited_evidence: {r['absent_names']} (a warning, not a verdict: presence of a name would not prove the claim either)")
        if r.get("support_layers"):
            row["support_layers"] = r["support_layers"]
        if r.get("visual_temporal"):
            row["flags"].append("visual_temporal_unverified: times/ordering of visual events read from pictures; neither the pictures nor the times were checked")
        unread = [b["id"] for b in basis if delivered.get(b["id"], {}).get("media_read") is False]
        if unread:                                                                   # the sentence rests on text ABOUT a recording whose audio/video was not read by any model
            row["flags"].append(f"native_media_not_read: it rests on the text of {unread[:3]} only; whether the audio/video says the same was not established")
        # corroboration is reported, never counted: how many distinct model-derived items support it, and from how many producers
        model_items = [b for b in basis if b["origin"] != "original"]
        if len(model_items) >= 2:
            row["corroboration"] = {"model_derived_items": len(model_items), "distinct_producers": len({b["producer"] or b["id"].split(":")[0] for b in model_items}),
                                    "note": "agreement among model readings is reported, not counted: it does not change the status or verification"}
        rows.append(row)
    summary = {s: sum(1 for x in rows if x["status"] == s) for s in STATUSES}
    return {"schema": SCHEMA, "claims": rows, "summary": summary, "policy": POLICY,
            "uncertain": [x["sentence"] for x in rows if x["kept"] and x["status"] in (VISUAL_UNVERIFIED, MODEL_OBSERVATION, CONTRADICTED, CONFLICTING, INSUFFICIENT)]}


POLICY = {"verification": "lexical at best; none for model-derived or visual claims; the word 'verified' is never used",
          "citation_or_uncertainty_label": "never upgrades a status: the status comes from what is cited (origin, kind), not from phrasing",
          "model_agreement": "reported as corroboration, counted as nothing",
          "withheld": "not established, not false: wording rules are not a perception check",
          "can_assert_as_fact": "True only for text_attributed, as an attribution to the cited text"}


def annotate(answer: str, claim_status: Dict[str, Any]) -> str:
    """The answer with a short status marker after every kept sentence that is not plain text attribution.  Presentation only: the contract is the data; ``answer`` itself is unchanged."""
    out = answer or ""
    marks = {VISUAL_UNVERIFIED: "[visual reading, unverified]", MODEL_OBSERVATION: "[model observation]", CONFLICTING: "[model readings disagree]", CONTRADICTED: "[contradicted by its cited source]",
             INSUFFICIENT: "[not established]"}
    for c in claim_status.get("claims", []):
        if c["kept"] and c["status"] in marks and c["sentence"] in out and marks[c["status"]] not in out[out.index(c["sentence"]):out.index(c["sentence"]) + len(c["sentence"]) + 40]:
            out = out.replace(c["sentence"], c["sentence"] + " " + marks[c["status"]], 1)
    return out
