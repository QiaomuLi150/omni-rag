"""Support assessment between retrieval and the expensive native-media reader (M5-C, Part B).

Why.  In the M5-B real smoke, "a submarine sonar ping in deep water" and a spoken sentence about caching both retrieved a recording (positive cosine, rank 1) and the system spent an observer call and a
reader call describing it.  A positive embedding score or a top-1 rank says what is NEAREST in the corpus; it does not say that the requested content EXISTS there.

What this module does.  Two deterministic, model-free steps; neither is a similarity threshold, and neither is calibrated.

  ``assess_retrieval``  BEFORE the observer.  It looks at the request's TEXT component (typed, or the transcript of a spoken question) and at the text that is already available for the retrieved recordings
                        (titles, descriptions, caption tracks, ingestion-time ASR shadows), plus one retrieval diagnostic: do the independently searched spaces point at a common recording?  It declares a request
                        ``unsupported_clear`` only if ALL of these hold: (1) every component of the request is text-derived (a supplied image, sound or video is never overridden by a lexical test: no supplied modality
                        is silently ignored); (2) the text has at least two content terms; (3) NONE of them occurs in any text available for any retrieved recording; (4) the spaces searched for the text disagree
                        about the best recording (no recording is in the top three of every list).  Anything else is ``undetermined`` (or ``not_applicable``) and the pipeline proceeds exactly as before.
  ``coverage``          AFTER the observer.  Which content terms of the question occur nowhere in the evidence the final reader will get (observer notes, source texts).  This is passed to the reader as a
                        fact to take into account and reported; it never withholds anything by itself.

What it is not.  The title-only terms of a sound recording often do not name its content, so (3) alone would be a poor test; (4) is only a diagnostic of the retrieval spaces; the conjunction is meant to
be conservative, not accurate.  Failure mode (measured only on the 7 smoke cases, so NOT a calibration): a request about content that no title names, where the text space and the audio space happen to
disagree, is wrongly declared unsupported (a false abstention).  Every verdict carries ``calibrated: false`` and its signals; the abstention names them.  Lexical matching is word-stem equality: synonyms are
not matched, which is why the post-observer step only informs the reader.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from src.omni import clip_select as cs

NOTICE = ("heuristic and uncalibrated: a conjunction of lexical coverage of the question's words in the available source text and the agreement of the searched spaces; it was exercised only on a handful of "
          "small cases and is not claimed to be reliable (false abstentions are possible when a recording's content is not named by its text and the searched spaces disagree)")
MIN_TERMS = 2

UNSUPPORTED_CLEAR, UNDETERMINED, NOT_APPLICABLE = "unsupported_clear", "undetermined", "not_applicable"


def content_terms(text: str) -> List[str]:
    return cs.terms_of(text or "")


def _match(term: str, hay: set) -> bool:
    return term in hay or any(h.startswith(term) or term.startswith(h) for h in hay if min(len(h), len(term)) >= 5)


def coverage(question_text: str, evidence_texts: Sequence[str]) -> Dict[str, Any]:
    """Which content terms of ``question_text`` occur (as stems) in none of ``evidence_texts``?"""
    terms = content_terms(question_text)
    hay = set()
    for t in evidence_texts:
        hay |= set(content_terms(t))
    found = [t for t in terms if _match(t, hay)]
    return {"terms": terms, "found": found, "missing": [t for t in terms if t not in found], "match": "word-stem equality (synonyms are not matched)"}


def assess_retrieval(text_query: str, components: Sequence[str], candidate_texts: Sequence[str], agreement: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """``components``: the labels of the request's parts ("text", "speech_text", "image", "video_frames", ...).  ``candidate_texts``: every text available for any retrieved recording.  ``agreement``: the
    av channel's ``detail.agreement`` (lists, top3_assets, shared_by_all_lists, disjoint)."""
    base: Dict[str, Any] = {"schema": "omni.support_assessment/v1", "calibrated": False, "notice": NOTICE, "stage": "pre_observer"}
    non_text = sorted(set(components) - {"text", "speech_text"})
    if non_text:
        return {**base, "verdict": NOT_APPLICABLE, "reason": f"the request supplies {non_text}: those parts are retrieved by their own spaces and a lexical test never overrides them", "signals": {"components": list(components)}}
    cov = coverage(text_query, candidate_texts)
    shared = (agreement or {}).get("shared_by_all_lists")
    sig = {"components": list(components), "terms": cov["terms"], "found_in_available_text": cov["found"], "missing_from_available_text": cov["missing"], "n_candidate_texts": len(candidate_texts),
           "spaces_agree_on_a_recording": None if shared is None else bool(shared), "lists": (agreement or {}).get("lists")}
    if len(cov["terms"]) < MIN_TERMS:
        return {**base, "verdict": UNDETERMINED, "reason": f"fewer than {MIN_TERMS} content terms in the question: no lexical judgement is made", "signals": sig}
    if cov["found"]:
        return {**base, "verdict": UNDETERMINED, "reason": f"some of the question's words occur in the available text of the retrieved recordings ({cov['found']})", "signals": sig}
    if shared is None:
        return {**base, "verdict": UNDETERMINED, "reason": "only one space was searched, so there is no second signal to compare", "signals": sig}
    if shared:
        return {**base, "verdict": UNDETERMINED, "reason": f"the searched spaces agree on a recording ({shared}) although no title or description names the question's words", "signals": sig}
    return {**base, "verdict": UNSUPPORTED_CLEAR, "signals": sig,
            "reason": "none of the question's content words occurs in any text available for the retrieved recordings, and the searched spaces disagree about which recording is best"}
