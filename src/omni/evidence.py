"""One evidence record and one response envelope for both backends (Federated MVP v0).

``unit_to_canonical`` maps a lecture ``Unit`` to the gateway's ``CanonicalEvidence`` (identity, times, modality, asset/licence/ACL provenance are kept).  ``normalise_live_response`` and
``normalise_lecture_response`` wrap what a backend returned in ``UnifiedResponse``: ids at each stage (candidate, selected, delivered) when the backend reports them, the reader that answered, citations,
fallbacks, failures and timings.  Whatever a backend does not report is ``None`` and is named in ``provenance_gaps``; nothing is inferred to fill it.  The backend's own output is kept unchanged in
``native``.  Pure functions: no services, no network, no model.
"""

from __future__ import annotations

import copy
import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional

from src.gateway.canonical_evidence import CanonicalEvidence
from src.gateway.minicpm_budget import model_post_summary
from src.lectures.schema import MODALITY, Kind, Unit, ms
from src.omni import SYSTEM_LABEL

SCHEMA = "omni.unified_response/v0"

# outcome_class: what the backend's own outcome means for the caller.  ``ok`` = the request finished with a typed outcome; ``supported`` = it is an answer whose citations check out.
# ``retrieved`` = a retrieval_only request: the live controller reports it as ANSWERED_SUPPORTED with a canned sentence although no reader ran and no citation was verified, so it is never ``supported``.
ANSWERED, ANSWERED_UNSUPPORTED, ABSTAINED, FAILED, UNKNOWN, RETRIEVED = "answered", "answered_unsupported", "abstained", "failed", "unknown", "retrieved"
_LIVE_OUTCOME = {"ANSWERED_SUPPORTED": ANSWERED, "ABSTAINED_NO_EVIDENCE": ABSTAINED, "ABSTAINED_PARTIAL_EVIDENCE": ABSTAINED, "FAILED": FAILED}
_LECTURE_OUTCOME = {"ANSWERED_CITED": ANSWERED, "ANSWERED_NO_VALID_CITATION": ANSWERED_UNSUPPORTED, "ABSTAINED_NO_EVIDENCE": ABSTAINED}
_CLIENT_FAULTS = ("INVALID_REQUEST", "UNSUPPORTED_MEDIA")      # live primary_failure_reason values caused by the request itself


# ------------------------------------------------------------------------------------------------- lecture units
def unit_to_canonical(unit: Unit, ranks: Optional[Dict[str, int]] = None, scores: Optional[Dict[str, float]] = None) -> CanonicalEvidence:
    """A lecture ``Unit`` as ``CanonicalEvidence``.  Times are the unit's own (``schema.ms`` rounding); licence keys, asset ids, ACL scope and provenance travel in ``metadata``."""
    cand: Dict[str, Any] = {
        "candidate_id": unit.item_id, "source_id": unit.source_id, "page_number": unit.page_number, "modality": unit.modality,
        "text": unit.text or unit.asr_transcript or unit.ocr_text or None, "image_path": unit.image_path, "frame_paths": list(unit.frame_paths),
        "start_ms": ms(unit.start_timestamp) if unit.start_timestamp is not None else None,
        "end_ms": ms(unit.end_timestamp) if unit.end_timestamp is not None else None,
        "first_stage_ranks": dict(ranks or {}), "first_stage_scores": dict(scores or {}), "retrieval_tracks": sorted(ranks or {}),
        "metadata": {"kind": unit.kind.value, "course_id": unit.course_id, "lecture_id": unit.lecture_id, "section_title": unit.section_title, "media_path": unit.media_path,
                     "asset_ids": list(unit.asset_ids), "license_keys": list(unit.license_keys), "acl_scope": unit.acl_scope, "transcript_source": unit.transcript_source,
                     "content_hash": unit.content_hash, "index_version": unit.index_version, "provenance": dict(unit.provenance), "links": {k: list(v) for k, v in unit.links.items()}},
    }
    return CanonicalEvidence.from_candidate(cand)


def _kind_modality(kind: Optional[str]) -> str:
    try:
        return MODALITY[Kind(kind)]
    except (ValueError, KeyError):
        return "UNKNOWN"


def _response_unit(u: Dict[str, Any], moment_id: Optional[str], delivered: bool) -> CanonicalEvidence:
    """A unit as the lecture HTTP response names it (id, kind, times, section, page).  Text, asset ids, licence and ACL are not in that response and are not invented."""
    cand = {"candidate_id": u["unit_id"], "source_id": None, "page_number": u.get("page"), "modality": _kind_modality(u.get("kind")),
            "start_ms": ms(u["t0"]) if u.get("t0") is not None else None, "end_ms": ms(u["t1"]) if u.get("t1") is not None else None,
            "metadata": {"kind": u.get("kind"), "section_title": u.get("section_title"), "moment_id": moment_id, "delivered_to_reader": delivered, "lecture_id": str(u["unit_id"]).split(":")[0]}}
    return CanonicalEvidence.from_candidate(cand)


# ------------------------------------------------------------------------------------------------- the envelope
@dataclass
class UnifiedResponse:
    backend: str
    request_id: Optional[str]
    ok: bool
    outcome_class: str
    status: Optional[str]
    outcome: Optional[str]
    answer: Optional[str]
    abstained: bool
    route: Dict[str, Any]
    citations: List[Dict[str, Any]]
    citation_issues: Dict[str, Any]
    evidence: Dict[str, Any]
    modalities: Dict[str, Any]
    fallbacks: List[str]
    failures: List[str]
    errors: List[Dict[str, Any]]
    timings_ms: Dict[str, Any]
    provenance_gaps: List[str]
    native_format: str
    native: Dict[str, Any]
    dispatch: Optional[Dict[str, Any]] = None
    model_calls: Optional[Dict[str, Any]] = None             # the request recorder's summary; None = recorder off or not applicable
    media_coverage: Optional[List[Dict[str, Any]]] = None    # the fail-closed media-root gate's per-attachment report; None = the gate did not run (MMR_MEDIA_ROOTS unset)
    reader_output: Optional[Dict[str, Any]] = None           # the reader's raw output beside the post-processed answer (needs the request recorder)
    answer_normalized: Optional[Dict[str, Any]] = None       # gold-blind extraction for an `answer_task`; the returned answer is never replaced
    schema: str = SCHEMA
    system: str = SYSTEM_LABEL

    @property
    def supported(self) -> bool:
        return self.outcome_class == ANSWERED

    def to_dict(self) -> Dict[str, Any]:
        d = {k: getattr(self, k) for k in ("schema", "system", "request_id", "ok", "backend", "dispatch", "route", "status", "outcome", "outcome_class", "answer", "abstained", "citations",
                                           "citation_issues", "evidence", "modalities", "model_calls", "media_coverage", "reader_output", "answer_normalized", "fallbacks", "failures", "errors", "timings_ms", "provenance_gaps", "native_format", "native")}
        d["supported"] = self.supported
        return d


def to_json(obj: Any) -> str:
    """Deterministic JSON (sorted keys, no whitespace variation) for hashing and comparison."""
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)


def _ids(items: Iterable[Any]) -> List[str]:
    out: List[str] = []
    for x in items:
        if x is not None and str(x).strip() and str(x) not in out:
            out.append(str(x))
    return out


def _timings(native_timings: Any, omni_timings: Optional[Dict[str, float]]) -> Dict[str, Any]:
    return {"backend": dict(native_timings) if isinstance(native_timings, dict) else {}, "omni": dict(omni_timings or {})}


# ------------------------------------------------------------------------------------------------- live backend
def _score_passes(ledger: Any, passes: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Per candidate: the score each rerank pass gave it, and which pass the backend's final ``reranker_score`` came from (matched by value).  Nothing is normalised or merged."""
    by_id: Dict[str, Dict[str, Any]] = {}
    for p in passes:
        for o in p.get("output_order") or []:      # one entry per document, as the reranker returned it
            by_id.setdefault(str(o["id"]), {"passes": {}})["passes"][p["pass"]] = {"rank_in_pass": o["rank"], "score": o["score"]}
    for r in ledger or []:
        e = by_id.get(str(r.get("candidate_id")))
        final = r.get("reranker_score")
        if e is not None:
            e["ledger_reranker_score"] = final
            e["ledger_reranker_rank"] = r.get("reranker_rank")
            e["final_score_from_pass"] = next((k for k, v in sorted(e["passes"].items(), reverse=True) if final is not None and abs(v["score"] - float(final)) < 1e-4), None)
    return by_id



def retrieval_record(tel: Dict[str, Any], recorder: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Was a corpus actually searched?  Observed signals only: an embedding call or a rerank pass seen by the recorder, or a positive retrieval time reported by the backend.  A stage ledger alone is NOT a signal
    (the controller also builds one for supplied evidence, attachments and transcripts), and a configured scope is never a signal."""
    signals: List[str] = []
    if recorder is not None:
        g = recorder["modalities"]["groups"]
        if g["embed"]["calls"]:
            signals.append(f"recorder: {g['embed']['calls']} embedding call(s)")
        if g["rerank"]["calls"]:
            signals.append(f"recorder: {g['rerank']['calls']} rerank pass(es)")
    t = tel.get("timings") or {}
    if isinstance(t, dict):
        ms = max([float(t.get(k) or 0.0) for k in ("retrieval_total_ms", "retrieval_text_ms", "retrieval_dense_ms", "retrieval_sparse_ms")] or [0.0])
        if ms > 0:
            signals.append(f"backend: retrieval time {ms:.0f} ms")
    return {"performed": bool(signals), "signals": signals}


def delivery_table(nat: Dict[str, Any], ledger: Any, recorder: Dict[str, Any]) -> Dict[str, Any]:
    """Per candidate: how far it got (retrieved -> reranked -> selected -> delivered) and in WHAT FORM it reached the reader (text: how many of its characters; native image: yes/no), with the reason for every omission
    or transformation.  Built from the backend's ledger and evidence list and the request recorder's reader call; nothing is inferred beyond them."""
    calls = [c for c in recorder["calls"] if c["role"] in ("reader", "minicpm_text")]
    last = calls[-1] if calls else None
    blocks = {b["id"]: b for b in ((last or {}).get("evidence_blocks") or []) if b.get("id")}
    media_names = {m.get("name") for m in ((last or {}).get("media") or []) if m and m.get("kind") == "image"}
    n_images_unnamed = sum(1 for m in ((last or {}).get("media") or []) if m and m.get("kind") == "image" and not m.get("name"))
    ev_by_id = {str(e.get("candidate_id")): e for e in nat.get("evidence") or [] if e.get("candidate_id")}
    adapter = next((e for e in recorder.get("events") or [] if e.get("kind") == "evidence_adapter"), None)
    windowed = {w["id"]: w for w in (adapter or {}).get("windowed", [])}
    img_note = (adapter or {}).get("image")
    rows = []
    for pos, r in enumerate(ledger or [], 1):
        cid = str(r.get("candidate_id"))
        e = ev_by_id.get(cid)
        b = blocks.get(cid)
        row: Dict[str, Any] = {"id": cid, "rank": r.get("reranker_rank") or pos, "reranker_score": r.get("reranker_score"), "first_stage_rank": r.get("rrf_rank") or r.get("first_stage_rank"),
                               "selected": bool(r.get("selected_for_context")), "delivered_text": None, "delivered_image": False, "reasons": []}
        if not row["selected"]:
            row["reasons"].append("retrieved and reranked but not selected for the reader (below the evidence limit)")
        elif last is None:
            row["reasons"].append("selected, but no reader call was recorded (retrieval only, abstention or failure)")
        elif b is None:
            row["reasons"].append("selected but its block is not in the reader's prompt")
        else:
            src = len(str((e or {}).get("text") or "")) if e else None
            row["delivered_text"] = {"delivered_chars": b["content_chars"], "source_chars": src, "fraction": round(b["content_chars"] / src, 2) if src else None, "clipped": bool(b.get("marker")), "marker": b.get("marker")}
            if cid in windowed:
                w = windowed[cid]
                head = f"the first {w['head_chars']} characters plus " if w.get("head_chars") else ""
                row["reasons"].append(f"{head}a text window starting at {w['window_start']} of {w['source_chars']} characters, {b['content_chars']} delivered in all, chosen by the question's words (evidence adapter)")
            elif b.get("marker"):
                row["reasons"].append(f"text cut to the first {b['content_chars']} of {src} characters by the packer's per-block budget ({b['marker']})")
        base = os.path.basename(str((e or {}).get("image_path") or "")) if e else ""
        if row["selected"] and last is not None and base and base in media_names:
            row["delivered_image"] = True
            row["reasons"].append("native page image sent" + (f" (chosen by the evidence adapter: {img_note['why']})" if img_note and img_note.get("chosen_page") == cid and img_note.get("changed") else "; only one image is sent per request"))
        elif row["selected"] and last is not None and base:
            row["reasons"].append("page image not sent: the reader receives one image per request" if media_names or n_images_unnamed else "page image not sent")
        rows.append(row)
    return {"rows": rows, "reader_calls": len(calls), "overflow_or_repeat_calls": max(0, len(calls) - 1), "adapter": adapter,
            "summary": {"candidates": len(rows), "selected": sum(r["selected"] for r in rows), "delivered_as_text": sum(1 for r in rows if r["delivered_text"]), "delivered_as_image": [r["id"] for r in rows if r["delivered_image"]],
                        "text_clipped": [r["id"] for r in rows if r["delivered_text"] and r["delivered_text"]["clipped"]]},
            "note": "reasons are read from the recorded reader prompt and media, not inferred; a candidate that is not selected never reached the reader"}


def relevance_floor_record(tel: Dict[str, Any], ledger: Any, passes: List[Dict[str, Any]], floor: Optional[Dict[str, Any]], outcome_class: str) -> Dict[str, Any]:
    """What the controller's relevance floor did for this request, from its telemetry plus the recorded rerank passes.  The POLICY is the controller's and is not changed or re-implemented here.

    The controller (``_relevance_floor``) applies the floor only to corpus-searching requests (never to attachments, supplied source_context or retrieval_only) and compares
    ``best = max over the reranked candidates of max(rerank_score, rerank_text_score)`` with the scope's ``min_relevance`` (or ``MMR_RELEVANCE_FLOOR``).  Both passes of a two-pass request therefore count,
    whichever is higher; the scores are not merged or normalised.  ``best_relevance`` in the telemetry is set only when the floor was evaluated.  ``floor`` = {"value", "source"} from the registry/env."""
    best = tel.get("best_relevance")
    value = (floor or {}).get("value")
    evaluated = best is not None
    ids = {str(r.get("candidate_id")) for r in (ledger or [])}
    per_pass = []
    top = None
    for p in passes or []:
        sc = [(float(o["score"]), str(o["id"])) for o in (p.get("output_order") or []) if not ids or str(o["id"]) in ids]
        if not sc:
            continue
        m = max(sc)
        per_pass.append({"pass": p["pass"], "n_scored": len(sc), "max_score": round(m[0], 6), "max_candidate": m[1], "clears_floor": (m[0] >= value) if value is not None else None})
        if top is None or m[0] > top["value"]:
            top = {"value": round(m[0], 6), "pass": p["pass"], "candidate": m[1]}
    reconciled = (abs(top["value"] - float(best)) < 1e-3) if (evaluated and top is not None) else None
    reason = tel.get("citation_verifier_status")
    below = evaluated and value is not None and float(best) < float(value)
    if not evaluated:
        decision = "not_evaluated"
    else:
        decision = "abstained_below_floor" if (below and (outcome_class == ABSTAINED or reason == "NOT_RELEVANT_TO_CORPUS")) else ("below_floor_but_not_abstained" if below else "passed")
    return {"policy": "controller._relevance_floor (unchanged): registry min_relevance or MMR_RELEVANCE_FLOOR; corpus-searching requests only",
            "score_rule": "best = max over reranked candidates of max(rerank_score, rerank_text_score); abstain when best < floor (read from the controller code, not re-implemented)",
            "floor": value, "floor_configured": value is not None, "floor_source": (floor or {}).get("source"), "evaluated": evaluated, "best_relevance_reported": best, "best_from_recorded_passes": top, "reconciles_with_recorded_passes": reconciled,
            "per_pass": per_pass, "decision": decision, "threshold_abstention": decision == "abstained_below_floor",
            "note": ("not_evaluated: no floor is configured for this corpus scope (min_relevance is unset and its modality has no default)" if (not evaluated and value is None and floor is not None) else
                     "not_evaluated = the floor did not apply (attachment, supplied source_context, retrieval_only, non-corpus route) or the reranker was not APPLIED") if not evaluated else
                    "per_pass shows which pass would clear the floor on its own; the controller counts the higher of its two scores"}


def final_ranking_record(by_candidate: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Which rerank pass supplied the score behind each candidate's final ``reranker_score`` (matched by value, from ``_score_passes``) and behind the top candidate."""
    if not by_candidate:
        return None
    counts: Dict[str, int] = {}
    top, top_rank = None, None
    for cid, e in by_candidate.items():
        k = str(e.get("final_score_from_pass")) if e.get("final_score_from_pass") is not None else "unmatched"
        counts[k] = counts.get(k, 0) + 1
        r = e.get("ledger_reranker_rank")
        if r is not None and (top_rank is None or r < top_rank):
            top, top_rank = (cid, e.get("final_score_from_pass")), r
    return {"candidates_by_pass_of_final_score": counts, "top_ranked_candidate": top[0] if top else None, "top_ranked_final_score_from_pass": top[1] if top else None,
            "mixed_passes_in_final_ranking": len([k for k in counts if k != "unmatched"]) > 1,
            "note": "scores from different passes are shown, never merged; when mixed_passes_in_final_ranking is true the controller's order combines scores whose comparability is untested"}


def abstention_cause(tel: Dict[str, Any], outcome_class: str, floor_rec: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Why a backend abstained, kept apart from every other outcome.  ``relevance_floor`` = the abstention is the threshold's (best relevance below the floor)."""
    if outcome_class != ABSTAINED:
        return None
    reason = tel.get("primary_failure_reason")
    if floor_rec and floor_rec["threshold_abstention"]:
        cause = "relevance_floor"
    elif reason == "ASR_FAILED":
        cause = "asr_failed"
    elif reason == "RETRIEVAL_EMPTY":
        cause = "retrieval_empty"
    else:
        cause = "other"
    return {"cause": cause, "primary_failure_reason": reason, "citation_verifier_status": tel.get("citation_verifier_status"), "potentially_caused_by_threshold": cause == "relevance_floor"}


def evidence_forms(recorder: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Native media that reached a model versus text derived from audio by ASR, from the recorded calls (None when nothing was recorded)."""
    if recorder is None:
        return None
    g = recorder["modalities"]["groups"]
    native = {k: g["reader"][k] for k in ("image", "audio", "video") if g["reader"][k]}
    asr = g["asr"]["calls"]
    return {"native_media_to_reader": native, "asr_calls": asr, "asr_derived_text_in_reader_input": bool(asr and (g["reader"]["calls"] or g["minicpm_text"]["calls"])),
            "answer_is_asr_transcript": bool(asr and not g["reader"]["calls"] and not g["minicpm_text"]["calls"]),
            "note": "native_media_to_reader counts media items sent with reader calls; ASR calls transcribe audio to text (a separate model call); both can occur in one request"}


def normalise_live_response(native: Dict[str, Any], dispatch: Optional[Dict[str, Any]] = None, omni_timings: Optional[Dict[str, float]] = None, native_format: str = "AgentResponse.to_dict",
                            retrieval_only: bool = False, recorder: Optional[Dict[str, Any]] = None, recorder_enabled: bool = False,
                            floor: Optional[Dict[str, Any]] = None, delivered_text: Optional[Dict[str, str]] = None, reader_raw: Optional[str] = None, query: Optional[str] = None,
                            answer_task: Optional[str] = None) -> UnifiedResponse:
    """``native`` is the live controller's output as ``AgentResponse.to_dict()`` or the ``/v1/search`` JSON body (both carry the telemetry under ``metrics`` / ``telemetry``).

    ``recorder`` is the request recorder's summary (``src.omni.recorder``); with it the modalities, the reader endpoint and the rerank passes are OBSERVED rather than unavailable.
    A ``retrieval_only`` result is a list of evidence candidates: it has no answer and no citations."""
    nat = copy.deepcopy(native)
    tel = nat.get("telemetry") or nat.get("metrics") or {}
    tel = tel if isinstance(tel, dict) else {}
    budget = tel.get('minicpm_request_budget')
    gaps: List[str] = []

    items: List[CanonicalEvidence] = []
    for e in nat.get("evidence") or []:
        try:
            items.append(CanonicalEvidence.from_candidate(e))
        except ValueError:
            gaps.append("an evidence item had no persistent candidate_id and is not listed in evidence.items")
    selected = _ids(i.candidate_id for i in items)

    ledger = tel.get("stage_ledger")
    candidate_ids = _ids(r.get("candidate_id") for r in ledger) if isinstance(ledger, list) and ledger else None
    if candidate_ids is None:
        gaps.append("candidate ids: the backend returned no stage_ledger (retrieval-only, attachment-only or abstained before ranking)")
    else:
        gaps.append("candidate ids are the candidates handed to the reranker; candidates cut before it are not reported")
    delivered = tel.get("evidence_candidate_ids")
    delivered_ids = _ids(delivered) if isinstance(delivered, list) and delivered else None
    if retrieval_only:
        delivered_ids = []                                   # no reader ran, whatever the telemetry lists as handed to it
    elif delivered_ids is None:
        gaps.append("delivered ids: the backend did not report which evidence reached the reasoner (selected ids are NOT assumed to be delivered)")
    image_ids = tel.get("context_image_candidate_ids")
    image_ids = _ids(image_ids) if isinstance(image_ids, list) and image_ids else None

    citations: List[Dict[str, Any]] = []
    for c in ([] if retrieval_only else nat.get("citations") or []):             # retrieval_only: the controller's "citations" are the selected evidence, which is not an answer's citation
        cid = c.get("candidate_id") or c.get("evidence_id")
        citations.append({"id": cid, "id_kind": "candidate_id", "delivered": (cid in delivered_ids) if (delivered_ids is not None and cid) else None, "valid": c.get("citation_valid"), "native": c})

    outcome = nat.get("outcome")
    outcome_class = _LIVE_OUTCOME.get(str(outcome), UNKNOWN)
    if retrieval_only and outcome_class == ANSWERED:
        outcome_class = RETRIEVED
    reason = tel.get("primary_failure_reason")
    failures = [str(reason)] if reason not in (None, "NONE", "SAFE_ABSTENTION") else []
    errors = [{"source": "backend", "code": str(reason), "client_fault": reason in _CLIENT_FAULTS}] if outcome_class == FAILED and reason else []
    if outcome_class == FAILED and not reason:
        errors = [{"source": "backend", "code": "FAILED_WITHOUT_REASON", "client_fault": False}]
    route = {"backend_route": tel.get("route_selected"), "backend_route_reason": tel.get("routing_reason"), "reader": tel.get("reasoner_model") or None, "corpus_scope": tel.get("corpus_scope"),
             "corpus_collection": tel.get("corpus_collection") or None, "input_modality": tel.get("input_modality"), "rerank_status": tel.get("rerank_status"),
             "citation_verifier_status": tel.get("citation_verifier_status")}
    # the controller always reports the DEFAULT corpus scope/collection, also for requests that never search (supplied evidence, attachments): keep that as "configured" and report a searched corpus only when a
    # search was observed
    retrieval = retrieval_record(tel, recorder)
    route["corpus_configured"] = {"scope": route["corpus_scope"], "collection": route["corpus_collection"], "note": "what the controller reports as the request's corpus scope; NOT evidence that it was searched"}
    if not retrieval["performed"]:
        route["corpus_scope"], route["corpus_collection"] = None, None
    route["retrieval_performed"] = retrieval["performed"]
    asr_route = route["backend_route"] == "ASR_QWEN" or str(route["reader"] or "").startswith("faster-whisper")
    if asr_route:
        # the ASR response builder labels the reader "faster-whisper ..." unconditionally; with MMR_ASR_BACKEND=minicpm the transcript comes from MiniCPM-o
        route["reader_label_trusted"] = False
        route["reader_reported_by_backend"] = route["reader"]
        route["reader"] = None
    if retrieval_only:
        route["reader"] = None
        gaps.append("retrieval_only: no reader ran and no citation was checked; the backend's own answer text is a canned sentence and is kept only in native")
    elif asr_route and recorder is None:
        gaps.append("reader: on the ASR route the backend labels the reader 'faster-whisper' unconditionally, so the label is not reported; the real endpoint is known only with the request recorder")
    elif not route["reader"]:
        gaps.append("reader: the backend named no reasoner (nothing was generated)")
    modalities = {"reported": False, "evidence_modalities": sorted({i.modality for i in items}), "images_sent_to_reader_ids": image_ids, "media_processed": tel.get("media"),
                  "note": "the live controller does not report which modalities reached the reader; images_sent_to_reader_ids exists only with context_budget_mode"}
    evidence_extra: Dict[str, Any] = {}
    if recorder is not None:
        m = recorder["modalities"]
        modalities = {"reported": True, "source": "request recorder (wrapped client objects)", "unavailable": False, "reader_called": m["reader_called"], "by_purpose": m["groups"], "note": m["note"],
                      "evidence_modalities": modalities["evidence_modalities"], "media_processed": tel.get("media"), "images_sent_to_reader_ids": image_ids}
        eps = recorder.get("reader_endpoints") or []
        route["reader_reported_by_backend"] = route.get("reader_reported_by_backend", route["reader"])
        route["reader_observed"] = eps
        route["reader"] = None if retrieval_only else (", ".join(sorted({f"{e['model'] or e['client'] + '.' + e['method']} @ {e['endpoint']}" for e in eps})) or None)
        reported = str(route["reader_reported_by_backend"] or "")
        route["reader_label_conflict"] = bool(reported and route["reader"] and reported.split(" ")[0].lower() not in route["reader"].lower())
        evidence_extra = {"rerank_passes": recorder["rerank_passes"], "rerank_score_by_candidate": _score_passes(ledger, recorder["rerank_passes"]) if recorder["rerank_passes"] else None,
                          "ids_named_in_reader_inputs": sorted({i for c in recorder["calls"] if c["role"] in ("reader", "minicpm_text") for i in (c.get("evidence_ids_in_input") or [])})}
        gaps.append("recorder coverage: " + "; ".join(recorder["coverage"]["wrapped"]) + " | not visible: " + "; ".join(recorder["coverage"]["not_visible"]))
        if recorder.get("unattributed_calls"):
            gaps.append(f"{recorder['unattributed_calls']} model call(s) were made on a thread with no request context and could not be attributed")
    else:
        gaps.append("modalities delivered: not reported by the live controller" + (" (recorder was enabled but returned nothing)" if recorder_enabled else " (request recorder is off)"))
        gaps.append("rerank passes: unavailable (request recorder is off)" if not recorder_enabled else "rerank passes: unavailable")
    floor_rec = relevance_floor_record(tel, ledger, recorder["rerank_passes"], floor, outcome_class) if recorder is not None else None
    if floor_rec is not None:
        evidence_extra["relevance_floor"] = floor_rec
        evidence_extra["final_ranking"] = final_ranking_record(evidence_extra.get("rerank_score_by_candidate"))
    cause = abstention_cause(tel, outcome_class, floor_rec) if recorder is not None else (None if outcome_class != ABSTAINED else {"cause": "unknown (recorder off)", "primary_failure_reason": reason})
    evidence_extra["abstention"] = cause
    evidence_extra["retrieval"] = {**retrieval, "configured_scope_is_not_a_search": True}
    if recorder is not None:
        evidence_extra["evidence_forms"] = evidence_forms(recorder)
        evidence_extra["delivery"] = delivery_table(nat, ledger, recorder)
        from src.omni.support import citation_support

        src_text = {str(e.get("candidate_id")): str(e.get("text") or "") for e in nat.get("evidence") or [] if e.get("candidate_id")}
        evidence_extra["citation_support"] = citation_support(None if retrieval_only else nat.get("answer"), delivered_text or {}, src_text, delivered_ids, {c["id"]: c["valid"] for c in citations if c.get("id")})
        up = [e for e in recorder.get("upstream_errors") or []]
        anomalies = recorder.get("upstream_anomalies") or []
        evidence_extra["upstream_errors_observed"] = up
        evidence_extra["upstream_anomalies_observed"] = anomalies
        evidence_extra["events"] = recorder.get("events") or []
        unrecovered_embed = [e for e in up if e["role"] == "embed" and not e["recovered"]]
        unrecovered_asr = [e for e in up if e["role"] == "asr" and not e["recovered"]]
        blocked = [x for x in (recorder.get("events") or []) if x.get("kind") == "asr_fallback_blocked"]
        if (unrecovered_embed or any(a["role"] == "embed" for a in anomalies)) and outcome_class in (ABSTAINED, RETRIEVED, ANSWERED, ANSWERED_UNSUPPORTED) and not selected:
            # the backend answered "no evidence" / an empty retrieval although its embedding call failed or returned an unusable vector: that is a service failure, not an empty result
            errors.append({"source": "recorder", "code": "UPSTREAM_EMBEDDING_FAILED_MASKED", "client_fault": False, "backend_outcome": str(outcome), "calls": unrecovered_embed or anomalies})
            failures.append("UPSTREAM_EMBEDDING_FAILED_MASKED")
            outcome_class = FAILED
        elif (unrecovered_asr or blocked) and outcome_class == ABSTAINED and not selected:
            # "no speech could be transcribed" after the ASR call raised (or after the Whisper fallback was blocked) is a failed transcription, not an empty transcript
            errors.append({"source": "recorder", "code": "UPSTREAM_ASR_FAILED_MASKED", "client_fault": False, "backend_outcome": str(outcome), "calls": unrecovered_asr, "asr_fallback_blocked": len(blocked)})
            failures.append("UPSTREAM_ASR_FAILED_MASKED")
            outcome_class = FAILED
        for e in up:
            if not (e in unrecovered_embed or e in unrecovered_asr):
                failures.append(f"UPSTREAM_{e['role'].upper()}_ERROR_{'RECOVERED' if e['recovered'] else 'UNRECOVERED'}")
        gaps.append("upstream failures: only errors raised to the wrapped client are seen; a failure swallowed below it (an HTTP retry or endpoint fallback inside a provider) or a successful-looking but wrong embedding "
                    "is not distinguishable here -- the counting proxy sees status codes and retries")
    answer_text = None if retrieval_only else nat.get("answer")
    reader_output = None
    if recorder is not None and not retrieval_only:
        reader_output = {"raw": reader_raw, "raw_available": reader_raw is not None, "post_processed": answer_text, "differs": (reader_raw.strip() != (answer_text or "").strip()) if (reader_raw is not None and answer_text is not None) else None,
                         "reader_calls": sum(1 for c in recorder["calls"] if c["role"] in ("reader", "minicpm_text")), "source": "request recorder (last reader call), with the prompt's evidence labels shown as their IDs; the controller strips scratch work and evaluates <calc> before returning the answer"}
    answer_normalized = None
    if answer_text and answer_task:
        from src.omni.answer_norm import normalize_answer

        n = normalize_answer(answer_task, query or "", answer_text)
        answer_normalized = {"task": answer_task, "text": n["text"], "rule": n["rule"], "changed": n["changed"], "note": "gold-blind extraction from the question and the answer only; the returned answer is not replaced"}
    elif answer_text:
        answer_normalized = {"task": None, "note": "no answer_task given: no extraction is applied"}
    status = nat.get("status")
    return UnifiedResponse(
        backend="live", request_id=nat.get("request_id") or nat.get("agent_run_id") or tel.get("request_id"), ok=outcome_class in (ANSWERED, ABSTAINED, ANSWERED_UNSUPPORTED, RETRIEVED), outcome_class=outcome_class,
        status=str(status) if status is not None else None, outcome=str(outcome) if outcome is not None else None, answer=None if retrieval_only else nat.get("answer"), abstained=outcome_class == ABSTAINED,
        route=route, citations=citations, citation_issues={"verifier_status": tel.get("citation_verifier_status"), **({"note": "retrieval_only: selected_ids are evidence candidates; there is no answer and no citation"} if retrieval_only else {})},
        evidence={"candidate_ids": candidate_ids, "candidate_granularity": "page/segment (reranker input)", "selected_ids": selected, "delivered_ids": delivered_ids, "items": [i.to_dict() for i in items], **evidence_extra},
        modalities=modalities, fallbacks=[str(f) for f in (tel.get("fallbacks") or [])], failures=failures, errors=errors, timings_ms=_timings(tel.get("timings") or nat.get("timings_ms"), omni_timings),
        provenance_gaps=gaps, native_format=native_format, native=nat, dispatch=dispatch,
        model_calls=({**(recorder or {}), 'minicpm_provider_calls':budget['attempted'],
                      'minicpm_calls_scope':'budgeted_minicpm_client_attempts', 'minicpm_stage_budget':budget,
                      'generation_model_posts':model_post_summary(budget)}
                     if budget is not None and (budget['planned'] or budget.get('model_posts')) else recorder), reader_output=reader_output, answer_normalized=answer_normalized)


# ------------------------------------------------------------------------------------------------- lecture backend
def normalise_lecture_response(native: Dict[str, Any], dispatch: Optional[Dict[str, Any]] = None, omni_timings: Optional[Dict[str, float]] = None) -> UnifiedResponse:
    """``native`` is the dict ``LectureService.ask`` returns (what ``POST /v1/lecture/ask`` serves)."""
    nat = copy.deepcopy(native)
    ev = nat.get("evidence") or {}
    dev = nat.get("delivered_evidence") or {}
    gaps = ["candidate ids: the retrieval pool before moment assembly is not in the lecture response; selected ids are the assembled moments and the frames considered",
            "unit text, asset ids, licence keys and ACL scope are not in the lecture response; items carry only what it names"]
    moments = ev.get("moments") or []
    moment_ids = _ids(m.get("moment_id") for m in moments)
    sent_units = _ids(dev.get("units") or [])
    frames_delivered = _ids((f.get("unit_id") if isinstance(f, dict) else f) for f in (dev.get("frames") or []))
    delivered_ids = _ids(list(sent_units) + frames_delivered + (list(dev.get("moments") or []) if dev.get("reader") == "native_av" else []))
    delivered_set = set(delivered_ids)

    items: List[CanonicalEvidence] = []
    seen = set()
    for m in moments:
        for u in m.get("units_sent") or []:
            if u["unit_id"] not in seen:
                seen.add(u["unit_id"])
                items.append(_response_unit(u, m.get("moment_id"), u["unit_id"] in delivered_set))
    for f in ev.get("frames_considered") or []:
        if f["unit_id"] not in seen:
            seen.add(f["unit_id"])
            items.append(_response_unit({"unit_id": f["unit_id"], "kind": Kind.KEYFRAME.value, "t0": f.get("t"), "t1": f.get("t")}, f.get("moment"), f["unit_id"] in delivered_set))
    frames_considered = _ids(f["unit_id"] for f in ev.get("frames_considered") or [])
    selected = _ids(moment_ids + frames_considered)

    citations = [{"id": c.get("moment_id"), "id_kind": "moment_id", "delivered": c.get("delivered"), "valid": None, "native": c} for c in nat.get("citations") or []]
    outcome = nat.get("outcome")
    outcome_class = _LECTURE_OUTCOME.get(str(outcome), UNKNOWN)
    r = nat.get("route") or {}
    mod = nat.get("modalities") or {}
    modalities = {"reported": bool(mod), "delivered": mod.get("delivered"), "retrieved_but_not_sent": mod.get("retrieved_but_not_sent"), "missing": mod.get("missing"),
                  "user_image": ev.get("user_image")}
    if not mod:
        gaps.append("modalities delivered: absent from the lecture response")
    failures = [str(f) for f in nat.get("failures") or []]
    errors = [{"source": "backend", "code": "RECORDED_FAILURE", "message": f, "client_fault": False} for f in failures]
    status = nat.get("status")
    return UnifiedResponse(
        backend="lecture", request_id=nat.get("request_id"), ok=outcome_class in (ANSWERED, ABSTAINED, ANSWERED_UNSUPPORTED), outcome_class=outcome_class, status=str(status) if status is not None else None,
        outcome=str(outcome) if outcome is not None else None, answer=nat.get("answer"), abstained=bool(nat.get("abstained")),
        route={"backend_route": r.get("retrieval"), "reader": r.get("reader"), "reader_model": r.get("selected_model"), "reader_mode": r.get("mode"), "av_policy": r.get("av_policy")},
        citations=citations,
        citation_issues={"invalid": nat.get("invalid_citations") or [], "uncited_sentences": nat.get("uncited_sentences") or [], "repaired_unverified": nat.get("repaired_citations_unverified") or [],
                         "claim_status_counts": nat.get("claim_status_counts") or {}, "factual_correctness": nat.get("factual_correctness")},
        evidence={"candidate_ids": None, "candidate_granularity": "moment + frame", "selected_ids": selected, "delivered_ids": delivered_ids, "items": [i.to_dict() for i in items]},
        modalities=modalities, fallbacks=[str(f) for f in nat.get("fallbacks") or []], failures=failures, errors=errors, timings_ms=_timings(nat.get("timings_ms"), omni_timings),
        provenance_gaps=gaps, native_format="LectureService.ask", native=nat, dispatch=dispatch)
