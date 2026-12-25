"""Two retrieval channels behind one small interface (M4): documents from the live retrieval backend, lecture moments from the lecture backend.

A channel RETRIEVES; it never answers.  ``DocumentChannel`` runs the live controller in its existing ``retrieval_only`` mode and returns the evidence list it selected (page text, page image path, source id, page
number, reranker score and rank).  ``LectureChannel`` embeds the question once and calls ``MomentRetriever.search`` of the lecture service (dense text + BM25 + dense image, the lecture backend's own moment
assembly, its relevance floor, its ACL principal and its reviewed exclusions), then returns one candidate per assembled moment.  A lecture answer (``LectureService.ask``) is never used as retrieval output.

Both return ``ChannelCandidate`` objects built on the existing canonical evidence (``CanonicalEvidence``), so identity, page/time locators, text shadow and provenance have one representation.  Each candidate keeps
its channel-native rank and its channel-native scores under their own names; scores of different channels are never compared or merged (they come from different models on different scales): fusion uses ranks only.

Failure is data: a channel that is not configured, not authorised, empty, times out or fails returns ``status`` and an explicit ``error``; it never raises into the caller and never fabricates a candidate.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

from src.gateway.canonical_evidence import CanonicalEvidence

OK, EMPTY, DENIED, UNAVAILABLE, TIMEOUT, ERROR = "ok", "empty", "denied", "unavailable", "timeout", "error"
UNSUPPORTED = "unsupported_query"          # M5-B: none of the request's inputs is a modality this channel retrieves with; it was not run (recorded, never silently skipped)
STATUSES = (OK, EMPTY, DENIED, UNAVAILABLE, TIMEOUT, ERROR, UNSUPPORTED)
DOCUMENT, LECTURE = "document", "lecture"
ACTIVE_ORIGIN = "original"          # retrieved material is the source's own; only a model's reading of it is "model_derived" (src.omni.manifest)


@dataclass
class ChannelCandidate:
    """One retrieved item of one channel, before any fusion."""

    channel: str
    backend: str
    native_rank: int                                     # 1-based rank inside this channel, as the channel's own ranker ordered it
    native_scores: Dict[str, float]                      # named, channel-specific, never compared across channels
    evidence: CanonicalEvidence
    native_modality: str                                 # what the item natively is: pdf_page | image_page | audio_video_segment | text
    text_shadow: Optional[str]                           # text derived from the native item (OCR / extracted text / transcript); None when the item has none
    text_shadow_kind: Optional[str]
    source_id: Optional[str]
    locator: Dict[str, Any]                              # {"page": n} or {"moment_id", "lecture_id", "t0", "t1"}
    acl_scope: Optional[str] = None
    license_keys: List[str] = field(default_factory=list)
    license_status: str = "recorded"                     # recorded | not_recorded_by_backend
    origin: str = ACTIVE_ORIGIN
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def candidate_id(self) -> str:
        return self.evidence.candidate_id

    def to_dict(self, with_text: bool = True) -> Dict[str, Any]:
        d = {"channel": self.channel, "backend": self.backend, "candidate_id": self.candidate_id, "native_rank": self.native_rank, "native_scores": dict(self.native_scores), "native_modality": self.native_modality,
             "text_shadow_kind": self.text_shadow_kind, "text_shadow_chars": len(self.text_shadow or ""), "source_id": self.source_id, "locator": dict(self.locator), "acl_scope": self.acl_scope,
             "license_keys": list(self.license_keys), "license_status": self.license_status, "origin": self.origin}
        if with_text:
            d["text_shadow"] = self.text_shadow
        return d


@dataclass
class ChannelResult:
    channel: str
    backend: str
    status: str
    candidates: List[ChannelCandidate] = field(default_factory=list)
    error: Optional[Dict[str, Any]] = None
    searched: Dict[str, Any] = field(default_factory=dict)         # what was actually searched (scope / lectures), never what was merely configured
    calls: Dict[str, int] = field(default_factory=dict)             # model/service calls this channel made, by purpose
    latency_ms: float = 0.0
    quota: Optional[int] = None
    truncated_by_quota: int = 0
    notes: List[str] = field(default_factory=list)
    detail: Dict[str, Any] = field(default_factory=dict)            # channel-native extras kept for the record (recorder summary, caveats, ...)

    def to_dict(self, with_text: bool = False) -> Dict[str, Any]:
        return {"channel": self.channel, "backend": self.backend, "status": self.status, "error": self.error, "searched": self.searched, "calls": dict(self.calls), "latency_ms": round(self.latency_ms, 1),
                "quota": self.quota, "returned": len(self.candidates), "truncated_by_quota": self.truncated_by_quota, "notes": list(self.notes),
                "candidates": [c.to_dict(with_text) for c in self.candidates]}


def _fail(channel: str, backend: str, status: str, code: str, message: str, t0: float, **kw: Any) -> ChannelResult:
    return ChannelResult(channel, backend, status, error={"code": code, "message": str(message)[:400]}, latency_ms=(time.perf_counter() - t0) * 1000.0, **kw)


# ------------------------------------------------------------------------------------------------- documents (live retrieval backend)
class DocumentChannel:
    """Documents from the live retrieval backend.

    ``run_retrieval(query, corpus_scope, deadline_s, request_id, options) -> dict`` returns the controller's ``AgentResponse.to_dict()`` of a ``retrieval_only`` request (production wires the app's
    ``LiveExecutor``; tests inject a fake).  ``allowed_scopes`` is the ACL of this channel: a scope not listed is refused before anything is called.
    """

    name, backend = DOCUMENT, "live"
    accepts = frozenset({"text", "image"})                         # M5-B: an attached image is forwarded to the live backend's retrieval_only request; audio/video are not used by this channel (recorded, not dropped silently)
    accepts_bundle = True

    def __init__(self, run_retrieval: Callable[..., Any], allowed_scopes: Sequence[str], default_options: Optional[Dict[str, Any]] = None):
        self._run = run_retrieval
        self.allowed_scopes = tuple(allowed_scopes)
        self.default_options = dict(default_options or {})

    def search(self, query: str, spec: Dict[str, Any], quota: int, deadline_s: float, request_id: str, bundle: Any = None) -> ChannelResult:
        t0 = time.perf_counter()
        attachments = None
        if bundle is not None:
            query = getattr(bundle, "text_for_text_channels", None) or bundle.effective_text or query                  # a spoken question retrieves through its transcript; M5-D: plus the recorded model-derived text of the user's attachment
            if "image" in bundle.inputs.assets:
                attachments = {"image": bundle.inputs.assets["image"].path}
        scope = spec.get("corpus_scope")
        if not scope:
            return _fail(self.name, self.backend, DENIED, "DOCUMENT_SCOPE_REQUIRED", "the document channel needs an explicit corpus_scope; nothing is searched by default", t0)
        if scope not in self.allowed_scopes:
            return _fail(self.name, self.backend, DENIED, "DOCUMENT_SCOPE_NOT_AUTHORIZED", f"corpus scope {scope!r} is not authorised on this app", t0, searched={"corpus_scope": scope, "searched": False})
        opts = {**self.default_options, "retrieval_k": max(quota * 4, 12), "max_evidence_segments": quota}
        try:
            got = self._run(query, scope, deadline_s, request_id, opts, attachments=attachments) if attachments else self._run(query, scope, deadline_s, request_id, opts)
        except TimeoutError as exc:
            return _fail(self.name, self.backend, TIMEOUT, "DOCUMENT_TIMEOUT", exc, t0, searched={"corpus_scope": scope})
        except Exception as exc:                                              # a typed backend error is a channel failure, not a request failure
            return _fail(self.name, self.backend, ERROR, getattr(exc, "error_code", None) or type(exc).__name__, exc, t0, searched={"corpus_scope": scope})
        native, recorder = (got.native, got.recorder) if hasattr(got, "native") else (got, None)
        res = self.from_native(native, scope, quota)
        res.latency_ms = (time.perf_counter() - t0) * 1000.0
        if recorder is not None:
            g = recorder["modalities"]["groups"]
            res.calls = {"embedding": g["embed"]["calls"], "reranker": g["rerank"]["calls"]}
            res.detail["recorder"] = {"rerank_passes": len(recorder.get("rerank_passes") or []), "reader_called": recorder["modalities"].get("reader_called")}
        return res

    @staticmethod
    def from_native(native: Dict[str, Any], scope: str, quota: int) -> ChannelResult:
        """The controller's retrieval-only result as ranked candidates.  The order of ``evidence`` is the controller's own final order; its reranker score (when present) stays a native score."""
        if str(native.get("outcome")) == "FAILED":
            tel = native.get("telemetry") or native.get("metrics") or {}
            return ChannelResult(DOCUMENT, "live", ERROR, error={"code": str(tel.get("primary_failure_reason") or "FAILED"), "message": "the live retrieval backend finished with outcome FAILED"}, searched={"corpus_scope": scope})
        out: List[ChannelCandidate] = []
        for pos, e in enumerate(native.get("evidence") or [], 1):
            try:
                ev = CanonicalEvidence.from_candidate(e, fallback_rank=pos)
            except ValueError:                                                  # no persistent identity: cannot be cited, so it is not a candidate
                continue
            native_modality = {"PDF_PAGE": "document_page", "IMAGE": "image_page"}.get(ev.modality, ev.modality.lower())
            scores = {k: v for k, v in (("reranker_score", ev.reranker_score), ("dense_score", ev.dense_score), ("sparse_score", ev.sparse_score)) if v is not None}
            out.append(ChannelCandidate(DOCUMENT, "live", pos, scores, ev, native_modality, ev.text or None, "extracted_text" if ev.text else None, ev.source_document_id,
                                        {"page": ev.page_number, "source_document_id": ev.source_document_id}, acl_scope=f"corpus:{scope}", license_keys=[], license_status="not_recorded_by_backend",
                                        extra={"image_path": ev.image_path, "first_stage_rank": ev.first_stage_rank}))
        over = max(0, len(out) - quota)
        out = out[:quota]
        return ChannelResult(DOCUMENT, "live", OK if out else EMPTY, out, searched={"corpus_scope": scope, "searched": True}, quota=quota, truncated_by_quota=over,
                             notes=[] if out else ["the live backend returned no evidence for this scope"])


# ------------------------------------------------------------------------------------------------- lecture moments (lecture backend)
class LectureChannel:
    """Lecture moments from the lecture backend's retriever.  ``service`` is a ``LectureService`` (or anything with ``retriever``, ``principal``, ``lecture_ids``, ``provider``, ``index``); nothing in it is
    modified.  The principal, the cleared-lecture list and the reviewed exclusions are the service's own: a lecture that is not served is DENIED here, not searched.
    """

    name, backend = LECTURE, "lecture"
    accepts = frozenset({"text"})                                  # text (typed or transcribed) only; other query modalities are recorded as not used by this channel
    accepts_bundle = False

    def __init__(self, service_provider: Callable[[], Any], embed_query: Optional[Callable[[Any, str], Any]] = None):
        self._service = service_provider
        self._embed = embed_query or self._default_embed

    @staticmethod
    def _default_embed(service: Any, query: str) -> Any:
        import numpy as np

        from src.lectures.http_service import QUERY_INSTRUCTION          # the service's own instruction (a lecture test asserts it equals the benchmark's)

        return np.asarray(service.provider.embed_text([query], instruction=QUERY_INSTRUCTION).vectors[0], dtype=np.float64)

    def search(self, query: str, spec: Dict[str, Any], quota: int, deadline_s: float, request_id: str) -> ChannelResult:
        t0 = time.perf_counter()
        service = self._service()
        if service is None:
            return _fail(self.name, self.backend, UNAVAILABLE, "LECTURE_UNAVAILABLE", "the lecture service is not available on this app", t0)
        asked = list(spec.get("lectures") or [])
        served = list(service.lecture_ids)
        use = [l for l in (asked or served) if l in served]
        denied = [l for l in asked if l not in served]
        if not use:
            return _fail(self.name, self.backend, DENIED, "LECTURE_NOT_SERVED", f"none of the requested lectures is served (served: {served})", t0, searched={"lectures": [], "requested": asked, "searched": False})
        try:
            qvec = self._embed(service, query)
            rr = service.retriever.search(query, qvec, service.principal, use)
        except TimeoutError as exc:
            return _fail(self.name, self.backend, TIMEOUT, "LECTURE_TIMEOUT", exc, t0, searched={"lectures": use}, calls={"embedding": 1})
        except Exception as exc:
            return _fail(self.name, self.backend, ERROR, getattr(exc, "error_code", None) or type(exc).__name__, exc, t0, searched={"lectures": use}, calls={"embedding": 1})
        res = self.from_retrieval(rr, service, quota)
        res.searched = {"lectures": use, "requested": asked, "searched": True}
        if denied:
            res.notes.append(f"requested lectures not served and not searched: {denied}")
        res.calls = {"embedding": 1}
        res.latency_ms = (time.perf_counter() - t0) * 1000.0
        return res

    @staticmethod
    def from_retrieval(rr: Any, service: Any, quota: int) -> ChannelResult:
        """One candidate per assembled moment, in the retriever's own moment order (its moment score).  Native scores: the moment score and the best relevance of its seed units (each normalised inside the
        lecture index: not comparable with any other channel's scores).  The text shadow is the moment's speech and notes text (original, not model-derived)."""
        cands: List[ChannelCandidate] = []
        rel = {c.unit_id: c.relevance for c in rr.candidates}
        units = service.index.units
        for pos, m in enumerate(rr.evidence, 1):
            texts, licences, assets, kinds, acls = [], set(), [], set(), set()
            for u in m["units"]:
                full = units.get(u["unit_id"])
                kinds.add(u["kind"])
                if u["kind"] != "keyframe":
                    t = (full.text if full is not None and full.text else u.get("text")) or ""
                    if t.strip():
                        texts.append(t.strip())
                licences.update(u.get("license_keys") or [])
                if full is not None and full.acl_scope:
                    acls.add(full.acl_scope)
                assets += [a["asset_id"] for a in u.get("assets") or [] if a.get("role") in ("video", "audio")]
            t0, t1 = m["t0"], m["t1"]
            lecture = m["lecture_id"]
            video = next((a for a in assets), None)
            ev = CanonicalEvidence.from_candidate({
                "candidate_id": m["moment_id"], "source_id": lecture, "modality": "AUDIO_VIDEO_SEGMENT", "text": " ".join(texts) or None, "start_ms": int(round(t0 * 1000)) if t0 is not None else None,
                "end_ms": int(round(t1 * 1000)) if t1 is not None else None, "retrieval_tracks": ["lecture_moment"],
                "metadata": {"lecture_id": lecture, "video_asset_id": video, "acl_scope": sorted(acls), "kinds": sorted(kinds), "units": [u["unit_id"] for u in m["units"]], "standalone": bool(m.get("standalone")), "completeness": m.get("completeness")}})
            seed_rel = max([rel.get(u["unit_id"], 0.0) for u in m["units"]] or [0.0])
            cands.append(ChannelCandidate(LECTURE, "lecture", pos, {"moment_score": float(m["score"]), "seed_relevance": float(seed_rel)}, ev,
                                          "notes_section" if m.get("standalone") else "audio_video_segment", " ".join(texts) or None, "speech_transcript" if texts else None, lecture,
                                          {"moment_id": m["moment_id"], "lecture_id": lecture, "t0": t0, "t1": t1, "standalone": bool(m.get("standalone")), "units": [u["unit_id"] for u in m["units"]]},          # M6: the units a moment is made of are in the trace
                                          acl_scope=",".join(sorted(acls)) or None, license_keys=sorted(licences),
                                          extra={"units": [u["unit_id"] for u in m["units"]], "kinds": sorted(kinds), "channels_used": list(rr.channels_used), "moment": m}))
        over = max(0, len(cands) - quota)
        cands = cands[:quota]
        return ChannelResult(LECTURE, "lecture", OK if cands else EMPTY, cands, quota=quota, truncated_by_quota=over,
                             notes=[] if cands else ["the lecture backend returned no moment above its relevance floor"], detail={"caveats": list(rr.caveats)})
