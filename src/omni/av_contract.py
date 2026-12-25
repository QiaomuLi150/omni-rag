"""Generic audio/video evidence contract (M5-A): what ONE ingested non-lecture recording looks like as canonical evidence, with no lecture concepts in it.

Three records, all plain data (JSON round-trippable), kept in the corpus catalogue beside the vector index:

``AVAsset``    one media file: stable content-derived id (``av:<sha256[:16]>``: the same bytes are the same asset wherever they sit), where it came from (``source``), what it is (kind audio | video, duration,
               which streams it has), and WHO MAY USE IT (``AccessRecord``: ACL scope, licence key, rights status, basis).  The asset record is the single authority for access: a segment, a text shadow, a
               keyframe or a model observation derived from it has no access rule of its own, it inherits the asset's CURRENT record every time it is used (``effective_access``).
``AVSegment``  one time window of an asset and everything derived from it: native media reference (asset + span), keyframes with their own times and hashes, text shadows, embedding references and the lineage of
               each derived thing.  ``previous_id`` / ``next_id`` keep the temporal order of the windows of one asset.  Segments are the retrievable evidence units (``to_candidate`` gives the dict the existing
               ``CanonicalEvidence.from_candidate`` reads, so identity, time and modality have one representation across the system).
``TextShadow`` text that stands for a span of the media: ``original`` (a caption track, the asset's own title, a curator's description: somebody's words) or ``model_derived`` (an ASR transcript, a model's
               description: a model's reading, with its producer).  A shadow says which asset it came from; it never carries its own licence.

Rights.  ``rights_status`` is one of ``cleared`` (a person recorded that the licence permits the use), ``declared_research_use`` (the operator declares internal, non-redistributed research use under the
dataset's terms; the terms themselves were NOT audited by this system), ``needs_review`` and ``not_cleared`` (both block every use).  Nothing in this module infers a status from a file or a model.

Pure functions and dataclasses: no model, no network, no Qdrant.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

SCHEMA = "omni.av_evidence/v1"
ORIGINAL, MODEL_DERIVED = "original", "model_derived"
VIDEO_SEGMENT, AUDIO_SEGMENT = "video_segment", "audio_segment"
AUDIO_VIDEO_SEGMENT = "audio_video_segment"             # a video window whose asset also has an audio stream: the observer can read both together
SHADOW_KINDS = {"caption_track": ORIGINAL, "asset_title": ORIGINAL, "curator_description": ORIGINAL, "asr_transcript": MODEL_DERIVED, "model_description": MODEL_DERIVED}
RIGHTS = ("cleared", "declared_research_use", "needs_review", "not_cleared")
USABLE_RIGHTS = ("cleared", "declared_research_use")    # may be retrieved and read by the project's own models for internal research
EXPORT_RIGHTS = ("cleared",)                            # may leave the machine (still subject to the licence's own conditions)
PURPOSES = ("retrieval", "model_processing", "fetch", "export")
NAMESPACE = uuid.UUID("5d0f6f66-6b0a-4c5a-9a34-0f8a6d0e5a11")

# licence keys this module understands; a key outside the table is refused at registration (an unknown licence cannot be reasoned about)
LICENCES: Dict[str, Dict[str, Any]] = {
    "OWNED": {"name": "Owned by the operator (generated or recorded by the operator)", "redistribution": True, "noncommercial_only": False},
    "CC0-1.0": {"name": "Creative Commons Zero 1.0", "redistribution": True, "noncommercial_only": False},
    "CC-BY-4.0": {"name": "Creative Commons Attribution 4.0", "redistribution": True, "noncommercial_only": False},
    "CC-BY-3.0": {"name": "Creative Commons Attribution 3.0 Unported", "redistribution": True, "noncommercial_only": False},
    "CC-BY-NC-SA-4.0": {"name": "Creative Commons Attribution-NonCommercial-ShareAlike 4.0", "redistribution": True, "noncommercial_only": True},
    "DATASET-TERMS-RESEARCH": {"name": "the benchmark dataset's own terms: research use, no redistribution (clips of third-party video/audio)", "redistribution": False, "noncommercial_only": True},
}


class AVContractError(ValueError):
    """The record violates the contract; the message names the field."""


class AVAccessError(PermissionError):
    """An access decision that refuses a use.  ``code`` is stable; ``status`` is the HTTP status a route should give it."""

    def __init__(self, code: str, message: str, status: int = 403, details: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.code, self.message, self.status, self.details = code, message, status, dict(details or {})

    def to_dict(self) -> Dict[str, Any]:
        return {"code": self.code, "message": self.message, "status": self.status, "details": self.details}


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def asset_id_for(sha256: str) -> str:
    return "av:" + sha256[:16]


def segment_id_for(asset_id: str, t0: float, t1: float) -> str:
    """Deterministic from the asset and the window: re-ingesting the same file with the same windows gives the same ids (an upsert, not a duplicate)."""
    return f"{asset_id}@{int(round(t0 * 1000)):08d}-{int(round(t1 * 1000)):08d}"


def point_uuid(segment_id: str) -> str:
    return str(uuid.uuid5(NAMESPACE, segment_id))


@dataclass
class AccessRecord:
    acl_scope: str                                     # e.g. "corpus:m5a_second"; a principal must hold exactly this scope
    licence_key: str
    rights_status: str
    basis: str                                         # who/what established the status, in words (never empty)
    attribution: str = ""
    recorded_by: str = ""
    rights_source: str = ""                            # where the rights information comes from (a file, a row, a URL): what a reviewer can re-check
    restrictions: str = ""                             # the use the rights were established for, in words
    allowed_uses: Optional[List[str]] = None           # None: whatever status and licence allow; a list: ONLY these purposes (e.g. no "export"), whatever the licence says

    def validate(self) -> List[str]:
        p = []
        if self.allowed_uses is not None and not set(self.allowed_uses) <= set(PURPOSES):
            p.append(f"allowed_uses must be a subset of {PURPOSES}")
        if not self.acl_scope or not self.acl_scope.strip():
            p.append("acl_scope is required")
        if self.licence_key not in LICENCES:
            p.append(f"unknown licence key {self.licence_key!r}")
        if self.rights_status not in RIGHTS:
            p.append(f"rights_status must be one of {RIGHTS}")
        if not (self.basis or "").strip():
            p.append("basis is required: say who or what established the rights status")
        return p


@dataclass
class TextShadow:
    shadow_id: str
    kind: str                                          # SHADOW_KINDS
    text: str
    t0: Optional[float] = None                         # None: the whole asset
    t1: Optional[float] = None
    producer: Optional[str] = None                     # model or person that produced it (required for model_derived)
    derived_from: List[str] = field(default_factory=list)       # asset ids (and, for a model's description, the keyframe ids it looked at)
    params: Dict[str, Any] = field(default_factory=dict)

    @property
    def origin(self) -> str:
        return SHADOW_KINDS.get(self.kind, MODEL_DERIVED)

    def validate(self) -> List[str]:
        p = []
        if self.kind not in SHADOW_KINDS:
            p.append(f"{self.shadow_id}: unknown shadow kind {self.kind!r}")
        if not (self.text or "").strip():
            p.append(f"{self.shadow_id}: empty text")
        if self.origin == MODEL_DERIVED and not self.producer:
            p.append(f"{self.shadow_id}: a model-derived shadow must name its producer")
        if not self.derived_from:
            p.append(f"{self.shadow_id}: derived_from must name the asset")
        if (self.t0 is None) != (self.t1 is None) or (self.t0 is not None and self.t1 < self.t0):
            p.append(f"{self.shadow_id}: bad time span")
        return p

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["origin"] = self.origin
        return d


@dataclass
class Keyframe:
    frame_id: str
    t: float                                           # seconds on the ASSET clock
    path: str
    sha256: str
    width: int = 0
    height: int = 0


@dataclass
class EmbeddingRef:
    space: str                                         # vector name: dense_multimodal | audio_native
    model: str
    dim: int
    input: str                                         # what was embedded: "keyframes+text_shadows" | "audio_waveform" | "text_shadows"
    collection: str
    point_id: str


@dataclass
class AVAsset:
    asset_id: str
    corpus: str
    kind: str                                          # "video" | "audio"
    path: str                                          # server path; never put in a response (file name only)
    sha256: str
    bytes: int
    duration_s: float
    has_video: bool
    has_audio: bool
    access: AccessRecord
    source: Dict[str, Any] = field(default_factory=dict)         # dataset, original name/url, retrieval note: where the file came from
    shadows: List[TextShadow] = field(default_factory=list)      # whole-asset and timed shadows as supplied/derived at ingestion
    streams: Dict[str, Any] = field(default_factory=dict)

    def validate(self) -> List[str]:
        p = list(self.access.validate())
        if self.kind not in ("video", "audio"):
            p.append("kind must be video or audio")
        if not (self.has_video or self.has_audio):
            p.append("an asset needs at least one of video / audio")
        if self.kind == "video" and not self.has_video:
            p.append("a video asset has no video stream")
        if self.kind == "audio" and self.has_video:
            p.append("an audio asset must not have a video stream")
        if self.asset_id != asset_id_for(self.sha256):
            p.append("asset_id is not derived from the content hash")
        if self.duration_s <= 0:
            p.append("duration_s must be positive")
        for s in self.shadows:
            p += s.validate()
        return p

    def to_dict(self, with_path: bool = False) -> Dict[str, Any]:
        d = asdict(self)
        d["shadows"] = [s.to_dict() for s in self.shadows]
        if not with_path:
            d["path"] = Path(self.path).name
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "AVAsset":
        d = dict(d)
        d["access"] = AccessRecord(**d["access"])
        d["shadows"] = [TextShadow(**{k: v for k, v in s.items() if k != "origin"}) for s in d.get("shadows", [])]
        return cls(**d)


@dataclass
class AVSegment:
    segment_id: str
    asset_id: str
    corpus: str
    index: int
    kind: str                                          # VIDEO_SEGMENT | AUDIO_SEGMENT | AUDIO_VIDEO_SEGMENT
    t0: float
    t1: float
    has_audio: bool
    has_video: bool
    previous_id: Optional[str] = None
    next_id: Optional[str] = None
    keyframes: List[Keyframe] = field(default_factory=list)
    shadows: List[TextShadow] = field(default_factory=list)       # shadows overlapping this window (clipped references, text is the shadow's own)
    embeddings: List[EmbeddingRef] = field(default_factory=list)
    lineage: List[Dict[str, Any]] = field(default_factory=list)   # [{"step", "tool", "from", "params"}]: how each derived thing was produced
    source_bound_only: bool = False                               # an authorized exact-source interval may be readable without a retrieval vector

    @property
    def span(self) -> List[float]:
        return [self.t0, self.t1]

    @property
    def text(self) -> str:
        return " ".join(s.text for s in self.shadows).strip()

    def validate(self) -> List[str]:
        p = []
        if self.segment_id != segment_id_for(self.asset_id, self.t0, self.t1):
            p.append(f"{self.segment_id}: id does not match asset and span")
        if not (self.t1 > self.t0 >= 0):
            p.append(f"{self.segment_id}: bad span")
        if self.kind not in (VIDEO_SEGMENT, AUDIO_SEGMENT, AUDIO_VIDEO_SEGMENT):
            p.append(f"{self.segment_id}: bad kind")
        if self.kind in (VIDEO_SEGMENT, AUDIO_VIDEO_SEGMENT) and not self.keyframes:
            p.append(f"{self.segment_id}: a video window needs at least one keyframe")
        for k in self.keyframes:
            if not (self.t0 - 1e-6 <= k.t <= self.t1 + 1e-6):
                p.append(f"{self.segment_id}: keyframe {k.frame_id} at {k.t} lies outside the window")
        for s in self.shadows:
            p += s.validate()
            if s.t0 is not None and (s.t1 < self.t0 or s.t0 > self.t1):
                p.append(f"{self.segment_id}: shadow {s.shadow_id} does not overlap the window")
        if not self.embeddings and not self.source_bound_only:
            p.append(f"{self.segment_id}: no embedding reference (the segment would not be searchable)")
        if self.source_bound_only and self.embeddings:
            p.append(f"{self.segment_id}: a source-bound-only segment must not carry retrieval embeddings")
        return p

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["shadows"] = [s.to_dict() for s in self.shadows]
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "AVSegment":
        d = dict(d)
        d["keyframes"] = [Keyframe(**k) for k in d.get("keyframes", [])]
        d["shadows"] = [TextShadow(**{k: v for k, v in s.items() if k != "origin"}) for s in d.get("shadows", [])]
        d["embeddings"] = [EmbeddingRef(**e) for e in d.get("embeddings", [])]
        return cls(**d)

    def to_candidate(self, asset: AVAsset) -> Dict[str, Any]:
        """The dict ``CanonicalEvidence.from_candidate`` reads.  Paths are server-side facts used by the media store, never shown in a response."""
        original = " ".join(s.text for s in self.shadows if s.origin == ORIGINAL).strip()
        return {"candidate_id": self.segment_id, "source_id": asset.asset_id, "asset_id": asset.asset_id,
                "modality": "VIDEO_SEGMENT" if self.has_video else "AUDIO", "text": original or None,
                "start_ms": int(round(self.t0 * 1000)), "end_ms": int(round(self.t1 * 1000)),
                "video_path": asset.path if self.has_video else None, "audio_path": asset.path if (self.has_audio and not self.has_video) else None,
                "frame_paths": [k.path for k in self.keyframes], "retrieval_tracks": ["av_segment"],
                "metadata": {"corpus": self.corpus, "asset_sha256": asset.sha256, "acl_scope": asset.access.acl_scope, "licence_key": asset.access.licence_key,
                             "rights_status": asset.access.rights_status, "segment_index": self.index, "native_kind": self.kind,
                             "source_bound_only": self.source_bound_only}}


def effective_access(asset: AVAsset, principal: Any, purpose: str) -> Dict[str, Any]:
    """THE access decision for anything derived from ``asset`` (segment, shadow, keyframe, observation, clip, fetched media).  Raises ``AVAccessError`` (never returns a partial allow).  ``principal`` has
    ``allows(scope)`` (``src.security.principals.Principal``); None is refused: there is no anonymous access to a corpus."""
    if purpose not in PURPOSES:
        raise ValueError(f"unknown purpose {purpose!r}")
    a = asset.access
    if principal is None or not hasattr(principal, "allows"):
        raise AVAccessError("AV_UNAUTHENTICATED", "a corpus can only be used by an authenticated principal", 401)
    if not principal.allows(a.acl_scope):
        raise AVAccessError("AV_FORBIDDEN_SCOPE", f"the principal does not hold the scope {a.acl_scope!r} of asset {asset.asset_id}", 403, {"asset_id": asset.asset_id, "scope": a.acl_scope})
    if a.rights_status not in USABLE_RIGHTS:
        raise AVAccessError("AV_RIGHTS_BLOCKED", f"asset {asset.asset_id} has rights status {a.rights_status!r}: no use is permitted until a person records it as cleared", 403, {"asset_id": asset.asset_id, "rights_status": a.rights_status})
    if a.allowed_uses is not None and purpose not in a.allowed_uses:
        raise AVAccessError("AV_USE_NOT_PERMITTED", f"asset {asset.asset_id}: the purpose {purpose!r} is outside the uses its rights were established for ({a.allowed_uses})", 403, {"asset_id": asset.asset_id, "purpose": purpose})
    if purpose == "export" and a.rights_status not in EXPORT_RIGHTS:
        raise AVAccessError("AV_EXPORT_BLOCKED", f"asset {asset.asset_id} is {a.rights_status!r}: usable here for internal research, not for export", 403, {"asset_id": asset.asset_id})
    lic = LICENCES.get(a.licence_key)
    if lic is None:
        raise AVAccessError("AV_LICENCE_UNKNOWN", f"licence key {a.licence_key!r} is unknown", 403, {"asset_id": asset.asset_id})
    if purpose == "export" and not lic["redistribution"]:
        raise AVAccessError("AV_EXPORT_BLOCKED", f"licence {a.licence_key} does not allow redistribution", 403, {"asset_id": asset.asset_id})
    return {"asset_id": asset.asset_id, "acl_scope": a.acl_scope, "licence_key": a.licence_key, "rights_status": a.rights_status, "purpose": purpose, "allowed": True}


def validate_all(assets: Iterable[AVAsset], segments: Iterable[AVSegment]) -> List[str]:
    """Every contract violation of a corpus, as strings (empty = valid).  Segments must refer to a known asset of the same corpus, lie inside its duration, keep a consistent previous/next chain, and
    every shadow's ``derived_from`` must name that asset."""
    assets = list(assets)
    segments = list(segments)
    by_id = {a.asset_id: a for a in assets}
    problems: List[str] = []
    for a in assets:
        problems += [f"{a.asset_id}: {x}" for x in a.validate()]
    seen = set()
    for s in segments:
        problems += s.validate()
        if s.segment_id in seen:
            problems.append(f"{s.segment_id}: duplicate segment id")
        seen.add(s.segment_id)
        a = by_id.get(s.asset_id)
        if a is None:
            problems.append(f"{s.segment_id}: unknown asset {s.asset_id}")
            continue
        if a.corpus != s.corpus:
            problems.append(f"{s.segment_id}: corpus differs from its asset's")
        if s.t1 > a.duration_s + 0.5:
            problems.append(f"{s.segment_id}: ends after the asset ({s.t1} > {a.duration_s})")
        if s.has_video and not a.has_video or s.has_audio and not a.has_audio:
            problems.append(f"{s.segment_id}: claims a stream its asset does not have")
        for sh in s.shadows:
            if a.asset_id not in sh.derived_from:
                problems.append(f"{s.segment_id}: shadow {sh.shadow_id} is not derived from its asset")
    ids = {s.segment_id for s in segments}
    for s in segments:
        for ref, name in ((s.previous_id, "previous_id"), (s.next_id, "next_id")):
            if ref is not None and ref not in ids:
                problems.append(f"{s.segment_id}: {name} {ref} is not in the corpus")
    return problems


def dumps(obj: Any) -> str:
    return json.dumps(obj, indent=1, sort_keys=True, default=str)
