"""Retrieval and native-media access for an ingested audio/video corpus (M5-A): the generic AV channel and the media store.

``AVMediaStore``  the ONLY door to an asset's bytes.  ``verify`` re-checks, every time, in this order: the principal's scope and the asset's rights (``effective_access``: derived evidence has no access
                  rule of its own), the file exists and is non-empty, it lies inside the approved media roots (``MMR_MEDIA_ROOTS``, as for every other attachment), and its bytes still hash to the catalogue's
                  ``sha256``.  A missing, moved, swapped or unauthorised asset raises a typed ``AVAccessError``; there is no fallback to "some other file".  ``fetch`` then cuts the segment's own span (video
                  with its audio, or audio alone) into a working directory and returns the clip with the hashes of the source and of the cut.
``AVChannel``     one retrieval channel over one or more corpora, same interface as the document and lecture channels (``search(query, spec, quota, deadline_s, request_id) -> ChannelResult``).  The corpus
                  list is the channel's ACL: a corpus not configured is DENIED before any model is called; so is one whose scopes the principal holds none of.  A text query is embedded once into the joint
                  text/visual space and once into the audio space (CLAP text tower), each space is searched, and the two ranked lists are merged INSIDE the channel by reciprocal rank (ranks only: raw
                  scores of different spaces are never compared; each stays a named native score).  Every hit is re-joined to the catalogue and decided there; a hit whose asset is blocked or missing is not
                  returned as a candidate but listed, with its code, in ``detail.excluded`` and the notes (explicit failure, never a silent drop).  At most ``per_asset`` windows of one asset are returned.
"""

from __future__ import annotations

import hashlib
import math
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from src.gateway.canonical_evidence import CanonicalEvidence
from src.omni import media as mediaroots
from src.omni.av_contract import (AUDIO_SEGMENT, AUDIO_VIDEO_SEGMENT, ORIGINAL, VIDEO_SEGMENT, AVAccessError, AVAsset, AVSegment, effective_access, sha256_file)
from src.omni.av_store import AUDIO, DENSE, AVCatalogue, AVIndex
from src.omni.channels import DENIED, EMPTY, ERROR, OK, TIMEOUT, UNAVAILABLE, ChannelCandidate, ChannelResult

AV = "av"
RRF_K = 60
SIBLING_RANK = 3                  # a further window of an already-retrieved asset is read together with it only if it is in the top ranks of one of the request's lists ...
PROTECTED_DEFAULT_RANGE = 0.02    # M9: a-priori default of the degenerate-list rule under the protected policy (best-per-asset cosines spanning no more than this carry no ranking information); configurable, not tuned
MAX_WINDOWS = 3                   # ... and at most this many windows (primary included) per asset


def component_of(list_key: str) -> str:
    """The INPUT a ranked list belongs to: typed text (both its lists), the transcript of a spoken question, an attached image, the two lists of an attached video (frames, soundtrack), an attached sound."""
    label = list_key.split(":")[0] if ":" in list_key else "text"
    return {"video_frames": "video", "video_audio": "video", "speech_text": "speech"}.get(label, label)


@dataclass
class FetchedMedia:
    kind: str                                   # "video" | "audio"
    path: str
    segment_id: str
    asset_id: str
    t0: float
    t1: float
    bytes: int
    sha256: str                                 # of the cut
    source_sha256: str                          # of the asset, as verified against the catalogue
    mime: str
    access: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = dict(self.__dict__)
        d["path"] = Path(self.path).name
        return d


class AVMediaStore:
    def __init__(self, catalogue: AVCatalogue, roots: Optional[Sequence[Path]] = None, workdir: Optional[Path] = None):
        self.cat = catalogue
        self.roots = [Path(r).resolve() for r in roots] if roots is not None else None
        self.workdir = Path(workdir) if workdir else None
        self._verified: Dict[Tuple[str, int, int], str] = {}

    def _roots(self) -> List[Path]:
        return self.roots if self.roots is not None else mediaroots.approved_roots()

    def present(self, asset: AVAsset) -> None:
        """Cheap check used at retrieval time (existence and size); the hash is checked when the bytes are actually used."""
        p = Path(asset.path)
        if not p.is_file():
            raise AVAccessError("AV_ASSET_MISSING", f"the file of asset {asset.asset_id} is missing", 404, {"asset_id": asset.asset_id, "name": p.name})
        if p.stat().st_size == 0:
            raise AVAccessError("AV_ASSET_MISSING", f"the file of asset {asset.asset_id} is empty", 404, {"asset_id": asset.asset_id, "name": p.name})

    def verify(self, asset: AVAsset, principal: Any, purpose: str) -> Path:
        acc = effective_access(asset, principal, purpose)
        self.present(asset)
        try:
            mediaroots.check_asset(asset.kind, asset.path, self._roots())
        except mediaroots.MediaCoverageError as exc:
            code = {mediaroots.NOT_COVERED: "AV_ASSET_OUTSIDE_ROOTS", mediaroots.ROOTS_UNSET: "AV_ASSET_OUTSIDE_ROOTS", mediaroots.NOT_FOUND: "AV_ASSET_MISSING"}.get(exc.code, "AV_ASSET_UNREADABLE")
            raise AVAccessError(code, exc.message, 422 if code == "AV_ASSET_OUTSIDE_ROOTS" else 404, {"asset_id": asset.asset_id, **exc.details}) from exc
        p = Path(asset.path).resolve()
        st = p.stat()
        key = (str(p), st.st_size, st.st_mtime_ns)
        digest = self._verified.get(key) or sha256_file(p)
        self._verified[key] = digest
        if digest != asset.sha256:
            raise AVAccessError("AV_ASSET_HASH_MISMATCH", f"the bytes of asset {asset.asset_id} no longer match the catalogue's sha256: refusing to use a different file under this id", 409,
                                {"asset_id": asset.asset_id, "expected": asset.sha256[:16], "found": digest[:16]})
        return p

    def fetch(self, segment_id: str, principal: Any, purpose: str = "fetch", pad_s: float = 0.0, whole_asset: bool = False) -> FetchedMedia:
        seg = self.cat.get_segment(segment_id)
        asset = self.cat.asset_of(seg)
        src = self.verify(asset, principal, purpose)
        mime = {"video": "video/mp4", "audio": "audio/wav"}["video" if seg.has_video else "audio"]
        if whole_asset:
            return FetchedMedia(asset.kind, str(src), seg.segment_id, asset.asset_id, 0.0, asset.duration_s, src.stat().st_size, asset.sha256, asset.sha256, "video/mp4" if asset.has_video else "audio/wav",
                                effective_access(asset, principal, purpose))
        if self.workdir is None:
            raise AVAccessError("AV_NO_WORKDIR", "this media store has no working directory to cut clips into", 500)
        self.workdir.mkdir(parents=True, exist_ok=True)
        t0, t1 = max(0.0, seg.t0 - pad_s), min(asset.duration_s, seg.t1 + pad_s)
        out = self.workdir / (hashlib.sha1(f"{seg.segment_id}:{t0}:{t1}".encode()).hexdigest()[:12] + (".mp4" if seg.has_video else ".wav"))
        self._cut(src, out, t0, t1, seg.has_video)
        return FetchedMedia("video" if seg.has_video else "audio", str(out), seg.segment_id, asset.asset_id, t0, t1, out.stat().st_size, sha256_file(out), asset.sha256, mime, effective_access(asset, principal, purpose))

    @staticmethod
    def _cut(src: Path, out: Path, t0: float, t1: float, video: bool) -> None:
        import imageio_ffmpeg

        cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{t0:.3f}", "-i", str(src), "-t", f"{t1 - t0:.3f}"]
        cmd += (["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac"] if video else ["-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le"]) + [str(out)]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if r.returncode != 0 or not out.exists() or out.stat().st_size == 0:
            raise AVAccessError("AV_CUT_FAILED", f"could not cut {src.name} [{t0:.2f}, {t1:.2f}]: {r.stderr[-200:]}", 500)


@dataclass
class AVCorpus:
    catalogue: AVCatalogue
    index: AVIndex
    media: AVMediaStore


class AVChannel:
    name, backend = AV, "av_corpus"

    def __init__(self, corpora: Dict[str, AVCorpus], principal_provider: Callable[[], Any], embedders: Any, per_asset: int = 2, k_per_space: int = 12, space_weights: Optional[Dict[str, float]] = None, min_score: float = 0.0, max_alternatives: int = 1, degenerate_space_range: Optional[float] = None, candidate_policy: str = "legacy"):
        self.corpora, self._principal, self.emb, self.per_asset, self.k = dict(corpora), principal_provider, embedders, per_asset, k_per_space
        if candidate_policy not in ("legacy", "protected"):
            raise ValueError("candidate_policy in (legacy, protected)")
        self.candidate_policy = candidate_policy                                  # M9: 'protected' = the rank-1 recording of every INFORMATIVE ranked list is kept among the candidates (degenerate lists cast no vote and protect nothing); 'legacy' = the earlier behaviour
        self.degenerate_range = (PROTECTED_DEFAULT_RANGE if degenerate_space_range is None and candidate_policy == "protected" else degenerate_space_range)                              # M7 (opt-in, default None = off): a searched space whose best-per-ASSET cosines span no more than this carries no ranking information (e.g. documents whose texts differ by a hash) and casts no rank vote
        self.max_alternatives = max_alternatives                                  # M5-E: when the searched spaces of ONE input disagree about the best recording, at most this many of the other spaces' best recordings are kept as ALTERNATIVES (they are not dropped by the quota)
        self.min_score = min_score                                                   # a hit whose cosine is not above this gets no rank credit in its space (0.0: no similarity at all is no evidence; NOT a calibrated relevance floor)
        self.space_weights = {DENSE: 1.0, AUDIO: 1.0, **(space_weights or {})}      # reciprocal-rank weight of each space (equal by default: NOT tuned; measured in the authorised smoke, docs/sdd/omni/M5A_REPORT.md)

    def corpus(self, name: str) -> AVCorpus:
        return self.corpora[name]

    accepts = frozenset({"text", "image", "audio", "video"})         # the query modalities this channel can retrieve with (M5-B); the runner records what it does with each
    accepts_bundle = True

    def resolve_source(self, spec: Dict[str, Any], source_id: Optional[str] = None, segment_id: Optional[str] = None) -> Dict[str, Any]:
        """Resolve one authorized catalogue record without embedding or index access.

        The catalogue and media store remain the only source of identity and
        bytes. Neither identifier is interpreted as a path or used to widen
        the requested corpus.
        """
        name = spec.get("corpus")
        if not name:
            raise AVAccessError("AV_CORPUS_REQUIRED", "the av channel needs an explicit corpus; nothing is resolved by default", 422)
        corp = self.corpora.get(name)
        if corp is None:
            raise AVAccessError("AV_CORPUS_NOT_AUTHORIZED", f"corpus {name!r} is not configured on this app", 404, {"corpus": name})
        principal = self._principal()
        if principal is None or not hasattr(principal, "allows"):
            raise AVAccessError("AV_UNAUTHENTICATED", "a corpus can only be used by an authenticated principal", 401)
        if not any(principal.allows(scope) for scope in corp.catalogue.acl_scopes):
            raise AVAccessError("AV_FORBIDDEN_SCOPE", f"the principal holds none of the scopes of corpus {name!r}", 403, {"corpus": name})
        if segment_id:
            seg = corp.catalogue.get_segment(segment_id)
            asset = corp.catalogue.asset_of(seg)
            if source_id and asset.asset_id != source_id:
                raise AVAccessError("AV_SOURCE_MISMATCH", f"segment {segment_id} does not belong to source {source_id}", 422,
                                    {"source_id": source_id, "segment_id": segment_id})
        elif source_id:
            asset = corp.catalogue.assets.get(source_id)
            if asset is None:
                raise AVAccessError("AV_SOURCE_UNKNOWN", f"unknown source {source_id}", 404, {"source_id": source_id})
            seg = next((s for sid in corp.catalogue.order if (s := corp.catalogue.segments[sid]).asset_id == source_id and s.has_audio), None)
            if seg is None:
                raise AVAccessError("AV_SOURCE_NO_AUDIO", f"source {source_id} has no audio segment", 422, {"source_id": source_id})
        else:
            raise AVAccessError("AV_SOURCE_REQUIRED", "source-bound av QA needs source_id, segment_id, or both", 422)
        if not seg.has_audio:
            raise AVAccessError("AV_SEGMENT_NOT_AUDIO", f"segment {seg.segment_id} has no audio stream", 422, {"segment_id": seg.segment_id})
        # Access, approved roots and the catalogue hash are checked before
        # candidate construction or any downstream observer call.
        effective_access(asset, principal, "model_processing")
        corp.media.verify(asset, principal, "model_processing")
        return {"corpus": name, "segment": seg, "asset": asset, "principal": principal}

    def source_bound(self, spec: Dict[str, Any], quota: int, source_id: Optional[str], segment_id: Optional[str], resolved: Optional[Dict[str, Any]] = None) -> ChannelResult:
        """Return one catalogue-bound candidate; this is intentionally not a search."""
        t0 = time.perf_counter()
        resolved = resolved or self.resolve_source(spec, source_id, segment_id)
        name, seg, asset = resolved["corpus"], resolved["segment"], resolved["asset"]
        candidate = self._candidate(1, name, seg, asset, {"rrf": 1.0, "ranks": {"source_bound": 1}, "scores": {}})
        candidate.extra.update({"source_bound": True, "source_binding": {"corpus": name, "source_id": asset.asset_id, "segment_id": seg.segment_id}, "windows": []})
        searched = {"corpus": name, "scopes": [asset.access.acl_scope], "searched": False, "source_bound": True, "source_id": asset.asset_id, "segment_id": seg.segment_id}
        detail = {"source_bound": True, "no_retrieval": True, "identity": {"source_id": asset.asset_id, "segment_id": seg.segment_id, "asset_sha256": asset.sha256}, "excluded": []}
        return ChannelResult(AV, self.backend, OK, [candidate], searched=searched, calls={"embedding": 0, "audio_text_embedding": 0, "qdrant_reads": 0},
                             latency_ms=(time.perf_counter() - t0) * 1000.0, quota=quota, detail=detail, notes=["catalogue-bound source selected; generic embedding and index retrieval were not run"])

    def search(self, query: str, spec: Dict[str, Any], quota: int, deadline_s: float, request_id: str, bundle: Any = None) -> ChannelResult:
        """``bundle`` (``src.omni.query_plan.QueryBundle``): the request's inputs and their lazily computed representations.  Without one, ``query`` is a text query (the M5-A behaviour, names unchanged).  Each
        representation is searched in ITS OWN space and gives its own ranked list; lists are merged by reciprocal rank only (scores of different spaces are never compared)."""
        t0 = time.perf_counter()
        fail = lambda status, code, msg, **kw: ChannelResult(AV, self.backend, status, error={"code": code, "message": msg[:400]}, latency_ms=(time.perf_counter() - t0) * 1000.0, **kw)
        name = spec.get("corpus")
        if not name:
            return fail(DENIED, "AV_CORPUS_REQUIRED", "the av channel needs an explicit corpus; nothing is searched by default")
        corp = self.corpora.get(name)
        if corp is None:
            return fail(DENIED, "AV_CORPUS_NOT_AUTHORIZED", f"corpus {name!r} is not configured on this app", searched={"corpus": name, "searched": False})
        principal = self._principal()
        if principal is None or not hasattr(principal, "allows"):
            return fail(DENIED, "AV_UNAUTHENTICATED", "a corpus can only be searched by an authenticated principal", searched={"corpus": name, "searched": False})
        scopes = [s for s in corp.catalogue.acl_scopes if principal.allows(s)]
        if not scopes:
            return fail(DENIED, "AV_FORBIDDEN_SCOPE", f"the principal holds none of the scopes of corpus {name!r}", searched={"corpus": name, "searched": False})
        cat = corp.catalogue
        has_audio = any(a.has_audio for a in cat.assets.values())
        calls = {"embedding": 0, "audio_text_embedding": 0, "qdrant_reads": 0}
        before = dict(bundle.calls) if bundle is not None else {}
        lists: Dict[str, List[Dict[str, Any]]] = {}
        hidden = [0]                                                           # hits dropped because the CATALOGUE says the principal does not hold the asset's scope (a stale index payload cannot widen access)
        key_space: Dict[str, str] = {}
        skipped: List[str] = []
        try:
            if bundle is None:
                parts = [(DENSE, "text", DENSE), (AUDIO, "text", AUDIO)]
            else:
                parts = [((space if label == "text" else f"{label}:{space}"), label, space) for label, space in bundle.parts()]
            for key, label, space in parts:
                if time.perf_counter() - t0 > deadline_s:
                    return fail(TIMEOUT, "AV_TIMEOUT", f"the retrieval deadline passed before {key} was searched", searched={"corpus": name}, calls=calls)
                if space == AUDIO and not has_audio:
                    continue                                                      # nothing in this corpus has a sound to match
                if bundle is None:
                    if space == DENSE:
                        vec = self.emb.embed_query(query)                          # joint text/visual space: video windows (keyframes + shadows) and any window that has text
                        calls["embedding"] += 1
                    else:
                        vec = self.emb.embed_audio_text(query)                     # audio space: reachable without any transcript
                        calls["audio_text_embedding"] += 1
                else:
                    rep = bundle.representation(label, space)
                    vec = rep.vector if rep is not None else None
                    if vec is None:
                        skipped.append(f"{key}: no representation exists for this input in that space ({(rep.provenance.get('note') if rep else None) or 'the embedder has none'})")
                        continue
                if vec is None:                                                  # the embedder has no audio-space representation for this text: the space is not searched, and that is recorded
                    skipped.append(f"{key}: the embedder has no audio-space representation for this query")
                    continue
                lists[key], key_space[key] = self._visible(corp.index.search(space, vec, self.k, scopes, name), cat, principal, hidden), space
                calls["qdrant_reads"] += 1
        except TimeoutError as exc:
            return fail(TIMEOUT, "AV_TIMEOUT", str(exc), searched={"corpus": name}, calls=calls)
        except Exception as exc:
            return fail(ERROR, getattr(exc, "error_code", None) or type(exc).__name__, str(exc), searched={"corpus": name}, calls=calls)
        if bundle is not None:
            calls["embedding"] += bundle.calls["embedding"] - before.get("embedding", 0)
            calls["audio_text_embedding"] += bundle.calls["audio_embedding_local"] - before.get("audio_embedding_local", 0)

        all_lists = lists
        degenerate: Dict[str, Dict[str, Any]] = {}
        if self.degenerate_range is not None and len(lists) > 1:
            for key, hits in lists.items():
                best: Dict[str, float] = {}
                for h in hits:
                    if h["segment_id"] and h["score"] is not None and math.isfinite(h["score"]):
                        a = h["segment_id"].split("@")[0]
                        best[a] = max(best.get(a, -1.0), h["score"])
                if len(best) >= 3 and max(best.values()) - min(best.values()) <= self.degenerate_range:
                    degenerate[key] = {"assets": len(best), "cosine_range": round(max(best.values()) - min(best.values()), 6), "limit": self.degenerate_range}
            if degenerate and len(degenerate) < len(lists):
                lists = {k: v for k, v in lists.items() if k not in degenerate}
            else:
                degenerate = {}
        fused: Dict[str, Dict[str, Any]] = {}
        floored = 0
        for space, hits in lists.items():
            good = [h for h in hits if h["score"] is not None and math.isfinite(h["score"]) and h["score"] > self.min_score]          # a missing, non-finite or non-positive signal earns no rank credit
            floored += len(hits) - len(good)
            hits = good
            for h in hits:
                sid = h["segment_id"]
                if not sid:
                    continue
                e = fused.setdefault(sid, {"rrf": 0.0, "ranks": {}, "scores": {}})
                e["rrf"] += self.space_weights.get(key_space[space], 1.0) / (RRF_K + h["rank"])
                e["ranks"][space], e["scores"][space] = h["rank"], h["score"]
        order = sorted(fused.items(), key=lambda kv: (-kv[1]["rrf"], min(kv[1]["ranks"].values()), kv[0]))
        excluded: List[Dict[str, Any]] = []
        forbidden = hidden[0]
        per_asset: Dict[str, int] = {}
        capped = 0
        pre: List[Tuple[str, Dict[str, Any], AVSegment, AVAsset]] = []
        for sid, e in order:
            try:
                seg = cat.get_segment(sid)
                asset = cat.asset_of(seg)
                effective_access(asset, principal, "retrieval")            # the catalogue's CURRENT record decides, not the payload copy in the index
                corp.media.present(asset)
            except AVAccessError as exc:
                if exc.code == "AV_FORBIDDEN_SCOPE":                       # outside the principal's scopes: the response must not reveal that such an asset exists (no id, no scope name), only that hits were withheld
                    forbidden += 1
                    continue
                excluded.append({"segment_id": sid, "code": exc.code, "message": exc.message[:200]})
                continue
            if per_asset.get(asset.asset_id, 0) >= self.per_asset:
                capped += 1
                continue
            per_asset[asset.asset_id] = per_asset.get(asset.asset_id, 0) + 1
            pre.append((sid, e, seg, asset))
        # M5-C: each INPUT of the request (text, image, video, sound, spoken question) keeps its own best recording through selection: the strongest input cannot push the others out of the quota.  Components
        # are ranked by their own lists (reciprocal rank inside the component only); the best surviving window of each is "its representative".
        comps = self._components(lists, key_space, pre)
        alts = self._alternatives(comps, len(lists) if self.candidate_policy == "protected" else self.max_alternatives)
        reps = {c["top_segment"] for c in comps.values() if c.get("top_segment")} | set(alts)
        chosen = pre[:quota]
        for sid_r in [c["top_segment"] for c in comps.values() if c.get("top_segment")] + list(alts):
            if any(x[0] == sid_r for x in chosen):
                continue
            rep = next((x for x in pre if x[0] == sid_r), None)
            slot = next((i for i in range(len(chosen) - 1, -1, -1) if chosen[i][0] not in reps), None)
            if rep is not None and slot is not None:
                chosen[slot] = rep
        chosen.sort(key=lambda x: pre.index(x))
        over = max(0, len(pre) - quota)
        cands = [self._candidate(n, name, seg, asset, e) for n, (sid, e, seg, asset) in enumerate(chosen, 1)]
        for c in cands:
            c.extra["components"] = sorted(k for k, v in comps.items() if v.get("top_segment") == c.extra["segment_id"])
            if c.extra["segment_id"] in alts:
                c.extra["alternative_of"] = alts[c.extra["segment_id"]]
            if self.candidate_policy == "protected":
                c.extra["champion_of"] = sorted(k for v in comps.values() for k, t in v.get("tops", {}).items() if t["segment"] == c.extra["segment_id"])
            c.extra["windows"] = self._windows(c.extra["asset_id"], c.extra["segment_id"], fused, key_space, lists, cat)
        notes = [f"excluded {x['segment_id']}: {x['code']}" for x in excluded] + [f"space not searched - {x}" for x in skipped]
        if forbidden:
            notes.append(f"{forbidden} hit(s) were withheld because they lie outside the principal's scopes")
        if floored:
            notes.append(f"{floored} hit(s) with cosine <= {self.min_score} gave no rank credit")
        if capped:
            notes.append(f"{capped} further window(s) of already-returned assets were not returned (at most {self.per_asset} per asset)")
        res = ChannelResult(AV, self.backend, OK if cands else EMPTY, cands, searched={"corpus": name, "scopes": scopes, "spaces": sorted(set(key_space.values())), "lists": sorted(lists), "space_weights": {k: self.space_weights.get(key_space[k], 1.0) for k in sorted(lists)}, "searched": True}, calls=calls,
                            latency_ms=(time.perf_counter() - t0) * 1000.0, quota=quota, truncated_by_quota=over, notes=notes, detail={"excluded": excluded, "per_asset_capped": capped, "agreement": self._agreement(lists, cat), "components": {k: {kk: vv for kk, vv in v.items() if kk != "ranked"} for k, v in comps.items()}, "space_disagreement": {k: v["tops"] for k, v in comps.items() if v.get("agree") is False}, "alternatives": alts, "candidate_policy": self._policy_record(lists, all_lists, degenerate, comps, order, cands, pre), "space_lists": {sp: [{"segment_id": h["segment_id"], "rank": h["rank"], "score": round(h["score"], 6)} for h in hs] for sp, hs in all_lists.items()}, "degenerate_spaces": degenerate})
        if not cands and (excluded or forbidden):
            codes = {x["code"] for x in excluded} | ({"AV_FORBIDDEN_SCOPE"} if forbidden else set())
            res.status = DENIED if codes <= {"AV_RIGHTS_BLOCKED", "AV_FORBIDDEN_SCOPE", "AV_LICENCE_UNKNOWN"} else ERROR
            res.error = {"code": sorted(codes)[0] if len(codes) == 1 else "AV_ALL_HITS_EXCLUDED", "message": f"every retrieved window was excluded: {sorted(codes)}"}
        elif not cands:
            res.notes.append("no window of this corpus matched in any searched space")
        return res

    @staticmethod
    def _components(lists: Dict[str, List[Dict[str, Any]]], key_space: Dict[str, str], pre: List[Tuple[str, Dict[str, Any], AVSegment, AVAsset]]) -> Dict[str, Dict[str, Any]]:
        """Per INPUT of the request: its own reciprocal-rank order over ITS lists only (ranks, never raw scores), restricted to windows that survived access and presence checks.  Reports the best window and
        asset of each input and which lists voted for it; nothing here is a relevance judgement."""
        alive = {x[0]: x for x in pre}
        by: Dict[str, Dict[str, float]] = {}
        votes: Dict[str, List[str]] = {}
        best: Dict[str, Dict[str, float]] = {}
        for key, hits in lists.items():
            comp = component_of(key)
            for h in hits:
                sid = h["segment_id"]
                if sid not in alive or h["score"] is None or not math.isfinite(h["score"]) or h["score"] <= 0:
                    continue
                by.setdefault(comp, {})[sid] = by.setdefault(comp, {}).get(sid, 0.0) + 1.0 / (RRF_K + h["rank"])
                best.setdefault(comp, {})[sid] = max(best.setdefault(comp, {}).get(sid, -1.0), h["score"])
        rep_of = {x[3].asset_id: x[0] for x in reversed(pre)}                   # the surviving (best-fused) window of each asset
        out: Dict[str, Dict[str, Any]] = {}
        for comp, sc in by.items():
            order = sorted(sc, key=lambda sid: (-sc[sid], sid))
            top = order[0]
            votes_for = sorted(k for k in lists if component_of(k) == comp and any(h["segment_id"] == top for h in lists[k]))
            tops: Dict[str, Dict[str, Any]] = {}                                  # M5-E: what EACH searched space of this input ranks first (by asset), with its own within-space cosine margin
            for key in sorted(k for k in lists if component_of(k) == comp):
                first, nxt = None, None
                for h in lists[key]:
                    a = h["segment_id"].split("@")[0] if h.get("segment_id") else None
                    if a not in rep_of or h["score"] is None or not math.isfinite(h["score"]) or h["score"] <= 0:
                        continue
                    if first is None:
                        first = (a, h["score"])
                    elif a != first[0]:
                        nxt = h["score"]
                        break
                if first is not None:
                    tops[key] = {"asset": first[0], "segment": rep_of[first[0]], "cosine": round(first[1], 6), "next_asset_cosine": round(nxt, 6) if nxt is not None else None,
                                 "margin": round(first[1] - nxt, 6) if nxt is not None else None, "space": key_space.get(key)}
            out[comp] = {"top_segment": top, "top_asset": alive[top][3].asset_id, "top_cosine": round(best[comp][top], 6), "lists": sorted(k for k in lists if component_of(k) == comp), "lists_voting_for_top": votes_for,
                         "ranked": order, "tops": tops, "agree": (len({t["asset"] for t in tops.values()}) <= 1) if len(tops) >= 2 else None}
        return out

    @staticmethod
    def _alternatives(comps: Dict[str, Dict[str, Any]], limit: int) -> Dict[str, List[str]]:
        """Segments (the surviving window of an asset) that are the best recording of at least one searched space but not the input's fused best: kept as alternatives, at most ``limit``, never chosen by a score
        comparison across spaces.  ``segment -> [the lists that rank it first]``."""
        out: Dict[str, List[str]] = {}
        for comp, c in sorted(comps.items()):
            if c.get("agree") is not False:
                continue
            for key, t in sorted(c["tops"].items()):
                if t["asset"] != c["top_asset"]:
                    if t["segment"] not in out and len(out) >= limit:
                        continue
                    out.setdefault(t["segment"], []).append(key)
        return out

    def _policy_record(self, lists: Dict[str, List[Dict[str, Any]]], all_lists: Dict[str, List[Dict[str, Any]]], degenerate: Dict[str, Any], comps: Dict[str, Dict[str, Any]], order: List[Tuple[str, Dict[str, Any]]],
                       cands: List[Any], pre: List[Any]) -> Dict[str, Any]:
        """Per informative list, its top three assets and what became of each in THIS channel: retrieved (list rank), fused (position among all fused windows), selected as a candidate.  The runner adds what happened
        next (delivered as text / read natively) in the manifest; this is the retrieval half of that record."""
        fused_pos: Dict[str, int] = {}
        for n, (sid, _) in enumerate(order, 1):
            fused_pos.setdefault(sid.split("@")[0], n)
        selected_assets = {c.extra["asset_id"] for c in cands}
        sid_asset = {x[0]: x[3].asset_id for x in pre}
        rows: Dict[str, List[Dict[str, Any]]] = {}
        for key, hits in lists.items():
            seen: List[str] = []
            for h in hits:
                a = h["segment_id"].split("@")[0]
                if a in seen:
                    continue
                seen.append(a)
                rows.setdefault(key, []).append({"asset": a, "list_rank": h["rank"], "fused_position": fused_pos.get(a), "selected": a in selected_assets or sid_asset.get(h["segment_id"]) in selected_assets})
                if len(seen) >= 3:
                    break
        return {"policy": self.candidate_policy, "degenerate_range": self.degenerate_range, "degenerate_lists": sorted(degenerate), "informative_lists": sorted(lists), "all_lists": sorted(all_lists),
                "top3_per_informative_list": rows, "champions": {c.extra["asset_id"]: c.extra.get("champion_of", []) for c in cands if c.extra.get("champion_of")}}

    @staticmethod
    def _windows(asset_id: str, primary: str, fused: Dict[str, Dict[str, Any]], key_space: Dict[str, str], lists: Dict[str, List[Dict[str, Any]]], cat: AVCatalogue) -> List[Dict[str, Any]]:
        """The windows of ONE asset that the request's lists retrieved (primary first): the primary, then any other window of the same asset that is in the top ``SIBLING_RANK`` of at least one list.  The
        observer may read the ones that touch or overlap the primary (bounded: ``MAX_WINDOWS``); the times are the catalogue's, not a model's."""
        rows: List[Dict[str, Any]] = []
        for sid, e in fused.items():
            try:
                seg = cat.get_segment(sid)
            except AVAccessError:
                continue
            if seg.asset_id != asset_id:
                continue
            top = min(e["ranks"].values())
            if sid != primary and top > SIBLING_RANK:
                continue
            rows.append({"segment_id": sid, "t0": seg.t0, "t1": seg.t1, "best_list_rank": top, "ranks": dict(e["ranks"]), "primary": sid == primary})
        rows.sort(key=lambda r: (not r["primary"], r["best_list_rank"], r["t0"]))
        return rows[:MAX_WINDOWS]

    @staticmethod
    def _visible(hits: List[Dict[str, Any]], cat: AVCatalogue, principal: Any, hidden: List[int]) -> List[Dict[str, Any]]:
        """Drop hits of assets outside the principal's scopes BEFORE anything is recorded, and renumber the ranks: neither an id, a scope name nor a gap in the ranks may reveal that a restricted asset exists."""
        keep: List[Dict[str, Any]] = []
        for h in hits:
            try:
                a = cat.asset_of(cat.get_segment(h["segment_id"]))
            except AVAccessError:
                continue
            if not principal.allows(a.access.acl_scope):
                hidden[0] += 1
                continue
            keep.append(h)
        return [dict(h, rank=i) for i, h in enumerate(keep, 1)]

    @staticmethod
    def _agreement(lists: Dict[str, List[Dict[str, Any]]], cat: AVCatalogue) -> Dict[str, Any]:
        """Diagnostic only, never a gate: do the ranked lists of the different query parts point at the same assets?  (Disjoint top hits mean the parts of a mixed query found different things.)"""
        tops: Dict[str, List[str]] = {}
        for k, hs in lists.items():
            seen: List[str] = []
            for h in hs[:3]:
                try:
                    a = cat.get_segment(h["segment_id"]).asset_id
                except AVAccessError:
                    continue
                if a not in seen:
                    seen.append(a)
            tops[k] = seen
        sets = [set(v) for v in tops.values() if v]
        return {"lists": len(lists), "top3_assets": tops, "shared_by_all_lists": sorted(set.intersection(*sets)) if len(sets) > 1 else None, "disjoint": bool(len(sets) > 1 and not set.intersection(*sets))}

    @staticmethod
    def _candidate(rank: int, corpus: str, seg: AVSegment, asset: AVAsset, e: Dict[str, Any]) -> ChannelCandidate:
        ev = CanonicalEvidence.from_candidate(seg.to_candidate(asset), fallback_rank=rank)
        original = [s for s in seg.shadows if s.origin == ORIGINAL]
        native = AUDIO_VIDEO_SEGMENT if (seg.has_video and seg.has_audio) else VIDEO_SEGMENT if seg.has_video else AUDIO_SEGMENT
        scores = {"rrf": round(e["rrf"], 6)} | {f"{k}_cosine": float(v) for k, v in e["scores"].items()} | {f"{k}_rank": float(v) for k, v in e["ranks"].items()}
        return ChannelCandidate(AV, "av_corpus", rank, scores, ev, native, " ".join(s.text for s in original) or None, original[0].kind if original else None, asset.asset_id,
                                {"segment_id": seg.segment_id, "asset_id": asset.asset_id, "corpus": corpus, "t0": seg.t0, "t1": seg.t1, "index": seg.index, "previous_id": seg.previous_id, "next_id": seg.next_id},
                                acl_scope=asset.access.acl_scope, license_keys=[asset.access.licence_key], license_status=asset.access.rights_status,
                                extra={"segment_id": seg.segment_id, "asset_id": asset.asset_id, "corpus": corpus, "has_audio": seg.has_audio, "has_video": seg.has_video, "native_kind": seg.kind,
                                       "model_shadows": [s.shadow_id for s in seg.shadows if s.origin != ORIGINAL], "shadows": [{"id": s.shadow_id, "kind": s.kind, "origin": s.origin, "producer": s.producer, "text": s.text, "t0": s.t0, "t1": s.t1} for s in seg.shadows], "spaces": sorted(e["ranks"]), "asset_sha256": asset.sha256})
