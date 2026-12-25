"""Moment-level retrieval over the local staging index (E2): channels, fusion, calibrated-enough relevance, moments with links, deduplication and provenance.

Pipeline for one question: **channels** (dense text, BM25, dense image when the index holds frame vectors) are fused by weighted RRF; the candidates' **relevance** is the cosine of the
question vector to the unit vector **normalised by the best cosine of that kind** (text and image cosines live on different scales: the modality gap), kept above a floor; candidates
are grouped into **moments** (``moments.assemble``: clustering by time, notes links, frames and windows of the same stretch) and the evidence of each moment is **deduplicated** (repeated
captions by content hash; near-identical frames by dHash) and given its **provenance** (asset, licence, source page, section, times, the channels that found it).

What this is not: the relevance is **uncalibrated** (the production design uses the reranker; this is the offline stand-in), and a result is labelled with how it was produced:
``REAL-TEXT`` (real text vectors, no frame vectors: *not* a cross-modal retriever), ``SYNTHETIC-OMNI`` (simulated vectors with the alignment built in: says nothing about the real
embedder) or ``REAL-OMNI`` (real text and frame vectors; only after the frames are cleared and embedded).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from bench.lecturebench.staging import CHANNEL_WEIGHTS, TEXT_KINDS, StagingIndex, rrf
from src.lectures.moments import AssembleConfig, Assembly, assemble
from src.lectures.provenance import CorpusManifest
from src.lectures.schema import Kind, Moment, Unit, moment_id
from src.security.principals import Principal

REAL_TEXT, SYNTHETIC_OMNI, REAL_OMNI = "REAL-TEXT", "SYNTHETIC-OMNI", "REAL-OMNI"
DHASH_NEAR = 4


def hamming_hex(a: str, b: str) -> int:
    return bin(int(a, 16) ^ int(b, 16)).count("1")


@dataclass
class Candidate:
    unit_id: str
    kind: str
    relevance: float
    cosine: float
    channels: Dict[str, int] = field(default_factory=dict)          # channel -> rank (1-based)


@dataclass
class RetrievalResult:
    label: str
    question: str
    channels_used: List[str]
    candidates: List[Candidate]
    assembly: Assembly
    evidence: List[Dict[str, Any]]                                  # per moment: units with provenance, after deduplication
    removed_duplicates: List[Dict[str, Any]]
    caveats: List[str]
    visual_condition: Optional[str] = None        # set by the visual-first route: what the delivered frames were confirmed to show

    def to_dict(self) -> Dict[str, Any]:
        return {"label": self.label, "question": self.question, "channels_used": self.channels_used, "caveats": self.caveats, "removed_duplicates": self.removed_duplicates,
                "candidates": [c.__dict__ for c in self.candidates[:15]], "moments": self.evidence}


def dedupe_units(units: Sequence[Unit]) -> Tuple[List[Unit], List[Dict[str, Any]]]:
    """Drop repeated captions (same content hash) and near-identical frames (dHash within 4 bits of a frame already kept); the kept unit is the first in delivery order."""
    kept: List[Unit] = []
    removed: List[Dict[str, Any]] = []
    for u in units:
        dup = None
        for k in kept:
            if u.kind != k.kind:
                continue
            if u.kind == Kind.TRANSCRIPT_WINDOW and u.content_hash and u.content_hash == k.content_hash:
                dup = (k, "same caption text")
            elif u.kind == Kind.KEYFRAME:
                a, b = (u.provenance or {}).get("dhash"), (k.provenance or {}).get("dhash")
                if a and b and hamming_hex(a, b) <= DHASH_NEAR:
                    dup = (k, f"near-identical frame (dHash within {DHASH_NEAR} bits)")
            if dup:
                break
        if dup:
            removed.append({"removed": u.item_id, "kept": dup[0].item_id, "reason": dup[1]})
        else:
            kept.append(u)
    return kept, removed


class MomentRetriever:
    def __init__(self, index: StagingIndex, label: str, manifest: Optional[CorpusManifest] = None, assemble_cfg: AssembleConfig = AssembleConfig(), floor: float = 0.85,
                 depth: int = 40, frame_top: int = 3, link_s: float = 90.0, link_frames: int = 2, text_anchored: bool = True,
                 standalone_notes: bool = True, standalone_top: int = 3, max_standalone: int = 2):
        """``text_anchored``: when speech or notes pass the floor, moments are built around them and the board is attached by TIME (``link_frames`` frames of the lecture within ``link_s`` seconds
        of the moment, nearest first, similarity to the question as the tie-break); a frame found only by the image channel does not found a moment of its own.  Measured on the real corpus:
        global frame similarity is a weak timing signal (the same board is redrawn at several times, and writing is a small part of the image), so a frame ranked first by the question can belong to
        a different minute than the speech that answers it.  With no text evidence the frames found by the image channel found the moments, as before."""
        self.index, self.label, self.cfg = index, label, assemble_cfg
        self.link_s, self.link_frames, self.text_anchored = link_s, link_frames, text_anchored
        self.standalone_notes, self.standalone_top, self.max_standalone = standalone_notes, standalone_top, max_standalone
        self.manifest = {a.asset_id: a for a in manifest.assets} if manifest else {}
        self.floor, self.depth, self.frame_top = floor, depth, frame_top
        self.has_frames = any(u.kind == Kind.KEYFRAME for u in index.units.values())

    # -- provenance ------------------------------------------------------------
    def provenance(self, u: Unit, found_by: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
        assets = []
        for aid in u.asset_ids:
            a = self.manifest.get(aid)
            assets.append({"asset_id": aid, "role": a.role if a else None, "source_page": a.source_page if a else None, "license": a.license if a else None,
                           "attribution": a.attribution if a else None})
        return {"unit_id": u.item_id, "kind": u.kind.value, "lecture_id": u.lecture_id, "t0": u.start_timestamp, "t1": u.end_timestamp, "section_title": u.section_title,
                "page": u.page_number, "covered_spans": [list(s) for s in u.covered_spans], "assets": assets, "license_keys": u.license_keys, "content_hash": u.content_hash,
                "embedding_model": u.embedding_model, "found_by": found_by or {}, "image_path": u.image_path, "text": (u.text or "")[:600]}

    # -- visual-first search --------------------------------------------------------
    def search_visual_first(self, text: str, qvec: Optional[np.ndarray], principal: Principal, condition: str, verifier: Any, lecture_ids: Optional[Sequence[str]] = None,
                            required_kinds: Sequence[str] = (), pool_size: int = 8) -> Optional[RetrievalResult]:
        """Find the frames that show ``condition`` (candidate pool, then one verification by the vision-language model), resolve them to times, and assemble moments around them: the
        moment's speech and notes are joined by time, as in every moment.  Returns None when no frame is confirmed (the caller falls back to the text-first search)."""
        from src.lectures.visual_first import frame_pool

        pool = frame_pool(self.index, qvec, principal, lecture_ids, pool_size)
        if not pool:
            return None
        chosen = [pool[i] for i in verifier.verify(pool, condition)]
        if not chosen:
            return None
        # a confirmed frame is an INSTANT (its timestamp; the sampling interval only bounds how long the state may have lasted): the speech spoken at that instant (windows within
        # +-1 s of it) joins it as a candidate, so a frame whose interval barely touches the sentence still resolves to it
        cands_in = [(u, 1.0) for u in chosen]
        for u in chosen:
            cands_in += [(w, 0.95) for w in self.index.store.overlapping(u.lecture_id, Kind.TRANSCRIPT_WINDOW, u.start_timestamp - 1.0, u.start_timestamp + 1.0) if w.item_id in self.index.units]
        asm = assemble(cands_in, self.index.store, self.cfg, required_kinds)
        found = {u.item_id: {"visual_verify": r + 1, "pool_size": len(pool)} for r, u in enumerate(chosen)}
        evidence: List[Dict[str, Any]] = []
        removed_all: List[Dict[str, Any]] = []
        verified_ids = {u.item_id for u in chosen}
        for m in asm.moments:
            kept = [u for u in asm.evidence[m.moment_id] if u.kind != Kind.KEYFRAME or u.item_id in verified_ids]       # only the frames the verifier confirmed: a neighbour with another state is not evidence here
            kept += [u for u in chosen if u.item_id not in {k.item_id for k in kept} and m.t0 - 1.0 <= u.start_timestamp <= m.t1 + 1.0 and u.lecture_id == m.lecture_id]
            units, removed = dedupe_units(kept)
            removed_all += removed
            asm.evidence[m.moment_id] = units
            evidence.append({"moment_id": m.moment_id, "lecture_id": m.lecture_id, "t0": m.t0, "t1": m.t1, "score": m.score, "kinds": sorted({u.kind.value for u in units}), "completeness": m.completeness,
                             "links_used": m.links_used, "units": [self.provenance(u, found.get(u.item_id)) for u in units]})
        caveats = [f"visual-first: {len(chosen)} of {len(pool)} candidate frames confirmed by the vision-language model for the condition {condition!r}; the speech and notes are joined by time overlap",
                   "the verification is one model judgement per question, not independently validated"]
        if self.label == SYNTHETIC_OMNI:
            caveats.append("SIMULATED vectors")
        cands = [Candidate(u.item_id, u.kind.value, 1.0, 0.0, {"visual_verify": r + 1}) for r, u in enumerate(chosen)]
        return RetrievalResult(self.label, text, ["frame_pool", "visual_verify"], cands, asm, evidence, removed_all, caveats, visual_condition=condition)

    # -- standalone document evidence ------------------------------------------------
    def _add_standalone_notes(self, asm: Assembly, kept: List[Candidate], rankings: Dict[str, List[str]], channels: List[str], found: Dict[str, Dict[str, Any]]) -> None:
        """A notes section that strongly matches the question but is in no delivered moment (it has no time span, or its moment lost its slot) must not be silently lost: it is delivered as
        a standalone document moment, cited by its own section and page, with NO video timestamp (nothing is aligned that was not aligned).  To keep the extra evidence precise it must be in
        the first ``standalone_top`` of EVERY text channel that ran (dense and lexical agree) and passes the relevance floor; at most ``max_standalone`` are added, best first, after the moments."""
        delivered = {u.item_id for m in asm.moments for u in asm.evidence[m.moment_id]}
        text_channels = [c for c in channels if c in ("dense_text", "bm25")]
        picked = []
        for c in sorted(kept, key=lambda c: -c.relevance):
            u = self.index.units[c.unit_id]
            if u.kind != Kind.NOTES_SECTION or u.item_id in delivered:
                continue
            if not text_channels or any(c.channels.get(ch, 10 ** 9) > self.standalone_top for ch in text_channels):
                continue
            picked.append((u, c))
            if len(picked) >= self.max_standalone:
                break
        for u, c in picked:
            mid = f"{u.lecture_id}@notes-{u.item_id.split(':')[-1]}"
            asm.moments.append(Moment(mid, u.lecture_id, None, None, c.relevance, [u.item_id], [Kind.NOTES_SECTION.value], u.item_id, [], None, standalone=True))
            asm.evidence[mid] = [u]
            found.setdefault(u.item_id, {})["standalone"] = 1
        asm.unplaced = [x for x in asm.unplaced if x.get("item_id") not in {u.item_id for u, _ in picked}] + [dict(x, delivered_as="standalone") for x in asm.unplaced if x.get("item_id") in {u.item_id for u, _ in picked}]

    # -- temporal linking -----------------------------------------------------------
    def _link_frames(self, asm: Assembly, qn: Optional[np.ndarray], principal: Principal, lecture_ids: Optional[Sequence[str]], found: Dict[str, Dict[str, Any]], retrieved: Optional[set] = None) -> None:
        """Give every moment up to ``link_frames`` board frames, chosen by time: the frames of its lecture within ``link_s`` seconds of its span (distance 0 if the frame is on screen during it),
        nearest first, the question's cosine breaking ties.  The speech spoken at the instant of a linked frame (windows within 1 s of it) joins the moment, as in the visual-first route, so the
        words said while the board looked like that are delivered with it, but ONLY if that window was itself retrieved for the question with at least half the relevance floor (``retrieved``): a linked frame never drags unrelated speech in.  Spans only grow, and never into another moment.  Every link is recorded in ``found`` (``temporal_link_s``)."""
        from dataclasses import replace

        idx = self.index
        frames = [u for u in idx.units.values() if u.kind == Kind.KEYFRAME and principal.allows(u.acl_scope) and (not lecture_ids or u.lecture_id in lecture_ids)]
        if not frames:
            return
        for m in list(asm.moments):
            units = asm.evidence[m.moment_id]
            have = {u.item_id for u in units if u.kind == Kind.KEYFRAME}
            need = self.link_frames - len(have)
            if need <= 0:
                continue
            pool = []
            for f in frames:
                if f.lecture_id != m.lecture_id or f.item_id in have:
                    continue
                d = 0.0 if (min(f.end_timestamp or f.start_timestamp, m.t1) - max(f.start_timestamp, m.t0) >= self.cfg.min_overlap_s) else min(abs(f.start_timestamp - m.t1), abs(m.t0 - (f.end_timestamp or f.start_timestamp)))
                if d <= self.link_s:
                    pool.append((round(d), -(float(np.dot(qn, idx.vec[f.item_id])) if qn is not None else 0.0), f.start_timestamp, f, d))
            pool.sort(key=lambda x: x[:3])
            add = [x[3] for x in pool[:need]]
            if not add:
                continue
            t0, t1 = m.t0, m.t1
            joined: List[Unit] = []
            for f in add:
                found.setdefault(f.item_id, {})["temporal_link_s"] = int(round(next(x[4] for x in pool if x[3] is f)))
                have_ids = {u.item_id for u in units} | {u.item_id for u in joined}
                for w in idx.store.overlapping(m.lecture_id, Kind.TRANSCRIPT_WINDOW, f.start_timestamp - 1.0, f.start_timestamp + 1.0):
                    if w.item_id in idx.units and w.item_id not in have_ids and (retrieved is None or w.item_id in retrieved):
                        joined.append(w)
                        found.setdefault(w.item_id, {})["joined_at_frame"] = int(round(f.start_timestamp))
            new_t0 = min([t0] + [w.start_timestamp for w in joined])
            new_t1 = max([t1] + [w.end_timestamp for w in joined])
            others = [o for o in asm.moments if o is not m and o.lecture_id == m.lecture_id]
            if any(new_t0 < o.t1 and new_t1 > o.t0 for o in others):          # never grow into another moment: the frames are still linked, the extra speech is not
                joined, new_t0, new_t1 = [], t0, t1
                for f in add:
                    found[f.item_id].pop("joined_at_frame", None)
            windows = [u for u in units if u.kind == Kind.TRANSCRIPT_WINDOW] + joined
            windows.sort(key=lambda u: u.start_timestamp)
            notes = [u for u in units if u.kind == Kind.NOTES_SECTION]
            frames_in = sorted([u for u in units if u.kind == Kind.KEYFRAME] + add, key=lambda u: u.start_timestamp)
            new_units = notes + windows + frames_in
            new_id = moment_id(m.lecture_id, new_t0, new_t1)
            del asm.evidence[m.moment_id]
            m.moment_id, m.t0, m.t1 = new_id, new_t0, new_t1
            m.units, m.kinds = [u.item_id for u in new_units], sorted({u.kind.value for u in new_units})
            asm.evidence[new_id] = new_units

    # -- search ---------------------------------------------------------------------
    def search(self, text: str, qvec: Optional[np.ndarray], principal: Principal, lecture_ids: Optional[Sequence[str]] = None, required_kinds: Sequence[str] = ()) -> RetrievalResult:
        idx = self.index
        rankings: Dict[str, List[str]] = {}
        channels: List[str] = []
        if qvec is not None:
            rankings["dense_text"] = idx.dense(qvec, principal, list(TEXT_KINDS), self.depth, lecture_ids)
            channels.append("dense_text")
        rankings["bm25"] = idx.sparse(text, principal, list(TEXT_KINDS), self.depth, lecture_ids)
        channels.append("bm25")
        if qvec is not None and self.has_frames:
            rankings["dense_image"] = idx.dense(qvec, principal, [Kind.KEYFRAME.value], self.depth, lecture_ids)
            channels.append("dense_image")
        fused = rrf(rankings, CHANNEL_WEIGHTS)
        qn = None if qvec is None else np.asarray(qvec, dtype=np.float64) / np.linalg.norm(qvec)
        cos = {i: (float(np.dot(qn, idx.vec[i])) if qn is not None else 0.0) for i, _ in fused}
        best: Dict[str, float] = {}
        for i, _ in fused:
            k = idx.units[i].kind.value
            best[k] = max(best.get(k, 1e-9), cos[i])
        cands: List[Candidate] = []
        frames_taken = 0
        for i, s in fused:
            u = idx.units[i]
            rel = 0.0 if qn is None else max(0.0, cos[i]) / best[u.kind.value]
            if qn is None:                                          # lexical only: the fused score normalised by the best
                rel = s / fused[0][1]
            if u.kind == Kind.KEYFRAME:
                frames_taken += 1
                if frames_taken > self.frame_top:
                    continue
            cands.append(Candidate(i, u.kind.value, round(rel, 4), round(cos[i], 4), {ch: r.index(i) + 1 for ch, r in rankings.items() if i in r}))
        kept = [c for c in cands if c.relevance >= self.floor]
        text_kept = [c for c in kept if c.kind in TEXT_KINDS]
        seeds = text_kept if (self.text_anchored and text_kept) else kept
        asm = assemble([(idx.units[c.unit_id], c.relevance) for c in seeds], idx.store, self.cfg, required_kinds)
        evidence: List[Dict[str, Any]] = []
        removed_all: List[Dict[str, Any]] = []
        found = {c.unit_id: dict(c.channels) for c in cands}
        if self.text_anchored and text_kept and self.has_frames and self.link_frames > 0:
            self._link_frames(asm, qn, principal, lecture_ids, found, {c.unit_id for c in cands if c.relevance >= 0.5 * self.floor})
        if self.standalone_notes:
            self._add_standalone_notes(asm, kept, rankings, channels, found)
        for m in asm.moments:
            units, removed = dedupe_units(asm.evidence[m.moment_id])
            removed_all += removed
            asm.evidence[m.moment_id] = units                       # what is packed and read is the deduplicated evidence
            evidence.append({"moment_id": m.moment_id, "lecture_id": m.lecture_id, "t0": m.t0, "t1": m.t1, "score": m.score, "kinds": sorted({u.kind.value for u in units}),
                             "completeness": m.completeness, "links_used": m.links_used, "units": [self.provenance(u, found.get(u.item_id)) for u in units], "seed_kinds": m.seed_kinds, **({"standalone": True} if m.standalone else {})})
        caveats = ["relevance is uncalibrated (no reranker): a floor on the normalised cosine stands in for it"]
        if not self.has_frames:
            caveats.append("the index holds no frame vectors: this is a text retriever, not a cross-modal one")
        if qvec is None:
            caveats.append("no question vector: lexical channel only")
        if self.label == SYNTHETIC_OMNI:
            caveats.append("SIMULATED vectors with the cross-modal alignment built in: says nothing about the real embedder")
        return RetrievalResult(self.label, text, channels, cands, asm, evidence, removed_all, caveats)
