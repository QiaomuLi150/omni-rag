"""M6 evaluation harness: the frozen cases through the INTEGRATED Omni stack in four arms, with a per-stage funnel per (case, arm).  PREPARED AND REHEARSED ON THE CPU; a real run needs its own authorisation.

    python -m research.experiments.omni_m6_eval budget                    # the plan, the exact expected call counts (from a CPU rehearsal) and the proposed ceilings; prints the plan hash
    python -m research.experiments.omni_m6_eval rehearse [--out DIR]      # everything with stand-in services (no model, no network); proves the wiring, the counts and the records
    python -m research.experiments.omni_m6_eval run --authorized-by NAME --plan-sha HASH --confirm-ceilings [--out DIR]     # REAL services; refuses without all three
    python -m research.experiments.omni_m6_eval funnel --records DIR [--reviews FILE]      # recompute the funnel table from saved records (+ a person's judgements)
    python -m research.experiments.omni_m6_eval sheet --records DIR --out FILE             # the blinded review sheet

Arms (per frozen case; ``research.experiments.omni_m6_manifest`` decides which apply):
  normal        the integrated runner over isolated corpora: DocumentChannel over ``LocalDocBackend`` (own on-disk vectors, no reranker, no shared Qdrant), AVChannel over an isolated local AVIndex, LectureChannel over the lecture
                index with saved question vectors; the runner's own reader, observer, grounding guard and claim contract, unchanged
  oracle        retrieval bypassed: the authorised GOLD source is injected into the SAME reader path (text pages / the gold recording's windows / the lecture moments that overlap the gold span; for a visual page the gold page IMAGE goes to
                the same Qwen reader).  It separates "the reader could not use the evidence" from "the system did not find it"
  closed_book   no external evidence at all: the same Qwen reader gets the question alone.  It measures how much a model answers without the system
  leave_one_modality_out   the audio is withheld from the observer (Clotho: no observer, so the recording is delivered as its neutral title only) or the lecture clip is observed with its audio silenced / its pictures greyed
Isolation: the document pools, the audio corpus and the lecture index live in the output folder; the shared Qdrant, the live :8000-:8004 products and every FINAL dataset are not touched; the embedding, reader and observer servers
are called directly through counting proxies that refuse everything outside the plan.  Concurrency one, no automatic retries, nothing re-run or adjusted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from research.experiments import omni_m5a_accept as A
from research.experiments import omni_m5a_smoke as S5
from research.experiments import omni_m6_manifest as MF
from research.experiments.omni_m5a_smoke import CeilingExceeded, CompositeEmbedders, CountingAudio, CountingProvider, CountingTransport, Ledger
from src.omni import funnel as FN

ROOT = A.ROOT
M6 = ROOT / "docs" / "sdd" / "omni" / "m6"
LECTURE_ROOT = MF.LECTURE_ROOT
DOC_INSTRUCTION = {"text_fin": None, "text_retr": None, "docimg": "Find a document page that answers the given question."}          # the live registry's defaults by kind of corpus (src/search/corpus_registry.py)
RUN_CONFIG = {"embed_batch": 1, "embed_batch_note": "one document per request: whether a vector depends on its batch mates is not known (docs/sdd/OMNI_E1_REQUEST.md), so no batch confound; the ingester default of 16 would need ~11 instead of ~151 calls", "k_documents": 6, "doc_instruction": DOC_INSTRUCTION, "request_deadline_s": 120.0, "scope_audio": "corpus:m6_audio", "corpus_audio": "m6_audio", "audio_title": "audio recording <sha256[:8]>",
              "query_embedding_cache": "an identical (text, instruction) is embedded once per run; later arms reuse the vector (the ledger counts real calls only)",
              "closed_book_prompt": "Answer the question below from your own knowledge only. No document, recording or image is provided. If you cannot know the answer, say that you cannot determine it.\n\nQuestion: {q}\n\nAnswer:"}
CEILINGS: Dict[str, int] = {"embedding": 0, "reranker": 0, "shared_qdrant": 0, "minicpmo": 0, "qwen": 0}      # filled by ``proposed_ceilings`` from the rehearsal


# ================================================================================================================================================================================================
# isolated stores
# ================================================================================================================================================================================================
class MemoProvider:
    """Caches ``embed_text`` by (text, instruction): the same question is embedded once per run.  Wraps the COUNTING provider, so a cache hit costs no call and is not counted."""

    def __init__(self, inner: Any):
        self.inner, self.cache, self.hits = inner, {}, 0

    def embed_text(self, texts, instruction=None):
        keys = [(t, instruction) for t in texts]
        if keys and all(k in self.cache for k in keys):
            self.hits += 1
            return SimpleNamespace(vectors=[self.cache[k] for k in keys])
        r = self.inner.embed_text(texts, instruction=instruction)
        for k, v in zip(keys, r.vectors):
            self.cache[k] = v
        return r

    def __getattr__(self, name: str):
        return getattr(self.inner, name)


def _unit(v: Any) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v)
    return v / n if n else v


class LocalDocIndex:
    """One pool of documents with their vectors on disk (``vectors.npz`` + ``meta.json``).  Exact cosine, no approximate index: the pools hold tens of items."""

    def __init__(self, pool_id: str, kind: str, ids: List[str], meta: Dict[str, Dict[str, Any]], vectors: np.ndarray):
        self.pool_id, self.kind, self.ids, self.meta, self.vectors = pool_id, kind, ids, meta, vectors

    @classmethod
    def build(cls, pool_id: str, pool: Dict[str, Any], corp: Dict[str, Any], cases_by_corpus: Dict[str, Dict[str, Any]], provider: Any, out_dir: Path, batch: int) -> "LocalDocIndex":
        d = Path(out_dir) / pool_id
        sig = hashlib.sha256(json.dumps([pool["items"], pool["kind"]], sort_keys=True).encode()).hexdigest()
        if (d / "meta.json").exists() and json.loads((d / "meta.json").read_text()).get("sig") == sig:
            return cls.load(d)
        from src.gateway.base import MultimodalInputItem

        ids, meta, texts = [], {}, []
        for it in pool["items"]:
            cid = it["corpus_id"]
            c = corp[cid]
            if pool["kind"] == "docimg":
                meta[cid] = {"text": "", "image_path": c["source_asset_path"], "role": it["role"], "dataset": c["dataset_name"]}
            elif pool["kind"] == "text_fin":
                page = MF.render_page(cases_by_corpus[cid])
                meta[cid] = {"text": page, "image_path": None, "role": it["role"], "dataset": c["dataset_name"]}
            else:
                meta[cid] = {"text": ((c.get("title") or "") + "\n" + (c.get("text") or "")).strip(), "image_path": None, "role": it["role"], "dataset": c["dataset_name"]}
            ids.append(cid)
        vecs: List[np.ndarray] = []
        if pool["kind"] == "docimg":
            for cid in ids:                                                       # one image per request (the served embedder takes one image per input)
                vecs.append(_unit(provider.embed_multimodal([MultimodalInputItem(image_path=meta[cid]["image_path"])]).vectors[0]))
        else:
            for i in range(0, len(ids), batch):
                vecs += [_unit(v) for v in provider.embed_text([meta[c]["text"] for c in ids[i:i + batch]]).vectors]       # DOCUMENT form: no instruction
        d.mkdir(parents=True, exist_ok=True)
        np.savez(d / "vectors.npz", v=np.stack(vecs))
        (d / "meta.json").write_text(json.dumps({"sig": sig, "pool_id": pool_id, "kind": pool["kind"], "ids": ids, "meta": meta}, indent=1))
        return cls(pool_id, pool["kind"], ids, meta, np.stack(vecs))

    @classmethod
    def load(cls, d: Path) -> "LocalDocIndex":
        m = json.loads((Path(d) / "meta.json").read_text())
        return cls(m["pool_id"], m["kind"], m["ids"], m["meta"], np.load(Path(d) / "vectors.npz")["v"])

    def search(self, qvec: Any, k: int, exclude: Sequence[str] = ()) -> List[Tuple[str, float]]:
        q = _unit(qvec)
        sims = self.vectors @ q
        order = [i for i in np.argsort(-sims, kind="stable") if self.ids[i] not in set(exclude)]
        return [(self.ids[i], float(sims[i])) for i in order[:k]]


class LocalDocBackend:
    """The ``run_retrieval`` callable of ``DocumentChannel`` over the local pools: the same controller-shaped dict the live backend returns, with the dense cosine as the only native score (no reranker)."""

    def __init__(self, pools: Dict[str, LocalDocIndex], provider: Any, exclude: Sequence[str] = (), only: Optional[Sequence[str]] = None):
        self.pools, self.provider, self.exclude, self.only = pools, provider, set(exclude), list(only) if only is not None else None
        self.calls: List[Dict[str, Any]] = []

    def __call__(self, query: str, scope: str, deadline_s: float, request_id: str, opts: Dict[str, Any], attachments: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        idx = self.pools[scope]
        k = int(opts.get("max_evidence_segments") or RUN_CONFIG["k_documents"])
        if self.only is not None:                                              # oracle: the gold items, nothing is searched, no query is embedded
            hits = [(i, 1.0 - 0.01 * n) for n, i in enumerate(self.only) if i in idx.meta][:k]
        else:
            qv = self.provider.embed_text([query], instruction=DOC_INSTRUCTION[idx.kind]).vectors[0]
            hits = idx.search(qv, k, self.exclude)
        self.calls.append({"query": query, "scope": scope, "hits": [h[0] for h in hits]})
        ev = []
        for rank, (cid, sc) in enumerate(hits, 1):
            m = idx.meta[cid]
            ev.append({"candidate_id": cid, "source_id": cid, "page_number": 1, "modality": "IMAGE" if idx.kind == "docimg" else "PDF_PAGE", "text": m["text"], "image_path": m["image_path"], "dense_score": round(sc, 6), "first_stage_rank": rank})
        return {"outcome": "ANSWERED_SUPPORTED", "evidence": ev, "answer": "Retrieved (retrieval_only mode)", "telemetry": {"stage_ledger": [], "primary_failure_reason": "NONE"}}


# ================================================================================================================================================================================================
# the stacks
# ================================================================================================================================================================================================
def clotho_access(name: str, R: Dict[str, Any]) -> Dict[str, Any]:
    row = R["meta"][name]
    ok, key = MF.clotho_ok(name, str(S5.A.CLOTHO / name), R)
    if not ok:
        raise S5.RightsNotEstablished(f"{name}: {key}")
    att = f"{row['manufacturer']}, {row['sound_link']}, {row['license']}" + (" (attribution required)" if key == "CC-BY-3.0" else "")
    return dict(acl_scope=RUN_CONFIG["scope_audio"], licence_key=key, rights_status="cleared", attribution=att, recorded_by="M6 harness (per-file licence + both hash records)",
                basis=f"per-file licence in the Clotho-AQA metadata: {row['license']}; hash equals the acquisition provenance and the P29A manifest", rights_source=str(S5.CLOTHO_META),
                restrictions="private noncommercial research evaluation on this machine; export, redistribution and public serving disabled", allowed_uses=list(S5.USES))


def build_audio(pool: Dict[str, Any], corp: Dict[str, Any], emb: Any, out_dir: Path, ledger: Ledger, principal_scope: str) -> SimpleNamespace:
    from src.omni.av_channel import AVChannel, AVCorpus, AVMediaStore
    from src.omni.av_contract import AccessRecord
    from src.omni.av_ingest import AssetSpec, AVIngestor
    from src.omni.av_store import AVCatalogue, AVIndex
    from src.security.principals import Principal

    R = MF.clotho_rights()
    cat = AVCatalogue(out_dir / "catalogue", RUN_CONFIG["corpus_audio"])
    idx = AVIndex.local(f"av_{RUN_CONFIG['corpus_audio']}_v1", str(out_dir / "qdrant"))
    idx.create()
    roots = [Path(S5.A.CLOTHO).resolve()]
    ing = AVIngestor(cat, idx, emb, out_dir / "frames", transcriber=None, approved_roots=roots)
    amap: Dict[str, str] = {}
    if not cat.assets:
        for it in pool["items"]:
            name = corp[it["corpus_id"]]["source_id"]
            sha8 = MF.sha_file(Path(S5.A.CLOTHO) / name)[:8]
            rep = ing.ingest(AssetSpec(str(Path(S5.A.CLOTHO) / name), RUN_CONFIG["corpus_audio"], AccessRecord(**clotho_access(name, R)), {"origin": "M6 pool (Clotho-AQA, per-file licence)"}, title=f"audio recording {sha8}", speech=False))
            if rep.status != "ingested":
                raise RuntimeError(f"{name} was refused at ingestion: {rep.to_dict()}")
    for a in cat.assets.values():
        amap[f"Clotho:{Path(a.path).name}"] = a.asset_id
    principal = Principal("m6", frozenset({principal_scope}))
    media = AVMediaStore(cat, roots, out_dir / "work")
    corpus = AVCorpus(cat, idx, media)
    return SimpleNamespace(cat=cat, idx=idx, corpus=corpus, principal=principal, asset_map=amap, name=RUN_CONFIG["corpus_audio"], emb=emb)


class OracleAVChannel:
    """Retrieval bypassed: the windows of the GOLD recording (time order), with the sibling windows listed so the observer reads the whole short clip.  Everything after retrieval is the unchanged runner."""

    name, backend, accepts, accepts_bundle = "av", "av_corpus", frozenset({"text"}), False

    def __init__(self, inner: Any, gold_assets: Sequence[str]):
        self.inner, self.gold = inner, set(gold_assets)

    def search(self, query: str, spec: Dict[str, Any], quota: int, deadline_s: float, request_id: str, bundle: Any = None):
        from src.omni.av_contract import effective_access
        from src.omni.channels import EMPTY, OK, ChannelResult

        corp = self.inner.corpora[spec["corpus"]]
        cat, principal = corp.catalogue, self.inner._principal()
        segs = sorted((s for s in cat.segments.values() if s.asset_id in self.gold), key=lambda s: (s.asset_id, s.t0))
        for s in segs:
            effective_access(cat.asset_of(s), principal, "retrieval")
            corp.media.present(cat.asset_of(s))
        cands = []
        for n, s in enumerate(segs, 1):
            c = self.inner._candidate(n, spec["corpus"], s, cat.asset_of(s), {"rrf": 0.0, "ranks": {}, "scores": {}})
            c.extra["components"] = ["text"]
            c.extra["windows"] = [{"segment_id": x.segment_id, "t0": x.t0, "t1": x.t1, "best_list_rank": i, "ranks": {}, "primary": x.segment_id == s.segment_id} for i, x in enumerate(segs, 1) if x.asset_id == s.asset_id][:3]
            cands.append(c)
        return ChannelResult("av", "av_corpus", OK if cands else EMPTY, cands[:quota], searched={"corpus": spec["corpus"], "spaces": [], "lists": [], "searched": True, "oracle": True}, calls={"embedding": 0, "audio_text_embedding": 0, "qdrant_reads": 0},
                             quota=quota, detail={"oracle": True, "components": {}, "agreement": None, "space_lists": {}})


class ExcludeAVChannel:
    """Leave-gold-out: the real channel with the gold recording's windows removed from what it returns (the distractors stay)."""

    name, backend, accepts, accepts_bundle = "av", "av_corpus", frozenset({"text"}), False

    def __init__(self, inner: Any, gold_assets: Sequence[str]):
        self.inner, self.gold = inner, set(gold_assets)

    def search(self, query: str, spec: Dict[str, Any], quota: int, deadline_s: float, request_id: str, bundle: Any = None):
        r = self.inner.search(query, spec, quota + 4, deadline_s, request_id, bundle) if getattr(self.inner, "accepts_bundle", False) else self.inner.search(query, spec, quota + 4, deadline_s, request_id)
        keep = [c for c in r.candidates if c.extra.get("asset_id") not in self.gold]
        for n, c in enumerate(keep, 1):
            c.native_rank = n
        r.notes.append(f"leave-gold-out: {len(r.candidates) - len(keep)} window(s) of the gold recording were removed from the results")
        r.candidates = keep[:quota]
        return r


class FilterLectureChannel:
    """Oracle for lectures: the real channel asked for many moments, then only the moments that overlap the gold span / are the gold notes section are kept (renumbered)."""

    name, backend, accepts, accepts_bundle = "lecture", "lecture", frozenset({"text"}), False

    def __init__(self, inner: Any, refs: Sequence[Dict[str, Any]]):
        self.inner, self.refs = inner, list(refs)
        self.dropped = 0

    def _gold(self, c: Any) -> bool:
        for r in self.refs:
            loc = c.locator or {}
            if r["kind"] == "span" and loc.get("t0") is not None and min(loc["t1"], r["t1"]) - max(loc["t0"], r["t0"]) > 0:
                return True
            if r["kind"] == "frame_time" and loc.get("t0") is not None and loc["t0"] - 1.0 <= r["value"] <= loc["t1"] + 1.0:
                return True
            if r["kind"] == "prefix" and (str(c.candidate_id).startswith(r["value"]) or r["value"] in [str(u) for u in (c.extra or {}).get("units", [])]):
                return True
        return False

    def search(self, query: str, spec: Dict[str, Any], quota: int, deadline_s: float, request_id: str, bundle: Any = None):
        r = self.inner.search(query, spec, 200, deadline_s, request_id)
        keep = [c for c in r.candidates if self._gold(c)]
        self.dropped = len(r.candidates) - len(keep)
        for n, c in enumerate(keep, 1):
            c.native_rank = n
        r.notes.append(f"oracle: {self.dropped} retrieved moment(s) that are not the gold evidence were removed" + ("" if keep else "; NO retrieved moment is the gold evidence, the oracle has nothing to inject"))
        r.candidates = keep[:quota]
        return r


class RecordingLectureTransport:
    """Rehearsal stand-in for the lecture audio-video endpoint (the real run uses the HTTP transport)."""

    def __init__(self) -> None:
        self.requests: List[Dict[str, Any]] = []

    def post(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        self.requests.append({"messages": len(payload["messages"])})
        return {"choices": [{"message": {"content": "- (rehearsal) the lecturer writes a result down and reuses it [t=16:10]"}, "finish_reason": "stop"}]}


def build_lecture(tmp: Path, transport: Any, vectors: Dict[str, np.ndarray], provider: Any) -> SimpleNamespace:
    """The lecture backend on the CPU exactly as the M4 offline harness builds it; question vectors are the saved ones where they exist."""
    from bench.lecturebench.staging import StagingIndex
    from src.lectures import mvp, retriever as rt
    from src.lectures.http_service import QUERY_INSTRUCTION, load_av_windows
    from src.lectures.provenance import CorpusManifest
    from src.security.principals import Principal

    root, e1 = LECTURE_ROOT, LECTURE_ROOT / "_e1"
    excl = mvp.lecture_exclusions(root)
    timed = lambda u: u.start_timestamp is not None and u.end_timestamp is not None
    idx = StagingIndex.build(root, e1, tmp / "lecture_index", exclude=lambda u: timed(u) and bool(mvp.interval_exclusion(excl, u.lecture_id, u.start_timestamp, u.end_timestamp)))
    retr = rt.MomentRetriever(idx, rt.REAL_OMNI, CorpusManifest.read(root / "manifest.json"), floor=0.8)
    svc = SimpleNamespace(retriever=retr, principal=Principal("lecture-service", frozenset({"course:ocw6006s20"})), index=idx, lecture_ids=["ocw6006s20_l15"], settings=SimpleNamespace(root=root), av_transport=transport,
                          workdir_base=tmp, exclusions=excl, av_windows=load_av_windows(root))

    from src.lectures.moments import AssembleConfig

    wide = rt.MomentRetriever(idx, rt.REAL_OMNI, CorpusManifest.read(root / "manifest.json"), assemble_cfg=AssembleConfig(max_moments=40, max_span_s=90.0), floor=0.0, depth=300, standalone_top=30, max_standalone=20)
    oracle_svc = SimpleNamespace(**{**svc.__dict__, "retriever": wide})            # the oracle looks through a much wider net (no floor, 40 moments, 20 standalone notes) so that the gold moment is there to be injected

    def embed_query(_svc: Any, q: str) -> Any:
        if q in vectors:
            return np.asarray(vectors[q], dtype=np.float64)
        return np.asarray(provider.embed_text([q], instruction=QUERY_INSTRUCTION).vectors[0], dtype=np.float64)

    return SimpleNamespace(svc=svc, oracle_svc=oracle_svc, idx=idx, embed_query=embed_query)


def saved_lecture_vectors() -> Dict[str, np.ndarray]:
    qs = json.load(open(LECTURE_ROOT / "_eval_l15_v2" / "grading_package" / "question_set_frozen.json"))
    z = np.load(LECTURE_ROOT / "_eval_l15_v2" / "question_vectors.npz", allow_pickle=True)
    byid = {str(i): v for i, v in zip(z["ids"], z["vectors"])}
    return {q["question"]: byid[q["id"]] for q in qs["questions"] if q["id"] in byid}


# ================================================================================================================================================================================================
# gold references, arms
# ================================================================================================================================================================================================
def gold_refs(case: Dict[str, Any], stacks: SimpleNamespace) -> List[Dict[str, Any]]:
    g = case["gold"]
    if case["stratum"] == "negative":
        return []
    if case["pool"] == "lecture_l15":
        refs = [{"kind": "span", "t0": float(a), "t1": float(b)} for a, b in g.get("speech_spans_s", [])]
        refs += [{"kind": "prefix", "value": s} for s in g.get("notes_sections_any_of", [])]
        refs += [{"kind": "frame_time", "value": int(s.rsplit(":", 1)[1]) / 1000.0} for s in g.get("board_frames_any_of", [])]        # the id's digits are milliseconds (kf:000852852 = 14:12)
        return refs
    if case["pool"] == "audio":
        return [{"kind": "source_id", "value": stacks.audio.asset_map[i]} for i in g["corpus_ids"]]
    return [{"kind": "entry_id", "value": i} for i in g["corpus_ids"]]


def base_gold(case: Dict[str, Any]) -> List[str]:
    """The corpus ids of the gold evidence: the case's own, or - for a negative built from a validation case - the base case's (what leave-gold-out removes)."""
    return list(case["gold"].get("corpus_ids") or case["gold"].get("base_case_gold_corpus_ids") or [])


def gold_asset_ids(case: Dict[str, Any], stacks: SimpleNamespace) -> List[str]:
    return [stacks.audio.asset_map[i] for i in base_gold(case)] if case["pool"] == "audio" else []


def make_runner(case: Dict[str, Any], arm: str, variant: Optional[str], stacks: SimpleNamespace, reader: Any, cfg: Any) -> Tuple[Any, List[Dict[str, Any]]]:
    from src.omni.av_channel import AVChannel
    from src.omni.av_observer import AVObserver
    from src.omni.channels import DocumentChannel, LectureChannel
    from src.omni.multichannel import MultiChannelRunner
    from src.omni.observer import LectureObserver

    ch = case["channels"][0]
    spec: List[Dict[str, Any]]
    gold_ids = base_gold(case)
    if ch["channel"] == "document":
        be = LocalDocBackend(stacks.pools, stacks.memo, exclude=gold_ids if ch.get("exclude_gold") else (), only=gold_ids if arm == "oracle" else None)
        channels = {"document": DocumentChannel(be, tuple(stacks.pools))}
        spec = [{"channel": "document", "corpus_scope": ch["pool"]}]
        return MultiChannelRunner(channels, None, reader, cfg), spec
    if ch["channel"] == "av":
        a = stacks.audio
        real = AVChannel({a.name: a.corpus}, lambda: a.principal, a.emb)
        inner = OracleAVChannel(real, gold_asset_ids(case, stacks)) if arm == "oracle" else ExcludeAVChannel(real, gold_asset_ids(case, stacks)) if ch.get("exclude_gold") else real
        obs = None if (arm == "leave_one_modality_out") else AVObserver({a.name: a.corpus}, lambda: a.principal, av_transport=stacks.counting_joint, audio_transport=stacks.counting_audio, workdir_base=stacks.work, real_endpoint=stacks.real)
        return MultiChannelRunner({"av": inner}, None, reader, cfg, av_observer=obs), [{"channel": "av", "corpus": a.name}]
    lec = LectureChannel(lambda: stacks.lecture.svc, embed_query=stacks.lecture.embed_query)
    chan: Any = FilterLectureChannel(LectureChannel(lambda: stacks.lecture.oracle_svc, embed_query=stacks.lecture.embed_query), gold_refs(case, stacks)) if arm == "oracle" else lec
    ablate = {"audio": "audio", "video": "video"}.get(variant or "")
    observer = LectureObserver(lambda: stacks.lecture.svc, ablate=ablate)
    return MultiChannelRunner({"lecture": chan}, observer, reader, cfg), [dict(ch, channel="lecture", lectures=ch["lectures"])]


def closed_book(case: Dict[str, Any], provider: Any) -> Dict[str, Any]:
    from src.omni.grounding import ABSTAIN

    prompt = RUN_CONFIG["closed_book_prompt"].format(q=case["query"])
    t0 = time.perf_counter()
    g = provider.generate(prompt, media=None, max_tokens=420)
    text = g.text
    ident = {"model": getattr(g, "model", None), "finish_reason": getattr(g, "finish_reason", None), "prompt_tokens": getattr(g, "prompt_tokens", None), "completion_tokens": getattr(g, "completion_tokens", None), "max_tokens": 420}     # M7: the model that answered is recorded for closed-book calls too
    return {"outcome": "answered", "outcome_code": "CLOSED_BOOK_UNCLASSIFIED", "answer": text, "answer_raw": text, "manifest": {"schema": "omni.evidence_manifest/v1", "entries": [], "synthetic_direct_reader_path": True}, "reader_calls": [{"stage": "final_reader", "status": "ok", "raw_text": text, "latency_ms": round((time.perf_counter() - t0) * 1000, 1), **ident}],
            "citations": {"valid_ids": []}, "claim_status": None, "arm_note": "no evidence by design; the grounding guard does not apply", "declined_hint_NOT_A_CLASSIFICATION": bool(ABSTAIN.search(text or ""))}


# ================================================================================================================================================================================================
# planning
# ================================================================================================================================================================================================
def load_eligibility() -> Dict[str, Any]:
    p = M6 / "eligibility.json"
    if hashlib.sha256(p.read_bytes()).hexdigest() != (M6 / "ELIGIBILITY.sha256").read_text().split()[0]:
        raise SystemExit("refused: the recorded eligibility decisions changed")
    return json.loads(p.read_text())


def requests_of(manifest: Dict[str, Any], elig: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """Every (case, arm, variant) request of the plan, in a fixed order.  A case the eligibility record calls NOT evaluable (gold evidence outside the authorised windows) contributes no request and no model call."""
    elig = elig if elig is not None else load_eligibility()
    out = []
    for c in manifest["cases"]:
        e = elig["cases"][c["id"]]
        if not e["evaluable"]:
            continue
        for arm in c["arms"]:
            if arm == "leave_one_modality_out" and c["pool"] == "lecture_l15":
                out += [{"case": c["id"], "arm": arm, "variant": "audio"}, {"case": c["id"], "arm": arm, "variant": "video"}]
            else:
                out.append({"case": c["id"], "arm": arm, "variant": None})
    return out


def plan(manifest: Dict[str, Any]) -> Dict[str, Any]:
    elig = load_eligibility()
    reqs = requests_of(manifest, elig)
    by = {c["id"]: c for c in manifest["cases"]}
    kinds = lambda r: by[r["case"]]["channels"][0]["channel"]
    ub = {"qwen": 0, "minicpmo": 0, "embedding_queries": 0}
    for r in reqs:
        c, ch = by[r["case"]], kinds(r)
        if r["arm"] == "closed_book":
            ub["qwen"] += 1
        else:
            ub["qwen"] += 1                                                       # at most one final-reader request per runner request
            if ch in ("av", "lecture") and not (r["arm"] == "leave_one_modality_out" and ch == "av"):
                ub["minicpmo"] += 1                                               # at most one observer request
        if r["arm"] == "normal" and ch in ("document", "av"):
            ub["embedding_queries"] += 1
    ub["embedding_queries"] += 1                                                  # the one lecture question without a saved vector
    h = hashlib.sha256(json.dumps({"manifest": (M6 / "MANIFEST.sha256").read_text().split()[0], "eligibility": (M6 / "ELIGIBILITY.sha256").read_text().split()[0], "run_config": RUN_CONFIG, "requests": reqs, "page_images": True}, sort_keys=True).encode()).hexdigest()
    return {"manifest_sha256": (M6 / "MANIFEST.sha256").read_text().split()[0], "eligibility_sha256": (M6 / "ELIGIBILITY.sha256").read_text().split()[0], "not_evaluable": elig["not_evaluable"], "requests": reqs, "n_requests": len(reqs), "upper_bounds": ub, "plan_sha256": h}


# ================================================================================================================================================================================================
# execution
# ================================================================================================================================================================================================
def execute(provider: Any, joint_transport: Any, audio_transport: Callable[[str, str], str], audio_embedders: Any, lecture_transport: Any, out_dir: Path, ledger: Ledger, real: bool,
            only: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    from src.omni.av_wiring import RealAVEmbedders
    from src.omni.multichannel import MultiConfig, QwenFinalReader

    out_dir = Path(out_dir)
    (out_dir / "records").mkdir(parents=True, exist_ok=True)
    manifest = json.loads((M6 / "manifest.json").read_text())
    if hashlib.sha256((M6 / "manifest.json").read_bytes()).hexdigest() != (M6 / "MANIFEST.sha256").read_text().split()[0]:
        raise SystemExit("refused: the frozen manifest changed")
    pl = plan(manifest)
    elig = load_eligibility()
    dev = {c["case_id"]: c for c in MF.load_dev()}
    corp = MF.load_corpus()
    cases_by_corpus = {}
    for c in dev.values():
        for cid in c["relevant_corpus_ids"]:
            cases_by_corpus.setdefault(cid, c)
    rec: Dict[str, Any] = {"schema": "omni.m6_run/v1", "real": real, "plan_sha256": pl["plan_sha256"], "manifest_sha256": pl["manifest_sha256"], "eligibility_sha256": pl["eligibility_sha256"], "not_evaluable": pl["not_evaluable"], "ceilings": ledger.ceilings, "records": [], "stopped": None, "build": {}}
    cp = CountingProvider(provider, ledger)
    memo = MemoProvider(cp)
    audio = None
    try:
        t_build = time.perf_counter()
        pools = {pid: LocalDocIndex.build(pid, p, corp, cases_by_corpus, cp, out_dir / "pools", RUN_CONFIG["embed_batch"]) for pid, p in manifest["pools"].items() if p["kind"] != "audio"}
        rec["build"]["document_pools"] = {pid: {"items": len(ix.ids), "ledger_after": dict(ledger.counts)} for pid, ix in pools.items()}
        emb = CompositeEmbedders(RealAVEmbedders(memo), audio_embedders, ledger)
        audio = build_audio(manifest["pools"]["audio"], corp, emb, out_dir / "audio", ledger, RUN_CONFIG["scope_audio"])
        rec["build"]["audio"] = {"assets": len(audio.cat.assets), "segments": len(audio.cat.segments), "ledger_after": dict(ledger.counts), "asset_map": audio.asset_map}
        vecs = saved_lecture_vectors()
        if not real:                                                          # the rehearsal has no embedding service: the M4 question borrows the stored E1 vector of a notes title so the audio-video path can be exercised
            from bench.lecturebench.staging import weak_label_questions

            vecs[next(c["query"] for c in manifest["cases"] if c["id"] == "L15_m4_reuse")] = weak_label_questions(LECTURE_ROOT, LECTURE_ROOT / "_e1")[1]("Re-using Subproblem Solutions")
        lecture = build_lecture(out_dir, CountingTransport(lecture_transport, ledger), vecs, memo)
        stacks = SimpleNamespace(pools=pools, memo=memo, audio=audio, lecture=lecture, work=out_dir, real=real, counting_joint=CountingTransport(joint_transport, ledger), counting_audio=CountingAudio(audio_transport, ledger))
        rec["build"]["seconds"] = round(time.perf_counter() - t_build, 1)
        img_dirs = sorted({str(Path(m["image_path"]).resolve().parent) for ix in pools.values() if ix.kind == "docimg" for m in ix.meta.values() if m.get("image_path")})
        cfg = MultiConfig(media_roots=tuple(img_dirs))                         # least privilege: the folders that hold the pool's page images, nothing wider
        rec["build"]["media_roots_for_page_images"] = img_dirs
        by = {c["id"]: c for c in manifest["cases"]}
        reader = QwenFinalReader(memo)
        for rq in pl["requests"]:
            if only and rq["case"] not in only:
                continue
            case, arm, var = by[rq["case"]], rq["arm"], rq["variant"]
            snap, t0 = dict(ledger.counts), time.perf_counter()
            entry: Dict[str, Any] = {"case": case["id"], "arm": arm, "variant": var}
            try:
                if arm == "closed_book":
                    res = closed_book(case, memo)
                else:
                    runner, spec = make_runner(case, arm, var, stacks, reader, cfg)
                    res = runner.run(case["query"], spec, f"m6-{case['id']}-{arm}{('-' + var) if var else ''}", RUN_CONFIG["request_deadline_s"])
                    if arm == "oracle" and isinstance(runner.channels.get("lecture"), FilterLectureChannel):
                        res["oracle_dropped_moments"] = runner.channels["lecture"].dropped
            except CeilingExceeded:
                raise
            except Exception as exc:
                res = {"error": {"type": type(exc).__name__, "message": str(exc)[:400]}}
            refs = gold_refs(case, stacks)
            fun = FN.evaluate(res, case, refs, arm if var is None else f"{arm}:{var}")
            if "negative_validity" in elig["cases"][case["id"]]:
                fun["control_validity"] = elig["cases"][case["id"]]["negative_validity"]
            entry.update(request_s=round(time.perf_counter() - t0, 2), ledger_delta={k: ledger.counts[k] - snap.get(k, 0) for k in ledger.counts if ledger.counts[k] != snap.get(k, 0)}, funnel=fun, refs=refs, result=res)
            rec["records"].append({"case": case["id"], "arm": entry["arm"], "variant": var, "request_s": entry["request_s"], "ledger_delta": entry["ledger_delta"], "response": fun["stages"]["response"]["response_class"]})
            (out_dir / "records" / f"{case['id']}__{arm}{('_' + var) if var else ''}.json").write_text(json.dumps(entry, indent=1, default=str))
    except CeilingExceeded as exc:
        rec["stopped"] = {"reason": "ceiling", "message": str(exc)}
    except Exception as exc:
        rec["stopped"] = {"reason": type(exc).__name__, "message": str(exc)[:400]}
    finally:
        rec["ledger"] = dict(ledger.counts)
        rec["within_ceilings"] = all(ledger.counts.get(k, 0) <= v for k, v in ledger.ceilings.items())
        rec["ledger_calls"] = ledger.calls
        rec["query_embedding_cache_hits"] = memo.hits
        (out_dir / "m6_run.json").write_text(json.dumps(rec, indent=1, default=str))
        try:
            if audio is not None:
                audio.idx.client.close()
        except Exception:
            pass
    return rec


def rehearse(out_dir: Optional[Path] = None, ceilings: Optional[Dict[str, int]] = None, only: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    from bench import omni_av_fakes as F

    out = Path(out_dir) if out_dir else Path(tempfile.mkdtemp(prefix="m6_rehearsal_"))
    ledger = Ledger(ceilings or {"embedding": 10 ** 6, "reranker": 0, "shared_qdrant": 0, "minicpmo": 10 ** 6, "qwen": 10 ** 6})
    return execute(S5._FakeProvider(), F.PerceivingMiniCPMo(), F.PerceivingAudioTransport(), F.FakeEmbedders(audio_text=False), RecordingLectureTransport(), out, ledger, False, only)


def authorised_ceilings() -> Dict[str, int]:
    """The absolute ceilings the owner authorised (docs/sdd/omni/m6/ceilings.json); the plan's expected counts are below them and are reported next to them."""
    return json.loads((M6 / "ceilings.json").read_text())


def budget() -> Dict[str, Any]:
    manifest = json.loads((M6 / "manifest.json").read_text())
    pl = plan(manifest)
    reh = rehearse()
    ceil = authorised_ceilings()
    return {"plan_sha256": pl["plan_sha256"], "manifest_sha256": pl["manifest_sha256"], "eligibility_sha256": pl["eligibility_sha256"], "not_evaluable": pl["not_evaluable"], "n_cases": len(manifest["cases"]),
            "n_requests": pl["n_requests"], "requests_by_arm": {a: sum(1 for r in pl["requests"] if r["arm"] == a) for a in ("normal", "oracle", "closed_book", "leave_one_modality_out")},
            "rehearsal_counts_exact_for_embedding": {k: reh["ledger"].get(k) for k in ("embedding", "qwen", "minicpmo", "reranker", "shared_qdrant")}, "upper_bounds": pl["upper_bounds"], "authorised_absolute_ceilings": ceil,
            "within_ceilings": all(reh["ledger"].get(k, 0) <= v for k, v in ceil.items()) and pl["upper_bounds"]["qwen"] <= ceil["qwen"] and pl["upper_bounds"]["minicpmo"] <= ceil["minicpmo"],
            "embedding_breakdown": {"document_pools": {k: v["items"] for k, v in reh["build"]["document_pools"].items()}, "audio_assets": reh["build"]["audio"]["assets"], "audio_segments": reh["build"]["audio"]["segments"]},
            "concurrency": 1, "automatic_retries": 0, "stop_rule": "the first ceiling or authorisation violation or service error stops the run; records so far are kept; nothing is re-run or adjusted",
            "not_used": ["shared Qdrant", "reranker", "live :8000-:8004 as retrieval backends", "omni_patch.diff", "FINAL data", "MSR-VTT"]}


def run_real(authorized_by: str, plan_sha: str, out_dir: Path, ceilings: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
    from src.gateway.vllm_provider import VLLMProvider
    from src.lectures.avsync import HttpTransport
    from src.minicpmo_client import MiniCPMOClient
    from src.omni.av_wiring import RealAVEmbedders

    manifest = json.loads((M6 / "manifest.json").read_text())
    pl = plan(manifest)
    if plan_sha != pl["plan_sha256"]:
        raise SystemExit(f"refused: --plan-sha {plan_sha[:12]} is not the plan that `budget` printed ({pl['plan_sha256'][:12]})")
    for var, default in (("EMBEDDING_SERVICE_URL", "http://127.0.0.1:8001"), ("GENERATION_SERVICE_URL", "http://127.0.0.1:8003"), ("MMR_MINICPMO_BASE_URL", "http://127.0.0.1:8004")):
        if not re.match(r"^https?://(127\.0\.0\.1|localhost)(:\d+)?", os.environ.get(var, default)):
            raise SystemExit(f"refused: {var} is not a loopback endpoint")
    os.environ.setdefault("MMR_CLAP_DEVICE", "cpu")
    ceil = ceilings or json.loads((M6 / "ceilings.json").read_text())
    ledger = Ledger(ceil)
    provider = VLLMProvider(embedding_url=os.environ.get("EMBEDDING_SERVICE_URL", "http://127.0.0.1:8001"), generation_url=os.environ.get("GENERATION_SERVICE_URL", "http://127.0.0.1:8003"), max_retries=0, resend_on_500=False)
    mini = os.environ.get("MMR_MINICPMO_BASE_URL", "http://127.0.0.1:8004")
    client = MiniCPMOClient(base_url=mini, timeout=55.0)
    rec = execute(provider, HttpTransport(mini, timeout=55.0), lambda p, b: client.generate_audio(p, audio_base64=b, max_new_tokens=220)["text"], RealAVEmbedders(provider), HttpTransport(mini, timeout=55.0), Path(out_dir), ledger, True)
    rec["authorized_by"] = authorized_by
    (Path(out_dir) / "m6_run.json").write_text(json.dumps(rec, indent=1, default=str))
    return rec


# ================================================================================================================================================================================================
# funnel + review sheet from saved records
# ================================================================================================================================================================================================
def load_records(d: Path) -> List[Dict[str, Any]]:
    return [json.loads(p.read_text()) for p in sorted((Path(d) / "records").glob("*.json"))]


def refunnel(records_dir: Path, reviews: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    manifest = json.loads((M6 / "manifest.json").read_text())
    by = {c["id"]: c for c in manifest["cases"]}
    out = []
    for r in load_records(records_dir):
        rv = ((reviews or {}).get(r["case"]) or {}).get(r["arm"])
        out.append(FN.evaluate(r["result"], by[r["case"]], r["refs"], r["arm"] + (":" + r["variant"] if r.get("variant") else ""), rv))
    return out


def review_sheet(records_dir: Path, out: Path, seed: str = MF.SEED) -> Dict[str, Any]:
    """One section per case; the answers of all arms in a seeded random order under neutral letters (the arm is not shown), each with the question, the gold, the evidence that was DELIVERED to the reader (its text and the
    images by number), the observer's text, the claim list with the evidence each claim cites and its level, and the original permitted media to inspect for claims that need listening or viewing.  The key is a separate file."""
    manifest = json.loads((M6 / "manifest.json").read_text())
    elig = json.loads((M6 / "eligibility.json").read_text())
    by = {c["id"]: c for c in manifest["cases"]}
    recs = load_records(records_dir)
    key: Dict[str, Dict[str, str]] = {}
    lines = ["# M6 review sheet", "",
             "For each answer judge: observer_fact (does the observer text contain the relevant fact: yes/partial/no/na), evidence_used (does the answer use the evidence correctly), attribution (are claims attributed or qualified appropriately), "
             "answer_correct (against the gold, by MEANING; unsupported or invented claims count against it). Do not use number matching or citation ids as proof. A claim about what is heard or seen can only be marked correct after you listened to / "
             "looked at the original media named under each case; if you did not, write `cannot_verify` in the notes and leave the field `?`. An unanswered field is NOT a pass. The arm of each answer is hidden; the key is in a separate file.", ""]
    ne = elig["not_evaluable"]
    if ne:
        lines += ["## Cases not evaluable (gold evidence outside the authorised audio-video windows): " + ", ".join(ne) + " - no request was made for them.", ""]
    for cid in sorted({r["case"] for r in recs}):
        c = by[cid]
        arms = sorted((r for r in recs if r["case"] == cid), key=lambda r: hashlib.sha256(f"{seed}:{cid}:{r['arm']}:{r.get('variant')}".encode()).hexdigest())
        lines += [f"## {cid}  ({c['stratum']}, {c['label_kind']})", f"**Question:** {c['query']}", f"**Gold:** `{json.dumps({k: v for k, v in c['gold'].items() if k in ('answer_aliases', 'reference_answer', 'rubric_key_points', 'expected', 'speech_spans_s')}, ensure_ascii=False)}`  expected_abstain={c['expected_abstain']}",
                  f"**Original permitted media to inspect:** `{c['source_asset']['path']}`" if (c["modality"] in ("audio", "image", "lecture_video") and c.get("source_asset")) else (f"**Built from case {c.get('derived_from')}: inspect that case's media.**" if c.get("derived_from") else "")]
        nv = elig["cases"][cid].get("negative_validity")
        if nv:
            lines.append(f"**Control validity (the researcher's lexical screen, not proof of absence):** {nv['researcher_review']}")
        lines.append("")
        for n, r in enumerate(arms):
            letter = "ABCDEFGH"[n]
            key.setdefault(cid, {})[letter] = r["arm"] + (f":{r['variant']}" if r.get("variant") else "")
            f, res = r["funnel"], r["result"]
            obs = FN.observer_texts(res)
            lines += [f"### {cid} / answer {letter}", f"- kept answer: {f['answer_kept']!r}", f"- raw reader answer: {f['answer_raw']!r}", f"- cited ids: {f['stages']['evidence_used'].get('cited_ids')}"]
            de = res.get("delivered_evidence") or {}
            if de:
                lines.append("- evidence delivered to the reader:")
                lines += [f"    - [{i}] ({v['channel']}, {v['origin']}, {'+'.join(x for x in v['forms'] if x) or 'text'}): {str(v['text'])[:700]!r}" for i, v in de.items()]
            else:
                lines.append("- evidence delivered to the reader: none")
            if obs:
                lines.append("- observer text: " + " | ".join(o["text"].replace("\n", " / ")[:500] for o in obs))
            cl = (res.get("claim_status") or {}).get("claims") or []
            if cl:
                lines.append("- claims (status; evidence cited with its level; flags):")
                lines += [f"    - {c0['sentence'][:200]!r}: {c0['status']}{'' if c0['kept'] else ' (WITHHELD)'}; " + ", ".join(f"{b['id'][:40]} [{b.get('evidence_level')}]" for b in c0.get("basis", [])) + (f"; flags: {[x.split(':')[0] for x in c0['flags']]}" if c0.get("flags") else "") for c0 in cl]
            lines += ["- judgement: observer_fact = ?   evidence_used = ?   attribution = ?   answer_correct = ?", ""]
    out = Path(out)
    out.write_text("\n".join(lines))
    out.with_suffix(".key.json").write_text(json.dumps(key, indent=1))
    return {"sheet": str(out), "key": str(out.with_suffix(".key.json")), "cases": len(key)}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("budget")
    r = sub.add_parser("rehearse")
    r.add_argument("--out", default=None)
    g = sub.add_parser("run")
    g.add_argument("--authorized-by", required=True)
    g.add_argument("--plan-sha", required=True)
    g.add_argument("--confirm-ceilings", action="store_true")
    g.add_argument("--out", default=str(M6 / "real"))
    f = sub.add_parser("funnel")
    f.add_argument("--records", required=True)
    f.add_argument("--reviews", default=None)
    s = sub.add_parser("sheet")
    s.add_argument("--records", required=True)
    s.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "budget":
        print(json.dumps(budget(), indent=1))
        return 0
    if a.cmd == "rehearse":
        rec = rehearse(Path(a.out) if a.out else None)
        print(json.dumps({"ledger": rec["ledger"], "records": len(rec["records"]), "stopped": rec["stopped"]}, indent=1))
        return 0 if not rec["stopped"] else 1
    if a.cmd == "funnel":
        recs = refunnel(Path(a.records), json.load(open(a.reviews)) if a.reviews else None)
        print(FN.table(recs))
        return 0
    if a.cmd == "sheet":
        print(json.dumps(review_sheet(Path(a.records), Path(a.out)), indent=1))
        return 0
    if not a.confirm_ceilings:
        print("refused: pass --confirm-ceilings to confirm the ceilings in docs/sdd/omni/m6/ceilings.json are the authorised ones", file=sys.stderr)
        return 2
    rec = run_real(a.authorized_by, a.plan_sha, Path(a.out))
    print(json.dumps({"ledger": rec["ledger"], "within_ceilings": rec["within_ceilings"], "stopped": rec["stopped"]}, indent=1))
    return 0 if not rec["stopped"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
