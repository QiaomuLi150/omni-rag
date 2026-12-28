"""The lecture index: an embedded Qdrant collection of lecture units, searched by dense, BM25 and fused channels.

``StagingIndex`` runs Qdrant in process on a local folder (no server, no port, nothing written to shared collections).  Every
search carries the principal's mandatory scope filter.  The lecture backend (``src/lectures/retriever.py``, ``mvp.py``,
``http_service.py``) serves from it; the benchmark harness in ``bench/lecturebench/staging.py`` adds its evidence arms and
evaluator on top.  Moved here from that harness so that serving code imports no benchmark module.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from src.lectures.moments import AssembleConfig, UnitStore, assemble
from src.lectures.schema import Unit
from src.search.bm25 import BM25Model
from src.security.principals import Principal, effective_scopes

# The instruction a question is embedded with; the vectors of the index were built to match it.
QUERY_INSTRUCTION = "Find a lecture segment, board image or notes section that answers the given question."


@dataclass
class Hit:
    """One retrieved unit: a time span on a lecture, or a timeless notes section (``t0`` and ``t1`` None; its covered spans decide relevance)."""

    unit_id: str
    kind: str
    lecture_id: str
    t0: Optional[float] = None
    t1: Optional[float] = None
    covered_spans: Sequence[Tuple[float, float]] = ()
    score: float = 0.0


DENSE, SPARSE = "dense_multimodal", "sparse_bm25"
DIM = 2048
TEXT_KINDS = ("transcript_window", "notes_section")
RRF_K = 60
ARMS = ("B0_lexical", "B1_transcript", "B2_notes", "B3_transcript_notes", "B4_visual", "B5_unaligned", "full")
ARM_KINDS = {"B0_lexical": TEXT_KINDS, "B1_transcript": ("transcript_window",), "B2_notes": ("notes_section",), "B3_transcript_notes": TEXT_KINDS, "B4_visual": ("keyframe",),
             "B5_unaligned": TEXT_KINDS + ("keyframe",), "full": TEXT_KINDS + ("keyframe",)}
RESULT_SLOTS = 5                  # the units a unit-level arm hands the reader (v0.4.9 hands over 5 pages)
CHANNEL_WEIGHTS = {"dense_text": 1.0, "bm25": 1.0, "dense_image": 0.7}


def point_id(item_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"lecture-staging:{item_id}"))


def rrf(rankings: Mapping[str, Sequence[str]], weights: Mapping[str, float], k: int = RRF_K) -> List[Tuple[str, float]]:
    """Weighted reciprocal rank fusion over named rankings of item ids."""
    score: Dict[str, float] = {}
    for name, ids in rankings.items():
        for rank, item in enumerate(ids, start=1):
            score[item] = score.get(item, 0.0) + weights.get(name, 1.0) / (k + rank)
    return sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))


# NOTE: the arms of this harness keep the original assembly semantics (a notes section may found a moment: broad_notes_seed=True): the benchmark's design and its constructed fixtures are defined on it.
# The production retriever (src/lectures/retriever.py) uses the new default (broad notes do not found moments; standalone notes), which the harness does not model.
class StagingIndex:
    def __init__(self, path: Path, collection: str = "lectures_staging"):
        from qdrant_client import QdrantClient

        self.path, self.collection = Path(path), collection
        self.client = QdrantClient(path=str(self.path))
        self.units: Dict[str, Unit] = {}
        self.vec: Dict[str, np.ndarray] = {}
        self.bm25 = BM25Model()
        self.store: Optional[UnitStore] = None

    # -- building -------------------------------------------------------------
    @classmethod
    def build_from_arrays(cls, units: Sequence[Unit], vectors: Mapping[str, np.ndarray], path: Path, collection: str = "lectures_staging") -> "StagingIndex":
        from qdrant_client import models

        idx = cls(path, collection)
        if idx.client.collection_exists(collection):
            idx.client.delete_collection(collection)
        idx.client.create_collection(collection, vectors_config={DENSE: models.VectorParams(size=DIM, distance=models.Distance.COSINE)},
                                     sparse_vectors_config={SPARSE: models.SparseVectorParams()})
        embedded = [u for u in units if u.item_id in vectors]
        idx.units = {u.item_id: u for u in embedded}
        idx.vec = {u.item_id: np.asarray(vectors[u.item_id], dtype=np.float64) / np.linalg.norm(vectors[u.item_id]) for u in embedded}
        idx.bm25.fit([u.searchable_text for u in embedded if u.kind.value in TEXT_KINDS])
        points = []
        for u in embedded:
            vec: Dict[str, Any] = {DENSE: np.asarray(vectors[u.item_id], dtype=np.float32).tolist()}
            if u.kind.value in TEXT_KINDS:
                sp = idx.bm25.transform_document(u.searchable_text)
                vec[SPARSE] = models.SparseVector(indices=sp.indices, values=sp.values)
            payload = {"item_id": u.item_id, "kind": u.kind.value, "lecture_id": u.lecture_id, "acl_scope": u.acl_scope, "start_timestamp": u.start_timestamp,
                       "end_timestamp": u.end_timestamp, "covered_spans": [list(s) for s in u.covered_spans]}
            points.append(models.PointStruct(id=point_id(u.item_id), vector=vec, payload=payload))
        for i in range(0, len(points), 256):
            idx.client.upsert(collection, points[i:i + 256], wait=True)
        idx.store = UnitStore(embedded)
        return idx

    @classmethod
    def build(cls, root: Path, e1_out: Path, path: Path, collection: str = "lectures_staging", exclude: Optional[Any] = None) -> "StagingIndex":
        """``exclude(unit) -> bool``: units it selects are not indexed at all (a source interval a human reviewer excluded never becomes retrievable, so it cannot reach a reader request)."""
        units = [Unit.from_payload(json.loads(l)) for f in sorted((Path(root) / "_derived").glob("*/units.jsonl")) for l in f.read_text().splitlines() if l.strip()]
        if exclude is not None:
            units = [u for u in units if not exclude(u)]
        vectors: Dict[str, np.ndarray] = {}
        for group in ("text", "image"):
            f = Path(e1_out) / f"vectors_{group}.npz"
            if f.exists():
                z = np.load(f, allow_pickle=False)
                v = z["vectors"].astype(np.float64)
                v = v / np.linalg.norm(v, axis=1, keepdims=True)
                vectors.update(dict(zip(z["ids"].tolist(), v)))
        return cls.build_from_arrays(units, vectors, path, collection)

    def close(self) -> None:
        """Release the local folder (an embedded Qdrant allows one open client per folder)."""
        self.client.close()

    def count(self) -> int:
        return int(self.client.count(self.collection, exact=True).count)

    # -- channels ----------------------------------------------------------------
    def _filter(self, principal: Principal, kinds: Sequence[str], lecture_ids: Optional[Sequence[str]] = None):
        from qdrant_client import models

        scopes = effective_scopes(principal)
        must: List[Any] = []
        if scopes and "*" not in scopes:                           # the mandatory access filter: never optional
            must.append(models.FieldCondition(key="acl_scope", match=models.MatchAny(any=list(scopes))))
        must.append(models.FieldCondition(key="kind", match=models.MatchAny(any=list(kinds))))
        if lecture_ids:
            must.append(models.FieldCondition(key="lecture_id", match=models.MatchAny(any=list(lecture_ids))))
        return models.Filter(must=must)

    def dense(self, qvec: np.ndarray, principal: Principal, kinds: Sequence[str], limit: int = 40, lecture_ids: Optional[Sequence[str]] = None) -> List[str]:
        r = self.client.query_points(self.collection, query=np.asarray(qvec, dtype=np.float32).tolist(), using=DENSE, query_filter=self._filter(principal, kinds, lecture_ids),
                                     limit=limit, with_payload=["item_id"])
        return [p.payload["item_id"] for p in r.points]

    def sparse(self, text: str, principal: Principal, kinds: Sequence[str], limit: int = 40, lecture_ids: Optional[Sequence[str]] = None) -> List[str]:
        from qdrant_client import models

        q = self.bm25.transform_query(text)
        if not q.indices:
            return []
        r = self.client.query_points(self.collection, query=models.SparseVector(indices=q.indices, values=q.values), using=SPARSE,
                                     query_filter=self._filter(principal, [k for k in kinds if k in TEXT_KINDS] or list(TEXT_KINDS), lecture_ids), limit=limit, with_payload=["item_id"])
        return [p.payload["item_id"] for p in r.points]

    # -- arms ----------------------------------------------------------------------
    def _hit(self, item_id: str, score: float = 0.0) -> Hit:
        u = self.units[item_id]
        return Hit(item_id, u.kind.value, u.lecture_id, u.start_timestamp, u.end_timestamp, [tuple(s) for s in u.covered_spans], score)

    def retrieve(self, arm: str, text: str, qvec: np.ndarray, principal: Principal, k: int = 10, lecture_ids: Optional[Sequence[str]] = None,
                 assemble_cfg: AssembleConfig = AssembleConfig(broad_notes_seed=True), relevance: Optional[Callable[[str, np.ndarray, str], float]] = None, floor: float = 0.0
                 ) -> Tuple[List[Hit], List[str]]:
        """(ranked hits, kinds delivered to the reader).  Unit arms deliver the kinds of their top ``RESULT_SLOTS`` units; ``full`` the kinds of its moments.

        ``relevance(text, query_vector, item_id) -> r in [0, 1]`` is the calibrated relevance the moment score needs (the production design uses the reranker, with
        a floor): candidates below ``floor`` are dropped before assembly.  Without it the moment arm falls back on the fused rank scores normalised by their maximum,
        which cannot tell a relevant candidate from an irrelevant one (every channel returns its top items whatever the question): see ``tests``."""
        if arm not in ARMS:
            raise ValueError(f"unknown arm {arm!r}")
        kinds = ARM_KINDS[arm]
        rankings: Dict[str, List[str]] = {}
        text_kinds = [x for x in kinds if x in TEXT_KINDS]
        if text_kinds:
            if arm != "B0_lexical":                                # B0 is the lexical baseline: BM25 only, no embedding of the question at all
                rankings["dense_text"] = self.dense(qvec, principal, text_kinds, lecture_ids=lecture_ids)
            rankings["bm25"] = self.sparse(text, principal, text_kinds, lecture_ids=lecture_ids)
        if "keyframe" in kinds:
            rankings["dense_image"] = self.dense(qvec, principal, ["keyframe"], lecture_ids=lecture_ids)
        fused = rrf(rankings, CHANNEL_WEIGHTS)
        if arm != "full":
            hits = [self._hit(i, s) for i, s in fused[:k]]
            return hits, sorted({h.kind for h in hits[:RESULT_SLOTS]})
        # The moment score is ``max r + bonus`` with the bonus capped at 0.10 for a relevance r in [0, 1] (the reranker's scale).  A fused RRF score tops out near
        # 0.03, so used raw the bonus would outrank relevance (an irrelevant moment with three kinds of evidence would beat the right one); it is normalised by its maximum.
        top = fused[0][1] if fused else 1.0
        if relevance is not None:
            candidates = [(self.units[i], r) for i, _ in fused[:30] for r in [relevance(text, qvec, i)] if r >= floor]
        else:
            candidates = [(self.units[i], s / top) for i, s in fused[:30]]
        asm = assemble(candidates, self.store, assemble_cfg)
        hits = []
        for m in asm.moments:
            hits.append(Hit(m.moment_id, "moment", m.lecture_id, m.t0, m.t1, (), m.score))
        delivered = sorted({k for m in asm.moments for k in m.kinds})
        return hits[:k], delivered
