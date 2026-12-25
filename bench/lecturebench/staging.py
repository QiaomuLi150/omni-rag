"""A staging retrieval harness: an embedded Qdrant index of the lecture units, the evidence arms of SDD 13.4, and an evaluator.

**Staging index.**  ``qdrant_client.QdrantClient(path=...)`` runs Qdrant *in process* on a local folder: no server, no port, no shared service, nothing written to
the production or shared collections.  One collection with the named vectors of SDD 5.1 (``dense_multimodal`` 2048, ``sparse_bm25``); a unit is one point, its
payload carries what retrieval, access control and assembly need (kind, lecture, times, covered spans, ``acl_scope``).  Every search carries the **mandatory
scope filter** of the principal (``src/security/principals.py``): nothing is searched without one.

**Arms** (the same questions, the same index, only the evidence differs):

* ``B0_lexical``      BM25 only over transcript windows and notes sections (a strong, embedding-free baseline: the benchmark every dense arm must beat, not just random);
* ``B1_transcript``   dense + BM25 over transcript windows;
* ``B2_notes``        dense + BM25 over notes sections;
* ``B3_transcript_notes``  both, fused;
* ``B4_visual``       dense over keyframes (the query text against the board images; no text channel exists for them yet);
* ``B5_unaligned``    every kind retrieved by its channel and fused by weighted RRF (k = 60) into one list: what v0.4.9 would do with these units, no moments;
* ``full``            the B5 candidates grouped into **moments** (``lectures/moments.py``: clustering, scoring, expansion, links) and ranked by moment.

The reader is not involved: the arms are scored on **retrieval, temporal localization and evidence completeness** with ``metrics.py``; what the reader
makes of the evidence (answer correctness) is the next experiment.  Embedding a question is injected (``embed_query``): a simulated embedder offline, the live
embedding server only under a separate authorization.

    index = StagingIndex.build(root, e1_out, path)                         # offline: reads units and E1's vectors
    results = evaluate(index, questions, embed_query, principal)           # offline with a stand-in embedder

    python -m bench.lecturebench.staging build --root data/lectures/ocw_6006_s2020 --e1-out <E1 output> --index <local folder>
        -> builds the isolated local index and writes <local folder>.status.json: what is in it, what is missing and why, a self-retrieval check
"""

from __future__ import annotations

import json
import os
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):      # these tools run on a shared host: no numpy thread storm (set before numpy is imported)
    os.environ.setdefault(_var, os.environ.get("MMR_CV_THREADS", "2"))

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.lecturebench import metrics as mt  # noqa: E402
from bench.lecturebench.e1_analysis import random_hit_at_k  # noqa: E402
from bench.lecturebench import labels as lb  # noqa: E402
from bench.lecturebench.labels import Question  # noqa: E402
from src.lectures.moments import AssembleConfig, UnitStore, assemble  # noqa: E402
from src.lectures.schema import Kind, Unit  # noqa: E402
from src.search.bm25 import BM25Model  # noqa: E402
from src.security.principals import Principal, effective_scopes, payload_filter  # noqa: E402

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
    def _hit(self, item_id: str, score: float = 0.0) -> mt.Hit:
        u = self.units[item_id]
        return mt.Hit(item_id, u.kind.value, u.lecture_id, u.start_timestamp, u.end_timestamp, [tuple(s) for s in u.covered_spans], score)

    def retrieve(self, arm: str, text: str, qvec: np.ndarray, principal: Principal, k: int = 10, lecture_ids: Optional[Sequence[str]] = None,
                 assemble_cfg: AssembleConfig = AssembleConfig(broad_notes_seed=True), relevance: Optional[Callable[[str, np.ndarray, str], float]] = None, floor: float = 0.0
                 ) -> Tuple[List[mt.Hit], List[str]]:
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
            hits.append(mt.Hit(m.moment_id, "moment", m.lecture_id, m.t0, m.t1, (), m.score))
        delivered = sorted({k for m in asm.moments for k in m.kinds})
        return hits[:k], delivered


def chance_hit(index: StagingIndex, arm: str, q: Question, k: int = 5) -> Optional[float]:
    """The hit@k a random ranking of the arm's own candidates would get on this question: a lecture has only 8 to 12 notes sections, so a notes arm hits by
    chance far more often than a frame or window arm; every arm is reported with its chance level next to it.  None for the moment arm (no fixed pool)."""
    if arm == "full":
        return None
    pool = [u for u in index.units.values() if u.kind.value in ARM_KINDS[arm] and u.lecture_id in q.lecture_ids]
    relevant = sum(1 for u in pool if mt.matched_gold(index._hit(u.item_id), q.gold_moments))
    return random_hit_at_k(len(pool), relevant, k) if pool else 0.0


def cosine_relevance(index: StagingIndex) -> Callable[[str, np.ndarray, str], float]:
    """A stand-in for a calibrated relevance in offline tests: the cosine of the question vector to the unit vector, floored at 0.  Not what the experiment uses
    (the reranker is); it exists so the moment arm can be exercised without a model."""
    return lambda text, qvec, item_id: max(0.0, float(np.dot(qvec / np.linalg.norm(qvec), index.vec[item_id])))


def evaluate(index: StagingIndex, questions: Sequence[Question], embed_query: Callable[[str], np.ndarray], principal: Principal, arms: Sequence[str] = ARMS,
             ks: Sequence[int] = mt.KS, relevance: Optional[Callable[[str, np.ndarray, str], float]] = None, floor: float = 0.0) -> Dict[str, Any]:
    """Every arm on every answerable question: retrieval, localization, completeness; then the per-arm summaries and the paired ablation on hit@5."""
    results: List[mt.QuestionResult] = []
    chance: Dict[str, Dict[str, List[float]]] = {}
    for q in questions:
        if q.klass == "U":
            continue
        qvec = embed_query(q.question)
        for arm in arms:
            hits, delivered = index.retrieve(arm, q.question, qvec, principal, lecture_ids=q.lecture_ids, relevance=relevance, floor=floor)
            results.append(mt.score_question(q, arm, hits, delivered))
            c = chance_hit(index, arm, q)
            if c is not None:
                chance.setdefault(arm, {}).setdefault(q.klass, []).append(c)
    by_arm = {arm: mt.aggregate([r for r in results if r.arm == arm], by="klass") for arm in arms}
    out: Dict[str, Any] = {"questions": sum(q.klass != "U" for q in questions), "by_arm_and_class": by_arm,
                           "chance_hit@5_by_arm_and_class": {arm: {k: round(sum(v) / len(v), 4) for k, v in sorted(d.items())} for arm, d in chance.items()},
                           "by_arm": {arm: mt.aggregate([r for r in results if r.arm == arm], by="arm")[arm] for arm in arms}}
    if "full" in arms and any(a in mt.FIXED_BASELINES for a in arms):
        flag = {arm: {r.qid: bool(r.retrieval["hit@5"]) for r in results if r.arm == arm} for arm in arms}
        classes = {q.qid: q.klass for q in questions}
        lecture = {q.qid: q.lecture_ids[0] for q in questions}
        strata = {q.qid: lb.stratum(q) for q in questions}
        out["ablation_hit@5"] = mt.ablation(flag, lecture, classes=classes, strata=strata)
    out["transcript_search_guard"] = mt.guard_against_transcript_search(questions)
    return out


# ---------------------------------------------------------------------------
# step 1 of R1 without any new request: E1's own queries as weakly labelled questions
# ---------------------------------------------------------------------------

def weak_label_questions(root: Path, e1_out: Path) -> Tuple[List[Question], Callable[[str], np.ndarray]]:
    """The cross-modal queries E1 embedded (a notes section's title, its first board-like line) as **weakly labelled questions**: the gold moments are the section's covered spans
    from the alignment (merged within 15 s), the vector is the one E1 stored, so arms B1 to B5 can be scored on them with **no further request**.  Class ``W``, origin
    ``weak_label``: they are in no stratum of the evaluation (``labels.stratum`` says ``unassigned``) and are never a substitute for reviewed questions; the labels are as good as the
    unvalidated alignment, so what they give is a first look at the first stage and at its failures."""
    from bench import e1_embed as e1
    from bench.lecturebench.e1_analysis import gold_from_spans

    root, e1_out = Path(root), Path(e1_out)
    plan = e1.build_plan(root)
    z = np.load(e1_out / "vectors_query.npz", allow_pickle=False)
    stored = dict(zip(z["ids"].tolist(), z["vectors"]))
    questions: List[Question] = []
    vec_by_text: Dict[str, np.ndarray] = {}
    for item in plan.by_group("query"):
        if item.item_id not in stored:
            continue
        spans = item.meta_dict().get("spans") or []
        vec = np.asarray(stored[item.item_id], dtype=np.float64)
        vec_by_text.setdefault(item.text, vec / np.linalg.norm(vec))
        questions.append(Question(qid=item.item_id, klass="W", question=item.text or "", lecture_ids=[item.lecture_id], gold_answer="(weak label)", gold_moments=gold_from_spans(item.lecture_id, spans),
                                  required_kinds=[], annotator="alignment", blind_to_system=True, origin="weak_label", source="E1 query written from a notes section; gold = the section's covered spans"))
    return questions, (lambda text: vec_by_text[text])


# ---------------------------------------------------------------------------
# build and status of the isolated local index
# ---------------------------------------------------------------------------

def index_status(root: Path, e1_out: Path, index_path: Path, collection: str = "lectures_staging", sample: int = 20, plan: Optional[Any] = None) -> Dict[str, Any]:
    """Build the local index from the units and E1's vectors and report what it holds.

    * counts per kind and lecture, and the embeddable units that have **no vector** (not embedded, failed, gated for the licence review or excluded for a reviewed exception);
    * the **content hash** of every stored vector against the current unit (a vector that no longer matches its unit is not indexed);
    * a **self-retrieval check**: a sample of stored vectors queried against the index must return their own unit first (the wiring of ids, vectors and filters);
    * the isolation facts: a local folder, no server, no shared collection touched."""
    from bench import e1_embed as e1

    root, e1_out, index_path = Path(root), Path(e1_out), Path(index_path)
    units = [Unit.from_payload(json.loads(l)) for f in sorted((root / "_derived").glob("*/units.jsonl")) for l in f.read_text().splitlines() if l.strip()]
    plan = plan or e1.build_plan(root)
    stored_plan = json.loads((e1_out / "plan.json").read_text()) if (e1_out / "plan.json").exists() else {}
    e1a = json.loads((e1_out / "e1a_result.json").read_text()) if (e1_out / "e1a_result.json").exists() else None
    vectors: Dict[str, np.ndarray] = {}
    stale: List[str] = []
    for group in ("text", "image"):
        f = e1_out / f"vectors_{group}.npz"
        if not f.exists():
            continue
        z = np.load(f, allow_pickle=False)
        chash = {i.item_id: i.content_hash for i in plan.by_group(group)}
        hashes = dict(zip(z["ids"].tolist(), z["content_hash"].tolist())) if "content_hash" in z.files else {}
        for item_id, vec in zip(z["ids"].tolist(), z["vectors"]):
            if hashes.get(item_id) == chash.get(item_id) and chash.get(item_id) is not None:
                vectors[item_id] = vec
            else:
                stale.append(item_id)
    idx = StagingIndex.build_from_arrays(units, vectors, index_path, collection)
    try:
        embeddable = [u for u in units if u.kind.value in ("transcript_window", "notes_section", "keyframe")]
        by_kind: Dict[str, Dict[str, int]] = {}
        for u in embeddable:
            d = by_kind.setdefault(u.lecture_id, {})
            d[u.kind.value] = d.get(u.kind.value, 0) + int(u.item_id in idx.units)
        missing: Dict[str, Dict[str, int]] = {}
        for u in embeddable:
            if u.item_id not in idx.units:
                missing.setdefault(u.lecture_id, {}).setdefault(u.kind.value, 0)
                missing[u.lecture_id][u.kind.value] += 1
        dev = Principal("status-check", frozenset({"*"}))
        rng = np.random.RandomState(0)
        checks = {"checked": 0, "own_unit_first": 0, "failures": []}
        for kind in ("transcript_window", "notes_section", "keyframe"):
            pool = [i for i, u in idx.units.items() if u.kind.value == kind]
            for item_id in (rng.choice(pool, min(sample, len(pool)), replace=False).tolist() if pool else []):
                first = idx.dense(idx.vec[item_id], dev, [kind], limit=1)
                checks["checked"] += 1
                if first and first[0] == item_id or (first and np.allclose(idx.vec[first[0]], idx.vec[item_id])):          # identical inputs (a repeated caption) share a vector
                    checks["own_unit_first"] += 1
                else:
                    checks["failures"].append(item_id)
        status = {"collection": collection, "path": str(index_path), "points": idx.count(), "vectors_loaded": len(vectors), "stale_vectors_not_indexed": len(stale),
                  "plan_hash_current": plan.plan_hash, "plan_hash_of_e1_output": stored_plan.get("plan_hash"), "e1_output_matches_plan": stored_plan.get("plan_hash") == plan.plan_hash,
                  "e1a_passed": bool(e1a and e1a.get("passed") and e1a.get("e1a_hash") == plan.e1a_hash), "indexed_by_lecture_and_kind": by_kind, "embeddable_units_without_vector": missing,
                  "frames_excluded_for_reviewed_exceptions": len(plan.excluded), "self_retrieval": checks,
                  "isolation": {"engine": "qdrant_client local mode (in-process, on a local folder)", "server_started": False, "shared_qdrant_touched": False,
                                "dense_vector": f"{DENSE} ({DIM}, cosine)", "sparse_vector": SPARSE, "acl_filter": "mandatory on every query"},
                  "ready_for_retrieval_experiment": bool(vectors) and not missing and not stale and not checks["failures"]}
    finally:
        idx.close()
    Path(str(index_path) + ".status.json").write_text(json.dumps(status, indent=1, sort_keys=True))
    return status


def main(argv: Optional[List[str]] = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Build the isolated local retrieval index from E1's vectors and report its status.")
    ap.add_argument("command", choices=["build"])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--e1-out", type=Path, required=True)
    ap.add_argument("--index", type=Path, required=True)
    a = ap.parse_args(argv)
    status = index_status(a.root, a.e1_out, a.index)
    print(json.dumps(status, indent=1, sort_keys=True))
    return 0 if status["ready_for_retrieval_experiment"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
