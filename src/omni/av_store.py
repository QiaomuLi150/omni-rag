"""Corpus catalogue and isolated vector index for ingested audio/video (M5-A).

``AVCatalogue``   the authoritative record of one corpus on disk (``assets.json``, ``segments.jsonl``, ``access_log.jsonl``).  Retrieval re-joins every vector hit to the catalogue and decides access from the
                  ASSET's current record, so a payload copy of a licence or scope in the index can never grant what the catalogue no longer allows.
``AVIndex``       one Qdrant collection with the same vector names the existing physical indexes use (``dense_multimodal`` 2048-d: joint text/visual space of the Qwen3-VL embedder, as ``p30c_msrvtt_v3``;
                  ``audio_native`` 512-d: CLAP, as ``p29a_native_audio_v1``) and a payload shaped like theirs (``item_id``, ``modality``, ``start_timestamp``, ``end_timestamp``, ``video_path`` /
                  ``asset_path``, ``frame_paths``, ``asr_transcript``) plus ``acl_scope``/``corpus``, so the gateway's existing readers can read it.  EXPERIMENTAL WRITES ARE ISOLATED: the index refuses to
                  connect to anything that is not an in-memory/on-disk local store or an explicitly declared throw-away server port, and refuses collection names outside ``av_<corpus>_v<n>``; the shared
                  Qdrant (``:6333``) and the registry's collections are unreachable from here by construction.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from src.omni.av_contract import AVAccessError, AVAsset, AVSegment, dumps, point_uuid

DENSE_DIM, AUDIO_DIM = 2048, 512
DENSE, AUDIO = "dense_multimodal", "audio_native"
COLLECTION_NAME = re.compile(r"^av_[a-z0-9][a-z0-9_]{1,60}_v\d+$")
SHARED_PORTS = {"6333", "6334"}                                   # the shared Qdrant; never a legal target for this module
ISOLATED_PORTS_ENV = "MMR_AV_ISOLATED_QDRANT_PORTS"               # comma list of throw-away server ports the operator created for an experiment


class IsolationError(RuntimeError):
    pass


def assert_isolated(target: str) -> None:
    """``target``: ``":memory:"``, a directory path (local on-disk mode) or an ``http(s)://host:port`` URL.  URLs are accepted only for loopback hosts on a port the operator listed in
    ``MMR_AV_ISOLATED_QDRANT_PORTS`` and never for the shared ports."""
    t = str(target)
    if t == ":memory:" or not re.match(r"^https?://", t):
        return
    m = re.match(r"^https?://([^:/]+)(?::(\d+))?", t)
    host, port = (m.group(1), m.group(2) or "80") if m else ("", "")
    allowed = {p.strip() for p in os.environ.get(ISOLATED_PORTS_ENV, "").split(",") if p.strip()}
    if port in SHARED_PORTS or host not in ("127.0.0.1", "localhost") or port not in allowed:
        raise IsolationError(f"refused: {t} is not an isolated store (allowed: in-memory, a local directory, or a loopback port listed in {ISOLATED_PORTS_ENV}; the shared Qdrant is never allowed)")


def check_collection_name(name: str) -> None:
    if not COLLECTION_NAME.match(name):
        raise IsolationError(f"refused: collection name {name!r} must look like av_<corpus>_v<n> (the registry's collections are not writable from the AV ingester)")


class AVCatalogue:
    def __init__(self, directory: Path, corpus: Optional[str] = None):
        self.dir = Path(directory)
        self.corpus = corpus
        self.assets: Dict[str, AVAsset] = {}
        self.segments: Dict[str, AVSegment] = {}
        self.order: List[str] = []
        if (self.dir / "assets.json").exists():
            self.load()

    # -- persistence -------------------------------------------------------------------------------
    def load(self) -> "AVCatalogue":
        doc = json.loads((self.dir / "assets.json").read_text())
        self.corpus = doc["corpus"]
        self.assets = {a["asset_id"]: AVAsset.from_dict(a) for a in doc["assets"]}
        self.segments, self.order = {}, []
        seg_file = self.dir / "segments.jsonl"
        if seg_file.exists():
            for line in seg_file.read_text().splitlines():
                if line.strip():
                    s = AVSegment.from_dict(json.loads(line))
                    self.segments[s.segment_id] = s
                    self.order.append(s.segment_id)
        return self

    def save(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "assets.json").write_text(dumps({"schema": "omni.av_catalogue/v1", "corpus": self.corpus, "assets": [dict(a.to_dict(with_path=True)) for a in self.assets.values()]}))
        (self.dir / "segments.jsonl").write_text("\n".join(json.dumps(self.segments[i].to_dict(), sort_keys=True, default=str) for i in self.order) + "\n")

    # -- content -----------------------------------------------------------------------------------
    def put(self, asset: AVAsset, segments: Sequence[AVSegment]) -> None:
        self.corpus = self.corpus or asset.corpus
        if asset.corpus != self.corpus:
            raise ValueError(f"asset belongs to corpus {asset.corpus!r}, this catalogue is {self.corpus!r}")
        self.assets[asset.asset_id] = asset
        for sid in [i for i in self.order if self.segments[i].asset_id == asset.asset_id]:       # re-ingestion replaces, never duplicates
            self.order.remove(sid)
            del self.segments[sid]
        for s in segments:
            self.segments[s.segment_id] = s
            self.order.append(s.segment_id)

    def get_segment(self, segment_id: str) -> AVSegment:
        s = self.segments.get(segment_id)
        if s is None:
            raise AVAccessError("AV_SEGMENT_UNKNOWN", f"unknown segment {segment_id}", 404)
        return s

    def asset_of(self, segment: AVSegment) -> AVAsset:
        a = self.assets.get(segment.asset_id)
        if a is None:
            raise AVAccessError("AV_SEGMENT_UNKNOWN", f"segment {segment.segment_id} names an asset that is not in the catalogue", 404)
        return a

    @property
    def acl_scopes(self) -> List[str]:
        return sorted({a.access.acl_scope for a in self.assets.values()})

    def update_access(self, asset_id: str, by: str, reason: str, **fields: Any) -> None:
        """Change an asset's access record (the only way access changes).  Every change is appended to ``access_log.jsonl`` with who and why; derived evidence follows at once because it holds no rule of its own."""
        a = self.assets[asset_id]
        before = {k: getattr(a.access, k) for k in fields}
        for k, v in fields.items():
            if not hasattr(a.access, k):
                raise ValueError(f"unknown access field {k}")
            setattr(a.access, k, v)
        problems = a.access.validate()
        if problems:
            for k, v in before.items():
                setattr(a.access, k, v)
            raise ValueError("; ".join(problems))
        self.dir.mkdir(parents=True, exist_ok=True)
        with open(self.dir / "access_log.jsonl", "a") as f:
            f.write(json.dumps({"asset_id": asset_id, "by": by, "reason": reason, "before": before, "after": fields}, sort_keys=True) + "\n")
        self.save()


class AVIndex:
    def __init__(self, client: Any, collection: str, target: str = ":memory:"):
        assert_isolated(target)
        check_collection_name(collection)
        self.client, self.collection, self.target = client, collection, target

    @classmethod
    def local(cls, collection: str, path: Optional[str] = None) -> "AVIndex":
        from qdrant_client import QdrantClient

        return cls(QdrantClient(path=path) if path else QdrantClient(":memory:"), collection, path or ":memory:")

    def create(self, dense_dim: int = DENSE_DIM, audio_dim: int = AUDIO_DIM, recreate: bool = False) -> None:
        from qdrant_client import models

        if self.client.collection_exists(self.collection):
            if not recreate:
                return
            self.client.delete_collection(self.collection)
        self.client.create_collection(self.collection, vectors_config={DENSE: models.VectorParams(size=dense_dim, distance=models.Distance.COSINE),
                                                                         AUDIO: models.VectorParams(size=audio_dim, distance=models.Distance.COSINE)})

    def upsert(self, rows: Iterable[Dict[str, Any]]) -> int:
        """``rows``: {"segment_id", "vectors": {name: vector}, "payload": dict}.  A segment may carry only some vectors (a silent video has no ``audio_native``)."""
        from qdrant_client import models

        pts = [models.PointStruct(id=point_uuid(r["segment_id"]), vector={k: list(map(float, v)) for k, v in r["vectors"].items()}, payload=r["payload"]) for r in rows]
        if pts:
            self.client.upsert(self.collection, points=pts, wait=True)
        return len(pts)

    def delete_asset(self, asset_id: str) -> None:
        from qdrant_client import models

        self.client.delete(self.collection, points_selector=models.FilterSelector(filter=models.Filter(must=[models.FieldCondition(key="asset_id", match=models.MatchValue(value=asset_id))])), wait=True)

    def count(self) -> int:
        return int(self.client.count(self.collection, exact=True).count)

    def search(self, vector_name: str, vector: Sequence[float], limit: int, scopes: Sequence[str], corpus: str) -> List[Dict[str, Any]]:
        """Nearest segments in one vector space, restricted by the payload filter to the corpus and to the principal's scopes (a first line; the catalogue decision is the authoritative one)."""
        from qdrant_client import models

        flt = models.Filter(must=[models.FieldCondition(key="corpus", match=models.MatchValue(value=corpus)), models.FieldCondition(key="acl_scope", match=models.MatchAny(any=list(scopes)))])
        res = self.client.query_points(self.collection, query=list(map(float, vector)), using=vector_name, query_filter=flt, limit=int(limit), with_payload=True, with_vectors=False)
        return [{"segment_id": (p.payload or {}).get("item_id"), "score": float(p.score), "rank": i, "payload": dict(p.payload or {}), "space": vector_name} for i, p in enumerate(getattr(res, "points", res), 1)]
