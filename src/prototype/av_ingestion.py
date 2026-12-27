"""Bounded audio/video corpus ingestion for the loopback-only prototype.

This reuses the repository's AV contracts, segmentation and embedders while
writing only a new ``corpus_<scope>__v<version>`` collection. The production AV
index's shared-Qdrant isolation guard remains unchanged; this adapter is
explicitly for prototype-owned collections in the prototype registry.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import time
from pathlib import Path
from typing import Any, Dict, Optional

from src.omni.av_contract import AccessRecord
from src.omni.av_ingest import AVIngestor, AssetSpec, IngestRefusal, probe
from src.omni.av_store import AUDIO_DIM, DENSE_DIM
from src.prototype.av_transcripts import (
    FAILED, PARTIAL, TRANSCRIPT_VECTOR, default_transcriber, overall_status, transcribe_file, transcript_rows,
)


MAX_MEDIA_SECONDS = 180.0
MAX_AV_WINDOWS = 24
VIDEO_WINDOW_SECONDS = 10.0
VIDEO_OVERLAP_SECONDS = 2.0
AUDIO_WINDOW_SECONDS = 8.0
AUDIO_OVERLAP_SECONDS = 2.0
UPSERT_BATCH = 64
CLAP_MODEL = "laion/clap-htsat-unfused"
CLAP_REVISION = "8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a"


class PrototypeAVIndex:
    """Small AVIndex-compatible writer scoped to one newly-created collection."""

    def __init__(self, client: Any, collection: str, scope: str, derived_dir: Path):
        self.client = client
        self.collection = collection
        self.scope = scope
        self.derived_dir = Path(derived_dir)
        self._audio_by_asset: Dict[str, Any] = {}

    def create(self) -> None:
        from qdrant_client import models

        if self.client.collection_exists(self.collection):
            raise RuntimeError(f"Refusing to replace existing collection {self.collection}")
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config={
                "dense_multimodal": models.VectorParams(size=DENSE_DIM, distance=models.Distance.COSINE),
                "audio_native": models.VectorParams(size=AUDIO_DIM, distance=models.Distance.COSINE),
                # Speech passages are items of their own; windows have no such vector.
                TRANSCRIPT_VECTOR: models.VectorParams(size=DENSE_DIM, distance=models.Distance.COSINE),
            },
        )
        try:
            for field in ("item_id", "source_id", "corpus_scope", "modality", "acl_scope"):
                self.client.create_payload_index(
                    collection_name=self.collection,
                    field_name=field,
                    field_schema=models.PayloadSchemaType.KEYWORD,
                )
        except BaseException:
            self.client.delete_collection(collection_name=self.collection)
            raise

    def delete_asset(self, asset_id: str) -> None:
        from qdrant_client import models

        self.client.delete(
            collection_name=self.collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[models.FieldCondition(key="asset_id", match=models.MatchValue(value=asset_id))]
                )
            ),
            wait=True,
        )

    def upsert(self, rows: list[Dict[str, Any]]) -> int:
        from qdrant_client import models

        from src.omni.av_contract import point_uuid
        from src.lectures.avsync import decode_audio, write_wav

        points = []
        for row in rows:
            payload = dict(row["payload"])
            vectors = {
                str(name): [float(value) for value in values]
                for name, values in row["vectors"].items()
            }
            for name, size in (("dense_multimodal", DENSE_DIM), ("audio_native", AUDIO_DIM), (TRANSCRIPT_VECTOR, DENSE_DIM)):
                if name in vectors and (len(vectors[name]) != size or not all(math.isfinite(v) for v in vectors[name])):
                    raise ValueError(f"{name} vector must contain {size} finite values")
            if not vectors:
                raise ValueError("AV segment has no searchable vector")

            # The model receives the exact selected audio window, not the
            # entire uploaded recording. Decode once per source asset.
            if payload.get("modality") == "AUDIO":
                asset_path = str(payload.get("asset_path") or "")
                if asset_path not in self._audio_by_asset:
                    self._audio_by_asset[asset_path] = decode_audio(Path(asset_path))
                samples = self._audio_by_asset[asset_path]
                start = max(0, int(float(payload.get("start_timestamp") or 0.0) * 16_000))
                end = min(len(samples), int(float(payload.get("end_timestamp") or 0.0) * 16_000))
                if end <= start:
                    raise ValueError("audio segment has an empty source interval")
                digest = hashlib.sha256(str(payload["item_id"]).encode("utf-8")).hexdigest()[:24]
                segment_path = self.derived_dir / "audio_segments" / f"{digest}.wav"
                segment_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                write_wav(segment_path, samples[start:end])
                if not segment_path.is_file() or segment_path.stat().st_size == 0:
                    raise RuntimeError("failed to materialize an indexed audio segment")
                payload["audio_path"] = str(segment_path.resolve())
                payload["audio_sha256"] = hashlib.sha256(segment_path.read_bytes()).hexdigest()

            payload["ingested_by"] = "core_system.ingest_corpus"
            payload["corpus_scope"] = self.scope
            points.append(models.PointStruct(
                id=point_uuid(str(row["segment_id"])),
                vector=vectors,
                payload=payload,
            ))
        for start in range(0, len(points), UPSERT_BATCH):
            self.client.upsert(collection_name=self.collection, points=points[start:start + UPSERT_BATCH], wait=True)
        self._audio_by_asset.clear()
        return len(points)


def _estimated_windows(kind: str, duration: float) -> int:
    step = (VIDEO_WINDOW_SECONDS - VIDEO_OVERLAP_SECONDS) if kind == "video" else (AUDIO_WINDOW_SECONDS - AUDIO_OVERLAP_SECONDS)
    return max(1, int(math.ceil(duration / step)))


def _rights_record(scope: str, rights: Dict[str, Any]) -> AccessRecord:
    from src.omni.av_contract import LICENCES, USABLE_RIGHTS

    licence = str(rights.get("licence_key") or "").strip()
    status = str(rights.get("rights_status") or "needs_review").strip()
    basis = str(rights.get("basis") or "").strip()[:500]
    if licence not in LICENCES:
        raise ValueError("Choose a supported licence or ownership basis for uploaded audio/video.")
    if status not in USABLE_RIGHTS:
        raise ValueError("Audio/video indexing requires rights status 'cleared' or 'declared_research_use'.")
    if not basis:
        raise ValueError("Provide the basis for the selected audio/video rights status.")
    return AccessRecord(
        acl_scope=f"prototype:{scope}",
        licence_key=licence,
        rights_status=status,
        basis=basis,
        attribution=str(rights.get("attribution") or "").strip()[:300],
        recorded_by="prototype uploader",
        rights_source=str(rights.get("rights_source") or "").strip()[:300],
        restrictions="Internal prototype retrieval and model processing only",
        allowed_uses=["retrieval", "model_processing"],
    )


def av_registry_entry(scope: str, kind: str, collection: str, version: str, description: str,
                      speech: Dict[str, Any]) -> Dict[str, Any]:
    """The registry entry of an audio or video corpus, the same however it was built."""
    from scripts.ingest_corpus import MARK

    vector_name, vector_dim, model, revision = (
        ("audio_native", AUDIO_DIM, CLAP_MODEL, CLAP_REVISION)
        if kind == "audio"
        else ("dense_multimodal", DENSE_DIM, "Qwen/Qwen3-VL-Embedding-2B", "9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda")
    )
    entry = {
        "collection_name": collection,
        "collection_alias": None,
        "serving_role": "prototype_ingested_corpus",
        "request_selectable": True,
        "authorization_mode": "explicit_scope_only",
        "modality": kind,
        "dense_vector_name": vector_name,
        "dense_dim": vector_dim,
        "dense_model": model,
        "dense_revision": revision,
        "sparse_vector_name": None,
        "bm25_path": None,
        "identity_field": "item_id",
        "uses_persistent_engine": False,
        "allow_degraded_fallback": False,
        "required_payload": {"corpus_scope": scope, "ingested_by": MARK},
        "ingested_by": MARK,
        "description": description,
        "index_version": version,
        "transcripts": speech,
    }
    if speech["passages"]:
        entry["transcript_vector_name"] = TRANSCRIPT_VECTOR
    return entry


def build_av_index(
    *,
    scope: str,
    kind: str,
    source_dir: Path,
    derived_dir: Path,
    index_root: Path,
    registry_path: Path,
    description: str,
    rights: Dict[str, Any],
    client: Any = None,
    embedders: Any = None,
    transcriber: Any = None,
    stage_observer=None,
) -> Dict[str, Any]:
    """Create and validate a new AV collection; caller publishes its registry entry."""
    if kind not in {"audio", "video"}:
        raise ValueError("AV ingestion kind must be audio or video")
    access = _rights_record(scope, rights)
    files = sorted(path for path in Path(source_dir).iterdir() if path.is_file())
    if not files:
        raise ValueError("Upload at least one audio or video file.")

    media_probe_started = time.perf_counter()
    _emit_ingest_stage(stage_observer, "av_media_probe", "STARTED", files=len(files))
    media_info: Dict[Path, Dict[str, Any]] = {}
    total_windows = 0
    for path in files:
        try:
            info = probe(path)
        except IngestRefusal as exc:
            raise ValueError(f"{path.name}: {exc.message}") from exc
        if kind == "audio" and (info["has_video"] or not info["has_audio"]):
            raise ValueError(f"{path.name}: audio collections accept audio-only files.")
        if kind == "video" and not info["has_video"]:
            raise ValueError(f"{path.name}: video collections require a video stream.")
        if float(info["duration_s"]) > MAX_MEDIA_SECONDS:
            raise ValueError(f"{path.name}: maximum indexed duration is {MAX_MEDIA_SECONDS:.0f} seconds.")
        media_info[path] = info
        total_windows += _estimated_windows(kind, float(info["duration_s"]))
    if total_windows > MAX_AV_WINDOWS:
        raise ValueError(
            f"This build needs about {total_windows} segments; the limit is {MAX_AV_WINDOWS}. "
            "Use fewer or shorter recordings."
        )
    _emit_ingest_stage(
        stage_observer,
        "av_media_probe",
        "COMPLETED",
        elapsed_ms=round((time.perf_counter() - media_probe_started) * 1000.0, 3),
        files=len(files),
        estimated_windows=total_windows,
        total_duration_seconds=round(sum(float(info["duration_s"]) for info in media_info.values()), 3),
    )

    version = time.strftime("%Y%m%d%H%M%S", time.gmtime())
    collection = f"corpus_{scope}__v{version}"
    started = time.perf_counter()
    index_dir = Path(index_root) / version
    if index_dir.exists():
        raise ValueError("AV metadata directory already exists; choose a new corpus label.")
    index_dir.mkdir(parents=True, mode=0o700)
    derived_dir.mkdir(parents=True, exist_ok=True, mode=0o700)

    created = False
    published = False
    owned_client = client is None
    try:
        if client is None:
            from qdrant_client import QdrantClient

            client = QdrantClient(url=os.environ.get("QDRANT_URL", "http://127.0.0.1:6333"), timeout=120)
        if embedders is None:
            from src.runtime_config import load_runtime_env
            from src.gateway.model_gateway import ModelGateway
            from src.omni.av_wiring import RealAVEmbedders

            load_runtime_env()
            provider = ModelGateway(embedding_url=os.environ.get("EMBEDDING_SERVICE_URL", "http://127.0.0.1:8001"))
            embedders = RealAVEmbedders(provider)

        from src.omni.av_store import AVCatalogue

        catalogue = AVCatalogue(index_dir / "catalogue", scope)
        index = PrototypeAVIndex(client, collection, scope, derived_dir)
        index.create()
        created = True
        frames_dir = Path(derived_dir) / "frames"
        ingestor = AVIngestor(
            catalogue,
            index,
            embedders,
            frames_dir,
            approved_roots=[Path(source_dir).resolve()],
            video_window_s=VIDEO_WINDOW_SECONDS,
            video_overlap_s=VIDEO_OVERLAP_SECONDS,
            frames_per_window=4,
            audio_window_s=AUDIO_WINDOW_SECONDS,
            audio_overlap_s=AUDIO_OVERLAP_SECONDS,
            max_asset_s=MAX_MEDIA_SECONDS,
        )
        reports = []
        segment_started = time.perf_counter()
        _emit_ingest_stage(stage_observer, "av_segment_embed_upsert", "STARTED", files=len(files))
        for path in files:
            spec = AssetSpec(
                path=str(path.resolve()),
                corpus=scope,
                access=access,
                source={"source_type": "prototype_upload", "original_filename": path.name},
                title=None,
                description=None,
                speech=False,
            )
            report = ingestor.ingest(spec)
            if report.status != "ingested":
                detail = (report.error or {}).get("message") or "media ingestion was refused"
                raise ValueError(f"{path.name}: {detail}")
            reports.append(report.to_dict())
        av_call_counts = {
            key: sum(int(report.get("calls", {}).get(key, 0)) for report in reports)
            for key in ("embed_window", "embed_documents", "embed_audio", "transcribe")
        }
        _emit_ingest_stage(
            stage_observer,
            "av_segment_embed_upsert",
            "COMPLETED",
            elapsed_ms=round((time.perf_counter() - segment_started) * 1000.0, 3),
            files=len(files),
            segments=sum(len(report.get("segments", [])) for report in reports),
            embedding_calls=av_call_counts,
        )

        # Speech, as passages of their own.  A file that cannot be transcribed
        # stays searchable by sound and picture, and is named in the result.
        speech_started = time.perf_counter()
        _emit_ingest_stage(stage_observer, "av_speech_transcription", "STARTED", files=len(files))
        if transcriber is None:
            transcriber = default_transcriber()
        transcripts = []
        passages = []
        for path, report in zip(files, reports):
            transcript = transcribe_file(path, transcriber, has_audio=bool(media_info[path]["has_audio"]))
            transcripts.append(transcript)
            picture_s = float(media_info[path]["duration_s"])
            if kind == "video" and transcript.cues:
                picture_s = video_duration(path)
            rows = transcript_rows(
                transcript, asset_id=report["asset_id"], source_path=path.resolve(), scope=scope, kind=kind,
                duration_s=picture_s, asset_sha256=_sha256_file(path), access=access,
                embed_documents=embedders.embed_documents,
            )
            if rows:
                index.upsert(rows)
                av_call_counts["embed_documents"] += 1
            passages.append(len(rows))
        av_call_counts["transcribe"] = sum(transcript.requests for transcript in transcripts)
        speech = {
            "status": overall_status(transcripts),
            "passages": sum(passages),
            "recognition_requests": av_call_counts["transcribe"],
            "files_not_fully_transcribed": [
                path.name for path, t in zip(files, transcripts) if t.status in (FAILED, PARTIAL)
            ],
        }
        _emit_ingest_stage(
            stage_observer,
            "av_speech_transcription",
            "COMPLETED",
            elapsed_ms=round((time.perf_counter() - speech_started) * 1000.0, 3),
            files=len(files),
            items=speech["passages"],
        )

        expected = sum(len(report["segments"]) for report in reports) + speech["passages"]
        validation_started = time.perf_counter()
        _emit_ingest_stage(stage_observer, "av_index_validation", "STARTED", expected_items=expected)
        stored = int(client.count(collection_name=collection, exact=True).count)
        if expected != stored or stored == 0:
            raise RuntimeError(f"AV index validation failed: expected {expected} points, found {stored}")
        _emit_ingest_stage(
            stage_observer,
            "av_index_validation",
            "COMPLETED",
            elapsed_ms=round((time.perf_counter() - validation_started) * 1000.0, 3),
            expected_items=expected,
            validated_items=stored,
        )

        entry = av_registry_entry(scope, kind, collection, version, description, speech)
        manifest_started = time.perf_counter()
        _emit_ingest_stage(stage_observer, "av_manifest_registry_activation", "STARTED")
        manifest = {
            "schema": "omni.prototype_av_index/v1",
            "scope": scope,
            "kind": kind,
            "collection": collection,
            "version": version,
            "description": description,
            "rights": {
                "licence_key": access.licence_key,
                "rights_status": access.rights_status,
                "basis": access.basis,
                "rights_source": access.rights_source,
            },
            "assets": [
                {
                    "filename": path.name,
                    "bytes": path.stat().st_size,
                    "sha256": _sha256_file(path),
                    "duration_seconds": round(float(media_info[path]["duration_s"]), 3),
                    "segments": len(report["segments"]),
                    "transcript": {"status": transcript.status, "passages": count,
                                   "failed_spans": transcript.failed_spans},
                }
                for path, report, transcript, count in zip(files, reports, transcripts, passages)
            ],
            "transcripts": speech,
            "total_segments": stored,
            "embedding_calls": av_call_counts,
            "segment_settings": {
                "video_window_seconds": VIDEO_WINDOW_SECONDS,
                "video_overlap_seconds": VIDEO_OVERLAP_SECONDS,
                "audio_window_seconds": AUDIO_WINDOW_SECONDS,
                "audio_overlap_seconds": AUDIO_OVERLAP_SECONDS,
                "max_windows": MAX_AV_WINDOWS,
                "max_asset_seconds": MAX_MEDIA_SECONDS,
            },
            "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        manifest_path = index_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        from scripts.ingest_corpus import load_registry, write_registry

        registry = load_registry(Path(registry_path))
        if scope in registry.get("scopes", {}):
            raise ValueError(f"Corpus '{scope}' already exists; no existing scope was replaced.")
        registry.setdefault("scopes", {})[scope] = entry
        write_registry(registry, Path(registry_path))
        published = True
        _emit_ingest_stage(
            stage_observer,
            "av_manifest_registry_activation",
            "COMPLETED",
            elapsed_ms=round((time.perf_counter() - manifest_started) * 1000.0, 3),
            items=stored,
            active=True,
        )
        return {
            "entry": entry,
            "collection": collection,
            "version": version,
            "documents": len(files),
            "items": stored,
            "item_kinds": {
                "audio_segment" if kind == "audio" else "video_segment": stored - speech["passages"],
                **({"speech_passage": speech["passages"]} if speech["passages"] else {}),
            },
            "transcripts": speech,
            "manifest_sha256": digest,
            "embedding_calls": manifest["embedding_calls"],
            "elapsed_seconds": round(time.perf_counter() - started, 2),
        }
    except BaseException:
        if published:
            try:
                from scripts.ingest_corpus import load_registry, write_registry

                registry = load_registry(Path(registry_path))
                current = registry.get("scopes", {}).get(scope, {})
                if current.get("collection_name") == collection:
                    registry["scopes"].pop(scope, None)
                    write_registry(registry, Path(registry_path))
            except Exception:
                pass
        if created and client is not None:
            try:
                client.delete_collection(collection_name=collection)
            except Exception:
                pass
        shutil.rmtree(index_dir, ignore_errors=True)
        raise
    finally:
        if owned_client and client is not None:
            try:
                client.close()
            except Exception:
                pass


def video_duration(path: Path) -> float:
    from src.gateway.temporal_video_handoff import video_duration as picture_track_seconds

    return picture_track_seconds(path)


def _emit_ingest_stage(observer, stage: str, status: str, **metrics: Any) -> None:
    """Emit bounded counts and timings; never include media/source metadata."""
    if observer is None:
        return
    row: Dict[str, Any] = {"stage": stage, "status": status}
    for key, value in metrics.items():
        if isinstance(value, bool) or value is None:
            row[key] = value
        elif isinstance(value, int):
            row[key] = value
        elif isinstance(value, float) and math.isfinite(value):
            row[key] = round(value, 3)
        elif key == "embedding_calls" and isinstance(value, dict):
            row[key] = {
                str(name): int(count)
                for name, count in list(value.items())[:8]
                if str(name).replace("_", "").isalnum() and isinstance(count, int) and count >= 0
            }
    try:
        observer(row)
    except Exception:
        return


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
