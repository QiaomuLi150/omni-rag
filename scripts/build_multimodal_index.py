from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List
import uuid

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import numpy as np
import torch
from PIL import Image
from qdrant_client import models
from sentence_transformers import SentenceTransformer

from src.encoders import VisualFeatureEncoder, LEGACY_VISUAL_BASELINE, P2_MULTIMODAL_EMBEDDING
from src.gpu_launcher import acquire_gpu_context, list_gpus, GPUSpec
from src.multimodal_schema import ModalityType, MultimodalUnit
from src.pdf_page_processor import PDFPageProcessor
from src.video_segmenter import VideoSegmenter
from src.embeddings.qwen3_vl_embedder import (
    Qwen3VLMultimodalEmbedder,
    DEFAULT_MODEL_ID,
    DEFAULT_MODEL_REVISION,
    EMBEDDING_DIM,
)
from src.search.bm25 import BM25Model
from src.search.collection_manager import CollectionManager
from src.search.multimodal_collection import (
    MULTIMODAL_ALIAS_CURRENT,
    DENSE_TEXT_DIM,
    DENSE_MULTIMODAL_DIM,
    create_multimodal_collection,
    promote_multimodal_alias,
)
from src.search.qdrant_service import PersistentQdrantService

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("build_multimodal_index")


def get_git_commit() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_DIR,
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()
    except Exception:
        return "unknown"


def _generate_deterministic_point_id(item_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"rag.multimodal.{item_id}"))


def build_corpus_units() -> List[MultimodalUnit]:
    """Gather multi-source multimodal units across text, image, pdf, video, and audio."""
    units: List[MultimodalUnit] = []

    # 1. Text chunks from knowledge / docs
    sample_texts = [
        ("text_001", "Production-Oriented Multimodal AI Search Agent architecture overview and components."),
        ("text_002", "Persistent search infrastructure with Qdrant vector database and hybrid BM25 retrieval."),
        ("text_003", "Multimodal embedding models represent images, videos, and texts in a shared semantic vector space."),
        ("text_004", "Evaluation metrics for retrieval: Recall at 5, Recall at 10, Mean Reciprocal Rank, and latency."),
        ("text_005", "Audio transcription uses faster-whisper to produce timestamped text segments for indexing."),
    ]
    for tid, txt in sample_texts:
        units.append(
            MultimodalUnit(
                item_id=tid,
                source_id="sample_corpus",
                source_name="system_documentation.txt",
                modality=ModalityType.TEXT_CHUNK,
                text=txt,
            )
        )

    # 2. Image assets
    demo_img_path = PROJECT_DIR / "assets" / "Demo_image.jpg"
    if demo_img_path.exists():
        units.append(
            MultimodalUnit(
                item_id="img_demo_001",
                source_id="demo_image",
                source_name=demo_img_path.name,
                modality=ModalityType.IMAGE,
                image_path=str(demo_img_path),
                media_path=str(demo_img_path),
                text="Demonstration photograph of user interface and multimodal retrieval application.",
            )
        )

    docvqa_dir = PROJECT_DIR / "eval" / "questions" / "public" / "docvqa_small" / "images"
    if docvqa_dir.exists():
        for p in sorted(docvqa_dir.glob("*.png"))[:5]:
            units.append(
                MultimodalUnit(
                    item_id=f"docvqa_{p.stem}",
                    source_id=p.stem,
                    source_name=p.name,
                    modality=ModalityType.IMAGE,
                    image_path=str(p),
                    media_path=str(p),
                    text=f"DocVQA document page image: {p.stem}",
                )
            )

    # 3. PDF pages (create sample PDF if not already present)
    pdf_processor = PDFPageProcessor(output_dir=str(PROJECT_DIR / "data" / "rendered_pages"))
    sample_pdf_path = PROJECT_DIR / "data" / "sample_architecture_report.pdf"
    if not sample_pdf_path.exists():
        import pymupdf
        doc = pymupdf.open()
        p1 = doc.new_page()
        p1.insert_text((50, 72), "AI Search Agent Architecture Report\nPage 1: System Overview\nThe system uses Qdrant hybrid search, Qwen3-VL embeddings, and BM25 indexing.", fontsize=12)
        p2 = doc.new_page()
        p2.insert_text((50, 72), "Evaluation and Quality Benchmarks\nPage 2: Multimodal Performance\nDetailed comparisons across DocVQA and video segment retrieval.", fontsize=12)
        sample_pdf_path.parent.mkdir(parents=True, exist_ok=True)
        doc.save(str(sample_pdf_path))
        doc.close()

    pdf_units = pdf_processor.process_pdf(sample_pdf_path)
    units.extend(pdf_units)

    # 4. Video segments
    video_path = PROJECT_DIR / "assets" / "screen-recording-2026-04-30-at-150253-kfpgqw1z_TlZ3N0AA.mp4"
    if video_path.exists():
        segmenter = VideoSegmenter(
            output_frame_dir=str(PROJECT_DIR / "data" / "video_frames"),
            segment_duration_seconds=5.0,
            segment_overlap_seconds=1.0,
            frames_per_segment=4,
        )
        sample_asr = [
            {"start": 0.0, "end": 5.0, "text": "This screen recording demonstrates user interaction with the search interface."},
            {"start": 5.0, "end": 10.0, "text": "Visual navigation and results display in real time."},
        ]
        video_units = segmenter.segment_video(video_path, asr_segments=sample_asr)
        # Take up to 4 segments for offline index corpus
        units.extend(video_units[:4])

    # 5. Audio segment (simulated ASR transcript unit)
    units.append(
        MultimodalUnit(
            item_id="audio_seg_001",
            source_id="audio_sample_01",
            source_name="meeting_recording.wav",
            modality=ModalityType.AUDIO_SEGMENT,
            start_timestamp=0.0,
            end_timestamp=8.5,
            asr_transcript="We have completed the persistent search infrastructure and are evaluating multimodal indexing.",
            text="Audio transcript segment [0.0s - 8.5s] discussing search infrastructure.",
        )
    )

    return units


def main():
    parser = argparse.ArgumentParser(description="Build P2 Multimodal Index in Qdrant")
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_DIR / "data" / "indices"))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--min-free-memory-mb", type=int, default=10000)
    parser.add_argument("--recreate", action="store_true")
    parser.add_argument("--no-promote", action="store_true")
    args = parser.parse_args()

    start_time = time.time()
    logger.info("Starting P2 Multimodal Index Build...")

    # Step 1: Collect corpus units
    units = build_corpus_units()
    logger.info("Built %d canonical multimodal units across modalities:", len(units))
    counts_by_modality: Dict[str, int] = {}
    for u in units:
        m = u.modality.value
        counts_by_modality[m] = counts_by_modality.get(m, 0) + 1
    for m, c in counts_by_modality.items():
        logger.info("  %s: %d", m, c)

    # Step 2: Acquire GPU dynamically
    gpu_record = {}
    with acquire_gpu_context(min_free_memory_mb=args.min_free_memory_mb) as gpu:
        logger.info("Acquired GPU %d (%s, free: %d MiB)", gpu.index, gpu.name, gpu.free_memory_mb)
        gpu_record = {
            "physical_gpu_index": gpu.index,
            "gpu_uuid": gpu.uuid,
            "name": gpu.name,
            "free_memory_mb_before": gpu.free_memory_mb,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "torch_device_name": torch.cuda.get_device_name(0),
        }

        # Step 3: Compute legacy 22-dim visual features
        legacy_encoder = VisualFeatureEncoder()
        for u in units:
            target_img_path = u.image_path or (u.frame_paths[0] if u.frame_paths else None)
            if target_img_path and Path(target_img_path).exists():
                try:
                    img = Image.open(target_img_path)
                    encoding = legacy_encoder.encode_image(img)
                    u.legacy_visual_vector = encoding.vector
                except Exception as exc:
                    logger.warning("Could not extract legacy visual vector for %s: %s", u.item_id, exc)

        # Step 4: Compute dense_text embeddings (384d MiniLM)
        logger.info("Encoding text representations with MiniLM...")
        text_embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cuda:0")
        texts_to_encode = [u.searchable_text or u.source_name for u in units]
        dense_text_embeddings = text_embedder.encode(texts_to_encode, batch_size=args.batch_size, normalize_embeddings=True)

        # Step 5: Compute dense_multimodal embeddings (2048d Qwen3-VL-Embedding-2B)
        logger.info("Loading Qwen3-VL-Embedding-2B...")
        qwen_embedder = Qwen3VLMultimodalEmbedder(device="cuda:0")
        
        multimodal_inputs: List[Dict[str, Any]] = []
        for u in units:
            inp: Dict[str, Any] = {}
            if u.modality == ModalityType.TEXT_CHUNK:
                inp["text"] = u.text
            elif u.modality == ModalityType.IMAGE:
                inp["image"] = u.image_path or u.media_path
                if u.text:
                    inp["text"] = u.text
            elif u.modality == ModalityType.PDF_PAGE:
                inp["image"] = u.image_path
                if u.text:
                    inp["text"] = u.text
            elif u.modality == ModalityType.VIDEO_SEGMENT:
                inp["video"] = u.frame_paths
                if u.asr_transcript:
                    inp["text"] = u.asr_transcript
            elif u.modality == ModalityType.AUDIO_SEGMENT:
                inp["text"] = u.searchable_text
            multimodal_inputs.append(inp)

        logger.info("Encoding %d multimodal units with Qwen3-VL (batch_size=%d)...", len(multimodal_inputs), args.batch_size)
        vram_before = torch.cuda.memory_allocated() / (1024 * 1024)
        dense_multimodal_embeddings = qwen_embedder.encode_inputs(
            multimodal_inputs,
            batch_size=args.batch_size,
            normalize=True,
        )
        vram_after = torch.cuda.memory_allocated() / (1024 * 1024)
        gpu_record["vram_allocated_mb_after_load"] = round(vram_after, 2)
        logger.info("Finished multimodal encoding. Shape: %s", dense_multimodal_embeddings.shape)

    # Step 6: Fit BM25 model
    logger.info("Fitting BM25 model on searchable texts...")
    corpus_docs = [u.searchable_text or u.source_name for u in units]
    bm25_model = BM25Model()
    bm25_model.fit(corpus_docs)

    # Step 7: Qdrant setup
    service = PersistentQdrantService()
    col_mgr = CollectionManager(service, indices_dir=args.output_dir)
    collection_name = col_mgr.next_multimodal_version_name()
    logger.info("Target Qdrant collection: %s", collection_name)

    create_multimodal_collection(
        service.client,
        collection_name=collection_name,
        recreate=args.recreate,
        full_scan_threshold=100,
    )

    # Step 8: Prepare points for upsert
    points: List[models.PointStruct] = []
    for idx, unit in enumerate(units):
        pt_id = _generate_deterministic_point_id(unit.item_id)
        d_text = dense_text_embeddings[idx].tolist()
        d_mm = dense_multimodal_embeddings[idx].tolist()
        bm25_sparse = bm25_model.transform_document(unit.searchable_text or unit.source_name)

        points.append(
            models.PointStruct(
                id=pt_id,
                vector={
                    "dense_text": d_text,
                    "dense_multimodal": d_mm,
                    "sparse_bm25": models.SparseVector(
                        indices=bm25_sparse.indices,
                        values=bm25_sparse.values,
                    ),
                },
                payload=unit.to_dict(),
            )
        )

    # Batch upsert
    logger.info("Upserting %d points into %s...", len(points), collection_name)
    service.client.upsert(
        collection_name=collection_name,
        points=points,
        wait=True,
    )

    # Wait for indexing
    logger.info("Waiting for Qdrant indexing...")
    for _ in range(30):
        c_info = service.client.get_collection(collection_name)
        if c_info.status == models.CollectionStatus.GREEN and "ok" in str(c_info.optimizer_status).lower():
            break
        time.sleep(1.0)

    # Step 9: Smoke retrieval check
    smoke_query = "architecture overview"
    logger.info("Running smoke retrieval for '%s'...", smoke_query)
    qwen_text_embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    q_vec = qwen_text_embedder.encode(smoke_query, normalize_embeddings=True).tolist()
    res = service.client.query_points(
        collection_name=collection_name,
        query=q_vec,
        using="dense_text",
        limit=3,
    )
    hits = res.points
    logger.info("Smoke dense_text hits returned: %d", len(hits))

    q_mm_vec = qwen_embedder.encode_text(smoke_query, instruction="Represent this query for retrieving relevant multimodal documents: ").tolist()
    res_mm = service.client.query_points(
        collection_name=collection_name,
        query=q_mm_vec,
        using="dense_multimodal",
        limit=3,
    )
    logger.info("Smoke dense_multimodal hits returned: %d", len(res_mm.points))

    # Step 10: Promote alias unless --no-promote
    if not args.no_promote:
        promote_multimodal_alias(service.client, target_collection=collection_name)

    # Step 11: Persist manifest
    index_manifest_dir = Path(args.output_dir) / collection_name
    index_manifest_dir.mkdir(parents=True, exist_ok=True)
    bm25_model_path = index_manifest_dir / "bm25_model.json"
    bm25_model.save(bm25_model_path)

    elapsed_sec = time.time() - start_time
    manifest = {
        "index_version": collection_name,
        "collection_name": collection_name,
        "alias": MULTIMODAL_ALIAS_CURRENT if not args.no_promote else None,
        "git_commit": get_git_commit(),
        "build_timestamp": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(elapsed_sec, 2),
        "embedding": {
            "model_id": DEFAULT_MODEL_ID,
            "model_revision": DEFAULT_MODEL_REVISION,
            "dimension": DENSE_MULTIMODAL_DIM,
            "instruction": "Represent the user's input.",
            "normalization": "L2",
        },
        "dense_text": {
            "model_id": "sentence-transformers/all-MiniLM-L6-v2",
            "dimension": DENSE_TEXT_DIM,
        },
        "sparse": {
            "model": "BM25Okapi",
            "model_path": str(bm25_model_path),
            "vocab_size": len(bm25_model.vocab),
        },
        "video": {
            "segment_duration_seconds": 5.0,
            "segment_overlap_seconds": 1.0,
            "frames_per_segment": 4,
        },
        "pdf": {
            "dpi": 150,
        },
        "corpus": {
            "total_units": len(units),
            "counts_by_modality": counts_by_modality,
        },
        "gpu": gpu_record,
    }

    manifest_path = index_manifest_dir / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    logger.info("Wrote manifest to %s", manifest_path)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
