"""Bounded M13-B EmbeddingGemma 2 smoke and compact retrieval pilot.

This is an explicit opt-in experiment command.  Importing this module does
not load a model.  The runner uses the official SentenceTransformers
multimodal interface, local assets from the frozen M13-A manifest, direct
cosine ranking, and no Qdrant or Omni service.

Examples (run outside the restricted shell with GPU 0 visible)::

    CUDA_VISIBLE_DEVICES=0 python -m research.experiments.omni_m13_b smoke \
      --authorized-by owner --manifest docs/sdd/omni/m13_a/frozen_benchmark_manifest.json

    CUDA_VISIBLE_DEVICES=0 python -m research.experiments.omni_m13_b pilot \
      --authorized-by owner --manifest docs/sdd/omni/m13_a/frozen_benchmark_manifest.json

The command has no retry path.  It refuses to run without an explicit
authorization string, a CUDA device, the frozen manifest, and enough free GPU
memory for the recorded guard.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as metadata
import json
import math
import os
import tempfile
import time
import wave
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = ROOT / "docs" / "sdd" / "omni" / "m13_a" / "frozen_benchmark_manifest.json"
MODEL_ID = "google/embeddinggemma-2"
DEFAULT_HF_HOME = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache/huggingface")))
DEFAULT_MAX_VRAM_MIB = 12_288


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def hash_content(text: str, title: str = "") -> str:
    return hashlib.sha256(json.dumps({"text": text, "title": title}, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load_manifest(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    m = json.loads(path.read_text(encoding="utf-8"))
    if m.get("schema") != "omni.m13a_frozen_benchmark_manifest/v1":
        raise ValueError(f"unexpected manifest schema: {m.get('schema')}")
    if m.get("authorization_boundary", {}).get("shared_qdrant_writes") != 0:
        raise ValueError("manifest permits shared Qdrant writes")
    return m


def positive_ids(queries: Sequence[Mapping[str, Any]]) -> set[str]:
    return {str(rel["candidate_id"]) for q in queries for rel in q.get("relevance", [])}


def select_queries(all_queries: Sequence[Mapping[str, Any]], limit: int, candidate_limit: int) -> List[Dict[str, Any]]:
    """Take the stable prefix that keeps every selected positive in the smoke pool."""
    selected: List[Dict[str, Any]] = []
    positives: set[str] = set()
    for query in all_queries:
        next_positive = positives | {str(x["candidate_id"]) for x in query.get("relevance", [])}
        if selected and len(next_positive) > candidate_limit:
            break
        if not selected and len(next_positive) > candidate_limit:
            raise ValueError(f"first query has {len(next_positive)} positives, above candidate limit {candidate_limit}")
        selected.append(dict(query))
        positives = next_positive
        if len(selected) >= limit:
            break
    if not selected:
        raise ValueError("no queries fit the stage candidate limit")
    return selected


def select_candidates(all_candidates: Sequence[Mapping[str, Any]], queries: Sequence[Mapping[str, Any]], limit: int) -> List[Dict[str, Any]]:
    """Select a stage pool while retaining every positive for the selected queries."""
    by_id = {str(x["candidate_id"]): dict(x) for x in all_candidates}
    positives = positive_ids(queries)
    missing = sorted(positives - set(by_id))
    if missing:
        raise ValueError(f"selected query positives missing from candidate pool: {missing[:4]}")
    if len(positives) > limit:
        raise ValueError(f"stage candidate limit {limit} is smaller than positive union {len(positives)}")
    # Preserve frozen manifest order while retaining all selected positives.
    # This keeps bounded asset/window ceilings reproducible across runs.
    selected = []
    seen: set[str] = set()
    for row in all_candidates:
        cid = str(row["candidate_id"])
        if cid in positives and cid not in seen:
            selected.append(dict(row))
            seen.add(cid)
        if len(selected) >= limit:
            break
    if len(selected) < limit:
        for row in all_candidates:
            cid = str(row["candidate_id"])
            if cid not in seen:
                selected.append(dict(row))
                seen.add(cid)
        if len(selected) > limit:
            selected = selected[:limit]
        if len(selected) < limit:
            raise ValueError(f"candidate pool has {len(selected)} rows, requested {limit}")
    # The first pass can fill the pool with positives only; fill the remainder
    # in original manifest order without changing the selected-positive set.
    if len(selected) < limit:
        raise ValueError(f"candidate pool has {len(selected)} rows, requested {limit}")
    return selected[:limit]

def load_corpus_manifest(manifest: Mapping[str, Any]) -> Dict[str, Mapping[str, Any]]:
    path = next(x["path"] for x in manifest["source_files"] if x["role"] == "text/video corpus ids and source records")
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    out = {str(x["corpus_id"]): x for x in rows}
    return out


def format_documents(candidates: Sequence[Mapping[str, Any]], corpus: Mapping[str, Mapping[str, Any]]) -> List[str]:
    out = []
    for row in candidates:
        source = corpus.get(str(row["candidate_id"]))
        if not source:
            raise ValueError(f"text candidate missing from corpus manifest: {row['candidate_id']}")
        text, title = str(source.get("text") or ""), str(source.get("title") or "")
        if hash_content(text, title) != row.get("content_sha256"):
            raise ValueError(f"text content hash mismatch: {row['candidate_id']}")
        out.append(f"title: {title if title else 'none'} | text: {text}")
    return out


def rank_order(query: np.ndarray, candidates: np.ndarray, ids: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
    scores = np.asarray(query, dtype=np.float32) @ np.asarray(candidates, dtype=np.float32).T
    # Stable deterministic tie order: candidate id ascending after score descending.
    order = np.lexsort((np.asarray(ids, dtype=str), -scores))
    return order, scores[order]


def ndcg_at_k(grades: Mapping[str, int], ranked_ids: Sequence[str], k: int) -> float:
    vals = [int(grades.get(cid, 0)) for cid in ranked_ids[:k]]
    dcg = sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(vals))
    ideal = sorted((int(v) for v in grades.values()), reverse=True)[:k]
    idcg = sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def score_queries(query_vectors: np.ndarray, candidates: Sequence[Mapping[str, Any]], queries: Sequence[Mapping[str, Any]], candidate_vectors: np.ndarray, *, k_values: Sequence[int] = (1, 5, 10)) -> Dict[str, Any]:
    ids = [str(x["candidate_id"]) for x in candidates]
    rows: List[Dict[str, Any]] = []
    for i, query in enumerate(queries):
        order, sorted_scores = rank_order(query_vectors[i], candidate_vectors, ids)
        ranked = [ids[int(j)] for j in order]
        grades = {str(x["candidate_id"]): int(x.get("grade", 1)) for x in query.get("relevance", [])}
        first = next((r + 1 for r, cid in enumerate(ranked) if cid in grades), None)
        rows.append({
            "query_id": query["query_id"],
            "gold_count": len(grades),
            "gold_rank": first,
            "top10": [{"candidate_id": cid, "score": round(float(sorted_scores[r]), 7), "grade": int(grades.get(cid, 0))} for r, cid in enumerate(ranked[:10])],
            "ndcg@10": ndcg_at_k(grades, ranked, 10),
        })
    n = len(rows)
    metrics: Dict[str, Any] = {"queries": n}
    for k in k_values:
        metrics[f"recall@{k}"] = round(sum(1 for r in rows if r["gold_rank"] is not None and r["gold_rank"] <= k) / n, 6) if n else 0.0
    metrics["mrr@10"] = round(sum((1 / r["gold_rank"]) if r["gold_rank"] and r["gold_rank"] <= 10 else 0.0 for r in rows) / n, 6) if n else 0.0
    metrics["ndcg@10"] = round(sum(r["ndcg@10"] for r in rows) / n, 6) if n else 0.0
    return {"metrics": metrics, "per_query": rows}


def require_paths(rows: Iterable[Mapping[str, Any]], *, hash_field: str = "source_asset_hash") -> None:
    for row in rows:
        p = Path(str(row["source_asset_path"]))
        if not p.is_file():
            raise FileNotFoundError(p)
        if hash_field in row and row[hash_field] and sha256_file(p) != row[hash_field]:
            raise ValueError(f"source hash mismatch: {p}")


def audio_window_files(candidates: Sequence[Mapping[str, Any]], temp_dir: Path) -> Tuple[List[Dict[str, Any]], Dict[str, List[int]]]:
    from src.lectures.avsync import decode_audio, write_wav

    rows: List[Dict[str, Any]] = []
    by_asset: Dict[str, List[int]] = {}
    decoded: Dict[str, np.ndarray] = {}
    for candidate in candidates:
        cid = str(candidate["candidate_id"])
        source = Path(str(candidate["source_asset_path"]))
        samples = decoded.setdefault(cid, decode_audio(source))
        indices: List[int] = []
        for window in candidate["planned_production_windows"]:
            k = int(window["k"])
            out = temp_dir / f"{len(rows):04d}_{hashlib.sha1(cid.encode()).hexdigest()[:10]}_{k:03d}.wav"
            a, b = int(float(window["t0"]) * 16000), int(float(window["t1"]) * 16000)
            write_wav(out, samples[a:b])
            indices.append(len(rows))
            rows.append({"candidate_id": cid, "path": str(out), "t0": window["t0"], "t1": window["t1"], "k": k})
        by_asset[cid] = indices
    return rows, by_asset


def video_frame_array(path: Path, *, target_fps: float, max_frames: int) -> np.ndarray:
    """Decode only the bounded sample passed to the model processor.

    The host has OpenCV decoding available but not the shared FFmpeg libraries
    required by torchcodec.  Returning RGB frames also avoids making the
    model call depend on a process-global video decoder backend.
    """
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"could not open video: {path}")
    source_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if source_fps <= 0.0 or total <= 0:
        cap.release()
        raise RuntimeError(f"video has no usable fps/frame count: {path}")
    sampled_count = max(1, min(max_frames, int(math.ceil(total / source_fps * target_fps))))
    indices = [min(total - 1, int(i * source_fps / target_fps)) for i in range(sampled_count)]
    frames: List[np.ndarray] = []
    wanted = iter(indices)
    next_index = next(wanted, None)
    frame_index = 0
    while next_index is not None:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_index == next_index:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            next_index = next(wanted, None)
        frame_index += 1
    cap.release()
    if len(frames) != len(indices):
        raise RuntimeError(f"decoded {len(frames)} of {len(indices)} requested video frames: {path}")
    return np.stack(frames, axis=0)


def aggregate_audio_windows(window_vectors: np.ndarray, rows: Sequence[Mapping[str, Any]], candidates: Sequence[Mapping[str, Any]]) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    by_asset: Dict[str, List[int]] = {}
    for i, row in enumerate(rows):
        by_asset.setdefault(str(row["candidate_id"]), []).append(i)
    vectors: List[np.ndarray] = []
    winners: List[Dict[str, Any]] = []
    for candidate in candidates:
        cid = str(candidate["candidate_id"])
        indices = by_asset[cid]
        norms = window_vectors[indices] @ window_vectors[indices].T
        _ = norms  # keeps the aggregation explicitly vector-only; ranking uses query cosine below
        vectors.append(np.mean(window_vectors[indices], axis=0).astype(np.float32))
        winners.append({"candidate_id": cid, "window_count": len(indices), "aggregation": "max cosine deferred to query ranking", "windows": [{"k": rows[j]["k"], "t0": rows[j]["t0"], "t1": rows[j]["t1"]} for j in indices]})
    # A single asset vector cannot represent max-over-windows ranking.  The
    # caller uses the window-level matrix and asset-aware ranking instead.
    return np.asarray(vectors, dtype=np.float32), winners


def score_audio_asset_level(query_vectors: np.ndarray, window_vectors: np.ndarray, window_rows: Sequence[Mapping[str, Any]], candidates: Sequence[Mapping[str, Any]], queries: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    asset_ids = [str(x["candidate_id"]) for x in candidates]
    by_asset = {cid: [] for cid in asset_ids}
    for i, row in enumerate(window_rows):
        by_asset[str(row["candidate_id"])].append(i)
    scores = query_vectors @ window_vectors.T
    asset_scores = np.full((len(queries), len(candidates)), -np.inf, dtype=np.float32)
    winning: List[List[Dict[str, Any]]] = []
    for a, cid in enumerate(asset_ids):
        idx = by_asset[cid]
        asset_scores[:, a] = np.max(scores[:, idx], axis=1)
    rows: List[Dict[str, Any]] = []
    for qi, query in enumerate(queries):
        order = np.lexsort((np.asarray(asset_ids, dtype=str), -asset_scores[qi]))
        ranked = [asset_ids[int(j)] for j in order]
        grades = {str(x["candidate_id"]): int(x.get("grade", 1)) for x in query.get("relevance", [])}
        first = next((r + 1 for r, cid in enumerate(ranked) if cid in grades), None)
        top10 = []
        for r, j in enumerate(order[:10]):
            cid = asset_ids[int(j)]
            win = max(by_asset[cid], key=lambda w: float(scores[qi, w]))
            top10.append({"candidate_id": cid, "score": round(float(asset_scores[qi, int(j)]), 7), "grade": int(grades.get(cid, 0)), "winning_window": {"k": window_rows[win]["k"], "t0": window_rows[win]["t0"], "t1": window_rows[win]["t1"]}})
        rows.append({"query_id": query["query_id"], "gold_count": len(grades), "gold_rank": first, "top10": top10, "ndcg@10": ndcg_at_k(grades, ranked, 10)})
    n = len(rows)
    metrics = {"queries": n}
    for k in (1, 5, 10):
        metrics[f"recall@{k}"] = round(sum(1 for r in rows if r["gold_rank"] is not None and r["gold_rank"] <= k) / n, 6) if n else 0.0
    metrics["mrr@10"] = round(sum((1 / r["gold_rank"]) if r["gold_rank"] and r["gold_rank"] <= 10 else 0.0 for r in rows) / n, 6) if n else 0.0
    metrics["ndcg@10"] = round(sum(r["ndcg@10"] for r in rows) / n, 6) if n else 0.0
    return {"metrics": metrics, "per_query": rows}


def encode(model: Any, items: Sequence[Any], *, prompt_name: str | None, batch_size: int, processing_kwargs: Mapping[str, Any] | None, ledger: List[Dict[str, Any]], modality: str, kind: str) -> np.ndarray:
    started = time.perf_counter()
    print(f"M13B encode start modality={modality} kind={kind} items={len(items)}", flush=True)
    kwargs: Dict[str, Any] = {"batch_size": batch_size, "convert_to_numpy": True, "normalize_embeddings": True, "show_progress_bar": False}
    if prompt_name is not None:
        kwargs["prompt_name"] = prompt_name
    if processing_kwargs:
        kwargs["processing_kwargs"] = dict(processing_kwargs)
    vectors = np.asarray(model.encode(list(items), **kwargs), dtype=np.float32)
    # The official model is evaluated with cosine similarity.  BF16 output can
    # retain a small norm error after the library-side normalization, so apply
    # the final comparison normalization in float32 and record that contract.
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors = vectors / np.clip(norms, 1e-12, None)
    elapsed = time.perf_counter() - started
    ledger.append({"modality": modality, "kind": kind, "items": len(items), "batch_size": batch_size, "seconds": round(elapsed, 4), "shape": list(vectors.shape), "dtype": str(vectors.dtype), "finite": bool(np.isfinite(vectors).all()), "norm_min": float(np.linalg.norm(vectors, axis=1).min()) if len(vectors) else None, "norm_max": float(np.linalg.norm(vectors, axis=1).max()) if len(vectors) else None})
    print(f"M13B encode done modality={modality} kind={kind} items={len(items)} seconds={elapsed:.2f}", flush=True)
    return vectors


def validate_vectors(name: str, vectors: np.ndarray) -> None:
    if vectors.ndim != 2 or vectors.shape[1] != 768:
        raise ValueError(f"{name}: expected (*,768), got {vectors.shape}")
    if not np.isfinite(vectors).all():
        raise ValueError(f"{name}: non-finite output")
    norms = np.linalg.norm(vectors, axis=1)
    if not np.allclose(norms, 1.0, atol=2e-3):
        raise ValueError(f"{name}: output is not unit-normalized; range {norms.min()}..{norms.max()}")


def stage_limits(manifest: Mapping[str, Any], stage: str) -> Mapping[str, Any]:
    return manifest["future_inference_budget"]["stage_1_smoke" if stage == "smoke" else "stage_2_compact_pilot"]


def run_stage(stage: str, manifest_path: Path, authorized_by: str, device: str, out_dir: Path, max_vram_mib: int) -> Dict[str, Any]:
    if not authorized_by.strip():
        raise ValueError("--authorized-by is required")
    manifest = load_manifest(manifest_path)
    limits = stage_limits(manifest, stage)
    if device.startswith("cuda") and os.environ.get("CUDA_VISIBLE_DEVICES") not in {"0", "0,", "0,1"}:
        raise ValueError("run with CUDA_VISIBLE_DEVICES=0 so the physical GPU target is explicit")

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; this runner does not silently substitute CPU for the authorized GPU protocol")
    gpu = torch.device(device)
    free, total = torch.cuda.mem_get_info(gpu)
    if free < max_vram_mib * 1024 * 1024:
        raise RuntimeError(f"GPU free memory {free / 2**20:.0f} MiB is below the {max_vram_mib} MiB guard")

    from sentence_transformers import SentenceTransformer

    os.environ.setdefault("HF_HOME", str(DEFAULT_HF_HOME))
    os.environ.setdefault("HF_HUB_CACHE", str(DEFAULT_HF_HOME / "hub"))
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(gpu) else torch.float32
    load_started = time.perf_counter()
    model = SentenceTransformer(MODEL_ID, device=str(gpu), cache_folder=str(DEFAULT_HF_HOME / "sentence_transformers"), model_kwargs={"torch_dtype": dtype})
    load_seconds = time.perf_counter() - load_started
    model.eval()
    torch.cuda.reset_peak_memory_stats(gpu)

    text_all = manifest["text"]
    visual_all = manifest["visual_document"]
    audio_all = manifest["audio"]
    video_all = manifest["video"]
    q_text = select_queries(text_all["queries"], int(limits["text_queries"]), int(limits["text_passages"]))
    c_text = select_candidates(text_all["candidates"], q_text, int(limits["text_passages"]))
    q_visual = select_queries(visual_all["queries"], int(limits["visual_queries"]), int(limits["visual_pages"]))
    c_visual = select_candidates(visual_all["candidates"], q_visual, int(limits["visual_pages"]))
    q_audio = select_queries(audio_all["queries"], int(limits["audio_queries"]), int(limits["audio_assets"]))
    c_audio = select_candidates(audio_all["candidates"], q_audio, int(limits["audio_assets"]))
    q_video = select_queries(video_all["queries"], int(limits["video_queries"]), int(limits["video_clips"]))
    c_video = select_candidates(video_all["candidates"], q_video, int(limits["video_clips"]))
    require_paths(c_visual)
    require_paths(c_audio)
    require_paths(c_video, hash_field="source_asset_hash")
    corpus = load_corpus_manifest(manifest)
    ledger: List[Dict[str, Any]] = []
    run: Dict[str, Any] = {"schema": "omni.m13b_run/v1", "stage": stage, "authorized_by": authorized_by, "model_id": MODEL_ID, "device": str(gpu), "physical_gpu_visibility": os.environ.get("CUDA_VISIBLE_DEVICES"), "dtype": str(dtype), "manifest": str(manifest_path.resolve()), "manifest_sha256": sha256_file(manifest_path), "limits": dict(limits), "selection_counts": {"text_queries": len(q_text), "text_candidates": len(c_text), "visual_queries": len(q_visual), "visual_candidates": len(c_visual), "audio_queries": len(q_audio), "audio_candidates": len(c_audio), "video_queries": len(q_video), "video_candidates": len(c_video)}, "shared_qdrant_reads": 0, "shared_qdrant_writes": 0, "reader_calls": 0, "minicpm_calls": 0, "retries": 0, "model_load_seconds": round(load_seconds, 4), "gpu_total_mib": round(total / 2**20, 1), "gpu_free_before_load_mib": round(free / 2**20, 1), "ledger": ledger}

    q_text_v = encode(model, [q["query_text"] for q in q_text], prompt_name="SearchQuery", batch_size=8, processing_kwargs=None, ledger=ledger, modality="text", kind="query")
    d_text_v = encode(model, format_documents(c_text, corpus), prompt_name="Document", batch_size=8, processing_kwargs=None, ledger=ledger, modality="text", kind="document")
    validate_vectors("text queries", q_text_v)
    validate_vectors("text documents", d_text_v)
    run["text"] = score_queries(q_text_v, c_text, q_text, d_text_v)

    q_visual_v = encode(model, [q["query_text"] for q in q_visual], prompt_name="SearchQuery", batch_size=8, processing_kwargs=None, ledger=ledger, modality="visual_document", kind="query")
    visual_v = encode(model, [{"image": str(c["source_asset_path"])} for c in c_visual], prompt_name=None, batch_size=4, processing_kwargs={"image": {"max_soft_tokens": 280}}, ledger=ledger, modality="visual_document", kind="candidate")
    validate_vectors("visual queries", q_visual_v)
    validate_vectors("visual candidates", visual_v)
    run["visual_document"] = score_queries(q_visual_v, c_visual, q_visual, visual_v)

    q_audio_v = encode(model, [q["query_text"] for q in q_audio], prompt_name="SearchQuery", batch_size=8, processing_kwargs=None, ledger=ledger, modality="audio", kind="query")
    require_paths(c_audio)
    with tempfile.TemporaryDirectory(prefix="omni_m13b_audio_") as td:
        window_rows, _ = audio_window_files(c_audio, Path(td))
        if len(window_rows) > int(limits["audio_windows"]):
            raise RuntimeError(f"audio window ceiling exceeded: {len(window_rows)} > {limits['audio_windows']}")
        window_v = encode(model, [{"audio": row["path"]} for row in window_rows], prompt_name=None, batch_size=4, processing_kwargs={"audio": {"load_audio_backend": "librosa"}}, ledger=ledger, modality="audio", kind="production_window")
        validate_vectors("audio queries", q_audio_v)
        validate_vectors("audio windows", window_v)
        run["audio"] = score_audio_asset_level(q_audio_v, window_v, window_rows, c_audio, q_audio)
        audio_window_rows = window_rows
        audio_window_v = window_v

    q_video_v = encode(model, [q["query_text"] for q in q_video], prompt_name="SearchQuery", batch_size=8, processing_kwargs=None, ledger=ledger, modality="video", kind="query")
    video_items = [{"video": video_frame_array(Path(str(c["source_asset_path"])), target_fps=1.0, max_frames=8)} for c in c_video]
    # Frames are decoded locally at the recorded target rate, so the
    # processor cannot infer capture metadata for timestamp prompt tokens.
    video_v = encode(model, video_items, prompt_name=None, batch_size=1, processing_kwargs={"video": {"max_frames": 8, "overflow_strategy": "truncate", "add_timestamps": False}}, ledger=ledger, modality="video", kind="candidate")
    validate_vectors("video queries", q_video_v)
    validate_vectors("video candidates", video_v)
    run["video"] = score_queries(q_video_v, c_video, q_video, video_v)

    cross_q = q_audio[: int(limits["cross_modal_queries"])]
    cross_q_v = q_audio_v[: len(cross_q)]
    cross_c = c_audio
    # Cross-modal uses the already encoded audio windows and the same text
    # query embeddings; score_audio_asset_level therefore adds no inference.
    run["cross_modal"] = score_audio_asset_level(cross_q_v, audio_window_v, audio_window_rows, cross_c, cross_q)
    run["cross_modal"]["inference_reuse_note"] = "reused the audio query and production-window embeddings; no additional model items"

    if stage == "smoke":
        # One repeated text query checks deterministic inference without changing
        # any ranking pool. It is recorded as a separate bounded item.
        first = q_text[0]["query_text"] if q_text else ""
        a = encode(model, [first], prompt_name="SearchQuery", batch_size=1, processing_kwargs=None, ledger=ledger, modality="determinism", kind="repeat_a")
        b = encode(model, [first], prompt_name="SearchQuery", batch_size=1, processing_kwargs=None, ledger=ledger, modality="determinism", kind="repeat_b")
        run["determinism"] = {"max_abs_diff": float(np.max(np.abs(a - b))), "cosine": float(a[0] @ b[0]), "tolerance": 2e-3, "passed": bool(np.max(np.abs(a - b)) <= 2e-3)}
        if not run["determinism"]["passed"]:
            raise RuntimeError(f"determinism check failed: {run['determinism']}")

    run["peak_memory_allocated_mib"] = round(torch.cuda.max_memory_allocated(gpu) / 2**20, 1)
    run["peak_memory_reserved_mib"] = round(torch.cuda.max_memory_reserved(gpu) / 2**20, 1)
    run["total_encoded_items"] = sum(int(x["items"]) for x in ledger)
    run["completed_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "run.json").write_text(json.dumps(run, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"stage": stage, "out": str(out_dir), "total_encoded_items": run["total_encoded_items"], "peak_memory_allocated_mib": run["peak_memory_allocated_mib"], "metrics": {k: run[k]["metrics"] for k in ("text", "visual_document", "audio", "video", "cross_modal")}}, indent=2))
    return run


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "pilot"))
    parser.add_argument("--authorized-by", required=True)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--max-peak-vram-mib", type=int, default=DEFAULT_MAX_VRAM_MIB)
    args = parser.parse_args(argv)
    out = args.out or (ROOT / "docs" / "sdd" / "omni" / "m13_a" / "run" / args.stage)
    run_stage(args.stage, args.manifest, args.authorized_by, args.device, out, args.max_peak_vram_mib)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
