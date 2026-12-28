"""Offline preparation for the M13-A EmbeddingGemma 2 feasibility study.

This module only reads existing benchmark manifests and local media.  It never
imports a model library, contacts a service, downloads weights, opens Qdrant,
or writes a production index.  The generated manifest is the input contract
for a separately authorized M13-B smoke/pilot.

Usage (from ``core_system``)::

    python -m research.experiments.omni_m13_a_prepare prepare
    python -m research.experiments.omni_m13_a_prepare check

``prepare`` is the only subcommand that writes, and it writes only under
``docs/sdd/omni/m13_a``.  The checked-in JSON is intentionally generated from
the same deterministic rules so a later owner can reproduce or audit it.
"""

from __future__ import annotations

try:
    from scripts._paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
except ImportError:
    from _paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
import argparse
import csv
import hashlib
import json
import wave
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple


ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT.parent / "benchmarks" / "dev_unified_v2"
OMNI = ROOT / "docs" / "sdd" / "omni"
OUT = OMNI / "m13_a"
MANIFEST = OUT / "frozen_benchmark_manifest.json"
SEED = "omni-m13-a-2026-11-06-v1"

AUDIO_ROOT = external_data_root("clotho_aqa_audio/audio", ROOT)
AUDIO_CAPTIONS = ROOT.parent / "reports" / "P29A_test_evidence" / "source_annotations" / "clotho_captions_development.csv"
VISUAL_ROOT = ROOT.parent / "data" / "vidore_cache" / "images"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def stable_key(*parts: object) -> str:
    return sha256_text("|".join(str(x) for x in (SEED, *parts)))


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_cases(dataset: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with (BENCH / "dev_cases.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("dataset_name") == dataset:
                rows.append(row)
    return rows


def file_record(path: Path, *, role: str) -> Dict[str, Any]:
    return {"role": role, "path": str(path.resolve()), "sha256": sha256_file(path)}


def ground_truth(case: Mapping[str, Any], dataset: str) -> List[Dict[str, Any]]:
    """Return benchmark qrels using the source case's original grade values."""
    raw = case.get("ground_truth") or {}
    out = []
    for corpus_id in case.get("relevant_corpus_ids") or []:
        bare = str(corpus_id).split(":", 1)[1] if ":" in str(corpus_id) else str(corpus_id)
        out.append({
            "candidate_id": str(corpus_id),
            "grade": int(raw.get(bare, raw.get(str(corpus_id), 1))),
        })
    return out


def text_hash(text: str, title: str = "") -> str:
    return sha256_text(json.dumps({"text": text, "title": title}, ensure_ascii=False, sort_keys=True, separators=(",", ":")))


def select_cases(dataset: str, n: int) -> List[Dict[str, Any]]:
    rows = read_cases(dataset)
    rows.sort(key=lambda x: stable_key(dataset, x["case_id"]))
    return rows[:n]


def candidate_pool(
    rows: Sequence[Mapping[str, Any]],
    *,
    n: int,
    id_key: str = "corpus_id",
) -> List[Mapping[str, Any]]:
    """Include every selected positive, then stable-fill to the requested cap."""
    by_id = {str(row[id_key]): row for row in rows}
    positives = {str(g["candidate_id"]) for case in rows for g in (case.get("_qrels") or [])}
    ordered = sorted(rows, key=lambda x: stable_key("candidate", x[id_key]))
    selected: List[Mapping[str, Any]] = [by_id[i] for i in sorted(positives, key=lambda x: stable_key("positive", x)) if i in by_id]
    seen = {str(x[id_key]) for x in selected}
    for row in ordered:
        cid = str(row[id_key])
        if cid not in seen:
            selected.append(row)
            seen.add(cid)
        if len(selected) >= n:
            break
    return selected


def windows_for(duration_s: float, window_s: float = 10.0, overlap_s: float = 2.0) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    step = max(0.5, window_s - overlap_s)
    t = 0.0
    k = 0
    while t < duration_s - 1e-6:
        t1 = min(duration_s, t + window_s)
        if t1 - t >= 0.5 or not out:
            out.append({"k": k, "t0": round(t, 3), "t1": round(t1, 3)})
            k += 1
        t += step
        if t1 >= duration_s:
            break
    return out


def wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as f:
        return f.getnframes() / float(f.getframerate())


def audio_records(preflight: Mapping[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    by_file = {str(x["file"]): x for x in preflight["recordings"] if x.get("partition") == "prototype"}
    if len(by_file) != 437:
        raise AssertionError(f"expected 437 prototype recordings, found {len(by_file)}")

    captions: List[Dict[str, Any]] = []
    with AUDIO_CAPTIONS.open(newline="", encoding="utf-8") as f:
        for row_number, row in enumerate(csv.DictReader(f), start=2):
            name = row["file_name"]
            if name not in by_file:
                continue
            for i in range(1, 6):
                captions.append({
                    "query_id": f"clotho_caption:{name}:caption_{i}",
                    "query_text": row[f"caption_{i}"],
                    "caption_index": i,
                    "recording_file": name,
                    "csv_row": row_number,
                })
    captions.sort(key=lambda x: stable_key("audio-query", x["query_id"]))
    queries: List[Dict[str, Any]] = []
    used_files = set()
    for q in captions:
        if q["recording_file"] in used_files:
            continue
        used_files.add(q["recording_file"])
        rec = by_file[q["recording_file"]]
        queries.append({
            "query_id": q["query_id"],
            "query_text": q["query_text"],
            "query_text_sha256": sha256_text(q["query_text"]),
            "query_kind": "caption_to_audio",
            "dataset": "Clotho",
            "split": rec["official_split"],
            "partition": "prototype",
            "prior_exposure": "known_prior_artifact_or_cached_source",
            "source": {
                "caption_csv": str(AUDIO_CAPTIONS.resolve()),
                "caption_csv_row": q["csv_row"],
                "caption_index": q["caption_index"],
                "recording_file": q["recording_file"],
                "recording_sha256": rec["sha256"],
                "license": rec["licence"],
            },
            "relevance": [{"candidate_id": q["recording_file"], "grade": 1}],
        })
        if len(queries) == 50:
            break
    if len(queries) != 50:
        raise AssertionError(f"expected 50 audio queries, found {len(queries)}")

    names = sorted(by_file, key=lambda x: stable_key("audio-candidate", x))
    candidate_names: List[str] = [q["relevance"][0]["candidate_id"] for q in queries]
    for name in names:
        if name not in candidate_names:
            candidate_names.append(name)
        if len(candidate_names) == 250:
            break
    if len(candidate_names) != 250:
        raise AssertionError(f"expected 250 audio candidates, found {len(candidate_names)}")

    candidates: List[Dict[str, Any]] = []
    window_rows: List[Dict[str, Any]] = []
    for name in candidate_names:
        rec = by_file[name]
        path = AUDIO_ROOT / name
        if not path.is_file() or sha256_file(path) != rec["sha256"]:
            raise AssertionError(f"audio source failed frozen hash check: {name}")
        duration = round(wav_duration(path), 3)
        windows = windows_for(duration)
        candidates.append({
            "candidate_id": name,
            "canonical_corpus_id": f"Clotho:{name}",
            "modality": "audio",
            "source_asset_path": str(path.resolve()),
            "source_asset_hash": rec["sha256"],
            "license": rec["licence"],
            "official_split": rec["official_split"],
            "partition": "prototype",
            "duration_s": duration,
            "planned_production_windows": windows,
            "actual_embedding_performed": False,
        })
        for w in windows:
            window_rows.append({"candidate_id": name, **w})
    window_hash = sha256_text(json.dumps(window_rows, ensure_ascii=False, separators=(",", ":")))
    for q in queries:
        q["source"]["candidate_asset_is_in_pool"] = True
    return queries, candidates, {"planned_window_count": len(window_rows), "planned_window_list_sha256": window_hash, "window_s": 10.0, "overlap_s": 2.0, "step_s": 8.0, "min_final_window_s": 0.5, "aggregation": "max cosine over windows per recording; retain winning window"}


def text_section(corpus: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    cases = select_cases("FiQA", 40)
    corpus_rows = [x for x in corpus if x.get("dataset_name") == "FiQA" and x.get("modality") == "text"]
    by_id = {str(x["corpus_id"]): x for x in corpus_rows}
    case_rows = []
    positive_ids = set()
    for case in cases:
        qrels = ground_truth(case, "FiQA")
        positive_ids.update(x["candidate_id"] for x in qrels)
        case_rows.append({
            "query_id": case["case_id"],
            "query_text": case["query_or_question"],
            "query_text_sha256": sha256_text(case["query_or_question"]),
            "query_kind": "text_to_passage",
            "dataset": "FiQA",
            "split": case["split"],
            "prior_exposure": case["prior_exposure"],
            "source": {"query_source_path": case["source_asset_path"], "query_source_hash": case["source_asset_hash"], "license": case["license_or_usage_constraints"]},
            "relevance": qrels,
        })
    selected = [by_id[i] for i in sorted(positive_ids, key=lambda x: stable_key("text-positive", x))]
    seen = set(positive_ids)
    for row in sorted(corpus_rows, key=lambda x: stable_key("text-candidate", x["corpus_id"])):
        if row["corpus_id"] not in seen:
            selected.append(row)
            seen.add(row["corpus_id"])
        if len(selected) == 200:
            break
    if len(selected) != 200 or not positive_ids.issubset(seen):
        raise AssertionError(f"FiQA candidate pool is {len(selected)} and positives={len(positive_ids)}")
    candidates = []
    for row in selected:
        candidates.append({
            "candidate_id": row["corpus_id"],
            "modality": "text",
            "source_asset_path": row["source_asset_path"],
            "source_asset_hash": row["source_asset_hash"],
            "content_sha256": text_hash(row.get("text", ""), row.get("title", "")),
            "source_id": row["source_id"],
            "license": "BEIR/FiQA terms; cached HuggingFace artifact",
            "split": "test",
        })
    return {"status": "prepared", "dataset": "FiQA", "queries": case_rows, "candidates": candidates, "candidate_pool_note": "40 stable DEV queries; all 110 positive ids are inside the 200-passage pool"}


def visual_section() -> Dict[str, Any]:
    # The DEV file also contains image-query DocVQA rows.  The Omni visual-
    # document retrieval protocol uses the 194 text-query finance rows, whose
    # qrels identify page ids in the local page-image corpus.
    cases = [x for x in read_cases("ViDoRe") if x.get("modality") == "text"]
    cases.sort(key=lambda x: stable_key("ViDoRe", x["case_id"]))
    cases = cases[:50]
    local = {}
    for path in VISUAL_ROOT.glob("vidore_*.jpg"):
        suffix = path.stem.removeprefix("vidore_")
        if suffix.isdigit():
            local[f"ViDoRe:{int(suffix)}"] = path
    qrows = []
    positive_ids = set()
    for case in cases:
        qrels = ground_truth(case, "ViDoRe")
        for q in qrels:
            q["candidate_id"] = f"vidore_{q['candidate_id'].split(':', 1)[1]}"
            q["canonical_corpus_id"] = f"ViDoRe:{q['candidate_id'].split('_', 1)[1]}"
        positive_ids.update(q["candidate_id"] for q in qrels)
        qrows.append({
            "query_id": case["case_id"],
            "query_text": case["query_or_question"],
            "query_text_sha256": sha256_text(case["query_or_question"]),
            "query_kind": "text_to_visual_document_page",
            "dataset": "ViDoRe",
            "split": case["split"],
            "prior_exposure": case["prior_exposure"],
            "source": {"query_source_path": case["source_asset_path"], "query_source_hash": case["source_asset_hash"], "license": case["license_or_usage_constraints"]},
            "relevance": qrels,
        })
    selected_ids = [x for x in sorted(positive_ids, key=lambda x: stable_key("visual-positive", x)) if x in {f"vidore_{k.split(':',1)[1]}" for k in local}]
    for cid in sorted((f"vidore_{k.split(':',1)[1]}" for k in local), key=lambda x: stable_key("visual-candidate", x)):
        if cid not in selected_ids:
            selected_ids.append(cid)
        if len(selected_ids) == 200:
            break
    if len(selected_ids) != 200 or not positive_ids.issubset(set(selected_ids)):
        missing = sorted(positive_ids - set(selected_ids))
        raise AssertionError(f"visual candidate pool is {len(selected_ids)}, missing={missing[:5]}")
    candidates = []
    for cid in selected_ids:
        canonical = f"ViDoRe:{cid.split('_', 1)[1]}"
        path = local[canonical]
        candidates.append({
            "candidate_id": cid,
            "canonical_corpus_id": canonical,
            "modality": "visual_document_page",
            "source_asset_path": str(path.resolve()),
            "source_asset_hash": sha256_file(path),
            "license": "ViDoRe dataset terms; cached local page-image artifact",
            "page_unit": True,
        })
    return {"status": "prepared", "dataset": "ViDoRe DEV", "queries": qrows, "candidates": candidates, "candidate_pool_note": "50 stable text-query cases; qrels are page identities and the pool uses the same page-unit ids as the existing Omni visual path", "independent_validation": False}


def video_section(corpus: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    cases = select_cases("MSR-VTT", 20)
    corpus_rows = [x for x in corpus if x.get("dataset_name") == "MSR-VTT" and x.get("modality") == "video"]
    by_id = {str(x["corpus_id"]): x for x in corpus_rows}
    qrows = []
    positive_ids = set()
    for case in cases:
        qrels = ground_truth(case, "MSR-VTT")
        positive_ids.update(x["candidate_id"] for x in qrels)
        qrows.append({
            "query_id": case["case_id"],
            "query_text": case["query_or_question"],
            "query_text_sha256": sha256_text(case["query_or_question"]),
            "query_kind": "text_to_video_clip",
            "dataset": "MSR-VTT",
            "split": case["split"],
            "prior_exposure": case["prior_exposure"],
            "source": {"query_source_path": case["source_asset_path"], "query_source_hash": case["source_asset_hash"], "license": case["license_or_usage_constraints"]},
            "relevance": qrels,
        })
    selected = [by_id[i] for i in sorted(positive_ids, key=lambda x: stable_key("video-positive", x))]
    seen = set(positive_ids)
    for row in sorted(corpus_rows, key=lambda x: stable_key("video-candidate", x["corpus_id"])):
        if row["corpus_id"] not in seen:
            selected.append(row)
            seen.add(row["corpus_id"])
    candidates = []
    for row in selected:
        path = Path(row["source_asset_path"])
        if not path.is_file():
            raise AssertionError(f"video source missing: {path}")
        candidates.append({
            "candidate_id": row["corpus_id"],
            "modality": "video",
            "source_asset_path": str(path.resolve()),
            "source_asset_hash": sha256_file(path),
            "source_manifest_hash": row["source_asset_hash"],
            "license": "MSR-VTT dataset terms; official test caption archive",
            "clip_unit": True,
        })
    return {"status": "prepared_with_pool_shortfall", "dataset": "MSR-VTT", "queries": qrows, "candidates": candidates, "candidate_pool_note": "30 locally indexed clips are available in the committed corpus manifest; the 80-clip upper target is not padded with unlabeled or unindexed media", "frame_policy": "M13-B must pin the official processor's fps/max_frames/timestamps; M13-A does not precompute or encode frames", "independent_validation": False}


def build_manifest() -> Dict[str, Any]:
    corpus = read_json(BENCH / "corpus_manifest.json")
    preflight = read_json(OMNI / "m10" / "preflight.json")
    audio_queries, audio_candidates, audio_plan = audio_records(preflight)
    text = text_section(corpus)
    visual = visual_section()
    video = video_section(corpus)
    cross = {
        "status": "prepared_by_reuse",
        "task": "text_to_audio_cross_modal_retrieval",
        "query_source": "audio",
        "candidate_source": "audio",
        "query_ids": [q["query_id"] for q in audio_queries[:20]],
        "candidate_pool_ref": "audio.candidates",
        "relevance_ref": "audio.queries[].relevance",
        "note": "This is the same caption-to-audio gold relation evaluated with a text query against audio candidates; no labels are invented and no new media are added.",
    }
    source_files = [
        file_record(BENCH / "dev_cases.jsonl", role="DEV cases and qrels"),
        file_record(BENCH / "corpus_manifest.json", role="text/video corpus ids and source records"),
        file_record(OMNI / "m9" / "caption_retrieval" / "partition.json", role="sealed audio partition and exposure record"),
        file_record(OMNI / "m10" / "preflight.json", role="audio hashes, licenses and prototype/unseen partition"),
        file_record(OMNI / "m11" / "window_plan.json", role="production-aligned audio window reference"),
        file_record(AUDIO_CAPTIONS, role="Clotho caption queries"),
        file_record(ROOT / "config" / "model_services.yaml", role="current service configuration audit input"),
    ]
    manifest = {
        "schema": "omni.m13a_frozen_benchmark_manifest/v1",
        "created_by": "research/experiments/omni_m13_a_prepare.py",
        "created_utc": "2026-11-06",
        "selection_seed": SEED,
        "purpose": "offline EmbeddingGemma 2 feasibility preparation; development diagnostic only",
        "authorization_boundary": {"real_model_inference": False, "model_download": False, "gpu_allocation": False, "shared_qdrant_reads": False, "shared_qdrant_writes": 0, "final_data_access": False, "reader_calls": 0, "minicpm_calls": 0},
        "sampling": {"case_order": "sha256(selection_seed|dataset|case_id)", "candidate_fill": "include every selected positive, then stable-fill from the existing local corpus/media inventory", "labels": "copied from DEV benchmark ground_truth/relevant_corpus_ids; no semantic labels inferred", "development_only": True, "independent_unseen_validation": False},
        "targets": {"text": {"queries": 40, "candidates": 200}, "visual_document": {"queries": 50, "candidates": 200}, "audio": {"queries": 50, "candidates": 250}, "video": {"queries": 20, "candidates": 80}, "cross_modal": {"queries": 20, "candidates": "reuse indexed audio candidates"}},
        "source_files": source_files,
        "audio_window_plan": audio_plan,
        "text": text,
        "visual_document": visual,
        "audio": {"status": "prepared", "dataset": "Clotho caption retrieval", "queries": audio_queries, "candidates": audio_candidates, "candidate_pool_note": "250 of the 437 cleared prototype recordings; the 224 sealed/unseen recordings are not presented as independent validation", "fair_comparison_unit": "same 10-second production windows, 2-second overlap, 8-second step, max-cosine asset aggregation"},
        "video": video,
        "cross_modal": cross,
        "baseline_artifacts": {
            "clap": {"status": "reusable_for_audio_baseline", "model": "laion/clap-htsat-unfused", "snapshot": "8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a", "dimension": 512, "normalisation": "L2", "centred_vectors": "docs/sdd/omni/m10/run/audio_vectors.npz", "window_vectors": "docs/sdd/omni/m11/run/window_vectors.npz", "caption_vectors": ["docs/sdd/omni/m10/run/text_vectors_prototype.npz", "docs/sdd/omni/m10/run/text_vectors_unseen.npz"], "compatibility": "M10/M11 frozen configs and source hashes verified; subset selection is by exact recording filename"},
            "qwen3_vl_embedding": {"status": "not_reusable_as_local_export", "model": "Qwen/Qwen3-VL-Embedding-2B", "revision": "9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda", "dimension": 2048, "normalisation": "service/index contract; no local exported vectors in M13-A", "collections": ["p11_vidore_v3_v0001", "p30c_fiqa_v1"], "action": "recompute or obtain an authorized read-only export in a later comparison; do not silently treat Qdrant vectors as EmbeddingGemma-compatible"},
            "bm25": {"status": "reference_only", "action": "keep the existing sparse baseline separate; do not change RRF or fusion policy in M13-A"},
        },
        "future_inference_budget": {
            "guardrails": {"max_retries": 0, "max_gpu_concurrency": 1, "max_model_load_attempts_per_stage": 1, "max_cumulative_model_load_attempts": 2, "max_peak_vram_mib": 12288, "peak_vram_note": "provisional hard ceiling, not an official requirement; abort if GPU 0 free memory cannot satisfy it", "shared_qdrant_writes": 0, "shared_qdrant_reads": 0, "final_reader_calls": 0, "minicpm_calls": 0},
            "stage_1_smoke": {"text_queries": 5, "text_passages": 20, "visual_queries": 5, "visual_pages": 20, "audio_queries": 5, "audio_assets": 20, "audio_windows": 70, "video_queries": 5, "video_clips": 20, "video_frames_max": 160, "cross_modal_queries": 5, "cross_modal_audio_assets": 20, "max_batch_requests": 64, "batch_sizes": {"text": 8, "image": 4, "audio": 4, "video": 1}, "notes": "ceilings are item/window/frame ceilings; reuse across cross-modal checks does not add unique items"},
            "stage_2_compact_pilot": {"text_queries": 40, "text_passages": 200, "visual_queries": 50, "visual_pages": 200, "audio_queries": 50, "audio_assets": 250, "audio_windows": 764, "video_queries": 20, "video_clips": 30, "video_frames_max": 240, "cross_modal_queries": 20, "cross_modal_audio_assets": 250, "max_batch_requests": 384, "batch_sizes": {"text": 8, "image": 4, "audio": 4, "video": 1}, "notes": "video runs on all 30 locally indexed clips; no unlabeled padding to 80"},
            "baseline_recomputation": {"qwen3_vl": 0, "clap": 0, "reason": "reuse only the verified CLAP artifacts; Qwen local vectors are absent and production/Qdrant mutation is out of scope"},
        },
    }
    return manifest


def validate(manifest: Mapping[str, Any]) -> List[str]:
    errors: List[str] = []
    if manifest.get("selection_seed") != SEED:
        errors.append("selection seed drift")
    if manifest.get("authorization_boundary", {}).get("shared_qdrant_writes") != 0:
        errors.append("shared Qdrant writes are non-zero")
    for name, expected in (("text", (40, 200)), ("visual_document", (50, 200)), ("audio", (50, 250)), ("video", (20, 30))):
        section = manifest.get(name) or {}
        if len(section.get("queries", [])) != expected[0]:
            errors.append(f"{name} query count != {expected[0]}")
        if len(section.get("candidates", [])) != expected[1]:
            errors.append(f"{name} candidate count != {expected[1]}")
        ids = {x.get("candidate_id") for x in section.get("candidates", [])}
        for q in section.get("queries", []):
            for rel in q.get("relevance", []):
                if rel.get("candidate_id") not in ids:
                    errors.append(f"{name} missing positive {rel.get('candidate_id')} for {q.get('query_id')}")
    if manifest.get("audio_window_plan", {}).get("planned_window_count") != 764:
        errors.append("audio planned window count != 764")
    audio_ids = {x["query_id"] for x in manifest.get("audio", {}).get("queries", [])}
    cross_ids = set(manifest.get("cross_modal", {}).get("query_ids", []))
    if len(cross_ids) != 20 or not cross_ids.issubset(audio_ids):
        errors.append("cross-modal reuse does not reference 20 audio queries")
    if manifest.get("video", {}).get("status") != "prepared_with_pool_shortfall":
        errors.append("video pool shortfall status missing")
    return errors


def prepare() -> int:
    manifest = build_manifest()
    errors = validate(manifest)
    if errors:
        raise SystemExit("manifest validation failed: " + "; ".join(errors))
    OUT.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    digest = sha256_file(MANIFEST)
    (OUT / "FROZEN_BENCHMARK_MANIFEST.sha256").write_text(f"{digest}  {MANIFEST.name}\n", encoding="utf-8")
    print(json.dumps({"manifest": str(MANIFEST), "sha256": digest, "audio_windows": manifest["audio_window_plan"]["planned_window_count"], "video_candidates": len(manifest["video"]["candidates"])}, indent=2))
    return 0


def check() -> int:
    if not MANIFEST.is_file():
        raise SystemExit(f"missing {MANIFEST}; run prepare first")
    manifest = read_json(MANIFEST)
    errors = validate(manifest)
    expected_hash = (OUT / "FROZEN_BENCHMARK_MANIFEST.sha256").read_text(encoding="utf-8").split()[0]
    actual_hash = sha256_file(MANIFEST)
    if expected_hash != actual_hash:
        errors.append("manifest digest mismatch")
    if errors:
        print("FAIL")
        for error in errors:
            print("-", error)
        return 1
    print(json.dumps({"status": "ok", "manifest_sha256": actual_hash, "real_model_inference": False, "shared_qdrant_writes": 0}, indent=2))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "check"))
    args = parser.parse_args(argv)
    return prepare() if args.command == "prepare" else check()


if __name__ == "__main__":
    raise SystemExit(main())
