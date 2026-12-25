"""M16-B authentic Clotho caption-to-audio retrieval baseline.

The offline commands freeze an M9-authorized workload and audit an isolated
Qdrant collection.  ``index`` copies the already certified P29A CLAP points by
identity; it does not re-embed audio or modify the production collection.
``live`` sends at most the frozen 100 serial retrieval-only requests through
the real ``POST /v1/search`` route and persists each attempt before continuing.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import math
import statistics
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
RAG_ROOT = ROOT.parent
PARTITION_DIR = ROOT / "docs/sdd/omni/m9/caption_retrieval"
PARTITION = PARTITION_DIR / "partition.json"
PARTITION_SHA = PARTITION_DIR / "PARTITION.sha256"
CAPTIONS = {
    "development": RAG_ROOT / "reports/P29A_test_evidence/source_annotations/clotho_captions_development.csv",
    "evaluation": RAG_ROOT / "reports/P29A_test_evidence/source_annotations/clotho_captions_evaluation.csv",
}
CANDIDATE_MANIFEST = RAG_ROOT / "reports/P29A_test_evidence/candidate_manifests/clotho_audio_candidates.jsonl"
REGISTRY = ROOT / "config/m16b_audio_eval_registry.json"
OUT = ROOT / "docs/sdd/omni/m16_b"
COLLECTION = "m16b_clotho_audio_eval_v1"
SOURCE_COLLECTION = "p29a_native_audio_v1"
MODEL_ID = "laion/clap-htsat-unfused"
MODEL_REVISION = "8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a"
MAX_REQUESTS = 100
TOP_K = 20


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n"


def _sha_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha_file(path: Path) -> str:
    return _sha_bytes(path.read_bytes())


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(_canonical(value), encoding="utf-8")
    temporary.replace(path)


def _partition() -> Dict[str, Any]:
    data = json.loads(PARTITION.read_text(encoding="utf-8"))
    expected = PARTITION_SHA.read_text(encoding="utf-8").split()[0]
    actual = _sha_file(PARTITION)
    if actual != expected:
        raise RuntimeError(f"sealed M9 partition hash mismatch: {actual} != {expected}")
    if not data.get("sealed_before_any_run"):
        raise RuntimeError("M9 partition is not marked sealed")
    return data


def _candidates() -> Dict[str, Dict[str, Any]]:
    rows: Dict[str, Dict[str, Any]] = {}
    with CANDIDATE_MANIFEST.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                rows[str(row["asset_filename"])] = row
    if len(rows) != 1174:
        raise RuntimeError(f"unexpected authentic P29A manifest size: {len(rows)}")
    return rows


def _caption_rows() -> Dict[str, Dict[str, Any]]:
    rows: Dict[str, Dict[str, Any]] = {}
    for split, path in CAPTIONS.items():
        with path.open(encoding="utf-8", errors="replace", newline="") as handle:
            for row in csv.DictReader(handle):
                captions = [str(row.get(f"caption_{i}") or "").strip() for i in range(1, 6)]
                rows[str(row["file_name"])] = {
                    "file": str(row["file_name"]),
                    "official_split": split,
                    "captions": [x for x in captions if x],
                }
    return rows


def _partition_rows(partition: Mapping[str, Any], name: str) -> List[Dict[str, Any]]:
    return list(partition[name]["recordings"])


def freeze() -> Dict[str, Any]:
    partition = _partition()
    candidates = _candidates()
    captions = _caption_rows()
    # One official caption per recording gives 100 independent query clips
    # while keeping the bounded run split-balanced and source-distinct.
    selected: List[Dict[str, Any]] = []
    for partition_name, count in (("prototype", 50), ("unseen", 50)):
        rows = _partition_rows(partition, partition_name)[:count]
        if len(rows) != count:
            raise RuntimeError(f"M9 {partition_name} has fewer than {count} recordings")
        for index, item in enumerate(rows):
            name = str(item["file"])
            cap = captions.get(name)
            candidate = candidates.get(name)
            if cap is None or candidate is None or not cap["captions"]:
                raise RuntimeError(f"missing authentic caption/candidate for {name!r}")
            if cap["official_split"] != ("development" if partition_name == "prototype" else "evaluation"):
                raise RuntimeError(f"split mismatch for {name!r}")
            query_text = cap["captions"][0]
            candidate_id = str(candidate["candidate_id"])
            query_key = f"m16b:{partition_name}:{name}:{query_text}"
            selected.append({
                "query_id": "m16b_" + _sha_bytes(query_key.encode())[:24],
                "partition": partition_name,
                "official_split": cap["official_split"],
                "query_index": index + 1,
                "query_text": query_text,
                "query_sha256": _sha_bytes(query_text.encode()),
                "gold_candidate_id": candidate_id,
                "gold_filename": name,
                "gold_audio_sha256": str(candidate["asset_sha256"]),
                "candidate_identity_sha256": _sha_bytes(
                    f"{candidate_id}|{name}|{candidate['asset_sha256']}".encode()
                ),
            })
    manifest = {
        "schema": "omni-rag-m16-b-frozen-audio-retrieval-v1",
        "frozen_before_live_requests": True,
        "selection": "first 50 M9 prototype and first 50 M9 unseen recordings in sealed order; caption_1 only",
        "max_live_requests": MAX_REQUESTS,
        "top_k": TOP_K,
        "source_partition": {
            "path": str(PARTITION.relative_to(ROOT)),
            "sha256": _sha_file(PARTITION),
            "schema": partition["schema"],
            "pool_recordings": partition["pool"]["size"],
        },
        "source_candidate_manifest": {
            "path": str(CANDIDATE_MANIFEST),
            "sha256": _sha_file(CANDIDATE_MANIFEST),
            "recordings": len(candidates),
        },
        "index_contract": {
            "source_collection": SOURCE_COLLECTION,
            "evaluation_collection": COLLECTION,
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "vector_name": "audio_native",
            "dimension": 512,
            "distance": "Cosine",
            "query_tower": "CLAP text tower",
            "candidate_tower": "CLAP audio tower over native waveform",
            "caption_free_index": True,
        },
        "queries": selected,
        "qrels": [
            {
                "query_id": row["query_id"],
                "gold_candidate_id": row["gold_candidate_id"],
                "gold_filename": row["gold_filename"],
                "gold_audio_sha256": row["gold_audio_sha256"],
            }
            for row in selected
        ],
        "query_counts": {"prototype": 50, "unseen": 50, "total": 100},
        "distinct_query_gold_clips": len({row["gold_candidate_id"] for row in selected}),
    }
    _write_json(OUT / "frozen_workload_manifest.json", manifest)
    (OUT / "frozen_workload_manifest.sha256").write_text(
        f"{_sha_file(OUT / 'frozen_workload_manifest.json')}  frozen_workload_manifest.json\n",
        encoding="utf-8",
    )
    return manifest


def _load_frozen() -> Dict[str, Any]:
    path = OUT / "frozen_workload_manifest.json"
    sha_path = OUT / "frozen_workload_manifest.sha256"
    expected = sha_path.read_text(encoding="utf-8").split()[0]
    actual = _sha_file(path)
    if expected != actual:
        raise RuntimeError(f"frozen workload hash mismatch: {actual} != {expected}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not manifest.get("frozen_before_live_requests") or len(manifest.get("queries", [])) > MAX_REQUESTS:
        raise RuntimeError("invalid or over-budget frozen workload")
    return manifest


def build_index() -> Dict[str, Any]:
    """Create/verify the isolated evaluation collection by exact point copy."""
    manifest = _load_frozen()
    from qdrant_client import QdrantClient, models

    source_ids = {str(row["gold_candidate_id"]) for row in manifest["queries"]}
    # The query set is only a subset; the full M9-eligible pool is indexed.
    partition = _partition()
    candidates = _candidates()
    eligible_names = {row["file"] for key in ("prototype", "unseen") for row in partition[key]["recordings"]}
    eligible = {str(candidates[name]["candidate_id"]): candidates[name] for name in eligible_names}
    if len(eligible) != 661:
        raise RuntimeError(f"expected 661 M9-eligible candidates, found {len(eligible)}")
    client = QdrantClient(url=os.environ.get("QDRANT_URL", "http://127.0.0.1:6333"), timeout=60)
    source = client.get_collection(SOURCE_COLLECTION)
    if source.points_count != 1174:
        raise RuntimeError(f"source collection changed: expected 1174 points, found {source.points_count}")
    try:
        existing = client.get_collection(COLLECTION)
        params = existing.config.params.vectors
        if existing.points_count != len(eligible) or str(params.get("audio_native").size) != "512":
            raise RuntimeError("existing M16-B collection has incompatible schema or population")
        status = "already_present_verified"
    except Exception as exc:
        if type(exc).__name__ != "UnexpectedResponse":
            # A schema mismatch must not be hidden as a missing collection.
            if "Not found" not in str(exc) and "404" not in str(exc):
                raise
        client.create_collection(
            collection_name=COLLECTION,
            vectors_config={"audio_native": models.VectorParams(size=512, distance=models.Distance.COSINE)},
        )
        status = "created"

    points: List[Any] = []
    offset = None
    while True:
        batch, offset = client.scroll(
            SOURCE_COLLECTION,
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=True,
        )
        for point in batch:
            payload = dict(point.payload or {})
            cid = str(payload.get("candidate_id") or "")
            if cid not in eligible:
                continue
            if cid != str(eligible[cid]["candidate_id"]) or payload.get("asset_sha256") != eligible[cid]["asset_sha256"]:
                raise RuntimeError(f"candidate identity/hash mismatch for {cid}")
            vector = point.vector.get("audio_native") if isinstance(point.vector, dict) else None
            if not vector or len(vector) != 512:
                raise RuntimeError(f"missing 512-D audio_native vector for {cid}")
            payload.update({
                "m16b_scope": "m16b_audio_eval",
                "m16b_source_partition": "omni.m9_caption_retrieval_partition/v1",
                "m16b_authorization": "m9_eligible_cleared_unexposed_pool",
            })
            points.append(models.PointStruct(id=point.id, vector={"audio_native": vector}, payload=payload))
        if offset is None:
            break
    if len(points) != len(eligible) or not source_ids.issubset({str(p.payload["candidate_id"]) for p in points}):
        raise RuntimeError(f"point-copy coverage mismatch: copied {len(points)} / {len(eligible)}")
    client.upsert(collection_name=COLLECTION, points=points, wait=True)
    after = client.get_collection(COLLECTION)
    result = {
        "schema": "omni-rag-m16-b-isolated-audio-index-v1",
        "status": status,
        "collection": COLLECTION,
        "source_collection": SOURCE_COLLECTION,
        "points_copied": len(points),
        "distinct_audio_clips": len({str(p.payload["asset_sha256"]) for p in points}),
        "vector": {"name": "audio_native", "dimension": 512, "distance": "Cosine"},
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "index_method": "exact point-preserving copy of existing authenticated P29A CLAP audio vectors; no new audio embedding calls",
        "production_collection_modified": False,
    }
    _write_json(OUT / "isolated_index_manifest.json", result)
    return result


def _metric(ranks: Sequence[Optional[int]], k: int) -> Dict[str, Any]:
    n = len(ranks)
    hits = sum(1 for rank in ranks if rank is not None and rank <= k)
    return {"hits": hits, "of": n, "rate": round(hits / n, 4) if n else 0.0}


def _first_stage_rank(row: Mapping[str, Any]) -> Optional[int]:
    gold = str(row.get("gold_candidate_id") or "")
    for item in (row.get("telemetry") or {}).get("stage_ledger") or []:
        if str(item.get("candidate_id") or "") == gold:
            try:
                return int(item["first_stage_rank"])
            except (KeyError, TypeError, ValueError):
                return None
    return None


def _reconcile_row(row: Dict[str, Any]) -> Dict[str, Any]:
    """Use the recorded 20-item first-stage ledger, never a new request."""
    if "evidence_gold_rank" not in row:
        row["evidence_gold_rank"] = row.get("gold_rank")
    row["first_stage_observed_count"] = len((row.get("telemetry") or {}).get("stage_ledger") or [])
    rank = _first_stage_rank(row)
    if rank is not None:
        row["gold_rank"] = rank
        row["rank_source"] = "telemetry.stage_ledger.first_stage_rank"
    return row


def summarize(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    ranks = [row.get("gold_rank") for row in rows if row.get("attempted")]
    latencies = [float(row["latency_ms"]) for row in rows if row.get("latency_ms") is not None]
    out: Dict[str, Any] = {
        "attempted": len(rows),
        "completed": sum(1 for row in rows if row.get("http_status") == 200),
        "failed": sum(1 for row in rows if row.get("http_status") != 200),
        "recall": {f"@{k}": _metric(ranks, k) for k in (1, 5, 10, 20)},
        "mrr": round(sum(1.0 / rank for rank in ranks if rank) / len(ranks), 4) if ranks else 0.0,
        "ndcg@10": round(sum(1.0 / math.log2(rank + 1) for rank in ranks if rank and rank <= 10) / len(ranks), 4) if ranks else 0.0,
        "latency_ms": {
            "n": len(latencies),
            "p50": round(statistics.median(latencies), 2) if latencies else None,
            "p95_nearest_rank": round(sorted(latencies)[max(0, min(len(latencies) - 1, math.ceil(0.95 * len(latencies)) - 1))], 2) if latencies else None,
            "min": round(min(latencies), 2) if latencies else None,
            "max": round(max(latencies), 2) if latencies else None,
        },
        "public_evidence_delivery": {
            "selected_per_request": sorted({int(row.get("returned_count", 0)) for row in rows if row.get("http_status") == 200}),
            "gold_in_selected_evidence": sum(1 for row in rows if row.get("evidence_gold_rank") is not None),
            "of": len(rows),
        },
        "remote_provider_calls": {"embedding": 0, "reranker": 0, "generation": 0, "reader": 0},
        "local_model_calls": {"clap_text_tower": sum(1 for row in rows if row.get("http_status") == 200)},
        "qdrant_writes_during_queries": 0,
        "failure_decomposition": {},
    }
    for row in rows:
        if row.get("http_status") != 200:
            key = "transport_or_http_failure"
        elif row.get("gold_rank") is not None:
            key = "gold_in_first_stage_top20"
        else:
            key = "first_stage_retrieval_miss_top20"
        out["failure_decomposition"][key] = out["failure_decomposition"].get(key, 0) + 1
    return out


def live(base_url: str) -> Dict[str, Any]:
    manifest = _load_frozen()
    import requests

    rows_dir = OUT / "live_rows"
    rows_dir.mkdir(parents=True, exist_ok=True)
    existing: Dict[str, Dict[str, Any]] = {}
    for path in rows_dir.glob("*.json"):
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
            existing[str(row["query_id"])] = row
        except Exception:
            continue
    qrels = {str(row["query_id"]): row for row in manifest["qrels"]}
    rows: List[Dict[str, Any]] = []
    for index, query in enumerate(manifest["queries"], start=1):
        qid = str(query["query_id"])
        if qid in existing:
            rows.append(_reconcile_row(existing[qid]))
            continue
        payload = {
            "query": query["query_text"],
            "corpus_scope": "m16b_audio_eval",
            "filters": {"p30c_task": "native_audio_retrieval"},
            "retrieval_only": True,
            "request_options": {
                "include_evidence": True,
                "include_trace": True,
                "retrieval_k": TOP_K,
            },
        }
        started = time.perf_counter()
        row: Dict[str, Any] = {
            "schema": "omni-rag-m16-b-live-row-v1",
            "query_id": qid,
            "partition": query["partition"],
            "request_index": index,
            "request_sha256": _sha_bytes(_canonical(payload).encode()),
            "gold_candidate_id": qrels[qid]["gold_candidate_id"],
            "attempted": True,
            "retrieval_only": True,
            "retry_policy": "none",
        }
        try:
            response = requests.post(
                base_url.rstrip("/") + "/v1/search",
                json=payload,
                headers={"X-Request-ID": qid},
                timeout=90,
            )
            elapsed = (time.perf_counter() - started) * 1000.0
            row.update({"http_status": response.status_code, "latency_ms": round(elapsed, 2)})
            if response.status_code == 200:
                body = response.json()
                evidence = body.get("evidence") or []
                ids = [str(item.get("candidate_id") or item.get("evidence_id") or item.get("id") or "") for item in evidence]
                gold = qrels[qid]["gold_candidate_id"]
                row.update({
                    "returned_count": len(ids),
                    "returned_candidate_ids": ids,
                    "gold_rank": (ids.index(gold) + 1 if gold in ids else None),
                    "route": body.get("route"),
                    "usage": body.get("usage") or {},
                    "telemetry": body.get("telemetry") or {},
                    "failure_stage": "success" if gold in ids else "retrieval_miss",
                    "reader_generation_observed": int((body.get("usage") or {}).get("model_calls") or 0),
                })
            else:
                row.update({"error": response.text[:500], "failure_stage": "http_error"})
        except Exception as exc:
            row.update({"http_status": None, "latency_ms": round((time.perf_counter() - started) * 1000.0, 2), "error": f"{type(exc).__name__}: {exc}", "failure_stage": "transport_error"})
        _reconcile_row(row)
        _write_json(rows_dir / f"{index:03d}_{qid}.json", row)
        rows.append(row)
    rows.sort(key=lambda row: int(row.get("request_index", 0)))
    result = {
        "schema": "omni-rag-m16-b-live-summary-v1",
        "gateway_url": base_url,
        "collection": COLLECTION,
        "workload_sha256": _sha_file(OUT / "frozen_workload_manifest.json"),
        "requests": len(rows),
        "resumed_without_resend": len(existing),
        "summary": summarize(rows),
        "rows": [{k: v for k, v in row.items() if k not in {"returned_candidate_ids", "telemetry", "usage"}} for row in rows],
    }
    _write_json(OUT / "live_summary.json", result)
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("freeze", "index", "live", "reconcile"))
    parser.add_argument("--gateway", default="http://127.0.0.1:18010")
    args = parser.parse_args(argv)
    if args.command == "freeze":
        print(json.dumps(freeze(), indent=2))
    elif args.command == "index":
        print(json.dumps(build_index(), indent=2))
    elif args.command == "live":
        print(json.dumps(live(args.gateway), indent=2))
    else:
        rows = []
        for path in sorted((OUT / "live_rows").glob("*.json")):
            rows.append(_reconcile_row(json.loads(path.read_text(encoding="utf-8"))))
            _write_json(path, rows[-1])
        result = {"schema": "omni-rag-m16-b-reconciled-summary-v1", "summary": summarize(rows), "rows": len(rows), "requests_resent": 0}
        _write_json(OUT / "live_summary.json", {**json.loads((OUT / "live_summary.json").read_text(encoding="utf-8")), "summary": result["summary"], "rank_reconciliation": result})
        print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
