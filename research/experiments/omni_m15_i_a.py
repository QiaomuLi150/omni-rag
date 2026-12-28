"""M15-I-A HotpotQA acquisition, freeze, isolated-corpus and live harness.

This module deliberately builds on :mod:`research.experiments.omni_m15_h` for the public
manifest contract, gold-blind checks, response observations and paired metric
shape.  It does not create a second serving/evaluation framework.

The downloaded parquet and private evaluator records are local, ignored data.
Only hashes, counts, IDs, configuration and privacy-safe live observations are
written under ``docs/sdd/omni/m15/m15_i_a``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import string
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / "data" / "m15_i_a"
HOTPot_ROOT = DATA_ROOT / "hotpotqa"
RUNTIME_ROOT = DATA_ROOT / "runtime"
OUT_ROOT = ROOT / "docs" / "sdd" / "omni" / "m15" / "m15_i_a"
PARQUET = HOTPot_ROOT / "validation-00000-of-00001.parquet"
CORPUS_ROOT = RUNTIME_ROOT / "corpus"
PRIVATE_RECORDS = RUNTIME_ROOT / "private_evaluator_records.json"
SCOPE = "m15i_hotpotqa_dev"
HF_URL = "https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/1908d6a/distractor/validation-00000-of-00001.parquet"
HF_REVISION = "1908d6a"
OFFICIAL_REPO = "https://github.com/hotpotqa/hotpot"
OFFICIAL_PAGE = "https://hotpotqa.github.io/"
LICENSE = "CC BY-SA 4.0"
LICENSE_URL = "https://creativecommons.org/licenses/by-sa/4.0/legalcode"

SMOKE_COUNT = 24
RESERVED_TARGET = 200
MAX_EMBEDDING_CALLS = 300
MAX_RERANKER_CALLS = 96
MAX_QDRANT_READS = 480
MAX_QDRANT_WRITES = 3000
MAX_GENERATIONS = 48

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.experiments import omni_m15_h as h  # noqa: E402
from research.experiments import omni_m15_g8 as g8  # noqa: E402


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def text_digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def file_digest(path: Path) -> Optional[str]:
    if not path.is_file():
        return None
    sha = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True, default=str) + "\n", encoding="utf-8")


def _secure_write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.parent.chmod(0o700)
    payload = (json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True, default=str) + "\n").encode("utf-8")
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "wb") as handle:
            fd = -1
            handle.write(payload)
    finally:
        if fd != -1:
            os.close(fd)


def _git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()
    except Exception:
        return "UNKNOWN"


def _load_rows(path: Path = PARQUET) -> List[Dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"HotpotQA fallback artifact is missing: {path}")
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("M15-I-A preparation requires pyarrow in the documented serving venv") from exc
    return [dict(row) for row in pq.read_table(path).to_pylist()]


def _source_text(sentences: Sequence[Any]) -> str:
    return " ".join(str(sentence or "").strip() for sentence in sentences if str(sentence or "").strip()).strip()


def _source_hash(title: str, text: str) -> str:
    return text_digest(_canonical({"title": str(title), "text": str(text)}))


def _passage_id(source_hash: str) -> str:
    return f"hotpot_source_{source_hash[:24]}"


def _item_id(passage_id: str) -> str:
    # ``scripts/ingest_corpus.py`` gives a JSONL row one deterministic chunk ID.
    return f"{SCOPE}:{passage_id}#c1"


def _contexts(row: Mapping[str, Any]) -> List[Dict[str, Any]]:
    context = row.get("context") or {}
    titles = list(context.get("title") or [])
    sentence_lists = list(context.get("sentences") or [])
    out: List[Dict[str, Any]] = []
    for title, sentences in zip(titles, sentence_lists):
        title_s = str(title)
        text = _source_text(sentences or [])
        source_hash = _source_hash(title_s, text)
        out.append({
            "title": title_s,
            "text": text,
            "source_hash": source_hash,
            "passage_id": _passage_id(source_hash),
            "item_id": _item_id(_passage_id(source_hash)),
        })
    return out


def _supporting_contexts(row: Mapping[str, Any], contexts: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    facts = row.get("supporting_facts") or {}
    titles = [str(value) for value in facts.get("title") or []]
    by_title: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    for context in contexts:
        by_title[str(context["title"])].append(context)
    selected: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for title in titles:
        matches = by_title.get(title) or []
        if not matches:
            raise ValueError(f"supporting fact title {title!r} is absent from context for {row.get('id')}")
        context = dict(matches[0])
        if context["source_hash"] not in seen:
            selected.append(context)
            seen.add(str(context["source_hash"]))
    return selected


def _base_request(query: str) -> Dict[str, Any]:
    return {
        "query": query,
        "corpus_scope": SCOPE,
        "request_options": {
            "include_evidence": True,
            "include_trace": True,
            "reranker_bypass_mode": "off",
            "enable_adaptive_k": False,
            "enable_page_expansion": False,
            "retrieval_k": 10,
            "max_evidence_segments": 5,
        },
    }


def _oracle_request(query: str, support: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    blocks = [f"Source title: {item['title']}\n{item['text']}" for item in support]
    source_context = {"title": "HotpotQA supporting context", "text": "\n\n".join(blocks)}
    request = _base_request(query)
    request["source_context"] = source_context
    return request


def _serialized_oracle_context(support: Sequence[Mapping[str, Any]]) -> str:
    """Mirror the production source-context serializer for its stable ID."""
    blocks = [f"Source title: {item['title']}\n{item['text']}" for item in support]
    return "HotpotQA supporting context\n\n" + "\n\n".join(blocks)


def _records_from_rows(rows: Sequence[Mapping[str, Any]], smoke: Sequence[Mapping[str, Any]], reserved: Sequence[Mapping[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    selected = list(smoke) + list(reserved)
    records: List[Dict[str, Any]] = []
    source_by_hash: Dict[str, Dict[str, Any]] = {}
    for raw in selected:
        contexts = _contexts(raw)
        support = _supporting_contexts(raw, contexts)
        case_id = f"hotpotqa_distractor_{raw['id']}"
        query = str(raw["question"])
        normal = _base_request(query)
        oracle = _oracle_request(query, support)
        target_ids = [str(item["item_id"]) for item in support]
        all_source_ids = [str(item["item_id"]) for item in contexts]
        source_hashes = [str(item["source_hash"]) for item in contexts]
        for item in contexts:
            source_by_hash.setdefault(str(item["source_hash"]), dict(item))
        oracle_context_text = _serialized_oracle_context(support)
        oracle_id = f"request_context_{text_digest(oracle_context_text)[:16]}"
        records.append({
            "case_id": case_id,
            "dataset": "HotpotQA",
            "split": "distractor_validation",
            "type": str(raw.get("type") or "unknown"),
            "level": str(raw.get("level") or "unknown"),
            "query": query,
            "gold_aliases": [str(raw["answer"])],
            "source_ids": all_source_ids,
            "target_ids": target_ids,
            "oracle_target_ids": [oracle_id],
            "source_hashes": source_hashes,
            "support_hashes": [str(item["source_hash"]) for item in support],
            "supporting_evidence": [{"title": item["title"], "text": item["text"]} for item in support],
            "request": normal,
            "oracle_request": oracle,
            "license_status": "AUTHENTIC_HOTPOTQA_CC_BY_SA_4_0",
            "prior_exposure": "SOURCE_UNSEEN_AUTHENTICATED",
            "cohort": "smoke" if raw in smoke else "reserved",
        })
    return records, source_by_hash


def _historical_exposure_inventory() -> Dict[str, set[str]]:
    """Collect only public identifiers/hashes; never retain historical raw text."""
    ids: set[str] = set()
    hashes: set[str] = set()
    roots = [ROOT / "docs" / "sdd" / "omni", ROOT / "bench", ROOT / "config"]

    def visit(value: Any, key: str = "") -> None:
        if isinstance(value, Mapping):
            for k, item in value.items():
                visit(item, str(k))
        elif isinstance(value, list):
            for item in value:
                visit(item, key)
        elif isinstance(value, (str, int, float, bool)):
            text = str(value)
            folded = key.casefold()
            if folded in {"case_id", "source_id", "item_id", "target_id"} or folded.endswith("_id"):
                ids.add(text)
            if "hash" in folded and len(text) in {32, 40, 64}:
                hashes.add(text)

    for root in roots:
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in {".json", ".jsonl"}:
                continue
            try:
                if path.suffix.lower() == ".jsonl":
                    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                        if line.strip():
                            visit(json.loads(line))
                else:
                    visit(json.loads(path.read_text(encoding="utf-8")))
            except Exception:
                continue
    return {"ids": ids, "hashes": hashes}


def _normalize_candidate(raw: Mapping[str, Any], exposure: Mapping[str, set[str]]) -> Dict[str, Any]:
    contexts = _contexts(raw)
    support = _supporting_contexts(raw, contexts)
    case_id = f"hotpotqa_distractor_{raw['id']}"
    context_hashes = {str(item["source_hash"]) for item in contexts}
    overlap_ids = [case_id, str(raw["id"])] + [str(item["item_id"]) for item in contexts]
    prior_ids = sorted(set(overlap_ids) & set(exposure["ids"]))
    prior_hashes = sorted(context_hashes & set(exposure["hashes"]))
    return {
        "raw": raw,
        "case_id": case_id,
        "type": str(raw.get("type") or "unknown"),
        "context_hashes": context_hashes,
        "support_hashes": {str(item["source_hash"]) for item in support},
        "prior_exposure": bool(prior_ids or prior_hashes),
        "prior_exposure_case_id_matches": prior_ids,
        "prior_exposure_source_hash_matches": prior_hashes,
        "context_count": len(contexts),
        "support_count": len(support),
    }


def _select(rows: Sequence[Mapping[str, Any]], count: int, types: Optional[set[str]], forbidden: set[str], require_disjoint: bool) -> Tuple[List[Mapping[str, Any]], set[str], Dict[str, Any]]:
    selected: List[Mapping[str, Any]] = []
    used = set(forbidden)
    rejected = Counter()
    exposure = _historical_exposure_inventory()
    for raw in sorted(rows, key=lambda item: str(item.get("id"))):
        candidate = _normalize_candidate(raw, exposure)
        if types and candidate["type"] not in types:
            rejected["type_balance"] += 1
            continue
        if candidate["prior_exposure"]:
            rejected["historical_exposure"] += 1
            continue
        if require_disjoint and candidate["context_hashes"] & used:
            rejected["source_overlap"] += 1
            continue
        selected.append(raw)
        used.update(candidate["context_hashes"])
        if len(selected) >= count:
            break
    return selected, used, {
        "requested": count,
        "selected": len(selected),
        "source_disjoint_enforced": require_disjoint,
        "rejected": dict(rejected),
        "historical_inventory_id_count": len(exposure["ids"]),
        "historical_inventory_hash_count": len(exposure["hashes"]),
    }


def _audit_records(records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    case_rows = []
    for record in records:
        source_ids = list(record["source_ids"])
        target_ids = list(record["target_ids"])
        case_rows.append({
            "case_id": record["case_id"],
            "query": record["query"],
            "gold_aliases": list(record["gold_aliases"]),
            "source_ids": source_ids,
            "target_ids": target_ids,
            "source_hashes": list(record["source_hashes"]),
            "license_status": record["license_status"],
            "prior_exposure": record["prior_exposure"],
            "supporting_evidence": list(record["supporting_evidence"]),
            "request": record["request"],
            "oracle_request": record["oracle_request"],
        })
    accepted, rejected = h._source_distinct_cases([{
        "datasets": ["HotpotQA"],
        "task_family": "TEXT_RAG_QA",
        "eligibility_category": "ELIGIBLE_NEW_DEVELOPMENT",
        "cases": case_rows,
    }])
    return {"accepted": accepted, "rejected": rejected, "case_rows": case_rows}


def prepare() -> Dict[str, Any]:
    rows = _load_rows()
    exposure = _historical_exposure_inventory()
    smoke_bridge, used, bridge_meta = _select(rows, SMOKE_COUNT // 2, {"bridge"}, set(), True)
    smoke_comparison, used, comparison_meta = _select(rows, SMOKE_COUNT - len(smoke_bridge), {"comparison"}, used, True)
    smoke = smoke_bridge + smoke_comparison
    reserved, reserved_used, reserved_meta = _select(rows, RESERVED_TARGET, {"bridge", "comparison"}, used, True)
    records, sources = _records_from_rows(rows, smoke, reserved)
    smoke_ids = {f"hotpotqa_distractor_{item['id']}" for item in smoke}
    reserved_ids = {f"hotpotqa_distractor_{item['id']}" for item in reserved}
    smoke_sources = set().union(*(set(_normalize_candidate(item, exposure)["context_hashes"]) for item in smoke)) if smoke else set()
    reserved_sources = set().union(*(set(_normalize_candidate(item, exposure)["context_hashes"]) for item in reserved)) if reserved else set()
    if smoke_sources & reserved_sources:
        raise RuntimeError("source-disjoint smoke/reserved freeze invariant failed")
    audit = _audit_records(records)
    if len(audit["accepted"]) != len(records):
        raise RuntimeError(f"M15-H schema audit rejected {len(records) - len(audit['accepted'])} selected cases")

    CORPUS_ROOT.mkdir(parents=True, exist_ok=True)
    corpus_path = CORPUS_ROOT / f"{SCOPE}.jsonl"
    with corpus_path.open("w", encoding="utf-8") as handle:
        for source_hash in sorted(sources):
            item = sources[source_hash]
            handle.write(json.dumps({"id": item["passage_id"], "title": item["title"], "text": item["text"]}, ensure_ascii=False) + "\n")
    _secure_write(PRIVATE_RECORDS, {"schema": "omni-rag-m15-i-a-private-evaluator-records-v1", "records": records})

    manifest_audit = {
        "source_commit": _git_head(),
        "accepted_cases": audit["accepted"][:SMOKE_COUNT],
        "block_reason": None,
    }
    manifest = h._manifest(manifest_audit)
    manifest["schema"] = "omni-rag-m15-i-a-frozen-evaluation-manifest-v1"
    manifest["dataset"] = "HotpotQA"
    manifest["split"] = "distractor_validation"
    manifest["smoke_case_count"] = min(SMOKE_COUNT, len(smoke))
    manifest["reserved_case_count"] = len(reserved)
    manifest["source_disjoint_smoke_reserved"] = not bool(smoke_sources & reserved_sources)
    manifest["manifest_sha256"] = digest({key: value for key, value in manifest.items() if key != "manifest_sha256"})

    acquisition = {
        "schema": "omni-rag-m15-i-a-acquisition-audit-v1",
        "dataset": "HotpotQA",
        "configuration": "distractor",
        "split": "validation",
        "download_url": HF_URL,
        "official_repository": OFFICIAL_REPO,
        "official_dataset_page": OFFICIAL_PAGE,
        "distribution_revision": HF_REVISION,
        "artifact_path": str(PARQUET.relative_to(ROOT)),
        "artifact_sha256": file_digest(PARQUET),
        "artifact_bytes": PARQUET.stat().st_size,
        "license": LICENSE,
        "license_url": LICENSE_URL,
        "code_license": "Apache 2.0 (official repository code)",
        "attribution": "HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering; Yang et al., 2018.",
        "foundation_pretraining_independence_claim": False,
        "full_wikipedia_dump_downloaded": False,
        "primary_cmu_url_status": "DNS_UNAVAILABLE_IN_EXECUTION_ENVIRONMENT",
        "fallback_used": True,
    }
    selection = {
        "schema": "omni-rag-m15-i-a-selection-audit-v1",
        "dataset_rows_available": len(rows),
        "smoke": {"case_count": len(smoke), "bridge": len(smoke_bridge), "comparison": len(smoke_comparison), "context_source_count": len(smoke_sources), "selector": {"bridge": bridge_meta, "comparison": comparison_meta}},
        "reserved": {"case_count": len(reserved), "context_source_count": len(reserved_sources), "selector": reserved_meta},
        "smoke_reserved_source_overlap_count": len(smoke_sources & reserved_sources),
        "selected_case_ids": {"smoke": sorted(smoke_ids), "reserved": sorted(reserved_ids)},
        "historical_exposure_audit": {"inventory_id_count": len(exposure["ids"]), "inventory_hash_count": len(exposure["hashes"]), "selected_case_matches": 0, "selected_source_hash_matches": 0, "status": "NO_EXACT_ID_OR_SOURCE_HASH_OVERLAP"},
        "deduplicated_corpus_passages": len(sources),
        "runtime_gold_labels_used_for_corpus_construction": False,
        "runtime_supporting_fact_filters": False,
    }
    corpus = {
        "schema": "omni-rag-m15-i-a-corpus-freeze-v1",
        "scope": SCOPE,
        "input_path": str(corpus_path.relative_to(ROOT)),
        "input_sha256": file_digest(corpus_path),
        "passage_count": len(sources),
        "source_hash_count": len(sources),
        "pool_case_count": len(records),
        "construction": "deduplicated context passages from smoke plus reserved pool; no gold-targeted corpus and no runtime target filters",
        "qdrant_collection": None,
        "qdrant_writes_authorized": True,
        "existing_production_collections_modified": False,
        "embedding_model": "Qwen/Qwen3-VL-Embedding-2B",
        "embedding_revision": "9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda",
        "sparse_model": "BM25Model from src.search.bm25",
    }
    _write(OUT_ROOT / "acquisition_manifest.json", acquisition)
    _write(OUT_ROOT / "selection_audit.json", selection)
    _write(OUT_ROOT / "corpus_manifest.json", corpus)
    _write(OUT_ROOT / "frozen_evaluation_manifest.json", manifest)
    (OUT_ROOT / "frozen_evaluation_manifest.sha256").write_text(manifest["manifest_sha256"] + "\n", encoding="utf-8")
    return {"acquisition": acquisition, "selection": selection, "corpus": corpus, "manifest": manifest, "private_records": str(PRIVATE_RECORDS.relative_to(ROOT))}


def _hotpot_tokens(value: Any) -> List[str]:
    text = str(value or "").lower()
    text = "".join(" " if char in string.punctuation else char for char in text)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return re.findall(r"\w+", text)


def hotpot_grade(answer: Any, gold_aliases: Sequence[Any]) -> Dict[str, Any]:
    predicted = _hotpot_tokens(answer)
    candidates = [_hotpot_tokens(alias) for alias in gold_aliases]
    exact = any(predicted == gold for gold in candidates)
    f1_values = []
    for gold in candidates:
        common = Counter(predicted) & Counter(gold)
        overlap = sum(common.values())
        precision = overlap / len(predicted) if predicted else 0.0
        recall = overlap / len(gold) if gold else 0.0
        f1_values.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return {"em": exact, "f1": round(max(f1_values) if f1_values else 0.0, 6), "contract": "HotpotQA normalized lowercase/article/punctuation/token F1"}


def _stage_rows(body: Mapping[str, Any]) -> List[Dict[str, Any]]:
    telemetry = body.get("telemetry") or body.get("metrics") or {}
    rows = telemetry.get("stage_ledger") if isinstance(telemetry, Mapping) else None
    return [dict(row) for row in rows if isinstance(row, Mapping)] if isinstance(rows, list) else []


def _required_metrics(stage: Sequence[Mapping[str, Any]], record: Mapping[str, Any]) -> Dict[str, Any]:
    target_ids = set(str(item) for item in record.get("target_ids") or [])
    by_id = {str(row.get("candidate_id")): row for row in stage if row.get("candidate_id")}
    ranks: Dict[str, int] = {}
    for cid in target_ids:
        row = by_id.get(cid)
        if not row:
            continue
        values = [row.get("first_stage_rank"), *(dict(row.get("first_stage_ranks") or {}).values())]
        values = [int(value) for value in values if isinstance(value, (int, float)) and int(value) > 0]
        if values:
            ranks[cid] = min(values)
    selected = {str(row.get("candidate_id")) for row in stage if row.get("selected_for_context")}
    delivered = set(str(value) for value in ((record.get("observed_delivered_ids") or [])))
    candidate_ids = set(by_id)
    return {
        "required_support_count": len(target_ids),
        "candidate_pool_count": len(candidate_ids),
        "required_in_candidates": len(ranks),
        "required_support_candidate_coverage": (len(ranks) / len(target_ids)) if target_ids else None,
        "required_support_selected": len(target_ids & selected),
        "required_support_selection_rate": (len(target_ids & selected) / len(target_ids)) if target_ids else None,
        "required_support_delivered": len(target_ids & delivered) if delivered else None,
        "required_support_delivery_rate": (len(target_ids & delivered) / len(target_ids)) if delivered else None,
        "first_stage_ranks": ranks,
        "reranked_relevant_positions": {cid: by_id[cid].get("reranker_rank") for cid in target_ids if cid in by_id},
    }


def _first_failure(row: Mapping[str, Any], required: Mapping[str, Any]) -> str:
    observed = row.get("observed") or {}
    if observed.get("routing_ok") is False:
        return "ROUTING_FAILURE"
    candidate_coverage = required.get("required_support_candidate_coverage")
    if candidate_coverage is None:
        return "UNKNOWN"
    if candidate_coverage == 0:
        return "RETRIEVAL_MISS"
    if candidate_coverage < 1:
        return "REQUIRED_EVIDENCE_PARTIALLY_RETRIEVED"
    if required.get("required_support_selection_rate") is None:
        return "UNKNOWN"
    if required.get("required_support_selection_rate") < 1:
        return "RERANKER_SELECTION_LOSS"
    if required.get("required_support_delivery_rate") is None:
        return "UNKNOWN"
    if required.get("required_support_delivery_rate") < 1:
        return "READER_DELIVERY_LOSS"
    if row.get("grade", {}).get("strict_correct") is False:
        return "READER_INTERPRETATION_ERROR"
    if row.get("verification", {}).get("released") is False and row.get("grade", {}).get("strict_correct") is True:
        return "VERIFICATION_RELEASE_ERROR"
    if row.get("grade", {}).get("strict_correct") is True:
        return "CORRECT"
    return "UNKNOWN"


def _response_row(record: Mapping[str, Any], arm: str, status: int, body: Mapping[str, Any], latency_ms: float) -> Dict[str, Any]:
    case = dict(record)
    if arm == "oracle_evidence":
        case["target_ids"] = list(record.get("oracle_target_ids") or [])
    row = h._response_observation(case, arm, status, body, latency_ms)
    stage = _stage_rows(body)
    telemetry = body.get("telemetry") or body.get("metrics") or {}
    selected_ids = [str(value) for value in (telemetry.get("evidence_candidate_ids") or [])] if isinstance(telemetry, Mapping) else []
    case_for_required = dict(record)
    case_for_required["observed_delivered_ids"] = selected_ids if arm == "normal_rag" else list(record.get("oracle_target_ids") or [])
    required = _required_metrics(stage, case_for_required) if arm == "normal_rag" else {"diagnostic": "oracle supplied support; retrieval funnel not applicable"}
    row["answer_quality"] = hotpot_grade((body or {}).get("answer"), record.get("gold_aliases") or [])
    row["required_support"] = required
    row["first_failure_stage"] = _first_failure(row, required) if arm == "normal_rag" else ("CORRECT" if row.get("grade", {}).get("strict_correct") is True else "READER_INTERPRETATION_ERROR")
    row["observability"] = {
        "stage_ledger_present": bool(stage),
        "reader_fingerprint_status": (telemetry.get("reader_input_fingerprint_status") if isinstance(telemetry, Mapping) else None),
        "raw_answer_persisted": False,
        "raw_source_text_persisted": False,
    }
    return row


def _aggregate(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    def rate(values: Sequence[Optional[bool]]) -> Dict[str, Any]:
        known = [value for value in values if value is not None]
        successes = sum(bool(value) for value in known)
        return {"successes": successes, "denominator": len(known), "rate": successes / len(known) if known else None, "unknown": len(values) - len(known)}
    latency = sorted(float(row.get("latency_ms") or 0.0) for row in rows)
    def percentile(p: float) -> Optional[float]:
        if not latency:
            return None
        pos = (len(latency) - 1) * p
        lo, hi = math.floor(pos), math.ceil(pos)
        return round(latency[lo] + (latency[hi] - latency[lo]) * (pos - lo), 3)
    reader_flags = [(row.get("reader_delivery") or {}).get("reader_invoked") for row in rows]
    dispatch_values = [(row.get("provider_accounting") or {}).get("logical_dispatch_count") for row in rows]
    reader_observed = any(value is not None for value in reader_flags)
    dispatch_observed = any(value is not None for value in dispatch_values)
    out = {
        "population": len(rows),
        "qa": {
            "hotpot_em": rate([row.get("answer_quality", {}).get("em") for row in rows]),
            "hotpot_f1_mean": (sum(float(row.get("answer_quality", {}).get("f1") or 0.0) for row in rows) / len(rows)) if rows else None,
            "m15h_strict_correctness": rate([(row.get("grade") or {}).get("strict_correct") for row in rows]),
            "correct_release": rate([(row.get("verification") or {}).get("released") and (row.get("grade") or {}).get("strict_correct") for row in rows]),
            "incorrect_release": rate([(row.get("verification") or {}).get("released") and (row.get("grade") or {}).get("strict_correct") is False for row in rows]),
            "answer_coverage": rate([(row.get("verification") or {}).get("released") for row in rows]),
            "abstention": rate([not bool(row.get("verification", {}).get("released")) for row in rows]),
        },
        "latency_ms": {"p50": percentile(0.50), "p95": percentile(0.95)},
        "reader_generations": (sum(1 for value in reader_flags if value is True) if reader_observed else None),
        "logical_dispatches": (sum(int(value or 0) for value in dispatch_values) if dispatch_observed else None),
        "telemetry_observability": {
            "reader_generations": "OBSERVED" if reader_observed else "UNAVAILABLE_IN_PUBLIC_SEARCH_TELEMETRY",
            "logical_dispatches": "OBSERVED" if dispatch_observed else "UNAVAILABLE_IN_PUBLIC_SEARCH_TELEMETRY",
        },
        "first_failure_counts": dict(Counter(str(row.get("first_failure_stage") or "UNKNOWN") for row in rows)),
    }
    for k in (1, 5, 10):
        values = []
        for row in rows:
            rank_map = (row.get("required_support") or {}).get("first_stage_ranks") or {}
            values.append(bool(rank_map) and all(int(rank) <= k for rank in rank_map.values()))
        out.setdefault("retrieval", {})[f"required_support_coverage@{k}"] = rate(values)
    return out


def _load_private(path: Path = PRIVATE_RECORDS) -> Dict[str, Dict[str, Any]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {str(row["case_id"]): dict(row) for row in raw.get("records", [])}


def _check_manifest(manifest: Mapping[str, Any]) -> None:
    expected = digest({key: value for key, value in manifest.items() if key != "manifest_sha256"})
    if manifest.get("manifest_sha256") != expected:
        raise RuntimeError("M15-I-A frozen manifest checksum mismatch")


def fake_preflight() -> Dict[str, Any]:
    checks = [
        {"check": "Hotpot normalized EM/F1 is deterministic", "passed": hotpot_grade("The answer", ["the answer"])["em"] and hotpot_grade("one two", ["one three"])["f1"] > 0},
        {"check": "normal request is gold blind", "passed": h._request_is_gold_blind(_base_request("What happened?"), "What happened?")},
        {"check": "gold field is rejected", "passed": not h._request_is_gold_blind({**_base_request("What happened?"), "gold_answer": "yes"}, "What happened?")},
        {"check": "oracle request has no answer field", "passed": "answer" not in _oracle_request("What happened?", [{"title": "T", "text": "Evidence."}])["source_context"]},
        {"check": "M15-H unknown stage remains unknown", "passed": h.classify_first_failure({"routing_ok": True}) == "UNKNOWN"},
        {"check": "retrieval classifications preserve partial support", "passed": _first_failure({"observed": {}, "grade": {"strict_correct": False}, "verification": {}}, {"required_support_candidate_coverage": 0.5}) == "REQUIRED_EVIDENCE_PARTIALLY_RETRIEVED"},
    ]
    return {"schema": "omni-rag-m15-i-a-offline-preflight-v1", "status": "PASS" if all(item["passed"] for item in checks) else "FAIL", "checks": checks, "model_inference": False, "qdrant_writes": 0, "shared_service_calls": 0}


def live(out: Path, authorized_by: str, gateway_url: Optional[str] = None, case_limit: int = SMOKE_COUNT) -> Dict[str, Any]:
    manifest = json.loads((out / "frozen_evaluation_manifest.json").read_text(encoding="utf-8"))
    _check_manifest(manifest)
    records = _load_private()
    public_cases = list(manifest.get("cases") or [])
    if not public_cases:
        return {"schema": "omni-rag-m15-i-a-live-execution-v1", "status": "BLOCKED_NO_FROZEN_CASES", "authorized_by": authorized_by, "used": {"gateway_requests": 0, "reader_generations": 0, "embedding": 0, "reranker": 0, "qdrant_reads": 0, "qdrant_writes": 0, "retries_resends": 0}}
    import requests
    endpoint = (gateway_url or os.environ.get("MMR_M15I_GATEWAY_URL") or "http://127.0.0.1:8000").rstrip("/") + "/v1/search"
    rows: List[Dict[str, Any]] = []
    used = {"gateway_requests": 0, "reader_generations": None, "reader_generations_observed": 0, "reader_generations_upper_bound": 0, "embedding": 0, "reranker": 0, "qdrant_reads": 0, "qdrant_writes": 0, "retries_resends": 0}
    started = time.time()
    case_limit = max(1, min(SMOKE_COUNT, int(case_limit)))
    request_ids: set[str] = set()
    cache_statuses: List[str] = []
    canary_checked = False
    for index, public_case in enumerate(public_cases[:case_limit], start=1):
        record = records.get(str(public_case.get("case_id")))
        if not record:
            raise RuntimeError(f"missing private record for {public_case.get('case_id')}")
        if digest(str(record["query"])) != public_case.get("query_sha256"):
            raise RuntimeError(f"query hash mismatch for {public_case.get('case_id')}")
        if digest(sorted(record["target_ids"])) != public_case.get("target_ids_sha256"):
            raise RuntimeError(f"target hash mismatch for {public_case.get('case_id')}")
        for arm in ("normal_rag", "oracle_evidence"):
            request = record["request"] if arm == "normal_rag" else record["oracle_request"]
            if not h._request_is_gold_blind(request, str(record["query"])):
                raise RuntimeError(f"gold leakage guard rejected {public_case.get('case_id')} {arm}")
            if used["gateway_requests"] >= 48:
                raise RuntimeError("gateway request ceiling reached")
            request_id = f"m15i_{index:02d}_{arm}"
            if request_id in request_ids:
                raise RuntimeError(f"duplicate request id {request_id}")
            request_ids.add(request_id)
            t0 = time.perf_counter()
            response = requests.post(endpoint, json=request, headers={"X-Request-ID": request_id}, timeout=65)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            used["gateway_requests"] += 1
            try:
                body = response.json()
            except ValueError:
                body = {"outcome": "HTTP_FAILURE", "answer": "", "abstained": True, "status": response.status_code}
            row = _response_row(record, arm, response.status_code, body, latency_ms)
            telemetry = body.get("telemetry") or body.get("metrics") or {}
            if isinstance(telemetry, Mapping):
                dispatch = telemetry.get("inference_dispatches") or {}
                dispatch_count = int((dispatch.get("dispatch_count") if isinstance(dispatch, Mapping) else 0) or 0)
                if not dispatch_count and isinstance(dispatch, Mapping):
                    dispatch_count = len(dispatch.get("records") or [])
                used["reader_generations_observed"] += dispatch_count
                used["reranker"] += int(telemetry.get("reranker_candidate_count") or 0) > 0
                cache_status = str(telemetry.get("rerank_cache_status") or "UNAVAILABLE")
                cache_statuses.append(cache_status)
                if cache_status not in {"DISABLED", "NOT_NEEDED", "UNAVAILABLE"}:
                    raise RuntimeError(f"opt-in reranker cache was not disabled: {cache_status}")
                # The ordinary telemetry contract does not expose Qdrant call
                # counts. Count the documented dense+sparse query upper bound
                # for each normal request and label it as an upper bound below;
                # do not report it as provider-observed telemetry.
                if arm == "normal_rag":
                    used["qdrant_reads"] += 2
                    used["embedding"] += 1
            rows.append(row)
            # The first four paired cases are the required canary.  Gate the
            # expansion before dispatching case five, while keeping the
            # entire run serial and within the single smoke budget.
            if index == 4 and arm == "oracle_evidence" and case_limit > 4:
                canary_checked = True
                canary_ok = all(int(item.get("http_status") or 599) < 400 and item.get("outcome") != "HTTP_FAILURE" for item in rows[:8])
                if not canary_ok:
                    raise RuntimeError("M15-I-A four-case canary failed before expansion")
    used["elapsed_s"] = round(time.time() - started, 3)
    used["reader_generations_upper_bound"] = len(rows)
    used["reader_generations"] = used["reader_generations_observed"] if used["reader_generations_observed"] else None
    used["within_caps"] = bool(used["gateway_requests"] <= 48 and used["reader_generations_upper_bound"] <= MAX_GENERATIONS and used["embedding"] <= MAX_EMBEDDING_CALLS and used["reranker"] <= MAX_RERANKER_CALLS and used["qdrant_reads"] <= MAX_QDRANT_READS and used["qdrant_writes"] <= 0 and used["retries_resends"] == 0)
    cache_ok = bool(cache_statuses) and all(value in {"DISABLED", "NOT_NEEDED", "UNAVAILABLE"} for value in cache_statuses)
    canary_ok = all(int(row.get("http_status") or 599) < 400 and row.get("outcome") != "HTTP_FAILURE" for row in rows[:8]) and cache_ok
    if case_limit <= 4:
        canary_checked = True
    status = "PASS" if used["within_caps"] and canary_ok and (canary_checked or case_limit <= 4) else ("CANARY_FAILED" if not canary_ok else "CAP_EXCEEDED")
    result = {"schema": "omni-rag-m15-i-a-live-execution-v1", "status": status, "authorized_by": authorized_by, "endpoint": endpoint, "paired_cases": len(public_cases[:case_limit]), "gateway_requests": len(rows), "concurrency": 1, "cache_required": "DISABLED", "cache_statuses": sorted(set(cache_statuses)), "cache_observability": "UNAVAILABLE_IN_PUBLIC_SEARCH_TELEMETRY; source default remains off", "reader_generation_observability": "UNAVAILABLE_IN_PUBLIC_SEARCH_TELEMETRY; upper bound used for cap enforcement", "canary_gate": canary_ok and canary_checked, "provider_qdrant_counts": "NOT_EXPOSED; qdrant_reads is a conservative dense+sparse upper bound", "used": used, "caps": {"embedding": MAX_EMBEDDING_CALLS, "reranker": MAX_RERANKER_CALLS, "qdrant_reads": MAX_QDRANT_READS, "reader_generations": MAX_GENERATIONS, "gateway_requests": 48, "qdrant_writes": 0, "retries_resends": 0}, "model_inference": True, "final_data_accessed": False}
    prefix = "canary_" if case_limit < SMOKE_COUNT else ""
    _write(out / f"{prefix}live_execution.json", result)
    _write(out / f"{prefix}per_case_failure_ledger.json", {"schema": "omni-rag-m15-i-a-failure-ledger-v1", "status": result["status"], "cases": rows})
    normal = [row for row in rows if row.get("arm") == "normal_rag"]
    oracle = [row for row in rows if row.get("arm") == "oracle_evidence"]
    _write(out / f"{prefix}metrics.json", {"schema": "omni-rag-m15-i-a-metrics-v1", "normal_rag": _aggregate(normal), "oracle_evidence": _aggregate(oracle), "paired": {"paired_case_count": len(normal), "normal_em": sum(row.get("answer_quality", {}).get("em", False) for row in normal), "oracle_em": sum(row.get("answer_quality", {}).get("em", False) for row in oracle), "normal_f1_mean": _aggregate(normal)["qa"]["hotpot_f1_mean"], "oracle_f1_mean": _aggregate(oracle)["qa"]["hotpot_f1_mean"]}})
    return result


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare")
    sub.add_parser("fake")
    live_parser = sub.add_parser("live")
    live_parser.add_argument("--authorized-by", required=True)
    live_parser.add_argument("--gateway-url", default=None)
    live_parser.add_argument("--cases", type=int, choices=(4, 23, 24), default=24)
    args = parser.parse_args(argv)
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    if args.command == "prepare":
        result = prepare()
        print(json.dumps({"status": "PASS", "smoke": result["manifest"]["smoke_case_count"], "reserved": result["manifest"]["reserved_case_count"], "private_records": result["private_records"]}, sort_keys=True))
        return 0
    if args.command == "fake":
        result = fake_preflight()
        _write(OUT_ROOT / "offline_preflight.json", result)
        print(json.dumps(result, sort_keys=True))
        return 0 if result["status"] == "PASS" else 1
    result = live(OUT_ROOT, args.authorized_by, args.gateway_url, args.cases)
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
