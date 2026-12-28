#!/usr/bin/env python3
"""Bounded M16-R gold-reader and native-image packaging validation.

This harness has two deliberately isolated diagnostics:

* ``gold_reader`` assembles evaluator-only evidence from the frozen M16-P
  corpus manifest and calls the existing Qwen reader method directly.  Gold
  answers and support identities never enter a production request route.
* ``packaging`` reuses the preserved M16-P selected evidence traces and runs
  paired legacy-cap versus M16-O-cap-5 reader calls.  Retrieval, selection,
  text/table material and reader settings are held constant.

The harness records IDs, hashes, counts and keyed reader fingerprints, but not
raw source text, prompts or image bytes.  It is not a production feature and
does not write Qdrant or alter the serving configuration.
"""

from __future__ import annotations

try:
    from scripts._paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
except ImportError:
    from _paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.experiments.m16k_forensics import official_list_em, official_list_f1  # noqa: E402
from src.agent.schemas import EvidenceCitation, SearchEvidence  # noqa: E402
from src.gateway.dispatch_fence import DispatchLedger  # noqa: E402
from src.gateway.model_gateway import ModelGateway  # noqa: E402
from src.gateway.production_controller import (  # noqa: E402
    ProductionMultimodalController,
    ProductionRoute,
)
from src.gateway.vllm_provider import VLLMProvider  # noqa: E402


ROOT = project_root(repo_root(__file__))
CORE = Path(__file__).resolve().parents[2]
M16P = ROOT / "evaluation-data" / "m16p"
M16O = ROOT / "evaluation-data" / "m16o"
FROZEN_P = M16P / "frozen_v1"
FROZEN_O = M16O / "frozen_v1"
M16O_HELDOUT = M16O / "live_eval_v1" / "evaluator_heldout100.jsonl"
P_BASELINE = M16P / "dev_baseline" / "cases"
SOURCE_AWARE = CORE / "docs/sdd/omni/post_m16p/selector_eval_v1/source_aware/cases"
OLD_CEILING = CORE / "docs/sdd/omni/post_m16p/reader_ceiling_eval_v2/cases"

GOLD_ARMS = ("gold_only",)
PACKAGING_ARMS = ("legacy_single_image", "m16o_cap5")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def sha256_file(path: Path) -> str | None:
    try:
        h = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def support_ids(gold: dict[str, Any]) -> list[str]:
    return list(
        dict.fromkeys(
            f"{str(item.get('doc_part') or '').lower()}:{item.get('doc_id')}"
            for item in gold.get("supporting_context") or []
        )
    )


def gold_answers(gold: dict[str, Any]) -> list[str]:
    values: list[str] = []
    for item in gold.get("answers") or []:
        value = item.get("answer") if isinstance(item, dict) else item
        if isinstance(value, list):
            values.extend(str(part) for part in value)
        elif value is not None:
            values.append(str(value))
    return values


def score(answer: str, gold: dict[str, Any]) -> tuple[bool, float]:
    expected = gold_answers(gold)
    return (
        any(bool(official_list_em(answer, [value])) for value in expected),
        max((float(official_list_f1(answer, [value])) for value in expected), default=0.0),
    )


def load_manifest(path: Path) -> dict[str, dict[str, Any]]:
    rows = read_jsonl(path)
    by_item = {str(row["item_id"]): row for row in rows}
    if len(by_item) != len(rows):
        raise RuntimeError(f"manifest item_id collision: {path}")
    return by_item


def evidence_from_manifest(
    candidate_id: str,
    manifest: dict[str, dict[str, Any]],
    *,
    assembly: str,
) -> SearchEvidence:
    cid = str(candidate_id)
    record = manifest.get(cid)
    if record is None:
        raise RuntimeError(f"candidate {cid} is absent from evaluator corpus manifest")
    image_path = record.get("image_path") if str(record.get("modality")) == "IMAGE" else None
    if image_path and not Path(str(image_path)).is_file():
        raise RuntimeError(f"native image payload is missing for {cid}: {image_path}")
    text = str(record.get("content") or "")
    return SearchEvidence(
        evidence_id=cid,
        candidate_id=cid,
        source_id=str(record.get("source_id") or ""),
        source_name=str(record.get("source_name") or record.get("source_id") or ""),
        modality=str(record.get("modality") or "TEXT"),
        text=text,
        image_path=str(image_path) if image_path else None,
        citation_token=f"[{cid}]",
        metadata={
            "source_url": record.get("source_url"),
            "archive_path": record.get("archive_path"),
            "source_hash_sha256": record.get("source_hash_sha256"),
            "evaluator_only_assembly": assembly,
        },
    )


def evidence_citations(evidence: list[SearchEvidence]) -> list[EvidenceCitation]:
    return [
        EvidenceCitation(
            citation_id=item.candidate_id,
            evidence_id=item.evidence_id,
            source_name=item.source_name,
            modality=item.modality,
            candidate_id=item.candidate_id,
            citation_token=item.citation_token,
        )
        for item in evidence
    ]


def ids(values: Iterable[Any]) -> list[str]:
    return list(dict.fromkeys(str(value) for value in values if value))


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1))
    return round(float(ordered[index]), 2)


def set_reader_environment(*, native_packaging: bool, fingerprint_key: str) -> None:
    os.environ["MMR_READER_TYPED_CONTRACT"] = "typed_answer_citations_v1"
    os.environ["MMR_READER_ANSWER_CONTRACT"] = "concise_v1"
    os.environ["MMR_M16O_NATIVE_EVIDENCE_PACKAGING"] = "1" if native_packaging else "0"
    os.environ["MMR_M16O_NATIVE_IMAGE_CAP"] = "5"
    os.environ["MMR_PROVIDER_MAX_RETRIES"] = "0"
    os.environ["MMR_PROVIDER_RESEND_ON_500"] = "0"
    os.environ["MMR_READER_FINGERPRINT_KEY"] = fingerprint_key
    os.environ["MMR_READER_OBSERVABILITY"] = "1"
    os.environ["MMR_M15K_MULTI_HOP_HINT"] = "0"
    os.environ["MMR_M15L_CANONICALIZE"] = "0"


def build_controller(generation_url: str, timeout_s: float) -> ProductionMultimodalController:
    provider = VLLMProvider(
        generation_url=generation_url,
        timeout_sec=timeout_s,
        max_retries=0,
        resend_on_500=False,
    )
    gateway = ModelGateway(provider=provider)

    class UnusedMiniCPM:
        base_url = "isolated-m16r-unused"

    return ProductionMultimodalController(
        model_gateway=gateway,
        minicpm_client=UnusedMiniCPM(),
        max_evidence_segments=12,
        max_image_pages=10,
        max_generation_tokens=256,
        max_model_calls=1,
        default_deadline_seconds=timeout_s,
    )


def safe_reader_metadata(meta: dict[str, Any], ledger: DispatchLedger) -> dict[str, Any]:
    dispatches = []
    for item in meta.get("reader_dispatches") or []:
        dispatches.append(
            {
                key: item.get(key)
                for key in (
                    "authorized_step_id",
                    "reason",
                    "route",
                    "model",
                    "generation",
                    "answer_contract",
                    "evidence_format",
                    "structured_output",
                    "prompt_sha256",
                    "prompt_chars",
                    "media",
                    "evidence_contract",
                    "reader_input_fingerprint",
                    "reader_input_fingerprint_status",
                    "provider_call_count",
                    "terminal_state",
                    "transport_status",
                    "completion_status",
                    "provider_request_id",
                    "provider_model",
                )
                if key in item
            }
        )
    return {
        "model": meta.get("model"),
        "generation_latency_ms": meta.get("gpu_seconds", 0.0) * 1000.0,
        "input_tokens": meta.get("input_tokens"),
        "output_tokens": meta.get("output_tokens"),
        "images_count": meta.get("images_count"),
        "native_evidence_packaging": meta.get("native_evidence_packaging"),
        "evidence_pack_observation": meta.get("evidence_pack_observation"),
        "reader_dispatches": dispatches,
        "dispatch_ledger": ledger.snapshot(),
    }


def physical_ids(evidence: list[SearchEvidence], meta: dict[str, Any]) -> dict[str, Any]:
    pack = meta.get("evidence_pack_observation") or {}
    packaged = ids(
        block.get("candidate_id")
        for block in pack.get("blocks") or []
        if isinstance(block, dict)
    )
    if not packaged:
        packaged = [item.candidate_id for item in evidence]
    native = meta.get("native_evidence_packaging") or {}
    native_all = ids(native.get("candidate_ids") or [])
    native_images = [value for value in native_all if value.startswith("image:")]
    return {
        "packaged_ids": packaged,
        "native_image_ids": native_images,
        "payload_count": int(native.get("payload_count") or 0),
        "image_cap": int(native.get("image_cap") or 0),
        "provider_consumption": native.get("provider_consumption"),
    }


def evidence_hashes(evidence: list[SearchEvidence]) -> dict[str, Any]:
    return {
        "ordered_candidate_ids": [item.candidate_id for item in evidence],
        "text_sha256": [hashlib.sha256((item.text or "").encode("utf-8")).hexdigest() for item in evidence],
        "source_hash_sha256": [str((item.metadata or {}).get("source_hash_sha256") or "") for item in evidence],
        "ordered_evidence_sha256": digest(
            [
                {
                    "candidate_id": item.candidate_id,
                    "source_id": item.source_id,
                    "modality": item.modality,
                    "text_sha256": hashlib.sha256((item.text or "").encode("utf-8")).hexdigest(),
                }
                for item in evidence
            ]
        ),
    }


def image_payload_hashes(evidence: list[SearchEvidence], native_image_ids: Iterable[str]) -> list[dict[str, Any]]:
    wanted = set(native_image_ids)
    payloads = []
    for item in evidence:
        if item.candidate_id not in wanted or not item.image_path:
            continue
        path = Path(item.image_path)
        payloads.append(
            {
                "candidate_id": item.candidate_id,
                "archive_path": (item.metadata or {}).get("archive_path"),
                "path_exists": path.is_file(),
                "byte_length": path.stat().st_size if path.is_file() else None,
                "sha256": sha256_file(path),
            }
        )
    return payloads


def packaged_support_complete(row: dict[str, Any]) -> bool:
    if "packaged_support_complete" in row:
        return bool(row.get("packaged_support_complete"))
    required = set(row.get("required_support_ids") or [])
    packaged = set(row.get("packaged_ids") or [])
    return bool(required) and required.issubset(packaged)


def answer_record(
    *,
    controller: ProductionMultimodalController,
    qid: str,
    question: str,
    gold: dict[str, Any],
    evidence: list[SearchEvidence],
    arm: str,
    output_dir: Path,
    request_label: str,
    capacity_feasible_5: bool | None,
    expanded_budget_used: bool,
) -> dict[str, Any]:
    case_path = output_dir / "cases" / arm / f"{qid}.json"
    case_path.parent.mkdir(parents=True, exist_ok=True)
    started_at = time.time()
    started = {
        "schema": "omni-rag-m16r-case-started-v1",
        "state": "started",
        "qid": qid,
        "arm": arm,
        "request_label": request_label,
        "question_sha256": hashlib.sha256(question.encode("utf-8")).hexdigest(),
        "selected_evidence": evidence_hashes(evidence),
        "gold_scope": "evaluator_only_not_sent_to_reader",
        "started_at_unix": started_at,
    }
    case_path.write_text(json.dumps(started, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    ledger = DispatchLedger(f"m16r_{request_label}_{qid}", total_budget=1)
    t0 = time.perf_counter()
    try:
        internal_answer, meta = controller._generate_answer(
            question,
            ProductionRoute.QWEN_IMAGE,
            evidence,
            controller.default_deadline_seconds,
            dispatch_ledger=ledger,
        )
        typed = dict(meta.get("typed_contract") or {})
        canonical = meta.get("_canonical_answer_for_release")
        if typed.get("enabled") is True and typed.get("status") == "answered" and isinstance(canonical, str):
            public_answer = canonical
        elif typed.get("enabled") is True:
            public_answer = ""
        else:
            public_answer = internal_answer
        citations = evidence_citations(evidence)
        citation_supported, verified, citation_reason, cleaned = controller._verify_answer(
            internal_answer,
            citations,
            evidence,
        )
        physical = physical_ids(evidence, meta)
        required = support_ids(gold)
        packaged = set(physical["packaged_ids"])
        native = set(physical["native_image_ids"])
        physically_delivered = [
            cid for cid in required if cid in (native if cid.startswith("image:") else packaged)
        ]
        em, f1 = score(public_answer, gold)
        dispatch = safe_reader_metadata(meta, ledger)
        reader_rows = dispatch.get("reader_dispatches") or []
        primary = reader_rows[0] if reader_rows else {}
        result = {
            "schema": "omni-rag-m16r-case-v1",
            "state": "completed",
            "qid": qid,
            "arm": arm,
            "request_label": request_label,
            "question_type": gold.get("question_type"),
            "required_modalities": list(gold.get("required_modalities") or []),
            "required_support_ids": required,
            "required_support_count": len(required),
            "capacity_feasible_5": capacity_feasible_5,
            "expanded_budget_used": expanded_budget_used,
            "selected_evidence": evidence_hashes(evidence),
            "packaged_ids": physical["packaged_ids"],
            "native_image_ids": physical["native_image_ids"],
            "native_image_payloads": image_payload_hashes(evidence, physical["native_image_ids"]),
            "payload_count": physical["payload_count"],
            "native_image_cap": physical["image_cap"],
            "provider_consumption": physical["provider_consumption"],
            "physically_delivered_support_ids": physically_delivered,
            "packaged_support_complete": all(cid in packaged for cid in required) and bool(required),
            "physical_support_complete": len(physically_delivered) == len(required) and bool(required),
            "native_image_support_complete": all(
                cid in native for cid in required if cid.startswith("image:")
            ),
            "raw_answer_sha256": hashlib.sha256(str(internal_answer).encode("utf-8")).hexdigest(),
            "public_answer": public_answer,
            "public_answer_is_citation_free": not any(token in public_answer for token in ("[image:", "[text:", "[table:")),
            "abstained": typed.get("status") == "insufficient_evidence" or not public_answer,
            "typed_contract": typed,
            "answer_release": {
                "mode": "TYPED_CANONICAL_VALUE" if typed.get("enabled") is True and typed.get("status") == "answered" else "NOT_RELEASED",
                "citations_separate": typed.get("enabled") is True,
            },
            "citation_verifier_status": citation_reason,
            "structural_citation_valid": bool(citation_supported and verified),
            "verified_citation_ids": [str(item.candidate_id or item.evidence_id) for item in verified],
            "cleaned_answer_sha256": hashlib.sha256(str(cleaned).encode("utf-8")).hexdigest(),
            "official_em": bool(em),
            "official_f1": round(float(f1), 4),
            "answer_grade": "ABSTAINED" if not public_answer else ("CORRECT_EM" if em else ("PARTIAL_F1" if f1 > 0 else "INCORRECT")),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "reader_latency_ms": round(float(dispatch.get("generation_latency_ms") or 0.0), 2),
            "reader_call_count": int(ledger.snapshot().get("physical_dispatch_count") or 0),
            "reader_metadata": dispatch,
            "completed_at_unix": time.time(),
        }
    except Exception as exc:
        result = {
            **started,
            "state": "unresolved",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "error_type": type(exc).__name__,
            "error": str(exc)[:1200],
            "reader_metadata": {"dispatch_ledger": ledger.snapshot()},
            "completed_at_unix": time.time(),
        }
    case_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def choose_gold_workload() -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    evaluator = {str(row["qid"]): row for row in read_jsonl(FROZEN_P / "frozen_evaluator.jsonl")}
    selected: list[dict[str, Any]] = []
    for path in sorted(SOURCE_AWARE.glob("development_*_source_aware_r1.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        if row.get("state") == "completed" and str(row.get("qid")) in evaluator:
            selected.append(row)
    by_modality: dict[str, list[dict[str, Any]]] = {"image+table": [], "image+text": []}
    for row in selected:
        gold = evaluator[str(row["qid"])]
        key = "+".join(sorted(str(value) for value in gold.get("required_modalities") or []))
        if key in by_modality:
            by_modality[key].append(row)
    chosen = by_modality["image+table"][:10] + by_modality["image+text"][:10]
    chosen.sort(key=lambda row: str(row["qid"]))
    if len(chosen) != 20:
        raise RuntimeError(f"expected 20 balanced M16-R gold cases, got {len(chosen)}")
    return chosen, evaluator


def choose_packaging_workload() -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    evaluator = {str(row["qid"]): row for row in read_jsonl(M16O_HELDOUT)}
    by_modality: dict[str, list[dict[str, Any]]] = {"image+table": [], "image+text": []}
    for path in sorted(P_BASELINE.glob("*.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        qid = str(row.get("qid"))
        if qid not in evaluator:
            continue
        selected_ids = list((row.get("response") or {}).get("telemetry", {}).get("evidence_candidate_ids") or [])
        image_count = sum(str(value).startswith("image:") for value in selected_ids)
        key = "+".join(sorted(str(value) for value in evaluator[qid].get("required_modalities") or []))
        if key in by_modality and image_count >= 2:
            row["_selected_ids_for_m16r"] = selected_ids
            by_modality[key].append(row)
    chosen = by_modality["image+table"][:20] + by_modality["image+text"][:20]
    chosen.sort(key=lambda row: str(row["qid"]))
    if len(chosen) != 40:
        raise RuntimeError(f"expected 40 paired packaging cases, got {len(chosen)}")
    return chosen, evaluator


def previous_rejections() -> list[str]:
    result: set[str] = set()
    for path in (OLD_CEILING / "gold_only").glob("*.json"):
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if row.get("state") != "completed" and row.get("error_type") == "RuntimeError":
            result.add(str(row.get("qid")))
    return sorted(result)


def run_gold(args: argparse.Namespace, controller: ProductionMultimodalController, output: Path) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=True)
    selected, evaluator = choose_gold_workload()
    manifest = load_manifest(FROZEN_P / "corpus_manifest.jsonl")
    plans: list[dict[str, Any]] = []
    for row in selected:
        qid = str(row["qid"])
        gold = evaluator[qid]
        required = support_ids(gold)
        plans.append(
            {
                "qid": qid,
                "question_type": gold.get("question_type"),
                "required_modalities": gold.get("required_modalities"),
                "required_support_ids": required,
                "required_support_count": len(required),
                "capacity_feasible_5": len(required) <= 5,
                "previous_replay_rejected": qid in set(previous_rejections()),
                "gold_scope": gold.get("gold_scope"),
            }
        )
    (output / "gold_reader_plans.json").write_text(json.dumps(plans, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    records = []
    for index, row in enumerate(selected, start=1):
        qid = str(row["qid"])
        gold = evaluator[qid]
        evidence = [
            evidence_from_manifest(cid, manifest, assembly="m16r_gold_evaluator_only")
            for cid in support_ids(gold)
        ]
        record = answer_record(
            controller=controller,
            qid=qid,
            question=str(gold["question"]),
            gold=gold,
            evidence=evidence,
            arm="gold_only",
            output_dir=output,
            request_label=f"gold_{index:02d}",
            capacity_feasible_5=len(evidence) <= 5,
            expanded_budget_used=len(evidence) > 5,
        )
        records.append(record)
        print(json.dumps({"phase": "gold_reader", "qid": qid, "state": record.get("state"), "completed": index, "total": len(selected)}, sort_keys=True), flush=True)
    return summarize_gold(records, plans)


def run_packaging(args: argparse.Namespace, controller: ProductionMultimodalController, output: Path) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=True)
    selected, evaluator = choose_packaging_workload()
    manifest = load_manifest(FROZEN_O / "corpus_manifest.jsonl")
    plans: list[dict[str, Any]] = []
    plan_by_qid: dict[str, dict[str, Any]] = {}
    for row in selected:
        qid = str(row["qid"])
        gold = evaluator[qid]
        selected_ids = list(row["_selected_ids_for_m16r"])
        evidence = [evidence_from_manifest(cid, manifest, assembly="m16r_preserved_m16p_selected_trace") for cid in selected_ids]
        plan = {
            "qid": qid,
            "question_type": gold.get("question_type"),
            "required_modalities": gold.get("required_modalities"),
            "required_support_ids": support_ids(gold),
            "selected_ids": selected_ids,
            "selected_evidence": evidence_hashes(evidence),
            "selected_image_count": sum(cid.startswith("image:") for cid in selected_ids),
            "selection_source": "evaluation-data/m16p/dev_baseline",
            "historically_evaluated": True,
        }
        plans.append(plan)
        plan_by_qid[qid] = {"gold": gold, "evidence": evidence}
    (output / "packaging_plans.json").write_text(json.dumps(plans, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    records: list[dict[str, Any]] = []
    for index, row in enumerate(selected, start=1):
        qid = str(row["qid"])
        gold = plan_by_qid[qid]["gold"]
        evidence = plan_by_qid[qid]["evidence"]
        for arm, enabled in (("legacy_single_image", False), ("m16o_cap5", True)):
            set_reader_environment(native_packaging=enabled, fingerprint_key=f"m16r-packaging-{arm}-v1")
            record = answer_record(
                controller=controller,
                qid=qid,
                question=str(gold["question"]),
                gold=gold,
                evidence=evidence,
                arm=arm,
                output_dir=output,
                request_label=f"pack_{index:02d}_{arm}",
                capacity_feasible_5=len(evidence) <= 5,
                expanded_budget_used=False,
            )
            records.append(record)
            print(json.dumps({"phase": "packaging", "arm": arm, "qid": qid, "state": record.get("state"), "completed": len(records), "total": len(selected) * 2}, sort_keys=True), flush=True)

    return summarize_packaging(records, plans)


def summarize_gold(records: list[dict[str, Any]], plans: list[dict[str, Any]]) -> dict[str, Any]:
    completed = [row for row in records if row.get("state") == "completed"]
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in completed:
        by_type[str(row.get("question_type"))].append(row)
    rejected = [row for row in records if row.get("state") != "completed"]
    return {
        "records": len(records),
        "completed": len(completed),
        "unresolved": len(rejected),
        "official_em_count": sum(bool(row.get("official_em")) for row in completed),
        "official_em_rate": round(sum(bool(row.get("official_em")) for row in completed) / len(completed), 4) if completed else None,
        "official_f1_mean": round(sum(float(row.get("official_f1") or 0.0) for row in completed) / len(completed), 4) if completed else None,
        "answered": sum(not bool(row.get("abstained")) for row in completed),
        "abstained": sum(bool(row.get("abstained")) for row in completed),
        "wrong_with_complete_evidence": sum(
            not bool(row.get("official_em")) and bool(row.get("physical_support_complete")) and not bool(row.get("abstained"))
            for row in completed
        ),
        "packaged_support_complete": sum(packaged_support_complete(row) for row in completed),
        "physical_support_complete": sum(bool(row.get("physical_support_complete")) for row in completed),
        "correct_with_complete_evidence": sum(bool(row.get("official_em")) and bool(row.get("physical_support_complete")) for row in completed),
        "native_image_complete": sum(bool(row.get("native_image_support_complete")) for row in completed),
        "structural_citation_valid": sum(bool(row.get("structural_citation_valid")) for row in completed),
        "canonical_release_valid": sum(bool(row.get("public_answer_is_citation_free")) and bool(row.get("typed_contract", {}).get("enabled")) for row in completed),
        "required_blocks": Counter(int(row.get("required_support_count") or 0) for row in plans),
        "capacity_infeasible_5": sum(not bool(row.get("capacity_feasible_5")) for row in plans),
        "previously_rejected_replayed": [row["qid"] for row in plans if row.get("previous_replay_rejected")],
        "latency_ms": {"p50": percentile([float(row["elapsed_ms"]) for row in completed], 0.5), "p95": percentile([float(row["elapsed_ms"]) for row in completed], 0.95)},
        "reader_latency_ms": {"p50": percentile([float(row["reader_latency_ms"]) for row in completed], 0.5), "p95": percentile([float(row["reader_latency_ms"]) for row in completed], 0.95)},
        "reader_calls": sum(int(row.get("reader_call_count") or 0) for row in records),
        "by_question_type": {
            key: {
                "n": len(value),
                "em": sum(bool(row.get("official_em")) for row in value),
                "f1_mean": round(sum(float(row.get("official_f1") or 0.0) for row in value) / len(value), 4),
                "abstained": sum(bool(row.get("abstained")) for row in value),
            }
            for key, value in sorted(by_type.items())
        },
    }


def summarize_packaging(records: list[dict[str, Any]], plans: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {"paired_cases": len(plans), "arms": {}}
    by_qid: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in records:
        by_qid[str(row.get("qid"))][str(row.get("arm"))] = row
    for arm in PACKAGING_ARMS:
        rows = [row for row in records if row.get("arm") == arm and row.get("state") == "completed"]
        result["arms"][arm] = {
            "records": len(rows),
            "unresolved": sum(row.get("arm") == arm and row.get("state") != "completed" for row in records),
            "official_em_count": sum(bool(row.get("official_em")) for row in rows),
            "official_em_rate": round(sum(bool(row.get("official_em")) for row in rows) / len(rows), 4) if rows else None,
            "official_f1_mean": round(sum(float(row.get("official_f1") or 0.0) for row in rows) / len(rows), 4) if rows else None,
            "answered": sum(not bool(row.get("abstained")) for row in rows),
            "abstained": sum(bool(row.get("abstained")) for row in rows),
            "packaged_support_complete": sum(packaged_support_complete(row) for row in rows),
            "physical_support_complete": sum(bool(row.get("physical_support_complete")) for row in rows),
            "native_image_complete": sum(bool(row.get("native_image_support_complete")) for row in rows),
            "structural_citation_valid": sum(bool(row.get("structural_citation_valid")) for row in rows),
            "canonical_release_valid": sum(bool(row.get("public_answer_is_citation_free")) and bool(row.get("typed_contract", {}).get("enabled")) for row in rows),
            "payload_count_distribution": Counter(int(row.get("payload_count") or 0) for row in rows),
            "image_byte_total": sum(int(item.get("byte_length") or 0) for row in rows for item in row.get("native_image_payloads") or []),
            "latency_ms": {"p50": percentile([float(row["elapsed_ms"]) for row in rows], 0.5), "p95": percentile([float(row["elapsed_ms"]) for row in rows], 0.95)},
            "reader_latency_ms": {"p50": percentile([float(row["reader_latency_ms"]) for row in rows], 0.5), "p95": percentile([float(row["reader_latency_ms"]) for row in rows], 0.95)},
            "reader_calls": sum(int(row.get("reader_call_count") or 0) for row in rows),
        }
    paired = []
    for qid, arms in sorted(by_qid.items()):
        a = arms.get("legacy_single_image")
        b = arms.get("m16o_cap5")
        if not a or not b or a.get("state") != "completed" or b.get("state") != "completed":
            continue
        dispatch_a = ((a.get("reader_metadata") or {}).get("reader_dispatches") or [{}])[0]
        dispatch_b = ((b.get("reader_metadata") or {}).get("reader_dispatches") or [{}])[0]
        paired.append(
            {
                "qid": qid,
                "selected_ids_equal": a.get("selected_evidence", {}).get("ordered_candidate_ids") == b.get("selected_evidence", {}).get("ordered_candidate_ids"),
                "selected_evidence_hash_equal": a.get("selected_evidence", {}).get("ordered_evidence_sha256") == b.get("selected_evidence", {}).get("ordered_evidence_sha256"),
                "prompt_hash_equal": dispatch_a.get("prompt_sha256") == dispatch_b.get("prompt_sha256"),
                "text_input_fingerprint_equal": (dispatch_a.get("evidence_contract") or {}).get("selected_evidence_ids") == (dispatch_b.get("evidence_contract") or {}).get("selected_evidence_ids"),
                "legacy_payload_count": a.get("payload_count"),
                "m16o_payload_count": b.get("payload_count"),
                "legacy_native_image_ids": a.get("native_image_ids"),
                "m16o_native_image_ids": b.get("native_image_ids"),
                "legacy_physical_complete": a.get("physical_support_complete"),
                "m16o_physical_complete": b.get("physical_support_complete"),
                "legacy_em": a.get("official_em"),
                "m16o_em": b.get("official_em"),
                "legacy_f1": a.get("official_f1"),
                "m16o_f1": b.get("official_f1"),
                "legacy_abstained": a.get("abstained"),
                "m16o_abstained": b.get("abstained"),
                "latency_delta_ms": round(float(b.get("elapsed_ms") or 0.0) - float(a.get("elapsed_ms") or 0.0), 2),
            }
        )
    result["paired"] = {
        "records": len(paired),
        "selected_id_mismatches": sum(not row["selected_ids_equal"] for row in paired),
        "selected_evidence_hash_mismatches": sum(not row["selected_evidence_hash_equal"] for row in paired),
        "prompt_hash_mismatches": sum(not row["prompt_hash_equal"] for row in paired),
        "physical_legacy_to_m16o_gain": sum(not row["legacy_physical_complete"] and row["m16o_physical_complete"] for row in paired),
        "physical_m16o_regressions": sum(row["legacy_physical_complete"] and not row["m16o_physical_complete"] for row in paired),
        "em_legacy_to_m16o_gain": sum(not row["legacy_em"] and row["m16o_em"] for row in paired),
        "em_m16o_to_legacy_loss": sum(row["legacy_em"] and not row["m16o_em"] for row in paired),
        "answer_changed_count": sum(
            row["legacy_f1"] != row["m16o_f1"]
            or row["legacy_abstained"] != row["m16o_abstained"]
            for row in paired
        ),
        "cases": paired,
    }
    return result


def run(args: argparse.Namespace) -> dict[str, Any]:
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    set_reader_environment(native_packaging=False, fingerprint_key="m16r-bootstrap-v1")
    controller = build_controller(args.generation_url, args.timeout_s)
    result: dict[str, Any] = {
        "schema": "omni-rag-m16r-validation-v1",
        "head_at_start": args.head,
        "actual_head_checked_by_runner": args.head,
        "configuration": {
            "reader_model": "Qwen/Qwen3.5-9B",
            "reader_endpoint": args.generation_url,
            "route": "QWEN_IMAGE",
            "typed_contract": "typed_answer_citations_v1",
            "answer_contract": "concise_v1",
            "canonical_release": "meta._canonical_answer_for_release used as public answer",
            "retrieval": "not invoked",
            "selector": "not invoked",
            "provider_retries": 0,
            "automatic_resends": 0,
            "concurrency": 1,
            "gold_answers_in_reader_requests": False,
            "shared_qdrant_writes": False,
        },
    }
    if args.phase in {"gold", "both"}:
        set_reader_environment(native_packaging=False, fingerprint_key="m16r-gold-reader-v1")
        result["gold_reader"] = run_gold(args, controller, output / "gold_reader")
    if args.phase in {"packaging", "both"}:
        result["packaging"] = run_packaging(args, controller, output / "packaging")
    (output / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True, default=_json_default) + "\n", encoding="utf-8")
    return result


def rebuild_summary(output: Path) -> dict[str, Any]:
    """Recompute the aggregate without dispatching any model calls."""
    summary_path = output / "summary.json"
    existing = json.loads(summary_path.read_text(encoding="utf-8"))
    gold_dir = output / "gold_reader"
    packaging_dir = output / "packaging"
    gold_records = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((gold_dir / "cases" / "gold_only").glob("*.json"))
    ]
    gold_plans = json.loads((gold_dir / "gold_reader_plans.json").read_text(encoding="utf-8"))
    packaging_records = [
        json.loads(path.read_text(encoding="utf-8"))
        for arm in PACKAGING_ARMS
        for path in sorted((packaging_dir / "cases" / arm).glob("*.json"))
    ]
    packaging_plans = json.loads((packaging_dir / "packaging_plans.json").read_text(encoding="utf-8"))
    existing["gold_reader"] = summarize_gold(gold_records, gold_plans)
    existing["packaging"] = summarize_packaging(packaging_records, packaging_plans)
    summary_path.write_text(json.dumps(existing, ensure_ascii=False, indent=2, sort_keys=True, default=_json_default) + "\n", encoding="utf-8")
    return existing


def _json_default(value: Any) -> Any:
    if isinstance(value, Counter):
        return dict(value)
    raise TypeError(f"not JSON serializable: {type(value).__name__}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("gold", "packaging", "both"), default="both")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--generation-url", default="http://127.0.0.1:8003")
    parser.add_argument("--timeout-s", type=float, default=120.0)
    parser.add_argument("--head", required=True)
    parser.add_argument("--rebuild-summary", action="store_true")
    args = parser.parse_args()
    if args.rebuild_summary:
        result = rebuild_summary(args.output.resolve())
        print(json.dumps({"head": result["head_at_start"], "gold_reader": result.get("gold_reader"), "packaging": {key: value for key, value in (result.get("packaging") or {}).items() if key != "paired"}}, indent=2, sort_keys=True, default=_json_default))
        return 0
    result = run(args)
    print(json.dumps({"head": result["head_at_start"], "gold_reader": result.get("gold_reader"), "packaging": {key: value for key, value in (result.get("packaging") or {}).items() if key != "paired"}}, indent=2, sort_keys=True, default=_json_default))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
