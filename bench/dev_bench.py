"""Measure this system on the project's DEV-UNIFIED-v2 benchmark.

The benchmark files are read-only inputs that live in the parent tree
(``../benchmarks/dev_unified_v2``; override with ``MMR_DEV_BENCH_DIR``).  Gold
labels are used only for scoring here and are never placed in a request.

Request construction and scoring follow the parent project's runner
(``scripts/p30m_unified.py::runtime_payload`` and
``scripts/p30mb_full_baseline.py``) so numbers are comparable with its frozen
baseline.  Two request protocols are supported:

``benchmark``   the parent runner's requests: ``retrieval_k=5`` plus the
                ``p30c_task`` route hint.
``production``  what a real client sends: the question, an optional corpus
                scope and optional attached media.  No route hint and no
                ``retrieval_k``.

Usage (from the ``core_system`` folder)::

    python -m bench.dev_bench --label baseline --per-dataset 50
    python -m bench.dev_bench --label baseline --datasets ViDoRe,NFCorpus --per-dataset 0
    python -m bench.compare baseline candidate
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import re
import statistics
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = Path(os.environ.get("MMR_DEV_BENCH_DIR", str(ROOT.parent / "benchmarks" / "dev_unified_v2")))
RESULTS_DIR = ROOT / "bench" / "results"

RETRIEVAL_DATASETS = ("NFCorpus", "SciFact", "FiQA", "COCO", "MSR-VTT", "ViDoRe")
QA_DATASETS = ("DocVQA", "ChartQA", "Clotho", "FinQA", "TAT-QA")
ASR_DATASETS = ("Common Voice",)
ALL_DATASETS = RETRIEVAL_DATASETS + QA_DATASETS + ASR_DATASETS

TASK_HINTS = {
    "COCO": "image_retrieval",
    "Clotho": "audio_qa",
    "Common Voice": "speech_asr",
    "MSR-VTT": "video_retrieval",
    "ChartQA": "chart_qa",
    "DocVQA": "visual_document_qa",
    "FinQA": "financial_table_qa",
    "TAT-QA": "table_qa",
}
BENCHMARK_SCOPES = {
    "NFCorpus": "nfcorpus_dev_p30c",
    "FiQA": "fiqa_dev",
    "SciFact": "scifact_dev",
    "COCO": "coco_dev",
    "MSR-VTT": "msrvtt_dev",
}


# ---------------------------------------------------------------------------
# Cases and requests
# ---------------------------------------------------------------------------

def load_cases(datasets: Tuple[str, ...], per_dataset: int, sizes: Optional[Dict[str, int]] = None) -> List[Dict[str, Any]]:
    """Load DEV cases, keeping a stable per-dataset sample (0 = all).

    ``sizes`` overrides the sample size for individual datasets."""
    by_dataset: Dict[str, List[Dict[str, Any]]] = {name: [] for name in datasets}
    with (BENCH_DIR / "dev_cases.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            case = json.loads(line)
            name = case.get("dataset_name")
            if name not in by_dataset:
                continue
            # Only the text-query ViDoRe cases are retrieval-valid in the parent protocol.
            if name == "ViDoRe" and case.get("modality") != "text":
                continue
            by_dataset[name].append(case)
    selected: List[Dict[str, Any]] = []
    for name in datasets:
        rows = sorted(by_dataset[name], key=lambda c: hashlib.sha1(c["case_id"].encode()).hexdigest())
        limit = (sizes or {}).get(name, per_dataset)
        selected.extend(rows[:limit] if limit > 0 else rows)
    return selected


def build_request(case: Dict[str, Any], protocol: str) -> Dict[str, Any]:
    """Build the request for one case; never includes gold labels or target IDs."""
    dataset = str(case["dataset_name"])
    task_type = str(case.get("task_type") or "")
    retrieval = task_type.endswith("retrieval")
    request: Dict[str, Any] = {
        "query": "Transcribe the supplied audio." if dataset == "Common Voice" else str(case["query_or_question"]),
        "retrieval_only": retrieval,
        "request_options": {},
    }
    filters: Dict[str, Any] = {}
    if protocol == "benchmark":
        request["request_options"]["retrieval_k"] = 5
        if dataset == "ViDoRe":
            filters["p30c_task"] = "visual_document_retrieval"
        elif dataset in TASK_HINTS:
            filters["p30c_task"] = TASK_HINTS[dataset]
        elif task_type == "text_retrieval":
            filters["p30c_task"] = "text_retrieval"
    if filters:
        request["filters"] = filters

    if dataset == "ViDoRe":
        request["corpus_scope"] = "vidore_dev"
    elif dataset in BENCHMARK_SCOPES:
        request["corpus_scope"] = BENCHMARK_SCOPES[dataset]

    meta = dict(case.get("metadata") or {})
    if dataset == "FinQA":
        request["source_context"] = {key: meta[key] for key in ("table", "pre_text", "post_text") if meta.get(key)}
    elif dataset == "TAT-QA":
        request["source_context"] = {key: meta[key] for key in ("table", "paragraphs") if meta.get(key)}

    media_path = case.get("source_asset_path")
    role = case.get("runtime_media_role")
    # Retrieval cases must never send the target asset as the query media.
    if media_path and role in {"image", "audio", "video"} and not retrieval:
        request[role] = media_path

    text = json.dumps(request, ensure_ascii=False)
    assert not any(tok in text for tok in ("ground_truth", "relevant_corpus_ids", "gold_inds", "\"program\"")), "gold leak"
    return request


# ---------------------------------------------------------------------------
# Scoring (same definitions as the parent runner)
# ---------------------------------------------------------------------------

def clean_text(value: Any) -> str:
    value = re.sub(r"\[[^\]]+\]", " ", str(value or ""))
    value = re.sub(r"[^a-zA-Z0-9%+\-.]+", " ", value.lower())
    return " ".join(value.split())


def _levenshtein(a: List[str], b: List[str]) -> int:
    previous = list(range(len(b) + 1))
    for i, token_a in enumerate(a, 1):
        current = [i]
        for j, token_b in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (token_a != token_b)))
        previous = current
    return previous[-1]


def wer(reference: str, hypothesis: str) -> float:
    ref, hyp = clean_text(reference).split(), clean_text(hypothesis).split()
    if not ref:
        return 0.0 if not hyp else 1.0
    return _levenshtein(ref, hyp) / len(ref)


def cer(reference: str, hypothesis: str) -> float:
    ref = list(clean_text(reference).replace(" ", ""))
    hyp = list(clean_text(hypothesis).replace(" ", ""))
    return _levenshtein(ref, hyp) / max(1, len(ref))


def _aliases(case: Dict[str, Any]) -> List[str]:
    gold = case.get("ground_truth")
    if isinstance(gold, list):
        return [str(x) for x in gold]
    if isinstance(gold, dict) or gold is None:
        return []
    return [str(gold)]


def answer_correct(case: Dict[str, Any], answer: str) -> Optional[bool]:
    """Parent-runner answer check: lenient containment plus 1% numeric tolerance."""
    if case["dataset_name"] == "Common Voice":
        return wer(str(case.get("ground_truth", "")), answer) <= 0.20
    aliases = _aliases(case)
    if isinstance(case.get("ground_truth"), dict):
        return None
    candidate = clean_text(answer)
    if not candidate or not aliases:
        return False
    for alias in aliases:
        target = clean_text(alias)
        if target and (target == candidate or target in candidate or candidate in target):
            return True
        try:
            target_value = float(target.replace("%", "").replace(",", ""))
            numbers = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", candidate.replace("%", ""))
            if numbers and abs(target_value - float(numbers[-1].replace(",", ""))) <= max(0.01, abs(target_value) * 0.01):
                return True
        except Exception:
            pass
    return False


def answer_correct_strict(case: Dict[str, Any], answer: str) -> Optional[bool]:
    """Stricter check used alongside the parent one: a gold alias must appear in
    the answer on word boundaries (or match numerically).  An answer that is
    merely a fragment of the gold text does not count."""
    aliases = _aliases(case)
    if not aliases:
        return None
    candidate = clean_text(answer)
    if not candidate:
        return False
    padded = f" {candidate} "
    for alias in aliases:
        target = clean_text(alias)
        if not target:
            continue
        if f" {target} " in padded:
            return True
        try:
            target_value = float(target.replace("%", "").replace(",", ""))
        except ValueError:
            continue
        for number in re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", candidate.replace("%", "")):
            try:
                if abs(target_value - float(number.replace(",", ""))) <= max(0.01, abs(target_value) * 0.01):
                    return True
            except ValueError:
                continue
    return False


def target_ids(case: Dict[str, Any]) -> set:
    result = set()
    for raw in case.get("relevant_corpus_ids", []):
        text = str(raw)
        result.add(text)
        if ":" in text:
            result.add(text.split(":", 1)[1])
    return result


def canonical_targets(case: Dict[str, Any]) -> set:
    return {str(raw).split(":", 1)[1] if ":" in str(raw) else str(raw) for raw in case.get("relevant_corpus_ids", [])}


def id_match(candidate_id: str, targets: set, dataset: str) -> bool:
    value = str(candidate_id)
    variants = {value}
    if ":" in value:
        variants.add(value.split(":", 1)[1])
    if dataset == "MSR-VTT" and "_seg_" in value:
        variants.add(value.split("_seg_", 1)[0])
    if dataset == "ViDoRe" and value.startswith("vidore_"):
        variants.add(value[len("vidore_"):])
    return bool(variants & targets)


def scored_identity(candidate_id: str, dataset: str) -> str:
    value = str(candidate_id)
    if ":" in value:
        value = value.split(":", 1)[1]
    if dataset == "MSR-VTT" and "_seg_" in value:
        return value.split("_seg_", 1)[0]
    if dataset == "ViDoRe" and value.startswith("vidore_"):
        return value[len("vidore_"):]
    return value


def retrieval_metrics(case: Dict[str, Any], ranked: List[str]) -> Dict[str, float]:
    dataset = case["dataset_name"]
    targets = canonical_targets(case)
    ranked = ranked[:20]
    out: Dict[str, float] = {}
    for k in (1, 5, 10, 20):
        out[f"hit@{k}"] = 1.0 if any(id_match(x, targets, dataset) for x in ranked[:k]) else 0.0
    rank = next((i + 1 for i, x in enumerate(ranked[:10]) if id_match(x, targets, dataset)), None)
    out["mrr@10"] = 1.0 / rank if rank else 0.0
    seen: set = set()
    dcg = 0.0
    for i, candidate in enumerate(ranked[:10]):
        if not id_match(candidate, targets, dataset):
            continue
        identity = scored_identity(candidate, dataset)
        if identity in seen:
            continue
        seen.add(identity)
        dcg += 1.0 / math.log2(i + 2)
    relevant = len([x for x in targets if x])
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(10, max(1, relevant))))
    out["ndcg@10"] = dcg / ideal if ideal else 0.0
    return out


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------

_controller = None
_controller_lock = threading.Lock()
_thread_state = threading.local()


def _get_controller():
    """Build the controller once and record what the reasoner wrote for each request.

    The controller discards the reasoner's text when it withholds an answer;
    keeping it here shows why an answer was withheld.
    """
    global _controller
    with _controller_lock:
        if _controller is None:
            from src.gateway.production_controller import get_production_controller

            _controller = get_production_controller()
            generate = _controller._generate_answer

            def recording_generate(*args, **kwargs):
                answer, meta = generate(*args, **kwargs)
                _thread_state.raw_answer = answer
                return answer, meta

            _controller._generate_answer = recording_generate
    return _controller


def run_in_process(request: Dict[str, Any], request_id: str, deadline: float) -> Dict[str, Any]:
    """Call the controller the same way ``api/routes/search.py`` does."""
    controller = _get_controller()
    options = request.get("request_options") or {}
    _thread_state.raw_answer = None
    response = controller.execute(
        query=request["query"],
        corpus_scope=request.get("corpus_scope"),
        document_ids=request.get("document_ids"),
        image=request.get("image"),
        audio=request.get("audio"),
        video=request.get("video"),
        filters=request.get("filters"),
        source_context=request.get("source_context"),
        retrieval_only=bool(request.get("retrieval_only")),
        custom_deadline_seconds=deadline,
        request_id=request_id,
        reranker_bypass_mode=options.get("reranker_bypass_mode", "off"),
        enable_adaptive_k=options.get("enable_adaptive_k", False),
        enable_page_expansion=options.get("enable_page_expansion", False),
        retrieval_k=options.get("retrieval_k"),
        max_evidence_segments=options.get("max_evidence_segments"),
        enable_context_budget=options.get("enable_context_budget"),
        context_budget_mode=options.get("context_budget_mode"),
    )
    telemetry = response.metrics if isinstance(response.metrics, dict) else {}
    return {
        "status": getattr(response.status, "value", str(response.status)),
        "outcome": getattr(response.outcome, "value", str(response.outcome)),
        "answer": response.answer or "",
        "route": telemetry.get("route_selected"),
        "reason": telemetry.get("routing_reason"),
        "primary_failure_reason": telemetry.get("primary_failure_reason"),
        "evidence_ids": [str(e.candidate_id or e.evidence_id) for e in response.evidence],
        "ledger_ids": [str(row.get("candidate_id")) for row in telemetry.get("stage_ledger", []) if row.get("candidate_id")],
        "citation_ids": [str(c.candidate_id or c.evidence_id) for c in response.citations],
        "timings": telemetry.get("timings") or {},
        "rerank_status": telemetry.get("rerank_status"),
        "fallbacks": telemetry.get("fallbacks") or [],
        "verifier": telemetry.get("citation_verifier_status"),
        "raw_answer": (getattr(_thread_state, "raw_answer", None) or "")[:400],
    }


def run_http(gateway: str, request: Dict[str, Any], request_id: str, deadline: float) -> Dict[str, Any]:
    import requests

    result = requests.post(
        gateway.rstrip("/") + "/v1/search",
        json=request,
        headers={"X-Request-ID": request_id, "X-Request-Timeout": str(deadline)},
        timeout=(10, deadline + 10),
    )
    try:
        body = result.json()
    except Exception:
        body = {}
    if result.status_code >= 400:
        raise RuntimeError(f"HTTP_{result.status_code}: {str(body)[:200]}")
    telemetry = body.get("telemetry") or {}
    return {
        "status": body.get("status"),
        "outcome": body.get("outcome"),
        "answer": body.get("answer") or "",
        "route": body.get("route") or telemetry.get("route_selected"),
        "reason": telemetry.get("routing_reason"),
        "primary_failure_reason": body.get("primary_failure_reason"),
        "evidence_ids": [str(e.get("candidate_id") or e.get("evidence_id")) for e in body.get("evidence") or []],
        "ledger_ids": [str(row.get("candidate_id")) for row in telemetry.get("stage_ledger", []) if row.get("candidate_id")],
        "citation_ids": [str(c.get("candidate_id") or c.get("evidence_id")) for c in body.get("citations") or []],
        "timings": telemetry.get("timings") or body.get("timings_ms") or {},
        "rerank_status": telemetry.get("rerank_status"),
        "fallbacks": telemetry.get("fallbacks") or [],
    }


def run_case(case: Dict[str, Any], protocol: str, gateway: Optional[str], deadline: float) -> Dict[str, Any]:
    dataset = case["dataset_name"]
    request = build_request(case, protocol)
    request_id = "bench_" + hashlib.sha1(case["case_id"].encode()).hexdigest()[:16]
    started = time.perf_counter()
    row: Dict[str, Any] = {"case_id": case["case_id"], "dataset": dataset, "protocol": protocol}
    try:
        out = run_http(gateway, request, request_id, deadline) if gateway else run_in_process(request, request_id, deadline)
        row.update(out)
        row["error"] = None
    except Exception as exc:  # recorded, never hidden
        row.update({"status": "ERROR", "answer": "", "route": None, "ledger_ids": [], "evidence_ids": [], "citation_ids": []})
        row["error"] = f"{type(exc).__name__}: {str(exc)[:240]}"
    row["latency_ms"] = round((time.perf_counter() - started) * 1000.0, 1)

    if dataset in RETRIEVAL_DATASETS:
        ranked = row.get("ledger_ids") or row.get("evidence_ids") or []
        row["metrics"] = retrieval_metrics(case, ranked)
        row["returned"] = len(ranked)
    elif dataset in ASR_DATASETS:
        reference = str(case.get("ground_truth", ""))
        row["metrics"] = {
            "wer": wer(reference, row.get("answer", "")),
            "cer": cer(reference, row.get("answer", "")),
            "wer_le_0.2": 1.0 if answer_correct(case, row.get("answer", "")) else 0.0,
        }
    else:
        row["metrics"] = {
            "correct": 1.0 if answer_correct(case, row.get("answer", "")) else 0.0,
            "strict_correct": 1.0 if answer_correct_strict(case, row.get("answer", "")) else 0.0,
        }
    row["answer"] = (row.get("answer") or "")[:400]
    return row


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def _pct(values: List[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))]


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    summary: Dict[str, Any] = {}
    for dataset in ALL_DATASETS:
        subset = [r for r in rows if r["dataset"] == dataset]
        if not subset:
            continue
        latencies = [r["latency_ms"] for r in subset]
        metric_names = sorted({name for r in subset for name in (r.get("metrics") or {})})
        entry: Dict[str, Any] = {
            "n": len(subset),
            "errors": sum(1 for r in subset if r.get("error")),
            "metrics": {name: round(statistics.fmean(r["metrics"].get(name, 0.0) for r in subset), 4) for name in metric_names},
            "latency_ms": {
                "mean": round(statistics.fmean(latencies), 1),
                "p50": round(_pct(latencies, 0.50), 1),
                "p95": round(_pct(latencies, 0.95), 1),
            },
            "routes": dict(Counter(str(r.get("route")) for r in subset)),
            "statuses": dict(Counter(str(r.get("status")) for r in subset)),
        }
        failures = Counter(str(r.get("primary_failure_reason")) for r in subset if r.get("primary_failure_reason") not in (None, "NONE"))
        if failures:
            entry["failure_reasons"] = dict(failures)
        summary[dataset] = entry
    return summary


PRIMARY = {
    "NFCorpus": "hit@5", "SciFact": "hit@5", "FiQA": "hit@5", "COCO": "hit@5", "MSR-VTT": "hit@5", "ViDoRe": "hit@5",
    "DocVQA": "correct", "ChartQA": "correct", "Clotho": "correct", "FinQA": "correct", "TAT-QA": "correct",
    "Common Voice": "wer",
}


def print_summary(summary: Dict[str, Any]) -> None:
    print(f"{'dataset':13s} {'n':>4s} {'err':>3s}  {'primary':>18s}  {'other':40s} {'mean ms':>8s} {'p95 ms':>8s}  routes")
    for dataset, entry in summary.items():
        primary = PRIMARY[dataset]
        value = entry["metrics"].get(primary)
        if dataset in RETRIEVAL_DATASETS:
            other = f"hit@1={entry['metrics'].get('hit@1')} mrr@10={entry['metrics'].get('mrr@10')}"
        elif dataset in ASR_DATASETS:
            other = f"cer={entry['metrics'].get('cer')} wer<=0.2={entry['metrics'].get('wer_le_0.2')}"
        else:
            other = f"strict={entry['metrics'].get('strict_correct')}"
        print(
            f"{dataset:13s} {entry['n']:4d} {entry['errors']:3d}  {primary + '=' + str(value):>18s}  {other:40s} "
            f"{entry['latency_ms']['mean']:8.0f} {entry['latency_ms']['p95']:8.0f}  {entry['routes']}"
        )
        if entry.get("failure_reasons"):
            print(f"{'':13s} withheld or failed: {entry['failure_reasons']}")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--label", required=True, help="name of this run; results go to bench/results/<label>/")
    parser.add_argument("--per-dataset", type=int, default=50, help="cases per dataset (0 = all)")
    parser.add_argument("--sizes", default="", help='per-dataset overrides, e.g. "Clotho=60,Common Voice=150"')
    parser.add_argument("--datasets", default=",".join(ALL_DATASETS))
    parser.add_argument("--protocol", choices=("benchmark", "production"), default="benchmark")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--deadline", type=float, default=60.0)
    parser.add_argument("--gateway", default=None, help="base URL of a running gateway; default runs the controller in-process")
    args = parser.parse_args(argv)

    os.chdir(ROOT)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    logging.disable(logging.WARNING)
    try:
        from src.runtime_config import load_runtime_env

        load_runtime_env()
    except ImportError:  # measuring a version that predates the settings file
        pass

    datasets = tuple(name.strip() for name in args.datasets.split(",") if name.strip())
    unknown = [name for name in datasets if name not in ALL_DATASETS]
    if unknown:
        parser.error(f"unknown datasets: {unknown}")
    sizes: Dict[str, int] = {}
    for item in args.sizes.split(","):
        if "=" in item:
            name, value = item.rsplit("=", 1)
            sizes[name.strip()] = int(value)
    cases = load_cases(datasets, args.per_dataset, sizes)
    print(f"cases: {len(cases)} from {BENCH_DIR}  protocol={args.protocol}  mode={'http ' + args.gateway if args.gateway else 'in-process'}")

    if not args.gateway:
        # Build the controller and open its connections before timing anything,
        # so start-up cost is not reported as request latency.
        _get_controller().gateway.embed_text(["warm up"])

    started = time.time()
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        rows = list(pool.map(lambda c: run_case(c, args.protocol, args.gateway, args.deadline), cases))
    elapsed = time.time() - started

    summary = summarize(rows)
    out_dir = RESULTS_DIR / args.label
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "cases.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    meta = {
        "label": args.label,
        "protocol": args.protocol,
        "per_dataset": args.per_dataset,
        "sizes": sizes,
        "datasets": list(datasets),
        "mode": "http" if args.gateway else "in-process",
        "workers": args.workers,
        "cases": len(rows),
        "elapsed_seconds": round(elapsed, 1),
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (out_dir / "summary.json").write_text(json.dumps({"meta": meta, "datasets": summary}, indent=1), encoding="utf-8")
    print_summary(summary)
    print(f"\n{len(rows)} cases in {elapsed:.0f}s -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
