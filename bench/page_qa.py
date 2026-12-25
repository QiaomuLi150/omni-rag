"""Retrieval, evidence and answer quality on the DEV page questions, per question.

The 194 ViDoRe DEV questions (finance reports, page-level graded qrels) are
asked twice through the controller with the scope a client would use
(``corpus_scope="vidore_dev"``):

  1. retrieval only, 20 items back: candidate Recall@20, graded nDCG@5/10,
     MRR@10 over the reranked list;
  2. a full request: whether a relevant page reached the reasoner (evidence
     completeness), the outcome, the answer and the stage times.

Each answer is graded against ViDoRe's reference answer by the reasoner on
:8003, blind to the configuration that produced it.  The grader is the same
model family as the generator, so absolute scores are indicative; paired
comparisons between configurations are what this is for.

Questions are split by source document into ``tune`` and ``holdout``
(stable hash of the first relevant page's report), so settings can be chosen
on one half and confirmed on the other.  Cohorts come from ViDoRe's own
labels: query type and content type.

Usage (from the core_system folder):
    python -m bench.page_qa run --label m0_baseline
    MMR_RERANK_IMAGES=leaders python -m bench.page_qa run --label m0_images
    python -m bench.page_qa compare m0_baseline m0_images
"""

from __future__ import annotations

import argparse
import ast
import glob
import hashlib
import json
import math
import os
import platform
import random
import re
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("MMR_DEV_BENCH_DIR", str(ROOT.parent / "benchmarks" / "dev_unified_v2"))

from bench.dev_bench import RESULTS_DIR, load_cases  # noqa: E402

VIDORE = Path(os.environ.get(
    "MMR_VIDORE_CACHE",
    "/mnt/example/user/.cache/huggingface/datasets/vidore___vidore_v3_finance_en",
))
SCOPE = "vidore_dev"
JUDGE_URL = os.environ.get("MMR_JUDGE_URL", "http://127.0.0.1:8003")
JUDGE_MODEL = "Qwen/Qwen3-VL-8B-Instruct"
JUDGE = """You grade answers to questions about financial reports.
Question: {q}
Reference answer: {ref}
Candidate answer: {cand}
Is the candidate answer correct, i.e. does it give the same key facts/figures as the reference (wording may differ; extra correct detail is fine; a refusal or a different figure is incorrect)? Reply with JSON {{"correct": true}} or {{"correct": false}}."""
STAGES = ("routing_ms", "retrieval_total_ms", "reranking_ms", "generation_ms", "request_total_ms")
GRADER_LABEL = "provisional: same-family LLM grader (Qwen3-VL-8B grading Qwen3-VL-8B); not an independent judgement"
METRICS = ("recall@20", "ndcg@5", "ndcg@10", "mrr@10", "evidence_hit", "answered", "correct")


# ---------------------------------------------------------------------------
# Questions
# ---------------------------------------------------------------------------

def _arrow(path: str):
    import pyarrow as pa

    with pa.memory_map(path) as source:
        try:
            return pa.ipc.open_stream(source).read_all()
        except pa.ArrowInvalid:
            return pa.ipc.open_file(source).read_all()


def _labels(value: Any) -> List[str]:
    try:
        items = ast.literal_eval(str(value))
    except (ValueError, SyntaxError):
        items = [value]
    return [str(x) for x in items if x and not str(x).startswith("N/A")]


def questions() -> List[Dict[str, Any]]:
    queries = {str(r["query_id"]): r for r in _arrow(glob.glob(str(VIDORE / "queries/*/*/*.arrow"))[0]).to_pylist()}
    doc_of: Dict[str, str] = {}
    for path in sorted(glob.glob(str(VIDORE / "corpus/*/*/*.arrow"))):
        table = _arrow(path).select(["corpus_id", "doc_id"])
        doc_of.update(zip(map(str, table.column("corpus_id").to_pylist()), map(str, table.column("doc_id").to_pylist())))
    rows = []
    for case in load_cases(("ViDoRe",), 0):
        meta = queries[str(case["original_query_id"])]
        gold = {str(k): float(v) for k, v in case["ground_truth"].items() if float(v) > 0}
        first_doc = doc_of.get(sorted(gold)[0], "") if gold else ""
        rows.append({
            "case_id": case["case_id"],
            "query": str(case["query_or_question"]),
            "reference": meta["answer"],
            "gold": gold,
            "split": "holdout" if int(hashlib.sha1(first_doc.encode()).hexdigest(), 16) % 2 else "tune",
            "query_types": _labels(meta["query_types"]),
            "content_types": _labels(meta["content_type"]),
            "documents": sorted({doc_of.get(g, "") for g in gold}),
        })
    return rows


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

_BY_DOCUMENT_PAGE: Dict[Tuple[str, int], str] = {}


def _document_pages() -> Dict[Tuple[str, int], str]:
    """(report, page number in the report) -> ViDoRe corpus id."""
    if not _BY_DOCUMENT_PAGE:
        for path in sorted(glob.glob(str(VIDORE / "corpus/*/*/*.arrow"))):
            table = _arrow(path).select(["corpus_id", "doc_id", "page_number_in_doc"])
            for cid, doc, page in zip(*[table.column(c).to_pylist() for c in ("corpus_id", "doc_id", "page_number_in_doc")]):
                _BY_DOCUMENT_PAGE[(str(doc), int(page))] = str(cid)
    return _BY_DOCUMENT_PAGE


def page_id(candidate_id: Any) -> str:
    """ViDoRe corpus id of a candidate or element: vidore_123, name:vidore_123.jpg.t2, or name:report#p107[.t2]."""
    value = str(candidate_id)
    match = re.search(r"vidore_(\d+)", value)
    if match:
        return match.group(1)
    match = re.match(r"^[^:]*:(.+?)#p(\d+)", value)
    if match:
        return _document_pages().get((match.group(1), int(match.group(2))), value)
    return value


def ranking_metrics(ranked: List[str], gold: Dict[str, float]) -> Dict[str, float]:
    pages = [page_id(x) for x in ranked]
    out = {"recall@20": len(set(pages[:20]) & set(gold)) / len(gold) if gold else 0.0}
    ideal_gains = sorted(gold.values(), reverse=True)
    for k in (5, 10):
        dcg = sum((2 ** gold.get(p, 0.0) - 1) / math.log2(i + 2) for i, p in enumerate(pages[:k]))
        idcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(ideal_gains[:k]))
        out[f"ndcg@{k}"] = dcg / idcg if idcg else 0.0
    rank = next((i + 1 for i, p in enumerate(pages[:10]) if p in gold), None)
    out["mrr@10"] = 1.0 / rank if rank else 0.0
    return out


def judge(question: str, reference: str, answer: str) -> bool:
    if not answer.strip():
        return False
    body = {
        "model": JUDGE_MODEL, "temperature": 0, "max_tokens": 20,
        "messages": [{"role": "user", "content": JUDGE.format(q=question, ref=reference, cand=answer[:2000])}],
        "response_format": {"type": "json_schema", "json_schema": {"name": "grade", "schema": {
            "type": "object", "properties": {"correct": {"type": "boolean"}}, "required": ["correct"]}}},
    }
    req = urllib.request.Request(f"{JUDGE_URL}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                return bool(json.loads(json.loads(resp.read())["choices"][0]["message"]["content"])["correct"])
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2)
    return False


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------

def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16] if path.exists() else ""


def _effective_serving() -> Dict[str, Any]:
    try:
        from src.serving.effective_config import effective_serving

        return effective_serving("generation", ROOT)
    except Exception as exc:  # recorded, not fatal
        return {"error": f"{type(exc).__name__}: {exc}"}


def manifest(label: str, n: int, scope: str = SCOPE) -> Dict[str, Any]:
    def git(*args):
        try:
            return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception:
            return ""

    services = {}
    for record in sorted((ROOT / "runtime" / "model_services").glob("*.json")):
        data = json.loads(record.read_text())
        services[record.stem] = {k: data.get(k) for k in ("model_id", "model_revision", "backend_version", "physical_gpu", "port")}
    collection = {}
    try:
        from qdrant_client import QdrantClient

        from src.search.corpus_registry import registry_file

        registry = json.loads(registry_file(ROOT).read_text())
        name = registry["scopes"][scope]["collection_name"]
        info = QdrantClient(url=os.environ.get("QDRANT_URL", "http://127.0.0.1:6333")).get_collection(name)
        collection = {"name": name, "points": info.points_count}
    except Exception as exc:  # recorded, not fatal
        collection = {"error": str(exc)}
    return {
        "label": label,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        "config_digests": {p: _sha(ROOT / p) for p in ("config/runtime.env", "config/corpus_registry.json", "config/model_services.yaml")},
        "mmr_environment": {k: v for k, v in sorted(os.environ.items()) if k.startswith("MMR_")},
        "collection": collection,
        "model_services": services,
        # what the generation service really runs with (live process), not what the committed yaml says; the yaml digest above is the intended configuration only
        "effective_serving": _effective_serving(),
        "judge": JUDGE_MODEL,
        "python": platform.python_version(),
        "questions": n,
        "dataset": "vidore/vidore_v3_finance_en DEV cases from dev_unified_v2",
        "scope": scope,
        "registry": str(__import__("src.search.corpus_registry", fromlist=["registry_file"]).registry_file(ROOT)),
    }


def run(label: str, workers: int, limit: int = 0, split: str = "", scope: str = SCOPE) -> Path:
    import logging

    logging.disable(logging.WARNING)
    from src.gateway.production_controller import get_production_controller

    rows = questions()
    if split:
        rows = [r for r in rows if r["split"] == split]
    if limit:
        rows = rows[:limit]
    out = RESULTS_DIR / label
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(json.dumps(manifest(label, len(rows), scope), indent=1))
    ctrl = get_production_controller()
    lock = threading.Lock()
    done = [0]
    # keep what the reasoner wrote, also when the controller then withholds it
    raw = threading.local()
    generate = ctrl._generate_answer

    def recording_generate(*args, **kwargs):
        answer, meta = generate(*args, **kwargs)
        raw.text = answer
        return answer, meta

    ctrl._generate_answer = recording_generate

    def one(row: Dict[str, Any]) -> Dict[str, Any]:
        retrieved = ctrl.execute(query=row["query"], corpus_scope=scope, retrieval_only=True,
                                 max_evidence_segments=20, request_id=f"pq-r-{row['case_id']}")
        ranked = [e.candidate_id for e in retrieved.evidence]
        started = time.time()
        raw.text = None
        resp = ctrl.execute(query=row["query"], corpus_scope=scope, request_id=f"pq-a-{row['case_id']}")
        seconds = time.time() - started
        metrics = resp.metrics if isinstance(resp.metrics, dict) else {}
        # what reached the reasoner, also when the answer was then withheld
        delivered = [page_id(x) for x in (metrics.get("evidence_candidate_ids") or [e.candidate_id for e in (resp.evidence or [])])]
        status = getattr(resp.status, "value", str(resp.status))
        answer = resp.answer or ""
        result = {
            **{k: row[k] for k in ("case_id", "split", "query_types", "content_types")},
            **ranking_metrics(ranked, row["gold"]),
            "ranked": [page_id(x) for x in ranked],
            "delivered": delivered,
            "evidence_hit": float(any(p in row["gold"] for p in delivered)),
            "status": status,
            "answered": float(status == "ANSWERED"),
            "failure_reason": metrics.get("primary_failure_reason"),
            "fallbacks": metrics.get("fallbacks", []),
            "answer": answer,
            "reasoner_reply": raw.text,
            "correct": float(status == "ANSWERED" and judge(row["query"], row["reference"], answer)),
            "seconds": round(seconds, 3),
            "timings": {k: (metrics.get("timings") or {}).get(k) for k in STAGES},
            "claim_check": metrics.get("claim_check"),
            "query_translation": metrics.get("query_translation"),
        }
        with lock:
            done[0] += 1
            if done[0] % 20 == 0:
                print(f"  {done[0]}/{len(rows)}", flush=True)
        return result

    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(one, rows))
    with (out / "per_query.jsonl").open("w") as handle:
        for r in results:
            handle.write(json.dumps(r) + "\n")
    summary = summarise(results)
    summary["grader"] = GRADER_LABEL
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print_summary(label, summary)
    return out


# ---------------------------------------------------------------------------
# Summaries and paired comparison
# ---------------------------------------------------------------------------

def _pct(values: List[float], q: float) -> Optional[float]:
    values = sorted(v for v in values if v is not None)
    return round(values[min(len(values) - 1, int(q * (len(values) - 1) + 0.5))], 1) if values else None


def cohorts(rows: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    groups: Dict[str, List[Dict[str, Any]]] = {"all": rows}
    for r in rows:
        groups.setdefault(f"split:{r['split']}", []).append(r)
        for t in r["query_types"]:
            groups.setdefault(f"type:{t}", []).append(r)
        for t in r["content_types"]:
            groups.setdefault(f"content:{t}", []).append(r)
    return groups


def summarise(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for name, group in cohorts(rows).items():
        entry: Dict[str, Any] = {"n": len(group)}
        for m in METRICS:
            entry[m] = round(statistics.fmean(r[m] for r in group), 4)
        out[name] = entry
    out["latency_ms"] = {
        "end_to_end": {"p50": _pct([r["seconds"] * 1000 for r in rows], 0.5), "p95": _pct([r["seconds"] * 1000 for r in rows], 0.95)},
        **{s: {"p50": _pct([r["timings"].get(s) for r in rows], 0.5), "p95": _pct([r["timings"].get(s) for r in rows], 0.95)} for s in STAGES},
    }
    out["failures"] = {k: sum(1 for r in rows if r["status"] == k) for k in sorted({r["status"] for r in rows})}
    return out


def print_summary(label: str, summary: Dict[str, Any]) -> None:
    print(f"== {label}")
    print(f"{'cohort':28s} {'n':>4s} " + " ".join(f"{m:>12s}" for m in METRICS))
    for name, e in summary.items():
        if isinstance(e, dict) and "n" in e:
            print(f"{name:28s} {e['n']:4d} " + " ".join(f"{e[m]:12.3f}" for m in METRICS))
    print("latency ms", json.dumps(summary["latency_ms"]))
    print("outcomes", summary["failures"])


def _load(label: str) -> Dict[str, Dict[str, Any]]:
    path = RESULTS_DIR / label / "per_query.jsonl"
    return {r["case_id"]: r for r in map(json.loads, path.read_text().splitlines())}


def paired(a: List[float], b: List[float], draws: int = 2000, seed: int = 7) -> Dict[str, float]:
    """Mean difference b - a with a 95% paired bootstrap interval."""
    diffs = [y - x for x, y in zip(a, b)]
    rng = random.Random(seed)
    boots = sorted(statistics.fmean(rng.choice(diffs) for _ in diffs) for _ in range(draws))
    return {"delta": round(statistics.fmean(diffs), 4), "lo": round(boots[int(0.025 * draws)], 4), "hi": round(boots[int(0.975 * draws)], 4)}


def compare(base: str, cand: str, metrics=METRICS) -> Dict[str, Any]:
    a, b = _load(base), _load(cand)
    shared = sorted(set(a) & set(b))
    rows = [a[k] for k in shared]
    report: Dict[str, Any] = {}
    print(f"{base} -> {cand}: {len(shared)} shared questions; delta [95% paired bootstrap]")
    for name, group in cohorts(rows).items():
        if len(group) < 10:
            continue
        ids = [r["case_id"] for r in group]
        entry = {m: paired([a[i][m] for i in ids], [b[i][m] for i in ids]) for m in metrics}
        report[name] = {"n": len(ids), **entry}
        cells = " ".join(f"{m}={e['delta']:+.3f}[{e['lo']:+.3f},{e['hi']:+.3f}]" for m, e in entry.items())
        print(f"{name:26s} n={len(ids):3d} {cells}")
    for side, data in ((base, a), (cand, b)):
        secs = [data[k]["seconds"] * 1000 for k in shared]
        rr = [data[k]["timings"].get("reranking_ms") for k in shared]
        print(f"{side}: end-to-end p50 {_pct(secs, .5)} p95 {_pct(secs, .95)} ms; rerank p50 {_pct(rr, .5)} p95 {_pct(rr, .95)} ms")
    return report


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--label", required=True)
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--split", choices=("tune", "holdout"), default="")
    r.add_argument("--scope", default=SCOPE, help="corpus to ask (its items must name their ViDoRe page, e.g. vidore_123)")
    c = sub.add_parser("compare")
    c.add_argument("base")
    c.add_argument("cand")
    args = parser.parse_args(argv)
    if args.command == "run":
        run(args.label, args.workers, args.limit, args.split, args.scope)
    else:
        compare(args.base, args.cand)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
