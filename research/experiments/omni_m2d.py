"""M2-D: the first complete retrieval-to-answer smoke test -- up to 12 DEV questions from already-indexed corpora through the isolated omni app (retrieval, reranking, evidence selection, Qwen generation).

    python -m research.experiments.omni_m2d preflight [--out DIR]                       # offline: the candidate pools, eligibility, label coverage, planned use versus the caps
    python -m research.experiments.omni_m2d rehearse  [--out DIR]                       # the whole harness with NO upstream (every proxy refuses everything)
    python -m research.experiments.omni_m2d run --authorized-by NAME [--out DIR]         # LIVE: the owner's M2-D authorization; caps are constants
    python -m research.experiments.omni_m2d rescore DIR                                 # offline: derive the scores again from the saved raw responses

Stack and safeguards are those of ``bench.omni_pilot`` / ``research.experiments.omni_m2c`` (own process on a loopback port, API key, outbound guard limited to the proxy ports, CUDA hidden, HF offline, Qdrant read-only, recorder
on, Whisper fallback blocked) with these caps: embedding 24, reranker 36, Qdrant 60 reads (0 writes), Qwen 16, MiniCPM-o 0 (no upstream at all: any contact is refused and ends the run).  Concurrency 1, one attempt
per request, no retry.  Before the app starts, read-only Qdrant calls THROUGH THE COUNTING PROXY confirm that the gold ids of every candidate case exist in the indexed collection and that every indexed page image
of the visual scope lies in the approved media root (the root is exactly the folder(s) holding those images).  Two canary requests run first; the rest follow only if the canaries show no critical
infrastructure or evidence-delivery problem.  Nothing is fixed or reconfigured between requests.

Labels: the BEIR sets (NFCorpus, SciFact, FiQA) and ViDoRe carry RELEVANCE judgments only; retrieval metrics are scored for all.  The ViDoRe v3 source also carries a reference answer per query; it is read
only for scoring (never sent) and only the ViDoRe questions get an answer check.  No answer label is created for any other dataset.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import requests  # noqa: E402

from bench import dev_bench as db  # noqa: E402
from research.experiments import omni_m2c as m2c  # noqa: E402
from bench import omni_pilot as pl  # noqa: E402
from bench import omni_smoke as sm  # noqa: E402
from bench.omni_stage2 import first_stage_scores, gold_trace, id_shape, lenient_hit, load_record, pct  # noqa: E402
from src.omni import media as md  # noqa: E402

CAPS_M2D = {"embedding": 24, "reranker": 36, "qdrant": 60, "reasoner": 16, "minicpmo": 0}
PLAN = (("FiQA", 3), ("SciFact", 3), ("NFCorpus", 2), ("ViDoRe", 4))                  # 12 requests; each dataset also gets 2 SPARES (used only if an index check removes a case)
SPARES = 2
# run order: canaries first (one text, one visual), then interleaved so that a budget trim removes the tail evenly
RUN_ORDER = ("FiQA", "ViDoRe", "SciFact", "ViDoRe", "NFCorpus", "FiQA", "ViDoRe", "SciFact", "NFCorpus", "FiQA", "ViDoRe", "SciFact")
N_CANARIES = 2
SCOPE = {"FiQA": "fiqa_dev", "SciFact": "scifact_dev", "NFCorpus": "nfcorpus_dev_p30c", "ViDoRe": "vidore_dev"}
COLLECTION = {"FiQA": "p30c_fiqa_v1", "SciFact": "p30c_scifact_v1", "NFCorpus": "p30c_nfcorpus_v1", "ViDoRe": "p11_vidore_v3_v0001"}
# planned per-request use (M2-B measured retrieval: 1 embedding, 1 rerank pass for text / 2 for ViDoRe, 2-3 Qdrant reads; one Qwen call; Qwen may be asked again when the evidence overflows its context)
PLANNED = {"text": {"embedding": 1, "reranker": 1, "qdrant": 3, "reasoner": 1, "minicpmo": 0}, "visual": {"embedding": 1, "reranker": 2, "qdrant": 3, "reasoner": 1, "minicpmo": 0}}
CEILING = {"text": {"embedding": 1, "reranker": 2, "qdrant": 4, "reasoner": 1, "minicpmo": 0}, "visual": {"embedding": 1, "reranker": 2, "qdrant": 4, "reasoner": 2, "minicpmo": 0}}
PRE_RUN_QDRANT_READS = 4                                                                  # one existence scroll per dataset, the visual one also lists every indexed page image
REVIEW_WAIT_S = 1500                                                                       # how long the harness waits for the canary review decision before stopping
CLIENT_PROBE = 1                                                                          # the Qdrant client's version probe when the controller is built


def kind_of(dataset: str) -> str:
    return "visual" if dataset == "ViDoRe" else "text"


# ------------------------------------------------------------------------------------------------- ViDoRe reference answers (scoring only)
def _arrow(path: str):
    import pyarrow as pa

    with pa.memory_map(path) as src:
        try:
            return pa.ipc.open_stream(src).read_all()
        except pa.ArrowInvalid:
            return pa.ipc.open_file(src).read_all()


_VIDORE: Dict[str, Any] = {}


def vidore_ref(case: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The source dataset's own reference answer for one DEV ViDoRe query (language, types, ``answer``, ``raw_answers``).  Read from the local copy named in the DEV case; NEVER put in a request."""
    p = case["metadata"]["query_source"]
    if p not in _VIDORE:
        t = _arrow(p)
        _VIDORE[p] = (t, {str(q): i for i, q in enumerate(t.column("query_id").to_pylist())})
    t, idx = _VIDORE[p]
    i = idx.get(str(case["original_query_id"]))
    if i is None:
        return None
    g = lambda n: t.column(n)[i].as_py() if n in t.schema.names else None
    qt = g("query_types")
    return {"language": g("language"), "query_types": qt if isinstance(qt, list) else [qt], "answer": g("answer"), "raw_answers": g("raw_answers")}


# ------------------------------------------------------------------------------------------------- selection (fixed before any request)
def eligible(dataset: str, case: Dict[str, Any]) -> bool:
    q = case["query_or_question"].strip()
    if not case.get("relevant_corpus_ids") or not q:
        return False
    if dataset in ("FiQA", "NFCorpus"):
        return q.endswith("?") and len(q.split()) >= 5
    if dataset == "SciFact":
        return len(q.split()) >= 6
    if dataset == "ViDoRe":
        r = vidore_ref(case)
        return bool(r and r["answer"] and r["language"] == "english" and set(r["query_types"]) & {"numerical", "boolean"})
    return False


def pools() -> Dict[str, List[Dict[str, Any]]]:
    """Per dataset: the DEV cases that pass the fixed eligibility filter, in the benchmark's own deterministic order (sha1 of the case id); the first ``n + SPARES`` form the pool."""
    need = dict(PLAN)
    return {ds: [c for c in db.load_cases((ds,), 0) if eligible(ds, c)][:need[ds] + SPARES] for ds in need}


def request_for(case: Dict[str, Any]) -> Dict[str, Any]:
    """Question + corpus scope only: no evidence, no source_context, no retrieval_only, no label."""
    return {"query": case["query_or_question"].strip(), "corpus_scope": SCOPE[case["dataset_name"]], "request_options": {}}


def gold_variants(case: Dict[str, Any]) -> List[str]:
    """Every spelling of a gold id the index could use: bare, 'Dataset:id', 'vidore_id'."""
    out: List[str] = []
    for raw in case["relevant_corpus_ids"]:
        bare = db.scored_identity(raw, case["dataset_name"])
        for v in (bare, f"{case['dataset_name']}:{bare}", f"vidore_{bare}" if case["dataset_name"] == "ViDoRe" else bare):
            if v not in out:
                out.append(v)
    return out


# ------------------------------------------------------------------------------------------------- offline preflight
def preflight(caps: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
    caps = caps or CAPS_M2D
    checks: List[Dict[str, Any]] = []

    def add(name: str, ok: bool, detail: Any = "") -> None:
        checks.append({"check": name, "ok": bool(ok), "detail": detail})

    pl_ = pools()
    reg = json.loads((ROOT / "config" / "corpus_registry.json").read_text())["scopes"]
    reservation = json.loads((db.BENCH_DIR / "final_eval_reservation_manifest.json").read_text())
    manifest = json.loads((db.BENCH_DIR / "corpus_manifest.json").read_text())
    corpus_ids = {x["corpus_id"] for x in manifest}
    dev_ids = {c["case_id"] for ds in SCOPE for c in db.load_cases((ds,), 0)}
    need = dict(PLAN)
    for ds, cs in pl_.items():
        add(f"{ds}: pool of {need[ds] + SPARES} eligible DEV cases", len(cs) == need[ds] + SPARES, len(cs))
        e = reg.get(SCOPE[ds])
        add(f"{ds}: scope {SCOPE[ds]} is selectable, explicit-only, collection {COLLECTION[ds]}", bool(e) and e["request_selectable"] and e["authorization_mode"] == "explicit_scope_only" and e["collection_name"] == COLLECTION[ds],
            (e or {}).get("collection_name"))
        for c in cs:
            req = request_for(c)
            lk = sm.leak_check(c, {**req, "retrieval_only": False})
            add(f"{c['case_id']}: DEV, not reserved FINAL, relevance gold in corpus_manifest, no gold or evidence in the request",
                c["case_id"] in dev_ids and c["case_id"] not in reservation.get("reserved_case_ids", []) and c["original_source_id"] not in reservation.get("reserved_source_ids", [])
                and all(i in corpus_ids for i in c["relevant_corpus_ids"]) and not lk["errors"] and set(req) == {"query", "corpus_scope", "request_options"}, lk["errors"][:2])
    # label coverage, stated before anything runs
    cov = {ds: {"relevance_judgments": True, "answer_labels": ds == "ViDoRe", "answer_label_source": "ViDoRe v3 source `answer` / `raw_answers` (human-verified reference answers; scoring only)" if ds == "ViDoRe" else None}
           for ds in pl_}
    # planned use
    seq = list(RUN_ORDER)
    exp, ceil = Counter(), Counter()
    for ds in seq:
        exp.update(PLANNED[kind_of(ds)])
        ceil.update(CEILING[kind_of(ds)])
    exp["qdrant"] += PRE_RUN_QDRANT_READS + CLIENT_PROBE
    ceil["qdrant"] += PRE_RUN_QDRANT_READS + CLIENT_PROBE
    for k in caps:
        add(f"expected use of {k} ({exp[k]}) fits the cap ({caps[k]})", exp[k] <= caps[k])
    for k in caps:
        add(f"ceiling use of {k} ({ceil[k]}) fits the cap ({caps[k]})", ceil[k] <= caps[k], "ceiling = the most a request is planned to use; Qwen may be called again when evidence overflows its context")
    add("MiniCPM-o has cap 0 (no upstream)", caps["minicpmo"] == 0)
    add("run order lists exactly the planned 12 requests, canaries first (one text, one visual)", sorted(Counter(RUN_ORDER).items()) == sorted(PLAN) and kind_of(RUN_ORDER[0]) != kind_of(RUN_ORDER[1]), RUN_ORDER[:2])
    return {"checks": checks, "ok": all(c["ok"] for c in checks), "caps": caps, "pools": {ds: [{"case_id": c["case_id"], "query": c["query_or_question"][:160], "n_gold": len(c["relevant_corpus_ids"])} for c in cs] for ds, cs in pl_.items()},
            "label_coverage": cov, "expected_use": dict(exp), "ceiling_use": dict(ceil)}


# ------------------------------------------------------------------------------------------------- read-only Qdrant checks through the counting proxy
def qdrant_scroll(base: str, collection: str, flt: Optional[Dict[str, Any]], include: List[str], limit: int = 10000) -> Dict[str, Any]:
    body: Dict[str, Any] = {"limit": limit, "with_payload": {"include": include}, "with_vector": False}
    if flt:
        body["filter"] = flt
    r = requests.post(f"{base}/collections/{collection}/points/scroll", json=body, timeout=60)
    r.raise_for_status()
    return r.json()["result"]


def index_check(base: str, pool: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    """Read-only (scroll) calls through the Qdrant counting proxy: which gold ids exist in each collection, and every indexed page image of the visual collection with whether its file exists."""
    out: Dict[str, Any] = {"calls": 0, "datasets": {}}
    for ds, cases in pool.items():
        if ds == "ViDoRe":
            res = qdrant_scroll(base, COLLECTION[ds], None, ["item_id", "image_path", "asset_path"])
            out["calls"] += 1
            pts = res["points"]
            more = res.get("next_page_offset")
            ids = {str(p["payload"].get("item_id")) for p in pts}
            imgs = {}
            for p in pts:
                ip = p["payload"].get("image_path") or p["payload"].get("asset_path")
                if ip:
                    imgs[str(p["payload"].get("item_id"))] = ip
            out["datasets"][ds] = {"points_listed": len(pts), "complete_listing": more is None, "image_paths": len(imgs), "images_missing": sorted(i for i, p in imgs.items() if not Path(p).is_file())[:10],
                                   "image_parent_dirs": sorted({str(Path(p).resolve().parent) for p in imgs.values() if Path(p).is_file()}), "_ids": ids}
        else:
            want = sorted({v for c in cases for v in gold_variants(c)})
            res = qdrant_scroll(base, COLLECTION[ds], {"must": [{"key": "item_id", "match": {"any": want}}]}, ["item_id"])
            out["calls"] += 1
            ids = {str(p["payload"].get("item_id")) for p in res["points"]}
            out["datasets"][ds] = {"points_listed": len(res["points"]), "complete_listing": res.get("next_page_offset") is None, "_ids": ids}
    return out


def gold_in_index(case: Dict[str, Any], ids: set) -> Dict[str, Any]:
    golds = [db.scored_identity(r, case["dataset_name"]) for r in case["relevant_corpus_ids"]]
    found = [g for g in golds if any(v in ids for v in (g, f"{case['dataset_name']}:{g}", f"vidore_{g}"))]
    return {"n_gold": len(golds), "found": len(found), "missing": [g for g in golds if g not in found][:5]}


def choose(pool: Dict[str, List[Dict[str, Any]]], chk: Dict[str, Any]) -> Tuple[List[Tuple[Dict[str, Any], Dict[str, Any]]], List[Dict[str, Any]]]:
    """The 12 requests in run order: the first ``n`` pool cases per dataset with at least one gold id in the index; a case dropped here is documented (``excluded``) and replaced by the next spare."""
    need = dict(PLAN)
    kept: Dict[str, List[Tuple[Dict[str, Any], Dict[str, Any]]]] = {}
    excluded: List[Dict[str, Any]] = []
    for ds, cases in pool.items():
        kept[ds] = []
        for c in cases:
            g = gold_in_index(c, chk["datasets"][ds]["_ids"])
            if g["found"] >= 1 and len(kept[ds]) < need[ds]:
                kept[ds].append((c, g))
            elif g["found"] < 1:
                excluded.append({"case_id": c["case_id"], "reason": "no gold id found in the indexed collection", "gold_in_index": g})
    nxt = defaultdict(int)
    order = []
    for ds in RUN_ORDER:
        if nxt[ds] < len(kept[ds]):
            order.append(kept[ds][nxt[ds]])
            nxt[ds] += 1
    return order, excluded


# ------------------------------------------------------------------------------------------------- per-request diagnostics
_STOPW = frozenset("""this that with from have has had were was are been being which their there these those would could should about into than then also such other more most some any each both over under between
while where when what whose whom will shall may might can not but and for the its our your they them his her she him who how why one two""".split())
_NUMTOK = re.compile(r"\d[\d,]*(?:\.\d+)?")
_CITE = re.compile(r"\[([^\]\s]{3,})\]")


def _nums(text: str) -> List[str]:
    out = []
    for m in _NUMTOK.findall(_CITE.sub(" ", text)):
        n = m.replace(",", "").rstrip(".")
        n = n.rstrip("0").rstrip(".") if "." in n else n
        if n and n not in out:
            out.append(n)
    return out


def _words(text: str) -> List[str]:
    return [w for w in re.findall(r"[a-z][a-z\-]{3,}", _CITE.sub(" ", text).lower()) if w not in _STOPW]


def support_check(answer: Optional[str], evidence: List[Dict[str, Any]], delivered_ids: Optional[List[str]]) -> Dict[str, Any]:
    """LEXICAL grounding diagnostics, per answer sentence: the numbers of the sentence and whether each occurs in the evidence the sentence cites / in any delivered evidence, and the share of its content words that
    occur in the cited evidence.  This finds numbers and terms that no delivered evidence contains; it does NOT establish that a sentence is semantically supported, and a cited id that was delivered is only a
    structural fact."""
    if not answer:
        return {"available": False}
    items = {str(e.get("candidate_id")): str(e.get("text") or "") for e in evidence if e.get("candidate_id")}
    deliv = [i for i in (delivered_ids if delivered_ids is not None else list(items)) if i in items]
    all_text = " ".join(items[i] for i in deliv)
    all_nums = set(_nums(all_text))
    all_words = set(_words(all_text))
    sentences = [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\[])", answer.strip()) if s.strip()]
    rows = []
    for s in sentences:
        cited = _CITE.findall(s)
        cited_text = " ".join(items.get(c, "") for c in cited)
        cn, cw = set(_nums(cited_text)), set(_words(cited_text))
        sn, sw = _nums(s), _words(s)
        rows.append({"sentence": s[:240], "cited_ids": cited, "cited_ids_delivered": [c in deliv for c in cited], "numbers": sn, "numbers_not_in_cited_evidence": [n for n in sn if n not in cn] if cited else None,
                     "numbers_not_in_any_delivered_evidence": [n for n in sn if n not in all_nums], "content_word_share_in_cited": round(sum(w in cw for w in sw) / len(sw), 2) if (cited and sw) else None,
                     "content_word_share_in_delivered": round(sum(w in all_words for w in sw) / len(sw), 2) if sw else None})
    return {"available": True, "n_sentences": len(rows), "sentences": rows, "uncited_sentences": sum(1 for r in rows if not r["cited_ids"]),
            "sentences_with_number_absent_from_all_delivered_evidence": sum(1 for r in rows if r["numbers_not_in_any_delivered_evidence"]),
            "sentences_with_number_absent_from_cited_evidence": sum(1 for r in rows if r["numbers_not_in_cited_evidence"]),
            "note": "lexical diagnostics only: a number or term found in the evidence is not proof of support, and a missing one may be a paraphrase or a computed value"}


def _ref_nums(text: str) -> List[float]:
    out = []
    for m in _NUMTOK.findall(text or ""):
        try:
            out.append(float(m.replace(",", "").rstrip(".")))
        except ValueError:
            pass
    return out


def vidore_answer_check(case: Dict[str, Any], answer: str) -> Dict[str, Any]:
    """Partial, deterministic checks against the source's reference answer (the reference is free text: this is NOT a correctness score).  ``boolean_agrees``: the first yes/no word of the answer equals the
    reference's (for boolean questions).  ``reference_numbers_found``: the share of the reference answer's numbers (as numbers, 1 % tolerance) that appear in the answer."""
    ref = vidore_ref(case)
    if not ref or not ref["answer"]:
        return {"label_available": False}
    a = sm.strip_citation_tags(answer)
    out: Dict[str, Any] = {"label_available": True, "label_source": "ViDoRe v3 reference answer", "query_types": ref["query_types"], "reference_answer": ref["answer"]}
    if "boolean" in ref["query_types"]:
        first = lambda t: next((w for w in re.findall(r"[a-zA-Z]+", t.lower()) if w in ("yes", "no")), None)
        out["boolean_agrees"] = first(a) == first(ref["answer"]) if first(ref["answer"]) else None
    rn, an = _ref_nums(ref["answer"]), _ref_nums(a)
    if rn:
        hit = [r for r in rn if any(abs(x - r) <= max(abs(r) * 0.01, 1e-9) for x in an)]
        out["reference_numbers"] = rn[:12]
        out["reference_numbers_found"] = round(len(hit) / len(rn), 2)
    out["note"] = "deterministic partial checks; semantic correctness is a separate reviewer assessment"
    return out


def stage_diagnosis(case: Dict[str, Any], tr: Dict[str, Any], gidx: Dict[str, Any]) -> Dict[str, Any]:
    """Where the first problem is, from the recorded stages (retrieval -> reranking -> packing -> reader).  Reader reasoning, answer format and semantic grounding need a reading of the answer and are NOT decided
    here (see the reviewer assessments).  Gold = the benchmark's relevance judgments."""
    if not tr["ok"]:
        return {"first_problem": "runtime", "detail": tr.get("error")}
    ds, targets = case["dataset_name"], db.canonical_targets(case)
    cands = [c["candidate_id"] for c in tr["candidates"]]
    hit = lambda ids: [i for i in ids if db.id_match(i, targets, ds)]
    gold_c = hit(cands)
    sel = tr["selected_ids"] or []
    deliv = tr["delivered_ids"] or []
    out: Dict[str, Any] = {"gold_in_candidates": len(gold_c), "gold_in_top5": len(hit(cands[:5])), "gold_in_selected": len(hit(sel)), "gold_in_delivered": len(hit(deliv)), "n_candidates": len(cands), "n_selected": len(sel),
                           "n_delivered": len(deliv), "gold_in_index_before_run": gidx}
    ranks = [g["rrf_rank"] if g["rrf_rank"] is not None else g["first_stage_rank"] for g in tr["gold_trace"] if (g["rrf_rank"] is not None or g["first_stage_rank"] is not None)]
    out["best_gold_first_stage_rank"] = min(ranks) if ranks else None
    reader_calls = (tr.get("recorder") or {}).get("reader_calls", 0)
    out["reader_calls"] = reader_calls
    if tr.get("outcome_class") == "abstained":
        out["first_problem"] = "abstained"
        out["abstention"] = (tr.get("evidence_record") or {}).get("abstention")
    elif not gold_c:
        out["first_problem"] = "retrieval_miss_or_unverified_mapping" if gidx.get("found") is None else ("retrieval_miss" if gidx["found"] else "index_mapping")
    elif not hit(sel):
        out["first_problem"] = "reranking_or_selection_loss" if (out["best_gold_first_stage_rank"] or 99) <= len(sel) + 5 else "retrieval_weak_then_not_selected"
    elif not hit(deliv):
        out["first_problem"] = "evidence_packing_loss"
    elif reader_calls > 1:
        out["first_problem"] = "none_found_but_reader_called_again"
    else:
        out["first_problem"] = "none_in_retrieval_to_delivery"
    return out


def project_rest(left: Dict[str, int], per_class: Dict[str, Dict[str, int]], datasets: List[str]) -> Tuple[int, Counter]:
    """How many of the remaining requests (in run order) fit what is left of the caps when each uses what the canary of its class (text / visual) used.  The rest are dropped, never run past a cap."""
    proj: Counter = Counter()
    keep = 0
    for ds in datasets:
        cand = proj + Counter(per_class[kind_of(ds)])
        if any(cand[k] > left[k] for k in left):
            break
        proj, keep = cand, keep + 1
    return keep, proj


def canary_problems(tr: Dict[str, Any], calls: Dict[str, int]) -> List[str]:
    """Critical infrastructure or evidence-delivery problems visible in one request's trace.  An abstention by the relevance floor is an outcome, not a problem."""
    p: List[str] = []
    if not tr["ok"]:
        return [f"request failed: HTTP {tr.get('http_status')} {(tr.get('error') or {}).get('error_code')}"]
    if not tr.get("retrieval", {}).get("performed"):
        p.append("no retrieval was observed")
    for svc in ("embedding", "reranker", "qdrant"):
        if not calls.get(svc):
            p.append(f"no {svc} call was made")
    if calls.get("minicpmo"):
        p.append("MiniCPM-o was contacted although its cap is 0")
    if not tr["candidates"]:
        p.append("no candidates")
    if not tr["selected_ids"]:
        p.append("no evidence selected")
    abst = tr.get("outcome_class") == "abstained"
    if not abst:
        if not calls.get("reasoner"):
            p.append("no reader call although the request was not abstained")
        if not tr["delivered_ids"]:
            p.append("no evidence reported as delivered to the reader")
        elif not set(tr["delivered_ids"]) <= set(tr["selected_ids"]):
            p.append("delivered ids are not a subset of the selected ids")
        named = set((tr.get("recorder") or {}).get("ids_named_in_reader_inputs") or [])
        if tr["delivered_ids"] and not set(tr["delivered_ids"]) <= named:
            p.append("a delivered id is not named in the reader's prompt")
        if not (tr.get("answer_returned") or "").strip():
            p.append("empty answer")
    if (tr.get("recorder") or {}).get("events"):
        ev = [e["kind"] for e in tr["recorder"]["events"]]
        if "media_dropped_outside_roots" in ev:
            p.append("a corpus media file was dropped outside the media roots")
    if (tr.get("recorder") or {}).get("unattributed_calls"):
        p.append("a model call could not be attributed to the request")
    if tr.get("recorder", {}).get("upstream_errors"):
        p.append("an upstream error was observed")
    return p


# ------------------------------------------------------------------------------------------------- one request's record
def build_trace(n: int, case: Dict[str, Any], gidx: Dict[str, Any], req: Dict[str, Any], status: int, js: Dict[str, Any], ms: float, delta: Dict[str, Any], record: Dict[str, Any]) -> Dict[str, Any]:
    ds = case["dataset_name"]
    ok = status == 200 and js.get("ok") is True
    ev = js.get("evidence") or {}
    native = js.get("native") or {}
    tel = (native.get("metrics") or native.get("telemetry") or {}) if ok else {}
    ledger = tel.get("stage_ledger") or []
    calls = record.get("calls", [])
    reader = [c for c in calls if c["role"] in ("reader", "minicpm_text")]
    gen = [a for a in delta["reasoner"]["audit"]]
    cand_ids = ev.get("candidate_ids") or []
    tr: Dict[str, Any] = {
        "n": n, "dataset": ds, "case_id": case["case_id"], "query": req["query"], "scope_sent": req["corpus_scope"], "http_status": status, "ok": ok,
        "error": None if ok else {k: js.get(k) for k in ("error_code", "message", "client_error", "non_json")} | {"backend_errors": (js.get("details") or {}).get("errors") if isinstance(js.get("details"), dict) else None},
        "route": js.get("route") if ok else None, "outcome_class": js.get("outcome_class") if ok else None, "outcome": js.get("outcome") if ok else None, "dispatch": js.get("dispatch") if ok else None,
        "retrieval": (ev.get("retrieval") or {}) if ok else None, "gold_ids": case["relevant_corpus_ids"], "gold_judged_relevant_count": len(case["relevant_corpus_ids"]),
        "candidates": [{k: r.get(k) for k in ("candidate_id", "retrieval_tracks", "first_stage_rank", "first_stage_ranks", "first_stage_scores", "rrf_rank", "reranker_rank", "reranker_score", "selected_for_context", "cited", "citation_valid")} for r in ledger],
        "selected_ids": ev.get("selected_ids") if ok else None, "delivered_ids": ev.get("delivered_ids") if ok else None,
        "rerank_passes": ev.get("rerank_passes") if ok else None, "rerank_score_by_candidate": ev.get("rerank_score_by_candidate") if ok else None, "final_ranking": ev.get("final_ranking") if ok else None,
        "evidence_record": {k: ev.get(k) for k in ("relevance_floor", "abstention", "evidence_forms", "upstream_errors_observed", "events")} if ok else None,
        "answer_returned": js.get("answer") if ok else None, "answer_scored_text": sm.strip_citation_tags(js.get("answer")) if ok and js.get("answer") is not None else None,
        "raw_model_output": ((reader[-1].get("result") or {}).get("text") if reader else None), "raw_model_output_source": (f"recorder: {reader[-1]['client']}.{reader[-1]['method']} @ {reader[-1]['endpoint']}" if reader else None),
        "citations": js.get("citations") if ok else None, "citation_issues": js.get("citation_issues") if ok else None, "abstained": js.get("abstained") if ok else None, "fallbacks": js.get("fallbacks") if ok else None,
        "failures": js.get("failures") if ok else None, "provenance_gaps": js.get("provenance_gaps") if ok else None,
        "timings_ms": {"client_total": round(ms, 1), "omni": (js.get("timings_ms") or {}).get("omni") if ok else None, "backend": (js.get("timings_ms") or {}).get("backend") if ok else None},
        "service_calls": {k: {kk: vv for kk, vv in d.items() if kk != "audit"} for k, d in delta.items()},
        "reader_payload": [{"path": a["path"], "status": a["status"], "request": {k: v for k, v in a["request"].items() if k not in ("json", "prompt_text")}, "prompt_chars": len(a["request"].get("prompt_text") or "")} for a in gen],
        "recorder": {"found": bool(record), "n_calls": len(calls), "reader_calls": len(reader), "unattributed_calls": record.get("unattributed_calls"), "events": record.get("events", []), "upstream_errors": record.get("upstream_errors", []),
                     "reader_endpoints": (js.get("model_calls") or {}).get("reader_endpoints") if ok else None, "modalities": js.get("modalities") if ok else None,
                     "ids_named_in_reader_inputs": ev.get("ids_named_in_reader_inputs") if ok else None,
                     "reader_calls_detail": [{"seq": c["seq"], "endpoint": c["endpoint"], "wall_ms": c["wall_ms"], "delivered": c.get("delivered"), "prompt_chars": (c.get("args") or {}).get("prompt_chars"),
                                              "evidence_ids": c.get("evidence_ids"), "finish_reason": (c.get("result") or {}).get("finish_reason"), "completion_tokens": (c.get("result") or {}).get("completion_tokens")} for c in reader]},
        "native_evidence_chars": {e.get("candidate_id"): len(str(e.get("text") or "")) for e in (native.get("evidence") or [])} if ok else None,
    }
    tr["gold_trace"] = gold_trace(case, tr["candidates"], tr["selected_ids"] or [])
    ranked = cand_ids or [c["candidate_id"] for c in tr["candidates"]]
    tr["retrieval_scores"] = sm.retrieval_scores(case, ranked) if ok and ranked else None
    tr["first_stage_order_scores"] = first_stage_scores(case, tr["candidates"]) if ok and tr["candidates"] else None
    tr["diagnosis"] = stage_diagnosis(case, tr, gidx)
    tr["support"] = support_check(tr["answer_returned"], (native.get("evidence") or []) if ok else [], tr["delivered_ids"]) if ok else None
    if ds == "ViDoRe" and ok and tr["answer_returned"] and not tr.get("abstained"):
        tr["answer_check"] = vidore_answer_check(case, tr["answer_returned"])
    elif ds == "ViDoRe":
        tr["answer_check"] = {"label_available": True, "note": "no answer to check (abstained or failed)"}
    else:
        tr["answer_check"] = {"label_available": False, "note": f"{ds} has relevance judgments only; no answer label exists and none is created"}
    return tr


# ------------------------------------------------------------------------------------------------- the run
class M2DPilot(pl.Pilot):
    def start_proxies(self) -> None:
        for p in self.proxies.values():
            p.start()
        self.logf = open(self.out / "omni_app.log", "w")

    def start_app_only(self, env: Dict[str, str]) -> None:
        import subprocess

        self.proc = subprocess.Popen([pl.PY, "-m", "api.omni_app", "--port", str(pl.APP_PORT)], cwd=str(ROOT), env=env, stdout=self.logf, stderr=subprocess.STDOUT)
        t0 = time.time()
        while time.time() - t0 < 120:
            if self.proc.poll() is not None:
                raise RuntimeError("the omni app exited: " + (self.out / "omni_app.log").read_text()[-1500:])
            try:
                if requests.get(self.base + "/v1/omni/capabilities", headers=self.headers("m2d_ready"), timeout=3).status_code == 200:
                    return
            except requests.RequestException:
                pass
            time.sleep(0.5)
        raise RuntimeError("the omni app did not become ready in 120 s")


def run(out: Path, live: bool, authorized_by: str, caps: Optional[Dict[str, int]] = None, gpu_load_waiver: Optional[str] = None) -> int:
    caps = caps or CAPS_M2D
    out.mkdir(parents=True, exist_ok=True)
    pre = preflight(caps)
    (out / "preflight.json").write_text(json.dumps(pre, indent=1, default=str))
    if not pre["ok"]:
        print("PREFLIGHT FAILED:", [c for c in pre["checks"] if not c["ok"]][:5])
        return 2
    busy = [p for p in list(pl.PROXY_PORTS.values()) + [pl.APP_PORT] if not pl.port_free(p)]
    if busy:
        print("ports already in use, not starting:", busy)
        return 2
    version_before = m2c.code_version()
    (out / "code_version_before.json").write_text(json.dumps(version_before, indent=1))
    if live and "no drift" not in version_before["eval_freeze"]:
        print("EVAL FREEZE CHECK FAILED:", version_before["eval_freeze"])
        return 2
    watch, gpu_pre, abort, reasons = None, None, threading.Event(), []
    if live:
        from bench.e2e_smoke import Watch, preflight as gpu_preflight, service_gpus

        gpus = service_gpus()
        gpu_pre = gpu_preflight(gpus, allow_shared=True)
        (out / "gpu_preflight.json").write_text(json.dumps(gpu_pre, indent=1))
        if not gpu_pre["ok"]:
            only_load = all("busy, full or hot" in x for x in gpu_pre["problems"])
            if gpu_load_waiver and only_load:                          # the owner waived the utilization check; temperature and memory guards stay on in the Watch below
                gpu_pre["waived_by"] = gpu_load_waiver
                gpu_pre["waived_problems"] = gpu_pre["problems"]
                print("GPU LOAD WAIVED by", gpu_load_waiver, "->", gpu_pre["problems"], flush=True)
            else:
                (out / "gpu_preflight.json").write_text(json.dumps(gpu_pre, indent=1))
                print("GPU PREFLIGHT FAILED:", gpu_pre["problems"])
                return 2
        (out / "gpu_preflight.json").write_text(json.dumps(gpu_pre, indent=1))
        watch = Watch(gpus, abort, reasons, allow_shared=True)
        watch.start()
    pool = pools()
    pilot = M2DPilot(out, live, authorized_by, caps=caps)
    rec_dir = out / "recorder"
    traces: List[Dict[str, Any]] = []
    notes: Dict[str, Any] = {"not_run": []}
    started = time.time()
    raw_dir = out / "raw"
    raw_dir.mkdir(exist_ok=True)
    snap: Dict[str, Any] = {}
    roots: List[Path] = []
    chk_public: Dict[str, Any] = {}
    order: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    audit: Dict[str, Any] = {}
    try:
        pilot.start_proxies()
        # ---- read-only index checks through the counting proxy (they count against the Qdrant cap)
        before_idx = pilot.counts()
        if live:
            chk = index_check(f"http://127.0.0.1:{pl.PROXY_PORTS['qdrant']}", pool)
            vi = chk["datasets"]["ViDoRe"]
            roots = [Path(d) for d in vi["image_parent_dirs"]]
            problems = []
            if not vi["complete_listing"]:
                problems.append("the ViDoRe listing was incomplete (more points than one scroll page)")
            if vi["images_missing"]:
                problems.append(f"indexed page images missing on disk: {vi['images_missing']}")
            if not roots or len(roots) > 3:
                problems.append(f"the indexed page images do not lie in 1-3 folders: {len(roots)}")
            if problems:
                pilot.stop_reasons.append("index/media check: " + "; ".join(problems))
        else:
            chk = {"calls": 0, "datasets": {ds: {"_ids": {db.scored_identity(r, ds) for c in cs for r in c["relevant_corpus_ids"]} | {f"vidore_{db.scored_identity(r, ds)}" for c in cs for r in c["relevant_corpus_ids"]},
                                                 "points_listed": 0, "rehearsal": True} for ds, cs in pool.items()}}
            roots = [out / "rehearsal_media_root"]
            roots[0].mkdir(exist_ok=True)
        chk_public = {ds: {k: v for k, v in d.items() if k != "_ids"} for ds, d in chk["datasets"].items()}
        notes["index_check"] = {"qdrant_reads": pilot.counts()["qdrant"] - before_idx["qdrant"], "datasets": chk_public, "approved_media_roots": [str(r) for r in roots]}
        (out / "index_check.json").write_text(json.dumps(notes["index_check"], indent=1))
        order, excluded = choose(pool, chk)
        notes["excluded_after_index_check"] = excluded
        if len(order) != sum(n for _, n in PLAN):
            pilot.stop_reasons.append(f"only {len(order)} eligible requests remain after the index check")
        (out / "selection.json").write_text(json.dumps([{"n": i + 1, "dataset": c["dataset_name"], "case_id": c["case_id"], "query": c["query_or_question"], "scope": SCOPE[c["dataset_name"]], "gold_in_index": g, "request": request_for(c)}
                                                        for i, (c, g) in enumerate(order)], indent=1))
        env = pl.app_env(pilot.key, roots, out, record_dir=rec_dir)
        env.update({"MMR_OMNI_REQUIRE_MEDIA_ROOTS": "1", "MMR_OMNI_ASR_FAIL_CLOSED": "1"})
        audit = pl.bypass_audit(env)
        (out / "bypass_audit.json").write_text(json.dumps(audit, indent=1))
        if not audit["ok"]:
            pilot.stop_reasons.append("bypass audit failed")
        if not pilot.stop_reasons:
            pilot.start_app_only(env)
            per_class: Dict[str, Dict[str, int]] = {}                      # measured use of one canary per request class (text / visual): the unit used to project the rest
            per_case_calls: Dict[str, Dict[str, int]] = {}
            for i, (case, gidx) in enumerate(order):
                if pilot.stop_reasons or abort.is_set():
                    break
                ds = case["dataset_name"]
                if i == N_CANARIES:                                         # canaries done: gate, then trim the rest to what the caps allow at the canaries' measured use
                    bad = [(t["case_id"], canary_problems(t, per_case_calls[t["case_id"]])) for t in traces]
                    bad = [b for b in bad if b[1]]
                    notes["canary_gate"] = {"problems": bad, "passed": not bad}
                    if bad:
                        pilot.stop_reasons.append(f"canary gate failed: {bad}")
                        break
                    if live:                                                   # the owner asked for the canary traces to be VERIFIED before the rest: wait for a person to read them (CONTINUE / ABORT file)
                        (out / "canary_review.json").write_text(json.dumps([{k: t.get(k) for k in ("case_id", "query", "route", "retrieval", "selected_ids", "delivered_ids", "outcome_class", "answer_returned", "calls_used", "diagnosis")}
                                                                            for t in traces], indent=1, default=str))
                        print("AWAITING_REVIEW: inspect canary_review.json / m2d_canaries; touch CONTINUE or ABORT in", out, flush=True)
                        t_wait = time.time()
                        while time.time() - t_wait < REVIEW_WAIT_S and not (out / "CONTINUE").exists() and not (out / "ABORT").exists():
                            time.sleep(2)
                        if (out / "ABORT").exists() or not (out / "CONTINUE").exists():
                            pilot.stop_reasons.append("stopped after the canaries on review" if (out / "ABORT").exists() else "no review decision within the wait: stopped after the canaries")
                            break
                    used = pilot.counts()
                    left = {k: caps[k] - used[k] for k in caps}
                    rest = order[i:]
                    keep, proj = project_rest(left, per_class, [c2["dataset_name"] for c2, _ in rest])
                    notes["budget_after_canaries"] = {"used": used, "left": left, "canary_unit_use": per_class, "projected_for_rest": dict(proj), "requests_kept": keep, "requests_dropped": len(rest) - keep}
                    for c2, _ in rest[keep:]:
                        notes["not_run"].append({"case_id": c2["case_id"], "reason": "budget: the canaries' measured use projects past a cap"})
                    order = order[:i + keep]
                    if i >= len(order):
                        break
                req = request_for(case)
                rid = "m2d_" + re.sub(r"\W", "_", case["case_id"])[:48]
                before = pilot.marks()
                b_counts = pilot.counts()
                status, js, ms = pilot.post(req, rid)
                delta = pilot.delta(before)
                record = load_record(rec_dir, rid)
                tr = build_trace(i + 1, case, gidx, req, status, js, ms, delta, record)
                traces.append(tr)
                a_counts = pilot.counts()
                unit = {k: a_counts[k] - b_counts[k] for k in caps}
                if i < N_CANARIES:
                    per_class[kind_of(ds)] = unit
                per_case_calls[case["case_id"]] = unit
                tr["calls_used"] = unit
                (raw_dir / f"{i + 1:02d}_{ds}.json").write_text(json.dumps({"case_id": case["case_id"], "request": req, "http_status": status, "response": js, "raw_model_output": tr["raw_model_output"]}, default=str))
                problems = pilot.breached()
                if problems:
                    pilot.stop_reasons.append(f"after {case['case_id']}: " + "; ".join(problems))
                if (record.get("unattributed_calls") or 0) > 0:
                    pilot.stop_reasons.append(f"after {case['case_id']}: a model call could not be attributed")
                if any(e["kind"] == "media_dropped_outside_roots" for e in record.get("events", [])):
                    pilot.stop_reasons.append(f"after {case['case_id']}: a corpus media file was dropped outside the media roots")
                if abort.is_set():
                    pilot.stop_reasons.append("GPU guard: " + "; ".join(reasons))
                if pilot.proc.poll() is not None:
                    pilot.stop_reasons.append("the omni app process exited")
                print(f"{i + 1:2d} {ds:9s} HTTP {status} {tr['outcome_class'] or (tr['error'] or {}).get('error_code')!s:22s} {ms / 1000:5.1f}s diag={tr['diagnosis']['first_problem']:30s} used=" +
                      ",".join(f"{k}:{v}" for k, v in unit.items() if v), flush=True)
    finally:
        if watch is not None:
            watch.stop_flag.set()
        snap = {k: p.snapshot() for k, p in pilot.proxies.items()}
        pilot.stop_all()
    log = (out / "omni_app.log").read_text() if (out / "omni_app.log").exists() else ""
    summary = {"authorized_by": authorized_by, "live": live, "caps": caps, "media_roots": [str(r) for r in roots], "totals_used": {k: sum(s["attempts"].values()) for k, s in snap.items()}, "proxy_snapshots": snap,
               "stop_reasons": pilot.stop_reasons, "wall_s": round(time.time() - started, 1), "notes": notes, "code_version_before": version_before, "code_version_after": m2c.code_version(), "bypass_audit": audit,
               "gpu_preflight": gpu_pre, "gpu_watch": watch.summary() if watch else None, "app_log_guard_refusals": log.count("refused by MMR_OUTBOUND_ALLOW_PORTS"), "app_log_tracebacks": log.count("Traceback"),
               "app_log_media_outside_roots": log.count("outside MMR_MEDIA_ROOTS"), "app_log_whisper_loaded": len(re.findall(r"Loading faster-whisper|WhisperModel|Whisper is running", log)),
               "recorder_dir_mode": oct((rec_dir.stat().st_mode & 0o777)) if rec_dir.exists() else None, "traces": traces}
    (out / "m2d_traces.json").write_text(json.dumps(summary, indent=1, default=str))
    print("totals used:", summary["totals_used"], "caps:", caps, "stop:", pilot.stop_reasons or "none")
    return 1 if pilot.stop_reasons else 0


# ------------------------------------------------------------------------------------------------- CLI
def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("preflight", "rehearse", "run"):
        p = sub.add_parser(name)
        p.add_argument("--out", default=None)
        if name == "run":
            p.add_argument("--authorized-by", required=True)
            p.add_argument("--accept-gpu-load", default="", help="WHO waives the GPU-utilization preflight (other users' load); temperature and memory guards stay on")
    a = ap.parse_args(argv)
    os.chdir(ROOT)
    out = Path(a.out) if a.out else ROOT / "bench" / "results" / "wip" / f"omni_m2d_{a.cmd}_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "preflight":
        pre = preflight()
        (out / "preflight.json").write_text(json.dumps(pre, indent=1, default=str))
        bad = [c for c in pre["checks"] if not c["ok"]]
        print(f"{len(pre['checks']) - len(bad)}/{len(pre['checks'])} checks ok; caps {pre['caps']}; expected {pre['expected_use']}; ceiling {pre['ceiling_use']}")
        for ds, cs in pre["pools"].items():
            for c in cs:
                print(f"  {ds:9s} {c['case_id']:34s} gold={c['n_gold']:3d}  {c['query'][:90]}")
        for c in bad:
            print("FAIL", c["check"], c["detail"])
        return 0 if pre["ok"] else 2
    if a.cmd == "rehearse":
        return run(out, live=False, authorized_by="rehearsal (no upstream)")
    if not a.authorized_by.strip():
        ap.error("--authorized-by must name the authorizing person")
    return run(out, live=True, authorized_by=a.authorized_by, gpu_load_waiver=a.accept_gpu_load.strip() or None)


if __name__ == "__main__":
    raise SystemExit(main())
