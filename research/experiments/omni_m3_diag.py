"""M3 Part 2: why did the ViDoRe reader give the wrong figure?  CPU audit of what was delivered, then a small bounded set of payload variants sent to the SAME model with the SAME prompt template.

    python -m research.experiments.omni_m3_diag audit  [--out DIR]                 # CPU only: for each known failure, what each retrieved page contributed to the prompt and where the key figure sits
    python -m research.experiments.omni_m3_diag run --authorized-by NAME [--out DIR] [--cases a,b] [--variants v0,v1]   # LIVE: variants through a counting proxy (Qwen only; every other service has no upstream)

The prompt is rebuilt EXACTLY as the controller builds it (``answer_prompts.grounded_prompt`` over the same evidence blocks; the rebuilt length equals the recorded one for all four M2-D ViDoRe requests), so
``v0_current`` reproduces the request that failed.  The variants change ONE thing at a time: the page image, the text window, text/image presence, the prompt kind (the existing TABLE prompt).  The evidence
comes from the saved M2-D responses (no retrieval is repeated).  ``oracle_*`` variants use the reference answer to choose the page or window: they diagnose, they are not a fix.  The gold-blind candidate fix
is ``query_window`` (a window of each page chosen by the QUESTION's words instead of the page's first characters).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import omni_figures as of  # noqa: E402
from research.experiments import omni_m2d as m2d  # noqa: E402
from bench import omni_pilot as pl  # noqa: E402
from bench import omni_smoke as sm  # noqa: E402
from src.gateway import answer_prompts as ap  # noqa: E402
from src.omni.evidence_adapter import query_window as _qw  # noqa: E402


def query_window(text: str, query: str, width: int) -> str:
    return _qw(text, query, width)[0]




RAG = ROOT.parent
PAGES = RAG / "data" / "vidore_cache" / "images"
M2D = ROOT / "docs" / "sdd" / "omni" / "m2d" / "run1"
CAPS_DIAG = {"embedding": 0, "reranker": 0, "qdrant": 0, "reasoner": 40, "minicpmo": 0}
PER_BLOCK_FLOOR = 1200
BUDGET = 12000                                  # the controller's pack_evidence(12000): per block max(1200, 12000 // n_blocks)
# the page that holds the reference's primary figure (for the ORACLE variants) and a short regex locating the figure inside its text
CASES = {"vidore_124": {"gold_page": "vidore_1081", "figure": r"\$73 million"},
         "vidore_117": {"gold_page": "vidore_1119", "figure": r"Markets \| 19,836"},
         "vidore_143": {"gold_page": "vidore_218", "figure": r"18,841"}}


def load_case(case_id: str) -> Dict[str, Any]:
    import tarfile

    raw = None
    with tarfile.open(M2D / "raw_responses.tgz") as tf:
        for m in tf.getmembers():
            if m.isfile() and m.name.endswith(".json"):
                r = json.load(tf.extractfile(m))
                if r["case_id"] == case_id:
                    raw = r
    assert raw, case_id
    ev = raw["response"]["native"]["evidence"]
    trace = next(t for t in json.load(open(M2D / "m2d_traces.json"))["traces"] if t["case_id"] == case_id)
    case = next(c for c in m2d.pools()["ViDoRe"] if c["case_id"] == case_id)
    return {"case": case, "query": raw["request"]["query"], "evidence": ev, "trace": trace, "reference": m2d.vidore_ref(case)["answer"]}


def pack(evs: List[Dict[str, Any]], texts: Optional[Dict[str, str]] = None, budget: int = BUDGET) -> str:
    """The controller's ``pack_evidence`` (prefix truncation at ``max(1200, budget // n)`` characters per block), optionally with replacement texts per candidate id."""
    per = max(PER_BLOCK_FLOOR, budget // max(1, len(evs)))
    blocks = []
    for e in evs:
        t = ((texts or {}).get(e["candidate_id"], e["text"]) or "").strip()
        if len(t) > per:
            t = t[:per].rstrip() + " …[evidence_text_truncated]"
        blocks.append("\n".join(["<EVIDENCE>", f"citation_id: {e['citation_token'] or '[' + e['candidate_id'] + ']'}", f"candidate_id: {e['candidate_id']}", f"document: {e.get('source_id') or e.get('source_name')}",
                                 f"page: {e['page_number'] if e.get('page_number') is not None else 'n/a'}", f"modality: {e['modality']}", "", "content:", t, "</EVIDENCE>"]))
    return "\n\n".join(blocks)


def audit(case_id: str) -> Dict[str, Any]:
    d = load_case(case_id)
    g = CASES[case_id]
    n = len(d["evidence"])
    per = max(PER_BLOCK_FLOOR, BUDGET // n)
    rows = []
    fig_re = re.compile(g["figure"])
    for rank, e in enumerate(d["evidence"], 1):
        t = e["text"] or ""
        m = fig_re.search(t)
        rows.append({"rank": rank, "id": e["candidate_id"], "source_chars": len(t), "delivered_chars": min(len(t), per), "delivered_fraction": round(min(len(t), per) / max(1, len(t)), 2), "truncated": len(t) > per,
                     "key_figure_at": m.start() if m else None, "key_figure_in_delivered_text": bool(m and m.start() < per), "is_gold_page": e["candidate_id"] == g["gold_page"],
                     "sent_as_image": (d["trace"]["recorder"]["reader_calls_detail"] and False) or None})
    img = d["trace"].get("reader_payload") or []
    rec = d["trace"]["recorder"]["reader_calls_detail"][0]
    # which page was the single image?
    top = d["evidence"][0]["candidate_id"]
    for r in rows:
        r["sent_as_image"] = r["id"] == top
    rebuilt = ap.grounded_prompt(d["query"], pack(d["evidence"]), [e["citation_token"] for e in d["evidence"]])
    figs = of.check_figures(d["query"], d["reference"], sm.strip_citation_tags(d["trace"]["answer_returned"]))
    return {"case_id": case_id, "query": d["query"], "reference_primary_figure": figs.get("primary_figure"), "per_block_char_budget": per, "blocks": rows, "image_page": top,
            "image_size_px": [1700, 2200], "recorded_prompt_chars": rec["prompt_chars"], "rebuilt_prompt_chars": len(rebuilt), "prompt_rebuild_exact": len(rebuilt) == rec["prompt_chars"],
            "model_context_limit_tokens": 8192, "recorded_prompt_tokens": next((c["result"].get("prompt_tokens") for c in json.load(open(ROOT / "bench" / "results" / "wip" / "omni_m2d_run1" / "recorder" / f"m2d_{case_id}.json"))["calls"] if c["role"] == "reader"), None)
            if (ROOT / "bench" / "results" / "wip" / "omni_m2d_run1" / "recorder" / f"m2d_{case_id}.json").exists() else None,
            "gold_page_text_chars_delivered_vs_total": next(((r["delivered_chars"], r["source_chars"]) for r in rows if r["is_gold_page"]), None),
            "answer": d["trace"]["answer_returned"], "figure_check_of_the_original_answer": {k: figs.get(k) for k in ("verdict", "primary_figure", "answer_key_figures", "cues_missing")}}


def variants(case_id: str) -> Dict[str, Dict[str, Any]]:
    d = load_case(case_id)
    g = CASES[case_id]
    ev, q = d["evidence"], d["query"]
    toks = [e["citation_token"] for e in ev]
    per = max(PER_BLOCK_FLOOR, BUDGET // len(ev))
    top = ev[0]["candidate_id"]
    gp = g["gold_page"]
    page = lambda cid: str(PAGES / f"{cid}.jpg")
    gold_ev = next(e for e in ev if e["candidate_id"] == gp)
    fig = re.search(g["figure"], gold_ev["text"])
    centred = None
    if fig:
        s = max(0, min(fig.start() - per // 2, len(gold_ev["text"]) - per))
        centred = "…[evidence_text_window] " + gold_ev["text"][s:s + per]
    qwin = {e["candidate_id"]: query_window(e["text"], q, per) for e in ev}
    g_toks = [gold_ev["citation_token"]]
    p1 = d["trace"].get("rerank_passes") or []
    p1_top = p1[0]["output_order"][0]["id"] if p1 else top
    V: Dict[str, Dict[str, Any]] = {
        "v0_current": {"prompt": ap.grounded_prompt(q, pack(ev), toks), "media": [page(top)], "what": "as served: 5 pages, each cut to its first %d characters, image of the rank-1 page" % per},
        "v1_text_only": {"prompt": ap.grounded_prompt(q, pack(ev), toks), "media": [], "what": "same text, no image"},
        "v2_oracle_image": {"prompt": ap.grounded_prompt(q, pack(ev), toks), "media": [page(gp)], "what": "ORACLE: same text, image of the page that holds the key figure"},
        "v3_oracle_text_window": {"prompt": ap.grounded_prompt(q, pack(ev, {gp: centred}) if centred else pack(ev), toks), "media": [page(top)], "what": "ORACLE: the key-figure page's text window centred on the figure (same size), rank-1 image"},
        "v4_query_window": {"prompt": ap.grounded_prompt(q, pack(ev, qwin), toks), "media": [page(top)], "what": "GOLD-BLIND candidate fix: each page's window chosen by the question's words, rank-1 image"},
        "v5_query_window_text_only": {"prompt": ap.grounded_prompt(q, pack(ev, qwin), toks), "media": [], "what": "query windows, no image"},
        "v6_oracle_gold_page_full": {"prompt": ap.grounded_prompt(q, pack([gold_ev], None, budget=7000), g_toks), "media": [page(gp)], "what": "ORACLE: only the gold page, full text (up to 7000 chars) + its image"},
        "v7_oracle_gold_image_only": {"prompt": ap.grounded_prompt(q, pack([{**gold_ev, "text": ""}]), g_toks), "media": [page(gp)], "what": "ORACLE: the gold page image with an empty text block (is the figure legible in the image alone?)"},
        "v8_table_prompt": {"prompt": ap.table_prompt(q, pack(ev), toks), "media": [page(top)], "what": "the EXISTING table prompt (figure-questions on the text route use it) with the as-served evidence", "table": True},
        "v10_query_window_pass1_image": {"prompt": ap.grounded_prompt(q, pack(ev, qwin), toks), "media": [page(p1_top)], "what": "GOLD-BLIND candidate: query windows + the image of the page the TEXT reranker (pass 1) ranked first instead of the pass-2 leader"},
        "v9_current_repeat": {"prompt": ap.grounded_prompt(q, pack(ev), toks), "media": [page(top)], "what": "repeat of v0 (run-to-run variance at temperature 0)"},
    }
    return V


def run(out: Path, authorized_by: str, cases: List[str], only: Optional[List[str]]) -> int:
    from src.gateway.calculation import apply_calculations
    from src.gateway.model_gateway import ModelGateway

    out.mkdir(parents=True, exist_ok=True)
    proxies = pl.make_proxies(live=True, caps=CAPS_DIAG)
    px = proxies["reasoner"]
    for name, p in proxies.items():
        p.start()
    url = f"http://127.0.0.1:{pl.PROXY_PORTS['reasoner']}"
    gw = ModelGateway(embedding_url=url, reranker_url=url, generation_url=url, timeout_sec=120)
    results: List[Dict[str, Any]] = []
    t0 = time.time()
    try:
        for cid in cases:
            d = load_case(cid)
            for name, v in variants(cid).items():
                if only and name not in only:
                    continue
                before = len(px.audits)
                err, text, ptoks, ctoks, fin = None, None, None, None, None
                t1 = time.time()
                try:
                    res = gw.generate(prompt=v["prompt"], media=v["media"], max_tokens=256 if v.get("table") else 128, temperature=0.0)
                    text, ptoks, ctoks, fin = res.text, res.prompt_tokens, res.completion_tokens, res.finish_reason
                except Exception as exc:                       # an overflow is a finding, not a crash
                    err = f"{type(exc).__name__}: {str(exc)[:300]}"
                answer = text
                if text and v.get("table"):
                    outc = apply_calculations(ap.final_answer(text, complete=True))
                    answer = ap.tidy_answer(outc.answer)
                fc = of.check_figures(d["query"], d["reference"], sm.strip_citation_tags(answer or "")) if answer else {"verdict": "no_answer"}
                results.append({"case_id": cid, "variant": name, "what": v["what"], "images": [Path(m).name for m in v["media"]], "prompt_chars": len(v["prompt"]), "prompt_tokens": ptoks, "completion_tokens": ctoks, "finish_reason": fin,
                                "wall_ms": round((time.time() - t1) * 1000, 1), "raw_output": text, "answer": answer, "figure_check": {k: fc.get(k) for k in ("verdict", "primary_figure", "answer_key_figures", "matched_answer_figure", "cues_missing")}, "error": err,
                                "proxy_calls_so_far": px.total_attempts()})
                print(f"{cid:11s} {name:28s} {fc.get('verdict'):34s} tok={ptoks} {('ERR ' + err[:60]) if err else repr((answer or '')[:110])}", flush=True)
    finally:
        snap = {k: p.snapshot() for k, p in proxies.items()}
        for p in proxies.values():
            p.stop()
    summary = {"authorized_by": authorized_by, "caps": CAPS_DIAG, "totals_used": {k: sum(s["attempts"].values()) for k, s in snap.items()}, "wall_s": round(time.time() - t0, 1), "results": results}
    (out / "variants.json").write_text(json.dumps(summary, indent=1, default=str))
    print("totals used:", summary["totals_used"])
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    ap_ = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap_.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("audit")
    a.add_argument("--out", default=None)
    r = sub.add_parser("run")
    r.add_argument("--out", default=None)
    r.add_argument("--authorized-by", required=True)
    r.add_argument("--cases", default=",".join(CASES))
    r.add_argument("--variants", default="")
    ns = ap_.parse_args(argv)
    out = Path(ns.out) if ns.out else ROOT / "bench" / "results" / "wip" / f"omni_m3_diag_{ns.cmd}_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    out.mkdir(parents=True, exist_ok=True)
    if ns.cmd == "audit":
        res = {c: audit(c) for c in CASES}
        (out / "audit.json").write_text(json.dumps(res, indent=1, default=str))
        for c, a_ in res.items():
            print(f"\n== {c}: {a_['query']}\n   reference primary figure {a_['reference_primary_figure']}; per-block budget {a_['per_block_char_budget']} chars; rebuilt prompt == recorded: {a_['prompt_rebuild_exact']} ({a_['rebuilt_prompt_chars']}); prompt tokens {a_['recorded_prompt_tokens']} of 8192; image page {a_['image_page']}")
            for b in a_["blocks"]:
                print(f"   rank {b['rank']} {b['id']:12s} source {b['source_chars']:5d} delivered {b['delivered_chars']:5d} ({b['delivered_fraction']:.0%}) key figure at {b['key_figure_at']} in delivered text: {b['key_figure_in_delivered_text']}  gold={b['is_gold_page']} image={b['sent_as_image']}")
        return 0
    return run(out, ns.authorized_by, [c for c in ns.cases.split(",") if c], [v for v in ns.variants.split(",") if v] or None)


if __name__ == "__main__":
    raise SystemExit(main())
