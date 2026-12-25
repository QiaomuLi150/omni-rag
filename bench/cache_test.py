"""A small controlled test of what the server's caches do to latency and to the reader's answer.

For each question, arm A's request is sent three times, one after the other, under salts that decide what the
prefix cache may serve (``cache_salt`` keeps KV blocks of one salt from being found under another):

    cold   salt X, first send        no prefix can be reused; the image may or may not be in the multimodal cache
    warm   salt X, sent again        the whole prompt is a cached prefix; the image is in the multimodal cache
    split  salt Y, same prompt       no prefix can be reused, but the image is in the multimodal cache (it was just sent)

Read with the per-request metric deltas (``bench.vllm_probe``): prefix-cache effect = split - warm; image-cache effect =
cold - split (when the first send really missed the image cache, which the metrics say); and whether the answer changes
between cold and warm, and between cold and split (same computation, nothing cached: should not change).

    python -m bench.cache_test run --cases ID ... --prefix NAME --authorized-by NAME     # sends 3 requests per case
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import reader_replay  # noqa: E402

CONDITIONS = ("cold", "warm", "split")
LABELS = {"cold": "new salt (first send)", "warm": "same salt again (warm)", "split": "different salt (prompt and image just sent)"}
MIN_ATTRIBUTABLE = 6          # of 8 questions, in every condition, before any statement about a mechanism is made
ISOLATION_TOLERANCE = 64      # cached prompt tokens tolerated in a request that should have found no prefix
WARM_SHARE = 0.9              # share of the prompt that a warm request should have found cached


def run_cache_test(rp: Any, case_ids: Sequence[str], prefix: str, authorized_by: str) -> Dict[str, Any]:
    """Three sends of A per question under one guard; writes ``<prefix>/replay.jsonl`` with the condition on each row."""
    guard = reader_replay.RunGuard()
    token = uuid.uuid4().hex[:8]
    state = {"case": "", "cond": ""}
    rp.services.salt = rp.services.salt or f"{prefix}-{token}"
    rp.services.salt_fn = lambda key, attempt: f"{prefix}-{token}-{state['case']}-{'Y' if state['cond'] == 'split' else 'X'}"
    rows: List[Dict[str, Any]] = []
    for case in case_ids:
        for cond in CONDITIONS:
            load = reader_replay.reasoner_load()
            if not guard.before(load, (case, cond)):
                break
            state["case"], state["cond"] = case, cond
            row = rp.run(case, "A", repeat=0, label=f"{prefix}-{cond}")
            row["load_before"], row["load_after"], row["condition"] = load, reader_replay.reasoner_load(), cond
            row["expect_cached"] = cond == "warm"            # the same salt again is meant to find its prefix; that is not a leak
            guard.after(row)
            rows.append(row)
            if guard.stop:
                break
        if guard.stop:
            break
    out = reader_replay.RESULTS / prefix
    out.mkdir(parents=True, exist_ok=True)
    (out / "replay.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + ("\n" if rows else ""))
    manifest = {"prefix": prefix, "authorized_by": authorized_by, "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "cases": list(case_ids), "git": reader_replay._git_sha(),
                "planned": len(case_ids) * len(CONDITIONS), "sent": len(rows), "stopped": guard.stop}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def _vllm(row: Dict[str, Any]) -> Dict[str, Any]:
    atts = [a.get("vllm") or {} for a in row.get("attempts") or []]
    return atts[-1] if atts else {}


def summarize(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Per condition and per question, using only readings that are ours alone; then the verdicts, each withheld when too few readings are attributable.

    No server-wide or cumulative figure enters here: a reading is used only if exactly our one request finished on the
    server between its two metric reads and none was running before (``vllm_probe.delta``)."""
    by: Dict[str, Dict[str, Dict[str, Any]]] = {c: {} for c in CONDITIONS}
    for r in rows:
        by[r["condition"]][r["case_id"]] = r
    cases = sorted(set(by["cold"]) & set(by["warm"]) & set(by["split"]))
    mine = {c: {k: _vllm(by[c][k]) for k in cases} for c in CONDITIONS}
    ok = {c: {k: v for k, v in mine[c].items() if v.get("attributable")} for c in CONDITIONS}
    out: Dict[str, Any] = {"cases": len(cases), "per_condition": {}}
    for cond in CONDITIONS:
        rs = [by[cond][c] for c in cases]
        ours = list(ok[cond].values())
        out["per_condition"][cond] = {
            "label": LABELS[cond], "median_reasoner_s": round(st.median(r["reasoner_seconds"] for r in rs), 3) if rs else None,
            "attributable": f"{len(ours)}/{len(cases)}", "median_cached_share": round(st.median(v["cached_share"] for v in ours), 3) if ours else None,
            "median_prefill_s": round(st.median(v["prefill_s"] for v in ours), 3) if ours else None,
            "image_items_found_in_cache": [sum(v["mm_hits"] for v in ours), sum(v["mm_items"] for v in ours)] if ours else None,
        }

    def paired(a: str, b: str, restrict: Optional[Sequence[str]] = None) -> Optional[Dict[str, Any]]:
        keys = [c for c in (restrict if restrict is not None else cases) if c in ok[a] and c in ok[b]]
        d = [by[a][c]["reasoner_seconds"] - by[b][c]["reasoner_seconds"] for c in keys]
        return {"median_s": round(st.median(d), 3), "first_slower": sum(x > 0 for x in d), "of": len(d)} if d else None

    # the image-cache contrast is only readable on questions whose first send really missed the image cache
    separable = [c for c in cases if c in ok["cold"] and ok["cold"][c]["mm_items"] and ok["cold"][c]["mm_hits"] < ok["cold"][c]["mm_items"]]
    prefix = paired("split", "warm")
    image = paired("cold", "split", separable)
    enough = all(len(ok[c]) >= MIN_ATTRIBUTABLE for c in CONDITIONS)
    leaks = [k for c in ("cold", "split") for k, v in ok[c].items() if v["cached_tokens"] > ISOLATION_TOLERANCE]
    warm_hit = [v["cached_share"] >= WARM_SHARE for v in ok["warm"].values()]
    out.update({
        "prefix_cache_effect_split_minus_warm": prefix, "image_cache_effect_cold_minus_split": image, "image_effect_separable_questions": len(separable),
        "answers_identical": {"cold_vs_warm": sum(by["cold"][c]["answer"] == by["warm"][c]["answer"] for c in cases),
                              "cold_vs_split": sum(by["cold"][c]["answer"] == by["split"][c]["answer"] for c in cases),
                              "warm_vs_split": sum(by["warm"][c]["answer"] == by["split"][c]["answer"] for c in cases), "of": len(cases)},
        "same_final_payload": sum(len({by[k][c]["final_payload_sha256"] for k in CONDITIONS}) == 1 for c in cases),
    })
    if not enough:
        out["verdicts"] = {"all": "undetermined: fewer than %d attributable readings in some condition; no statement about mechanism" % MIN_ATTRIBUTABLE}
    else:
        out["verdicts"] = {
            "salt_isolates_requests": "yes" if not leaks and warm_hit and all(warm_hit) else ("no: salted requests found cached prefixes in " + ", ".join(sorted(set(leaks))) if leaks else "partly: a warm request did not find its prefix"),
            "prefix_cache_effect": ("observed: a different salt was slower than a warm send in %d of %d questions (median %+.2f s)" % (prefix["first_slower"], prefix["of"], prefix["median_s"])
                                    if prefix and prefix["first_slower"] >= prefix["of"] - 1 and prefix["median_s"] > 0.1 else "not clearly observed"),
            "image_cache_effect": ("undetermined: too few questions whose first send missed the image cache" if len(separable) < MIN_ATTRIBUTABLE
                                   else ("observed (median %+.2f s)" % image["median_s"] if image and image["median_s"] > 0.1 else "not clearly observed")),
        }
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="SENDS 3 requests per case to the shared reasoner: needs the machine owner's authorization")
    r.add_argument("--cases", nargs="+", required=True); r.add_argument("--prefix", required=True); r.add_argument("--authorized-by", required=True)
    s = sub.add_parser("summarize", help="offline"); s.add_argument("--prefix", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        import bench.page_qa as pq
        from bench import vllm_probe
        from src.gateway.production_controller import get_production_controller

        queries = {q["case_id"]: q for q in pq.questions()}
        cases = {c: {"query": queries[c]["query"], "gold": sorted(queries[c]["gold"])} for c in a.cases}
        rp = reader_replay.Replayer(get_production_controller(), reader_replay._load_frozen(), cases, probe=vllm_probe.Probe(), salt=f"{a.prefix}-{uuid.uuid4().hex[:8]}")
        print(json.dumps(run_cache_test(rp, a.cases, a.prefix, a.authorized_by), indent=1))
    else:
        rows = [json.loads(l) for l in (reader_replay.RESULTS / a.prefix / "replay.jsonl").read_text().splitlines()]
        print(json.dumps(summarize(rows), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
