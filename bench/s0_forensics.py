"""What the stored S0 pilot rows and the two stored live runs say about latency and answer stability.

Offline: reads result files already on disk (no request to any service).  Two questions:

1. Why did the replay's reasoner time come out at 0.58x the live requests'?  The replay sent each prompt twice, one after
   the other, and the first attempt's prompts had been sent before the corrected run.  Within a case the same prompt is
   timed on its first send and on its repeat; that is a paired comparison with no other difference.
2. When is the reader's answer the same?  The two stored live runs (``long_reply_1`` and ``_2``) are classified by what
   differed in their input (pages, order, first page) and by whether the answer, its figures or its grade changed; the
   pilot's cold and warm sends of one prompt are compared the same way.

What the data can and cannot say is written into the result under ``reading``.

    python -m bench.s0_forensics            # writes bench/results/s0_forensics/summary.json
"""

from __future__ import annotations

import json
import re
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence

from bench.paired_stats import mcnemar_exact

RESULTS = Path(__file__).resolve().parent / "results"


def _read(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _by(rows: Iterable[Dict[str, Any]], repeat: int) -> Dict[str, Dict[str, Any]]:
    return {r["case_id"]: r for r in rows if r.get("repeat", 0) == repeat}


def fit(points: Sequence[Sequence[float]]) -> Dict[str, float]:
    """Least squares seconds = intercept + slope * output tokens."""
    n = len(points)
    mx, my = sum(p[0] for p in points) / n, sum(p[1] for p in points) / n
    sxx = sum((p[0] - mx) ** 2 for p in points)
    slope = sum((p[0] - mx) * (p[1] - my) for p in points) / sxx if sxx else 0.0
    return {"n": n, "intercept_s": round(my - slope * mx, 3), "s_per_output_token": round(slope, 4)}


def first_send_vs_repeat(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Seconds of the reasoner for the first send of a prompt and for its immediate repeat, case by case."""
    first, again = _by(rows, 0), _by(rows, 1)
    ids = sorted(set(first) & set(again))
    diffs = {c: first[c]["reasoner_seconds"] - again[c]["reasoner_seconds"] for c in ids}
    slower = sum(d > 0 for d in diffs.values())
    single = [c for c in ids if first[c]["n_attempts"] == 1 and again[c]["n_attempts"] == 1]
    return {
        "cases": len(ids), "first_send_slower": slower, "sign_test_p": mcnemar_exact(slower, len(ids) - slower),
        "median_first_s": round(st.median(first[c]["reasoner_seconds"] for c in ids), 3),
        "median_repeat_s": round(st.median(again[c]["reasoner_seconds"] for c in ids), 3),
        "median_difference_s": round(st.median(diffs.values()), 3),
        "fit_first": fit([(first[c]["completion_tokens_final"], first[c]["reasoner_seconds"]) for c in single]),
        "fit_repeat": fit([(again[c]["completion_tokens_final"], again[c]["reasoner_seconds"]) for c in single]),
    }


def figure_signature(answer: str, figures) -> List[str]:
    """The figures an answer states, citations dropped and separators ignored (2,391 and 2.391 are one token here)."""
    return sorted(re.sub(r"[ ,.]", "", f) for f in figures(re.sub(r"\[[^\]]*\]", "", answer or "")))


def classify_pair(a: Mapping[str, Any], b: Mapping[str, Any]) -> str:
    da, db = a["delivered"], b["delivered"]
    if da == db:
        return "same pages, same order"
    if sorted(da) == sorted(db):
        return "same pages, new order"
    return "different pages"


def stability_of_two_runs(r1: Mapping[str, Mapping[str, Any]], r2: Mapping[str, Mapping[str, Any]], ids: Sequence[str], figures) -> Dict[str, Any]:
    """Answer change between two live runs against what changed in the input the reader was given."""
    ids = [c for c in ids if c in r1 and c in r2]
    table: Dict[str, Counter] = defaultdict(Counter)
    for c in ids:
        a, b = r1[c], r2[c]
        key = classify_pair(a, b)
        if key == "same pages, same order":
            key += ", no context-shortening in either run" if not a["fallbacks"] and not b["fallbacks"] else ", context shortened in a run"
        t = table[key]
        t["questions"] += 1
        t["answer text differs"] += a["answer"] != b["answer"]
        t["figures differ"] += figure_signature(a["answer"], figures) != figure_signature(b["answer"], figures)
        t["grade differs"] += a.get("correct") != b.get("correct")
    by_first = defaultdict(Counter)
    for c in ids:
        a, b = r1[c], r2[c]
        k = "no page delivered" if not a["delivered"] or not b["delivered"] else ("first page same" if a["delivered"][0] == b["delivered"][0] else "first page differs")
        by_first[k]["questions"] += 1
        by_first[k]["answer text differs"] += a["answer"] != b["answer"]
    by_top20 = defaultdict(Counter)
    for c in ids:
        k = "ranked list same" if r1[c]["ranked"] == r2[c]["ranked"] else "ranked list differs"
        by_top20[k]["questions"] += 1
        by_top20[k]["answer text differs"] += r1[c]["answer"] != r2[c]["answer"]
    return {"questions": len(ids), "by_input_change": {k: dict(v) for k, v in sorted(table.items())},
            "by_first_page": {k: dict(v) for k, v in by_first.items()}, "by_ranked_list": {k: dict(v) for k, v in by_top20.items()}}


def repeats_of_one_prompt(cold_first: Sequence[Dict[str, Any]], later: Sequence[Dict[str, Any]], figures) -> Dict[str, Any]:
    """The pilot's replays: the same prompt sent twice in a row (first send, then repeat), and across the two runs."""
    first, again = _by(cold_first, 0), _by(cold_first, 1)
    ids = sorted(set(first) & set(again))
    flips = [c for c in ids if first[c]["answer"] != again[c]["answer"]]
    out: Dict[str, Any] = {
        "first_vs_repeat_same_run": {"cases": len(ids), "answers_identical": len(ids) - len(flips), "flipped": flips,
                                     "flips_that_change_a_figure": [c for c in flips if figure_signature(first[c]["answer"], figures) != figure_signature(again[c]["answer"], figures)]},
    }
    l0, l1 = _by(later, 0), _by(later, 1)
    out["repeat_vs_repeat_later_run"] = {"cases": len(set(l0) & set(l1)), "answers_identical": sum(l0[c]["answer"] == l1[c]["answer"] for c in set(l0) & set(l1))}
    same_input = [c for c in ids if c in l0 and first[c]["delivered"] == l0[c]["delivered"]]
    out["same_delivered_order_across_runs"] = {"cases": len(same_input), "answers_identical": sum(first[c]["answer"] == l0[c]["answer"] for c in same_input)}
    return out


def token_equality_is_weak(replay: Mapping[str, Mapping[str, Any]], live: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    """How often equal token counts coexisted with a different order or first page: why they cannot prove equal input."""
    ids = sorted(set(replay) & set(live))
    same_tokens = [c for c in ids if replay[c]["prompt_tokens_final"] == live[c]["input_tokens"]]
    return {
        "cases": len(ids), "equal_token_counts": len(same_tokens),
        "of_those_with_a_different_page_order": sum(replay[c]["delivered"] != live[c]["delivered"] for c in same_tokens),
        "of_those_with_a_different_first_page": sum(replay[c]["delivered"][0] != live[c]["delivered"][0] for c in same_tokens),
    }


def metrics_context(text: str) -> Dict[str, Any]:
    """Server-lifetime means from one reading of the reasoner's metrics page: context, not evidence about any request."""
    from bench import vllm_probe

    r = vllm_probe.reading(text)
    n = r["e2e_s_count"]
    return {
        "requests_since_start": n, "mean_prompt_tokens": round(r["prompt_tokens"] / n), "share_of_prompt_tokens_from_prefix_cache": round(r["cached_tokens"] / r["prompt_tokens"], 3),
        "multimodal_cache_hit_rate": round(r["mm_hits"] / r["mm_queries"], 3) if r["mm_queries"] else None,
        "mean_queue_s": round(r["queue_s_sum"] / n, 3), "mean_ttft_s": round(r["ttft_s_sum"] / n, 3), "mean_decode_s": round(r["decode_s_sum"] / n, 3),
        "mean_e2e_s": round(r["e2e_s_sum"] / n, 3), "mean_generation_tokens": round(r["generation_tokens"] / n),
        "note": "cumulative over the server's life and shared with other jobs; the build's prefill-time histogram is corrupt and not used",
    }


def build() -> Dict[str, Any]:
    from bench.table_render import figures

    corrected = _read(RESULTS / "s0_pilot_replay" / "replay.jsonl")
    attempt1 = _read(RESULTS / "s0_pilot_replay_attempt1_wrong_order" / "replay.jsonl")
    live = {r["case_id"]: r for r in _read(RESULTS / "s0_pilot_live" / "live.jsonl")}
    run1 = {r["case_id"]: r for r in _read(RESULTS / "long_reply_1" / "per_query.jsonl")}
    run2 = {r["case_id"]: r for r in _read(RESULTS / "long_reply_2" / "per_query.jsonl")}
    partitions = json.loads((Path(__file__).resolve().parents[1] / "docs" / "sdd" / "partitions.json").read_text())
    first_corrected = _by(corrected, 0)
    live_first_page = {"same_as_frozen": [], "differs": []}
    for c, row in first_corrected.items():
        live_first_page["same_as_frozen" if live[c]["delivered"][0] == row["delivered"][0] else "differs"].append(
            {"live_s": live[c]["reasoner_seconds"], "replay_s": row["reasoner_seconds"]})
    return {
        "source": "stored files only; no request was made to produce this (the metrics page was read once with a GET)",
        "metrics_context": metrics_context((RESULTS / "s0_forensics" / "vllm_metrics_2026-10-28.txt").read_text()),
        "latency": {
            "attempt1_prompts_first_send_vs_repeat": first_send_vs_repeat(attempt1),
            "corrected_run_first_vs_repeat": first_send_vs_repeat(corrected),
            "live_median_s": round(st.median(r["reasoner_seconds"] for r in live.values()), 3),
            "corrected_replay_median_s": round(st.median(r["reasoner_seconds"] for r in first_corrected.values()), 3),
            "live_with_same_first_page_as_frozen": {k: {"n": len(v), "median_live_s": round(st.median(x["live_s"] for x in v), 3), "median_replay_s": round(st.median(x["replay_s"] for x in v), 3)} for k, v in live_first_page.items() if v},
            "token_equality_weak": token_equality_is_weak({c: r for c, r in first_corrected.items()}, live),
        },
        "stability": {
            "two_live_runs_all_194": stability_of_two_runs(run1, run2, sorted(run1), figures),
            "two_live_runs_dx_62": stability_of_two_runs(run1, run2, partitions["roles"]["dx"], figures),
            "pilot_replays": repeats_of_one_prompt(attempt1, corrected, figures),
        },
        "reading": [
            "A prompt's second send is faster than its first in every one of the 16 cases (sign test); the stored rows cannot say whether the prefix KV cache, the multimodal input cache, or both account for it, because neither was read per request. The server-lifetime counters (see metrics_context) show both caches are active.",
            "Where two live runs delivered the same pages in the same order with no context shortening, a minority of answers still differed in text (counts under stability), mostly in wording or number format, a few in a figure; the pilot's replays of one prompt, sent first cold and then again, differ the same way. The reader is therefore not shown to be deterministic across cache states or under load; the 16 of 16 identical repeats compared two sends that were both warm.",
            "Equal token counts coexisted with different page order and a different first page, so they are not evidence of equal input.",
        ],
    }


def main() -> int:
    summary = build()
    out = RESULTS / "s0_forensics"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float) + "\n")
    print(json.dumps(summary, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
