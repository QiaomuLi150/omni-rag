"""Offline coverage audit of B2 on the development pages, and of the prompt-token cost of B and B2.

Population: the gold pages of the ``rules`` questions (the only pages rule writing may read), one row per question-page
pair.  Nothing here calls a service.  Two parts:

1. **Coverage funnel.**  Every pair ends in exactly one terminal category: the page has no table, the page's tables
   are all ineligible for B (with B's own reason), B2 fell back (with its code), or B2 acted.  Failures are then
   attributed to one of the causes the review named (table extraction, row/period alignment, multilingual matching,
   rules that are too conservative) or to "no match", by counterfactual: the same pair is re-run with one constraint
   relaxed at a time (the glossary off or on, the window, the confidence floor, the caps, the penalty for unmatched
   words), and a pair counts against a cause when relaxing it makes B2 act.  A counterfactual says that B2 *would act*,
   not that it would be right.
2. **Token budget.**  Tokens (the deployed model's own tokenizer, read from the local copy of the same revision) of each
   page as the reader gets it (first 2,400 characters) under A, B and B2, with the figures kept in that window; and, on the
   16 frozen S0 questions, the whole-prompt estimate (tokenizer count of the prompt text plus the image/template part
   measured in the real S0 runs) against the 8,192-token context.

Label-free except for one clearly separated in-sample diagnostic (``containment``), which reads the dataset's reference
answers of the ``rules`` questions to say whether an excerpt that acted contains the reference's figures.  It is reported
and not used to set any rule or constant.

    python -m bench.b2_audit            # writes bench/results/b2_audit/summary.json
"""

from __future__ import annotations

import glob
import json
import re
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from bench import fin_glossary, table_focus as tf, table_render as tr

import os
RESULTS = Path(__file__).resolve().parent / "results"
WINDOW = tf.WINDOW
TOKENIZER = Path(os.environ.get("OMNIRAG_QWEN3VL_TOKENIZER", str(Path.home() / ".cache/huggingface/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b/tokenizer.json")))
CONTEXT, MAX_TOKENS = 8192, 128

# B's block reasons -> the cause the review named
B_REASON_CAUSE = {
    "fewer than two data columns": "table extraction",
    "figure rows do not match the header width": "table extraction",
    "period header not mappable": "row/period alignment",
    "a data column has no name, or two share one": "row/period alignment",
    "a period spans columns that have no sub-headings": "row/period alignment",
    "no row-label column": "row/period alignment",
    "figures changed; original kept": "row/period alignment",
}
B2_CODE_CAUSE = {
    "no_content_word": "multilingual matching", "no_row_word": "no match", "no_row_share": "no match", "generic_only": "no match",
    "below_floor": "conservative rules", "too_many_rows": "conservative rules", "too_many_tables": "conservative rules", "too_many_cells": "conservative rules",
    "too_many_periods": "conservative rules", "too_long": "conservative rules", "beyond_window": "conservative rules",
    "period_absent": "row/period alignment", "column_words_absent": "row/period alignment", "no_column": "row/period alignment", "doubtful_cell": "table extraction",
}
RELAXATIONS: Dict[str, Dict[str, Any]] = {
    "window off (scope=page)": {"scope": "page"},
    "floor halved": {"params": {"MIN_SCORE": 0.3, "MIN_COVERAGE": 0.3}},
    "caps doubled": {"params": {"MAX_ROWS": 12, "MAX_CELLS": 48, "MAX_TABLES": 4, "MAX_CHARS": 1800, "MAX_PERIOD_COLUMNS": 16}},
    "unmatched-word penalty halved": {"params": {"UNMATCHED_WEIGHT": 0.25}},
}


def pairs() -> List[Dict[str, Any]]:
    """Question-page pairs of the ``rules`` partition: the question as asked and the page text."""
    import bench.page_qa as pq
    from bench import partitions

    rules = set(json.loads(partitions.OUT.read_text())["roles"]["rules"])
    qs = [q for q in pq.questions() if q["case_id"] in rules]
    gold = {g for q in qs for g in q["gold"]}
    pages: Dict[str, str] = {}
    for path in sorted(glob.glob(str(pq.VIDORE / "corpus/*/*/*.arrow"))):
        t = pq._arrow(path).select(["corpus_id", "markdown"])
        pages.update({str(c): m for c, m in zip(t.column("corpus_id").to_pylist(), t.column("markdown").to_pylist()) if str(c) in gold})
    return [{"case_id": q["case_id"], "query": q["query"], "page": pid, "markdown": pages[pid], "reference": q["reference"]} for q in qs for pid in sorted(q["gold"])]


def language_class(query: str) -> str:
    if tf._clearly_english(query):
        return "en"
    return fin_glossary.language_of(tf._WORD.findall(query))


def b_profile(markdown: str) -> Dict[str, Any]:
    out = tr.render_page(markdown)
    reasons = Counter(b["reason"] or "rebuilt" for b in out["blocks"])
    return {"blocks": len(out["blocks"]), "rebuilt": reasons.get("rebuilt", 0), "reasons": dict(reasons), "has_table": bool(out["blocks"])}


def terminal(pair: Dict[str, Any], prof: Dict[str, Any], res: Dict[str, Any]) -> Tuple[str, str]:
    """(terminal category, cause) for one pair, before counterfactuals."""
    if not prof["has_table"]:
        return "page has no table", "table extraction"
    if prof["rebuilt"] == 0:
        reasons = {r: n for r, n in prof["reasons"].items() if r != "rebuilt"}
        top = sorted(reasons.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        return f"B-ineligible: {top}", B_REASON_CAUSE.get(top, "table extraction")
    if res["excerpt"] is not None:
        return "B2 acted", "acted"
    code = res["fallback_code"]
    return f"B2 fallback: {code}", B2_CODE_CAUSE.get(code, "no match")


def audit_pairs(all_pairs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    funnel: Dict[str, Counter] = defaultdict(Counter)
    causes: Dict[str, Counter] = defaultdict(Counter)
    relax_hits: Dict[str, Counter] = defaultdict(Counter)
    glossary_effect = Counter()
    detail: List[Dict[str, Any]] = []
    unknown_words: Counter = Counter()
    translated = total_words = matched_passthrough = 0
    for p in all_pairs:
        lang = language_class(p["query"])
        group = "en" if lang == "en" else "de/it"
        prof = b_profile(p["markdown"])
        res = tf.focus_page(p["markdown"], p["query"], None, p["page"])
        term, cause = terminal(p, prof, res)
        # language: on pages B2 can read, would the glossary make the difference?
        if lang != "en" and prof["rebuilt"]:
            noglos = tf.focus_page(p["markdown"], p["query"], None, p["page"], glossary=False)
            glossary_effect["acts with glossary, not without" if (res["excerpt"] is not None and noglos["excerpt"] is None) else
                            "acts both" if res["excerpt"] is not None else "acts with neither"] += 1
        profile = tf.analyze_query(p["query"])
        if lang != "en":
            labels = {t for c in tr.render_page(p["markdown"])["cells"] for t in tf._label_terms(c["row"])}
            for w in profile.unknown:
                total_words += 1
                st_ = tf.stem(fin_glossary.fold(w))
                if prof["rebuilt"] and st_ in labels:
                    matched_passthrough += 1                  # an English term inside the question that is a row-label word on the page
                elif prof["rebuilt"]:
                    unknown_words[fin_glossary.fold(w)] += 1
            translated += len(profile.terms)
        hits = []
        if term.startswith("B2 fallback"):
            for name, kw in RELAXATIONS.items():
                r2 = tf.focus_page(p["markdown"], p["query"], None, p["page"], **kw)
                if r2["excerpt"] is not None:
                    hits.append(name)
                    relax_hits[group][name] += 1
            allrel = tf.focus_page(p["markdown"], p["query"], None, p["page"], scope="page", params={k: v for kw in RELAXATIONS.values() for k, v in kw.get("params", {}).items()})
            if allrel["excerpt"] is not None:
                relax_hits[group]["all relaxations together"] += 1
            if lang != "en" and profile.unknown and cause in ("no match", "multilingual matching"):
                cause = "multilingual matching"            # the glossary left words untranslated and nothing matched
            if hits and cause in ("conservative rules", "no match"):
                cause = "conservative rules"
        # B-ineligible pages: would a raw row of an unrebuilt table have matched?
        raw_potential = False
        if term.startswith("B-ineligible") or term == "page has no table":
            raw_potential = _raw_row_match(p["markdown"], profile.terms)
        funnel[group][term] += 1
        causes[group][cause] += 1
        if raw_potential:
            relax_hits[group]["raw-row mode (tables B did not rebuild)"] += 1
        detail.append({"case": p["case_id"], "page": p["page"], "lang": lang, "terminal": term, "cause": cause, "relaxations": hits, "raw_row_match": raw_potential})
    stage = {}
    for g, c in funnel.items():
        stage[g] = {"page has no table": c.get("page has no table", 0),
                    "page has tables, none eligible for B": sum(n for k, n in c.items() if k.startswith("B-ineligible")),
                    "B-eligible page, B2 fell back": sum(n for k, n in c.items() if k.startswith("B2 fallback")),
                    "B2 acted": c.get("B2 acted", 0)}
    return {
        "pairs": len(all_pairs), "by_group": {g: sum(c.values()) for g, c in funnel.items()}, "stage_summary": stage,
        "terminal_categories": {g: dict(sorted(c.items(), key=lambda kv: -kv[1])) for g, c in funnel.items()},
        "cause_of_not_acting": {g: dict(sorted(c.items(), key=lambda kv: -kv[1])) for g, c in causes.items()},
        "would_act_if_relaxed": {g: dict(c) for g, c in relax_hits.items()},
        "glossary_effect_on_b_eligible_pages_non_english": dict(glossary_effect),
        "glossary_gaps_non_english": {"words the glossary left alone": total_words, "of which an English row-label word on a B-eligible page (a passthrough that works)": matched_passthrough,
                                     "left alone and matching no row label on a B-eligible page (candidate gaps, top 25)": [w for w, _ in unknown_words.most_common(25)]},
        "detail": detail,
    }


def _raw_row_match(markdown: str, terms: Sequence[str]) -> bool:
    """Does any raw table row (in a table B did not rebuild) share at least two content stems with the question?"""
    for b in tr.table_blocks(markdown.split("\n")):
        for row in b.rows:
            label = " ".join(c for c in row if tr.kind(c) == "text")
            if len(set(tf._label_terms(label)) & set(terms)) >= 2:
                return True
    return False


# ---------------------------------------------------------------------------
# containment: in-sample, reads the reference answer, sets nothing
# ---------------------------------------------------------------------------

def _digits(token: str) -> str:
    return re.sub(r"[^\d]", "", token)


def figure_in(token: str, text: str) -> bool:
    """Is a reference figure stated in ``text``, under any reading of its separators, in the same or another scale and rounded as written?"""
    from bench.answer_score import match_value
    from src.gateway.claim_check import _readings

    return any(match_value(text, v)["matched"] for v in {r[0] for r in _readings(token)})


def ref_figures(reference: str) -> List[str]:
    return [f for f in tr.figures(reference) if _digits(f)]


def _containment_of(p: Dict[str, Any], res: Dict[str, Any]) -> str:
    ref = ref_figures(p["reference"])
    excerpt = " ".join(c["printed"] for c in res["excerpt"].cells)
    on_page = [f for f in ref if figure_in(f, p["markdown"])]
    in_excerpt = [f for f in on_page if figure_in(f, excerpt)]
    if not ref:
        return "reference has no figure"
    if not on_page:
        return "no reference figure is on this page"
    if len(in_excerpt) == len(on_page):
        return "excerpt has all reference figures present on the page"
    return "excerpt has some" if in_excerpt else "excerpt has none of them"


def containment(all_pairs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """In-sample diagnostic.  For pairs where B2 acts, of the reference answer's figures that are on the page at all, how many are in the excerpt?

    Reported for the rules as they are and, to tell caution from error, for the pairs that start to act when one constraint is relaxed.
    It reads the dataset's reference answers of the ``rules`` questions and sets no rule or constant; a relaxation would have to be justified
    and frozen separately before any other page is looked at."""
    out: Dict[str, Counter] = defaultdict(Counter)
    for p in all_pairs:
        base = tf.focus_page(p["markdown"], p["query"], None, p["page"])
        if base["excerpt"] is not None:
            out["rules as they are"]["acted"] += 1
            out["rules as they are"][_containment_of(p, base)] += 1
            continue
        if base["fallback_code"] in ("no_table_rebuilt",):
            continue
        union = {k: v for kw in RELAXATIONS.values() for k, v in kw.get("params", {}).items()}
        for name, kw in list(RELAXATIONS.items()) + [("all relaxations together", {"scope": "page", "params": union})]:
            r2 = tf.focus_page(p["markdown"], p["query"], None, p["page"], **kw)
            if r2["excerpt"] is not None:
                out[f"newly acting when relaxed: {name}"]["acted"] += 1
                out[f"newly acting when relaxed: {name}"][_containment_of(p, r2)] += 1
    return {k: dict(v) for k, v in out.items()}


def availability(all_pairs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """In-sample diagnostic: are the reference answer's figures in the text the reader gets?  (A ceiling for any text-side representation.)

    Per pair, over the figures of the reference answer (years excluded; matched under any separator reading, in the same or another scale,
    as rounded): all of them in the first 2,400 characters of the gold page, some, only elsewhere on the page, or nowhere in the page text.
    Reads reference answers of ``rules`` questions."""
    out = Counter()
    for p in all_pairs:
        ref = ref_figures(p["reference"])
        if not ref:
            out["reference has no figure"] += 1
            continue
        win, page = windowed(p["markdown"]), p["markdown"]
        in_win = [f for f in ref if figure_in(f, win)]
        in_page = [f for f in ref if figure_in(f, page)]
        if len(in_win) == len(ref):
            out["all in the served window"] += 1
        elif in_win:
            out["some in the served window"] += 1
        elif in_page:
            out["on the page but beyond the window"] += 1
        else:
            out["not in the page text at all"] += 1
    out["pairs"] = len(all_pairs)
    return dict(out)


# ---------------------------------------------------------------------------
# token budget
# ---------------------------------------------------------------------------

def tokenizer():
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(TOKENIZER))


def windowed(text: str, limit: int = WINDOW) -> str:
    """What the controller keeps of a page's text (``pack_evidence``: strip, cut at the per-page limit, mark the cut)."""
    t = (text or "").strip()
    return t[:limit].rstrip() + " …[evidence_text_truncated]" if len(t) > limit else t


def _summary(values: Sequence[float]) -> Dict[str, float]:
    v = sorted(values)
    if not v:
        return {}
    return {"n": len(v), "mean": round(sum(v) / len(v), 1), "median": v[len(v) // 2], "p90": v[int(0.9 * (len(v) - 1))], "max": v[-1], "min": v[0]}


def page_tokens(all_pairs: Sequence[Dict[str, Any]], tok) -> Dict[str, Any]:
    """Tokens and figures in the reader's window per page under A, B and (on pairs where it acted) B2."""
    count = lambda text: len(tok.encode(text).ids)
    seen: Dict[str, Dict[str, Any]] = {}
    for p in all_pairs:
        if p["page"] in seen:
            continue
        b_text = tr.render_page(p["markdown"], p["page"])["text"]
        seen[p["page"]] = {"a": windowed(p["markdown"]), "b": windowed(b_text), "changed": b_text != p["markdown"]}
    a_tok = {k: count(v["a"]) for k, v in seen.items()}
    b_tok = {k: count(v["b"]) for k, v in seen.items()}
    changed = [k for k, v in seen.items() if v["changed"]]
    figs = lambda t: len(tr.figures(t))
    lost = [(figs(seen[k]["a"]) - figs(seen[k]["b"])) for k in changed]
    b2_rows = []
    for p in all_pairs:
        res = tf.focus_page(p["markdown"], p["query"], None, p["page"])
        if res["excerpt"] is not None:
            w = windowed(res["text"])
            b2_rows.append({"page": p["page"], "tokens_b2": count(w), "tokens_b": b_tok[p["page"]], "tokens_a": a_tok[p["page"]], "figures_b2": figs(w), "figures_b": figs(seen[p["page"]]["b"]), "figures_a": figs(seen[p["page"]]["a"])})
    return {
        "pages": len(seen), "pages_changed_by_b": len(changed),
        "window_tokens_A_all_pages": _summary(list(a_tok.values())),
        "B_minus_A_tokens_on_changed_pages": _summary([b_tok[k] - a_tok[k] for k in changed]),
        "B_minus_A_tokens_share_of_changed_pages_longer": round(sum(b_tok[k] > a_tok[k] for k in changed) / len(changed), 3) if changed else None,
        "B_minus_A_figures_in_window_on_changed_pages": {"more": sum(x < 0 for x in lost), "same": sum(x == 0 for x in lost), "fewer": sum(x > 0 for x in lost), "total_difference": -sum(lost)},
        "B2_where_it_acted": {"pairs": len(b2_rows), "B2_minus_B_tokens": _summary([r["tokens_b2"] - r["tokens_b"] for r in b2_rows]),
                              "B2_minus_A_tokens": _summary([r["tokens_b2"] - r["tokens_a"] for r in b2_rows]),
                              "figures_in_window_B2_minus_A": [r["figures_b2"] - r["figures_a"] for r in b2_rows]},
    }


def prompt_budget_s0(tok) -> Dict[str, Any]:
    """Whole-prompt estimate on the 16 frozen S0 questions: tokenizer count of the prompt text + (real S0 prompt tokens - tokenizer count of A's text)."""
    from types import SimpleNamespace

    import bench.page_qa as pq
    from bench import ab_plan, reader_replay
    from src.gateway.production_controller import ProductionMultimodalController

    frozen = reader_replay._load_frozen()
    queries = {q["case_id"]: q["query"] for q in pq.questions()}
    real = {}
    for line in (RESULTS / "s0_pilot_replay" / "replay.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["repeat"] == 0 and r["attempts"]:
            real[r["case_id"]] = r["attempts"][0]["prompt_tokens"]
    reasoner = ab_plan.RecordingReasoner()
    ctrl = ProductionMultimodalController(model_gateway=reasoner, minicpm_client=SimpleNamespace(base_url="x"))
    rp = reader_replay.Replayer(ctrl, frozen, {c: {"query": queries[c], "gold": []} for c in frozen})
    prompts: Dict[str, Dict[str, str]] = {}
    for arm in ("A", "B", "B2"):
        for c in frozen:
            n = len(reasoner.calls)
            rp.run(c, arm, label="budget")
            prompts.setdefault(c, {})[arm] = reasoner.calls[n]["prompt"]
    rows = []
    limit = CONTEXT - MAX_TOKENS
    for c, by_arm in prompts.items():
        t = {arm: len(tok.encode(text).ids) for arm, text in by_arm.items()}
        if c not in real:
            continue
        offset = real[c] - t["A"]                              # image tokens and template, the same for every arm of the question
        rows.append({"case": c, "real_A": real[c], "offset": offset, **{f"est_{arm}": t[arm] + offset for arm in t}, "B_changes_text": by_arm["B"] != by_arm["A"], "B2_differs_from_B": by_arm["B2"] != by_arm["B"]})
    over = lambda key: sum(r[key] > limit for r in rows)
    return {
        "questions": len(rows), "input_limit_tokens": limit,
        "mean_real_A": round(sum(r["real_A"] for r in rows) / len(rows), 1) if rows else None,
        "mean_est_B_minus_A": round(sum(r["est_B"] - r["real_A"] for r in rows) / len(rows), 1) if rows else None,
        "mean_est_B2_minus_A": round(sum(r["est_B2"] - r["real_A"] for r in rows) / len(rows), 1) if rows else None,
        "over_input_limit": {"A": over("real_A"), "B": over("est_B"), "B2": over("est_B2")},
        "within_300_tokens_of_limit": {"A": sum(r["real_A"] > limit - 300 for r in rows), "B": sum(r["est_B"] > limit - 300 for r in rows)},
        "questions_where_B_changes_text": sum(r["B_changes_text"] for r in rows), "questions_where_B2_differs_from_B": sum(r["B2_differs_from_B"] for r in rows),
        "rows": rows,
        "note": "the estimate assumes the image and template part is the same for every arm of a question; a prompt over the limit is shortened by the production retry, which drops evidence",
    }


def main() -> int:
    ps = pairs()
    out = {
        "population": "gold pages of the rules questions; question as asked; glossary on; scope=window",
        "coverage": audit_pairs(ps),
        "containment (in-sample diagnostic; reads reference answers of rules questions; sets no rule)": containment(ps),
        "reference_figures_in_served_text (in-sample diagnostic)": availability(ps),
        "page_tokens": page_tokens(ps, tokenizer()),
        "prompt_budget_s0_questions": prompt_budget_s0(tokenizer()),
    }
    d = RESULTS / "b2_audit"
    d.mkdir(parents=True, exist_ok=True)
    (d / "summary.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    short = {k: v for k, v in out["coverage"].items() if k != "detail"}
    print(json.dumps({**out, "coverage": short}, indent=1, default=float)[:9000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
