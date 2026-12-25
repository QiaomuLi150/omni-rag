"""Paired report for arm B against arm A: is the comparison valid, and what does it show.

Reads the rows ``bench.reader_replay`` writes (one file per arm) and the judge's grades.  Everything is
computed from stored files; nothing here calls a service.  The report has two parts and the second is
only read if the first holds:

1. **Validity** (V1 to V7, `docs/sdd/READER_AB_PILOT_REQUEST.md`): the two arms differ in the text of pages B
   rebuilt and in nothing else; the requests reached the server as intended; the metrics can be attributed.
2. **Outcome**: paired difference on the questions B changed (S_B), with wins, losses, an exact p, a
   cluster-bootstrap interval, a judge-free secondary (reference figures stated), sensitivity cuts, and the
   reader's own movement on identical input (the repeated-A subset).

The decision rule is fixed in the request document and implemented in ``decide``; the pilot is a
feasibility stage and its verdicts are never confirmatory.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence

from bench import payload_fingerprint as pf
from bench.paired_stats import mcnemar_exact, paired_diff, sensitivity

RESULTS = Path(__file__).resolve().parent / "results"
GRADER_LABEL = "provisional: same-family LLM grader (Qwen3-VL-8B grading Qwen3-VL-8B); not an independent judgement"
BLOCK_TOKENS = 16        # vLLM's KV-cache block: a salted request that is cold may still show one block of "cached" tokens


def load(label: str) -> Dict[str, Dict[str, Any]]:
    path = RESULTS / label / "replay.jsonl"
    return {r["case_id"]: r for r in map(json.loads, path.read_text().splitlines()) if r.get("repeat", 0) == 0}


def first_post(row: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """Fingerprint of the first body posted for a question (the first attempt), the one that carries the arm's intent."""
    for attempt in row.get("attempts") or []:
        for post in attempt.get("posts") or []:
            return post["fingerprint"]
    return None


# ---------------------------------------------------------------------------
# 1. validity
# ---------------------------------------------------------------------------

def integrity(a: Mapping[str, Mapping[str, Any]], b: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    """Per question: did B change the text of some pages and nothing else (images, parameters, order, page set)?"""
    ids = sorted(set(a) & set(b))
    per: Dict[str, Dict[str, Any]] = {}
    for c in ids:
        fa, fb = first_post(a[c]), first_post(b[c])
        if fa is None or fb is None or not a[c].get("evidence") or not b[c].get("evidence"):
            per[c] = {"usable": False}
            continue
        diff, ev = pf.compare(fa, fb), pf.compare_evidence(a[c]["evidence"], b[c]["evidence"])
        per[c] = {
            "usable": True, "text_differs": diff["text"], "images_same": not diff["images"], "params_same": not diff["params"],
            "parts_same": not diff["parts"], "same_pages": ev["same_pages"], "same_order": ev["same_order"],
            "image_files_same": ev.get("image_changed") == [], "pages_text_changed": ev.get("text_changed", []),
            "same_attempt_path": a[c]["n_attempts"] == b[c]["n_attempts"] and [x.get("finish_reason") for x in a[c]["attempts"]] == [x.get("finish_reason") for x in b[c]["attempts"]],
            "prompt_tokens": [a[c].get("prompt_tokens_final"), b[c].get("prompt_tokens_final")],
        }
    ok = [v for v in per.values() if v["usable"]]
    intended = [v for v in ok if v["images_same"] and v["params_same"] and v["parts_same"] and v["same_pages"] and v["same_order"] and v["image_files_same"]]
    tokens = [(v["prompt_tokens"][0], v["prompt_tokens"][1]) for v in ok if all(v["prompt_tokens"])]
    return {
        "questions": len(ids), "usable": len(ok), "only_text_differs": len(intended), "text_differs": sum(v["text_differs"] for v in ok),
        "text_identical_but_run": sum(not v["text_differs"] for v in ok),
        "attempt_path_differs": sorted(c for c, v in per.items() if v.get("usable") and not v["same_attempt_path"]),
        "mean_prompt_tokens": [round(sum(t[0] for t in tokens) / len(tokens), 1), round(sum(t[1] for t in tokens) / len(tokens), 1)] if tokens else None,
        "per_question": per,
    }


def attribution(rows: Iterable[Mapping[str, Any]], salted: bool = True) -> Dict[str, Any]:
    """Share of attempts whose server metrics belong to our request alone, and (salted runs) that were served no cached prefix."""
    attempts = [x for r in rows for x in (r.get("attempts") or []) if not x.get("error")]
    seen = [x for x in attempts if x.get("vllm")]
    ours = [x["vllm"] for x in seen if x["vllm"].get("attributable")]
    out: Dict[str, Any] = {"attempts": len(attempts), "with_metrics": len(seen), "attributable": len(ours),
                           "attributable_share": round(len(ours) / len(attempts), 3) if attempts else None}
    if salted and ours:
        cold = [v for v in ours if v["cached_tokens"] <= BLOCK_TOKENS]
        out["cold_share"] = round(len(cold) / len(ours), 3)
        out["max_cached_tokens"] = max(v["cached_tokens"] for v in ours)
    return out


def validity(a, b, a2=None, expected_cases: Optional[Sequence[str]] = None, frozen_delivered: Optional[Mapping[str, Sequence[str]]] = None,
             stopped: Optional[str] = None) -> Dict[str, Any]:
    """V1 to V7 as pass / fail / info, each with the figure it rests on."""
    integ = integrity(a, b)
    rows = list(a.values()) + list(b.values()) + (list(a2.values()) if a2 else [])
    att = attribution(rows, salted=any(r.get("salted") for r in rows))
    v: Dict[str, Any] = {}
    cases = set(expected_cases or a)
    v["V0_all_cases_ran"] = {"pass": set(a) >= cases and set(b) >= cases and not stopped, "have_a": len(set(a) & cases), "have_b": len(set(b) & cases), "of": len(cases), "stopped": stopped}
    if frozen_delivered:
        same = [c for c in a if c in frozen_delivered and [str(x) for x in a[c]["delivered"]] == [str(x) for x in frozen_delivered[c]]]
        v["V1_replay_delivers_the_frozen_pages"] = {"pass": len(same) == len([c for c in a if c in frozen_delivered]), "equal": len(same), "of": len([c for c in a if c in frozen_delivered])}
    v["V2_b_changes_only_page_text"] = {"pass": integ["usable"] == integ["questions"] and integ["only_text_differs"] == integ["usable"] and integ["text_identical_but_run"] == 0,
                                        "only_text_differs": integ["only_text_differs"], "usable": integ["usable"], "text_identical_but_run": integ["text_identical_but_run"]}
    tokens = integ["mean_prompt_tokens"]
    v["V3_attempt_paths_and_length"] = {"pass": len(integ["attempt_path_differs"]) <= 0.10 * max(1, integ["usable"]) and (tokens is None or tokens[1] <= 1.10 * tokens[0]),
                                        "attempt_path_differs": integ["attempt_path_differs"], "mean_prompt_tokens_a_b": tokens}
    v["V4_cache_isolation"] = {"pass": att.get("cold_share") is None or att["cold_share"] >= 0.95, **{k: att.get(k) for k in ("cold_share", "max_cached_tokens")}}
    v["V5_metrics_attributable"] = {"pass": att["attributable_share"] is not None and att["attributable_share"] >= 0.90, "attributable_share": att["attributable_share"], "note": "if this fails, latency statements are withdrawn; outcomes remain usable"}
    v["V6_no_errors"] = {"pass": all(not r.get("error") and not r.get("n_failed_attempts") for r in rows) and not stopped, "rows_with_error": sum(1 for r in rows if r.get("error")), "failed_attempts": sum(r.get("n_failed_attempts", 0) for r in rows)}
    # outcome-bearing validity: the harness must be correct before its outcome is read
    v["all_pass_for_outcome"] = all(v[k]["pass"] for k in v if k.startswith("V") and k not in ("V5_metrics_attributable",))
    return {"checks": v, "integrity": {k: x for k, x in integ.items() if k != "per_question"}, "attribution": att}


# ---------------------------------------------------------------------------
# 2. outcome
# ---------------------------------------------------------------------------

def noise_on_identical_input(a, a2, grades_a: Mapping[str, bool], grades_a2: Mapping[str, bool], figures: Callable[[str], List[str]]) -> Dict[str, Any]:
    """The reader's own movement: arm A sent twice with the same evidence (each under its own cache salt)."""
    from bench.s0_forensics import figure_signature

    ids = sorted(set(a) & set(a2))
    same_payload = [c for c in ids if a[c].get("final_payload_sha256") == a2[c].get("final_payload_sha256")]
    return {
        "questions": len(ids), "same_final_payload": len(same_payload),
        "answer_text_identical": sum(a[c]["answer"] == a2[c]["answer"] for c in same_payload),
        "figures_identical": sum(figure_signature(a[c]["answer"], figures) == figure_signature(a2[c]["answer"], figures) for c in same_payload),
        "grade_flips": sum(grades_a.get(c) != grades_a2.get(c) for c in same_payload),
        "flipped": [c for c in same_payload if grades_a.get(c) != grades_a2.get(c)],
    }


def outcome(grades_a: Mapping[str, bool], grades_b: Mapping[str, bool], clusters: Optional[Mapping[str, str]] = None,
            subsets: Optional[Mapping[str, Sequence[str]]] = None, exclude: Optional[Mapping[str, Sequence[str]]] = None, n_boot: int = 10000) -> Dict[str, Any]:
    """B minus A on the given questions, overall and by subset, and with named exclusions (sensitivity)."""
    ids = sorted(set(grades_a) & set(grades_b))

    def one(sel: Sequence[str]) -> Dict[str, Any]:
        sel = [c for c in sel if c in grades_a and c in grades_b]
        if not sel:
            return {"n": 0}
        a, b = {c: grades_a[c] for c in sel}, {c: grades_b[c] for c in sel}
        r = paired_diff(a, b, {c: (clusters or {}).get(c, c) for c in sel}, n_boot=n_boot)
        r["wins_ids"] = [c for c in sel if b[c] and not a[c]]
        r["losses_ids"] = [c for c in sel if a[c] and not b[c]]
        r["ties_both_right"] = sum(a[c] and b[c] for c in sel)
        r["ties_both_wrong"] = sum(not a[c] and not b[c] for c in sel)
        r["grader"] = GRADER_LABEL
        return r

    out = {"all": one(ids)}
    for name, sel in (subsets or {}).items():
        out[name] = one(sel)
    for name, drop in (exclude or {}).items():
        out["excluding_" + name] = one([c for c in ids if c not in set(drop)])
    return out


def figure_outcome(rows_a, rows_b, references: Mapping[str, str]) -> Dict[str, Any]:
    """Judge-free secondary: share of the reference's figures each arm states, paired by question."""
    from bench.answer_score import reference_figures

    pairs = []
    for c in sorted(set(rows_a) & set(rows_b)):
        ra, rb = reference_figures(rows_a[c]["answer"], references[c]), reference_figures(rows_b[c]["answer"], references[c])
        if ra["scored"]:
            pairs.append((c, ra["share"], rb["share"], ra["all_stated"], rb["all_stated"]))
    wins = [c for c, _, _, xa, xb in pairs if xb and not xa]
    losses = [c for c, _, _, xa, xb in pairs if xa and not xb]
    return {"what": "reference-figure presence: does the answer state every figure of the dataset's reference answer (number only, no judge, no human label; the weaker of the two judge-free measures)",
            "questions": len(pairs), "mean_share_a": round(sum(p[1] for p in pairs) / len(pairs), 4) if pairs else None,
            "mean_share_b": round(sum(p[2] for p in pairs) / len(pairs), 4) if pairs else None,
            "all_figures_wins": wins, "all_figures_losses": losses,
            "ties_both_all_stated": sum(p[3] and p[4] for p in pairs), "ties_neither_all_stated": sum(not p[3] and not p[4] for p in pairs),
            "p_exact": mcnemar_exact(len(wins), len(losses))}


def structured_outcome(rows_a: Mapping[str, Mapping[str, Any]], rows_b: Mapping[str, Mapping[str, Any]], questions: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    """Structured numerical correctness, A against B: entity, metric, period, value and unit of every figure of the reference answer
    (``bench.structured_score``).  Wins, losses and ties on the strict verdict (every reference figure right), the mean share of
    reference figures right, and where each arm fails.  Heuristic and provisional, like the grader; no human label."""
    from bench import structured_score as ss

    per: Dict[str, Dict[str, Any]] = {}
    for c in sorted(set(rows_a) & set(rows_b)):
        sa = ss.score(questions[c]["query"], questions[c]["reference"], rows_a[c]["answer"])
        if not sa["scored"]:
            continue
        per[c] = {"a": sa, "b": ss.score(questions[c]["query"], questions[c]["reference"], rows_b[c]["answer"])}
    wins = [c for c, v in per.items() if v["b"]["structured_correct"] and not v["a"]["structured_correct"]]
    losses = [c for c, v in per.items() if v["a"]["structured_correct"] and not v["b"]["structured_correct"]]
    n = len(per)
    fails = lambda arm: dict(Counter(f for v in per.values() for f in v[arm]["failures"]))
    return {"what": "structured numerical correctness (entity, metric, period, value, unit); heuristic, provisional, no human label", "questions": n,
            "wins": wins, "losses": losses, "ties_both_right": sum(v["a"]["structured_correct"] and v["b"]["structured_correct"] for v in per.values()),
            "ties_both_wrong": sum(not v["a"]["structured_correct"] and not v["b"]["structured_correct"] for v in per.values()),
            "accuracy_a": round(sum(v["a"]["structured_correct"] for v in per.values()) / n, 4) if n else None,
            "accuracy_b": round(sum(v["b"]["structured_correct"] for v in per.values()) / n, 4) if n else None,
            "mean_claim_share_a": round(sum(v["a"]["claim_share"] for v in per.values()) / n, 4) if n else None,
            "mean_claim_share_b": round(sum(v["b"]["claim_share"] for v in per.values()) / n, 4) if n else None,
            "failures_by_component": {"a": fails("a"), "b": fails("b")}, "p_exact": mcnemar_exact(len(wins), len(losses))}


# screening thresholds per design: (minimum net wins, minimum wins per loss).  They screen; they do not test.
RULES = {"pilot48": (4, 2.0), "mini12": (3, 3.0)}


def decide(valid: Mapping[str, Any], main: Mapping[str, Any], figures: Mapping[str, Any], noise: Optional[Mapping[str, Any]] = None, rule: str = "pilot48") -> Dict[str, Any]:
    """The pre-registered feasibility verdict (never confirmatory).

    * invalid -> ``not interpretable``;
    * ``go to a fresh-sample study``: net wins >= 4 on S_B, wins >= 2 x losses, and the judge-free figure outcome does not point the other way (net >= 0);
    * ``stop``: net <= 0 on S_B, or the judge-free outcome is clearly negative (net <= -3);
    * otherwise ``inconclusive``: nothing is expanded on this result.

    The four-net-win rule is a **screening criterion** for whether a fresh-sample study is worth drawing, not a test of
    significance; the exact p, the interval and the ties are reported beside it and none of it is confirmatory."""
    if not valid["checks"]["all_pass_for_outcome"]:
        return {"verdict": "not interpretable", "reason": [k for k, x in valid["checks"].items() if isinstance(x, dict) and not x.get("pass", True)]}
    w, l = main["wins"], main["losses"]
    key_w, key_l = ("wins", "losses") if "wins" in figures else ("all_figures_wins", "all_figures_losses")
    fnet = len(figures.get(key_w, [])) - len(figures.get(key_l, []))
    net = w - l
    min_net, min_ratio = RULES[rule]
    if net >= min_net and w >= min_ratio * l and fnet >= 0:
        verdict = "go to a fresh-sample study"
    elif net <= 0 or fnet <= -3:
        verdict = "stop"
    else:
        verdict = "inconclusive"
    out = {"verdict": verdict, "net_wins_judge": net, "wins": w, "losses": l, "ties": main.get("ties_both_right", 0) + main.get("ties_both_wrong", 0),
           "net_wins_reference_figures": fnet, "p_exact": main["p_exact"], "ci95": [main.get("ci95_lo"), main.get("ci95_hi")],
           "criterion_kind": "screening (is a fresh-sample study worth drawing?); not a test of significance", "confirmatory": False,
           "rule": {"name": rule, "minimum_net_wins": min_net, "minimum_wins_per_loss": min_ratio},
           "grader": GRADER_LABEL}
    if noise:
        out["reader_movement_on_identical_input"] = {"grade_flips": noise["grade_flips"], "of": noise["same_final_payload"]}
        if noise["same_final_payload"] and noise["grade_flips"] / noise["same_final_payload"] > 0.15:
            out["warning"] = "the reader's grade moves on identical input by more than 15%: effects of this size are not separable in a pilot"
    return out


def grade(labels: Sequence[str], out_file: Path, judge: Optional[Callable[[str, str, str], bool]] = None) -> Path:
    """Judge every replay row of the given runs (one call to the grader per answered row) and write ``grades.jsonl``.

    The grader is the page_qa judge on the shared reasoner, so this step is part of the workload that needs authorization."""
    import bench.page_qa as pq

    judge = judge or pq.judge
    questions = {q["case_id"]: q for q in pq.questions()}
    lines = []
    for label in labels:
        for c, r in sorted(load(label).items()):
            ok = bool(r["status"] == "ANSWERED" and judge(questions[c]["query"], questions[c]["reference"], r["answer"]))
            lines.append(json.dumps({"arm_label": label, "case_id": c, "correct": ok, "answered": r["status"] == "ANSWERED", "grader": GRADER_LABEL}))
    out_file.write_text("\n".join(lines) + "\n")
    return out_file


def report(a_label: str, b_label: str, a2_label: Optional[str], grades_file: Path, out_label: str, plan: Optional[Path] = None) -> Dict[str, Any]:
    import bench.page_qa as pq
    from bench.table_render import figures as fig

    a, b = load(a_label), load(b_label)
    a2 = load(a2_label) if a2_label else None
    grades: Dict[str, Dict[str, bool]] = {}
    for line in grades_file.read_text().splitlines():
        r = json.loads(line)
        grades.setdefault(r["arm_label"], {})[r["case_id"]] = bool(r["correct"])
    questions = {q["case_id"]: q for q in pq.questions()}
    frozen = {r["case_id"]: r["delivered_stored"] for r in map(json.loads, (RESULTS / "reader_dx_frozen" / "candidates.jsonl").read_text().splitlines())}
    plan_doc = json.loads(plan.read_text()) if plan else None
    expected = [c["case"] for c in plan_doc["chosen"]] if plan_doc else None
    valid = validity(a, b, a2, expected_cases=expected, frozen_delivered=frozen)
    integ = integrity(a, b)
    s_b = [c for c, v in integ["per_question"].items() if v.get("usable") and v["text_differs"]]
    roles = json.loads((Path(__file__).resolve().parents[1] / "docs" / "sdd" / "partitions.json").read_text())["roles"]
    clusters = {c: sorted(questions[c]["gold"])[0] for c in a}
    main = outcome(grades[a_label], grades[b_label], clusters, {"S_B": s_b, "S_B_clean": [c for c in s_b if c in roles["clean"]], "S_B_dx": [c for c in s_b if c in roles["dx"]]},
                   {"attempt_path_differs": integ["attempt_path_differs"]})
    figs = figure_outcome({c: a[c] for c in s_b}, {c: b[c] for c in s_b}, {c: questions[c]["reference"] for c in s_b})
    structured = structured_outcome({c: a[c] for c in s_b}, {c: b[c] for c in s_b}, questions)
    noise = noise_on_identical_input(a, a2, grades[a_label], grades[a2_label], fig) if a2 else None
    sb = main["S_B"]
    accuracy = {"questions_run": sb.get("n"), "accuracy_a": sb.get("acc_a"), "accuracy_b": sb.get("acc_b"), "change_points_on_the_questions_run": round(100 * sb["diff"], 1) if sb.get("n") else None,
                "grader": GRADER_LABEL}
    if plan_doc:
        accuracy["note"] = f"the {sb.get('n')} questions drawn from the {plan_doc['S_B_size']} that B changes (context-safe, balanced by document); the figure is not extrapolated to the evaluation set"
    else:
        accuracy["evaluation_108_points_if_unchanged_outside_S_B"] = round(100 * (sb["wins"] - sb["losses"]) / 108, 1) if sb.get("n") else None
        accuracy["note"] = "questions outside S_B receive byte-identical requests and are not run; their answers are assumed unchanged, which the fingerprints support but answer noise (reader_noise) qualifies"
    out = {"grader_note": GRADER_LABEL, "validity": valid, "outcome": main, "overall_accuracy_change": accuracy, "reference_figures": figs, "structured_numerical_correctness": structured, "reader_noise": noise,
           "decision": decide(valid, main["S_B"], structured, noise, "mini12" if plan_doc else "pilot48"), "sensitivity_for_planning": sensitivity(len(s_b), [4, 6, 8, 10, 12])}
    (RESULTS / out_label).mkdir(parents=True, exist_ok=True)
    (RESULTS / out_label / "ab_report.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("grade", help="judge calls on the shared reasoner: needs authorization")
    g.add_argument("--labels", nargs="+", required=True); g.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("report", help="offline: reads stored rows and grades")
    r.add_argument("--a", required=True); r.add_argument("--b", required=True); r.add_argument("--a2")
    r.add_argument("--grades", type=Path, required=True); r.add_argument("--out", required=True); r.add_argument("--plan", type=Path)
    a = ap.parse_args(argv)
    if a.cmd == "grade":
        print(grade(a.labels, a.out))
    else:
        print(json.dumps(report(a.a, a.b, a.a2, a.grades, a.out, a.plan), indent=1, default=float)[:6000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
