"""M8: the saved Qwen3.5 smoke answers next to the saved M6 (Qwen3-VL-8B) answers for the same frozen inputs.  NOT a controlled comparison (model, context, thinking default, image re-encoding differ) and NOT a correctness
judgement: the columns are structural (citations valid / withheld by the guard, answer shape, a lexical look for the gold string) so a reviewer can read the two answers side by side.

    python -m research.experiments.omni_m8_smoke_compare [--smoke DIR]       # writes DIR/comparison.json and DIR/COMPARISON.md; reads only saved files; no service
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from research.experiments.omni_m7_guard_replay import delivered_map
from src.omni import grounding as G
from src.omni.grounding import ground_answer

ROOT = Path(__file__).resolve().parents[2]
REAL = ROOT / "docs/sdd/omni/m6/real"
SMOKE = ROOT / "docs/sdd/omni/m7/qwen35_smoke_real"


def gold_strings(c: Dict[str, Any]) -> List[str]:
    g = c.get("gold") or {}
    out = [str(a) for a in (g.get("answer_aliases") or [])]
    return [s for s in out if s.strip()]


def squash(s: str) -> str:
    return re.sub(r"[\s,$%]+", "", s.lower())


def compare(smoke: Path = SMOKE) -> Dict[str, Any]:
    run = json.loads((smoke / "qwen35_smoke.json").read_text())
    man = {c["id"]: c for c in json.loads((ROOT / "docs/sdd/omni/m6/manifest.json").read_text())["cases"]}
    rows = []
    for r in run["rows"]:
        rec = json.loads((REAL / "records" / f"{r['case']}__{r['arm']}.json").read_text())
        res, case = rec["result"], man[r["case"]]
        new = r.get("text") or ""
        old_raw = res.get("answer_raw") or (res.get("reader_calls") or [{}])[0].get("raw_text") or ""
        if not old_raw and r["arm"] == "closed_book":
            old_raw = res.get("answer") or ""
        row = {"purpose": r["purpose"], "case": r["case"], "arm": r["arm"], "expected_abstain": case["expected_abstain"], "query": case["query"],
               "model_new": r.get("model"), "finish_reason": r.get("finish_reason"), "prompt_tokens": r.get("prompt_tokens"), "completion_tokens": r.get("completion_tokens"), "latency_s": r.get("latency_s"),
               "reader_flags": r.get("reader_flags"), "old_answer_raw": old_raw, "new_answer_raw": new,
               "old_chars": len(old_raw), "new_chars": len(new)}
        gs = gold_strings(case)
        row["gold_strings"] = gs[:3]
        row["lexical_gold_in_old"] = any(squash(g) in squash(old_raw) for g in gs) if gs else None
        row["lexical_gold_in_new"] = any(squash(g) in squash(new) for g in gs) if gs else None
        row["abstention_phrase_old"] = bool(G.ABSTAIN.search(old_raw))
        row["abstention_phrase_new"] = bool(G.ABSTAIN.search(new))
        if r["arm"] != "closed_book":
            dm = delivered_map(res)
            g_old = res.get("grounding") or {}
            g_new = ground_answer(new, case["query"], dm)
            row["old"] = {"kept": g_old.get("kept_answer"), "withheld": [(w["status"]) for w in g_old.get("withheld", [])]}
            row["new"] = {"kept": g_new["kept_answer"], "withheld": [w["status"] for w in g_new["withheld"]], "cited_ids": sorted({c for cl in g_new["claims"] for c in cl["cited_ids"]}),
                          "invalid_cited_ids": sorted({c for cl in g_new["claims"] for c in cl["cited_ids"] if c not in dm}), "n_sentences": len(g_new["claims"])}
        else:
            row["closed_book_cites_something"] = bool(re.search(r"\[[^\]\s]{3,}\]", new))
        rows.append(row)
    return {"schema": "omni.m8_smoke_compare/v1", "qualification": "NOT a controlled comparison; structural and lexical columns only; correctness is not assessed", "plan_sha256": run["plan_sha256"], "calls": run["calls"], "rows": rows}


def markdown(c: Dict[str, Any]) -> str:
    L = ["# Qwen3.5 smoke vs M6 answers (not controlled; not correctness)", ""]
    for r in c["rows"]:
        L += [f"## {r['purpose']} - {r['case'][:40]} / {r['arm']}", f"Q: {r['query'][:160]}", f"tokens prompt {r['prompt_tokens']} / completion {r['completion_tokens']}, {r['finish_reason']}, {r['latency_s']} s, flags {r['reader_flags']}",
              f"gold strings (lexical look only): {r['gold_strings']}; in old: {r['lexical_gold_in_old']}; in new: {r['lexical_gold_in_new']}", "", f"* M6 (Qwen3-VL-8B): {r['old_answer_raw']!r}", f"* Qwen3.5:           {r['new_answer_raw']!r}"]
        if "new" in r:
            L.append(f"* guard on old: withheld {r['old']['withheld']}; on new: withheld {r['new']['withheld']}, cited {r['new']['cited_ids']}, invalid ids {r['new']['invalid_cited_ids']}")
        L.append("")
    return "\n".join(L)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", default=str(SMOKE))
    a = ap.parse_args(argv)
    c = compare(Path(a.smoke))
    (Path(a.smoke) / "comparison.json").write_text(json.dumps(c, indent=1, default=str))
    (Path(a.smoke) / "COMPARISON.md").write_text(markdown(c))
    print(f"wrote comparison for {len(c['rows'])} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
