"""M9: the grounding fixes (derived-figure verification, evidence-typed attribution) replayed over the SAVED answers: the 60 M6 reader answers (Qwen3-VL-8B) and the 14 Qwen3.5 smoke answers.  Originals are only read.

    python -m research.experiments.omni_m9_guard_regression [--out docs/sdd/omni/m9/guard_regression.json]

For every answer: the guard with the legacy profile (must reproduce the saved kept answer for the M6 answers), the guard with the m9 options, and the sentences whose fate changed.  A sentence that is KEPT only
under the m9 options is reported with the reason (a verified derivation, or an evidence-type correction) - and any such sentence that carries a figure without a verified derivation is a violation (listed).
Question asked here: are valid answers preserved and unsupported figures still rejected?  Not asked: are the answers correct (that is a reviewer's judgement).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from research.experiments.omni_m7_guard_replay import delivered_map
from src.omni import claims as claims_mod
from src.omni.grounding import ground_answer, nums

ROOT = Path(__file__).resolve().parents[2]
REAL = ROOT / "docs" / "sdd" / "omni" / "m6" / "real"
SMOKE = ROOT / "docs" / "sdd" / "omni" / "m7" / "qwen35_smoke_real" / "qwen35_smoke.json"


def kept_sentences(g: Dict[str, Any]) -> List[str]:
    return [c["sentence"] for c in g["claims"] if c["keep"]]


def one(answer: str, query: str, dm: Dict[str, Any]) -> Dict[str, Any]:
    leg = ground_answer(answer, query, dm)
    new = ground_answer(answer, query, dm, derived=True, typed_attribution=True)
    lk, nk = set(kept_sentences(leg)), set(kept_sentences(new))
    gained = [c for c in new["claims"] if c["keep"] and c["sentence"] not in lk]
    lost = [c for c in leg["claims"] if c["keep"] and c["sentence"] not in nk]
    st = claims_mod.assess(new, dm)
    by_sentence = {c["sentence"]: c for c in st["claims"]}
    rows = []
    for c in gained:
        sc = by_sentence.get(c["sentence"], {})
        deriv = c.get("derived_figures") or {}
        missing = [n for n in c["figures"] if n not in deriv and n not in set(nums(" ".join(dm[i]["text"] for i in c["valid_ids"] if i in dm)))] if not any(dm[i].get("kind") == "page_image" for i in c["valid_ids"] if i in dm) else []
        rows.append({"sentence": c["sentence"][:220], "why": "verified derivation" if deriv else "evidence-typed attribution", "derived_figures": deriv, "unverified_figures": missing, "can_assert_as_fact": sc.get("can_assert_as_fact"),
                     "flags": [f for f in sc.get("flags", []) if f.startswith("computed_figure")]})
    return {"legacy_kept_answer": leg["kept_answer"], "m9_kept_answer": new["kept_answer"], "gained": rows, "lost": [c["sentence"][:200] for c in lost], "violations": [r for r in rows if r["unverified_figures"]]}


def run(real: Path = REAL, smoke: Path = SMOKE) -> Dict[str, Any]:
    man = {c["id"]: c for c in json.loads((ROOT / "docs/sdd/omni/m6/manifest.json").read_text())["cases"]}
    rows: List[Dict[str, Any]] = []
    mism: List[str] = []
    for f in sorted((real / "records").glob("*.json")):
        r = json.loads(f.read_text())
        res = r["result"]
        raw = res.get("answer_raw")
        if not raw or r["arm"] == "closed_book" or not res.get("grounding"):
            continue
        dm = delivered_map(res)
        q = man[r["case"]]["query"]
        o = one(raw, q, dm)
        if ground_answer(raw, q, dm)["kept_answer"] != res["grounding"]["kept_answer"]:
            mism.append(f.name)
        rows.append({"source": "m6", "case": r["case"], "arm": r["arm"], **{k: o[k] for k in ("gained", "lost", "violations")}, "changed": o["legacy_kept_answer"] != o["m9_kept_answer"]})
    sm = json.loads(smoke.read_text())
    for x in sm["rows"]:
        if x["arm"] == "closed_book" or not x.get("text"):
            continue
        rec = json.loads((real / "records" / f"{x['case']}__{x['arm']}.json").read_text())["result"]
        dm = delivered_map(rec)
        o = one(x["text"], man[x["case"]]["query"], dm)
        rows.append({"source": "qwen35_smoke", "case": x["case"], "arm": x["arm"], **{k: o[k] for k in ("gained", "lost", "violations")}, "changed": o["legacy_kept_answer"] != o["m9_kept_answer"]})
    changed = [r for r in rows if r["changed"]]
    return {"schema": "omni.m9_guard_regression/v1", "n_m6_answers": sum(1 for r in rows if r["source"] == "m6"), "n_smoke_answers": sum(1 for r in rows if r["source"] == "qwen35_smoke"), "legacy_fidelity_mismatches_on_m6": mism,
            "answers_whose_kept_text_changed": [{"source": r["source"], "case": r["case"], "arm": r["arm"], "gained": r["gained"], "lost": r["lost"]} for r in changed], "sentences_lost_by_m9": sum(len(r["lost"]) for r in rows),
            "violations_unverified_figure_kept": [v for r in rows for v in r["violations"]], "records_sha256": hashlib.sha256(b"".join(f.read_bytes() for f in sorted((real / "records").glob("*.json")))).hexdigest(),
            "smoke_sha256": hashlib.sha256(smoke.read_bytes()).hexdigest()}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "docs/sdd/omni/m9/guard_regression.json"))
    a = ap.parse_args(argv)
    r = run()
    Path(a.out).write_text(json.dumps(r, indent=1, default=str))
    print(json.dumps({k: (v if not isinstance(v, list) else len(v)) for k, v in r.items()}, indent=1))
    for c in r["answers_whose_kept_text_changed"]:
        print(c["source"], c["case"][:30], c["arm"], [g["why"] for g in c["gained"]], "lost:", len(c["lost"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
