"""M6 Phase D: an OFFLINE comparison of candidate relevance signals on labelled positive and negative requests, to decide - with numbers, not with a default - whether any signal is safe enough to gate answers.

    python -m research.experiments.omni_m6_relevance recorded                # the labelled requests of the recorded M5-B / M5-C / M5-D real smokes (CPU only; no service)
    python -m research.experiments.omni_m6_relevance records --dir DIR       # the labelled requests of an M6 evaluation run (after it is authorised and run)

The support gate stays OFF by default (``MultiConfig.support_gate = False``) and nothing here enables it.  What this module does is measure, for each candidate signal and each fixed operating point:
  * the FALSE ABSTENTION rate on positives (a request whose answer IS in the corpus is judged unsupported), and
  * the UNSUPPORTED PASS rate on negatives (a request whose answer is NOT in the corpus is judged supported).
Raw scores of different embedding spaces are never put on one scale and never compared with each other: every signal is computed INSIDE one searched space, from that space's own ranked list of ASSETS (the best window of
each asset), and the spaces are combined only by "any space says supported" (a conservative OR: it can only reduce false abstention).

Signals (per space; larger = more supported):
  margin_z     (top1 - median(rest)) / MAD(rest) over the list's own tail - the null is the list itself (how far the best asset stands out of the same query's other assets);
  gap_ratio    (top1 - top2) / (top1 - median(rest)) - how much of the top's lead is over the runner-up (a lone peak versus a plateau);
  null_pct     the percentile of top1 among the top1 values of OTHER requests known to be unsupported in the same space (leave-one-out; the null comes from the negatives of the labelled set, never from the request itself);
  lexical      the existing M5-C lexical-coverage verdict (``unsupported_clear`` = abstain) when it was recorded, as the reference the new signals must beat.
The operating points are FIXED here (not tuned on the cases): margin_z in {1, 2, 3}, gap_ratio in {0.25, 0.5}, null_pct in {0.5, 0.8, 0.95}.  A signal is a candidate default only if, on the FROZEN validation cases of the evaluation
run, its false-abstention rate on positives is 0 of the positives (with their count stated) and it passes fewer negatives than the reference; the numbers of the recorded smokes below are an exploration of a handful of requests.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
OPERATING_POINTS = {"margin_z": [1.0, 2.0, 3.0], "gap_ratio": [0.25, 0.5], "null_pct": [0.5, 0.8, 0.95]}
RECORDED = [("m5b", "docs/sdd/omni/m5b/real/m5b_smoke.json"), ("m5c", "docs/sdd/omni/m5c/real/m5c_smoke.json"), ("m5d", "docs/sdd/omni/m5d/real/m5d_smoke.json")]


def asset_lists(space_lists: Dict[str, List[Dict[str, Any]]]) -> Dict[str, List[float]]:
    """Per space: the best score of each ASSET (segment ids are ``asset@t0-t1``), in descending order.  Windows of one asset share information; ranking windows would count one recording several times."""
    out: Dict[str, List[float]] = {}
    for sp, hits in (space_lists or {}).items():
        best: Dict[str, float] = {}
        for h in hits:
            a = str(h["segment_id"]).split("@")[0]
            if h.get("score") is not None and (a not in best or h["score"] > best[a]):
                best[a] = float(h["score"])
        out[sp] = sorted(best.values(), reverse=True)
    return out


def mad(xs: Sequence[float]) -> float:
    m = statistics.median(xs)
    return statistics.median([abs(x - m) for x in xs]) * 1.4826


def margin_z(scores: Sequence[float]) -> Optional[float]:
    if len(scores) < 4:
        return None
    rest = scores[1:]
    s = mad(rest)
    return (scores[0] - statistics.median(rest)) / s if s > 1e-9 else (float("inf") if scores[0] > statistics.median(rest) else 0.0)


def gap_ratio(scores: Sequence[float]) -> Optional[float]:
    if len(scores) < 3:
        return None
    lead = scores[0] - statistics.median(scores[1:])
    return (scores[0] - scores[1]) / lead if lead > 1e-9 else 0.0


def null_pct(top1: float, null_tops: Sequence[float]) -> Optional[float]:
    if len(null_tops) < 3:
        return None
    return sum(1 for x in null_tops if x < top1) / len(null_tops)


def signals(item: Dict[str, Any], null_by_space: Dict[str, List[float]]) -> Dict[str, Dict[str, Optional[float]]]:
    out: Dict[str, Dict[str, Optional[float]]] = {}
    for sp, sc in item["lists"].items():
        if not sc:
            continue
        out[sp] = {"margin_z": margin_z(sc), "gap_ratio": gap_ratio(sc), "null_pct": null_pct(sc[0], null_by_space.get(sp, []))}
    return out


def supported(sig: Dict[str, Dict[str, Optional[float]]], name: str, thr: float) -> Optional[bool]:
    """'Some searched space says supported' at a fixed operating point; None when no space could compute the signal (then the signal abstains from deciding and the request goes on: no signal gates by default)."""
    vals = [s[name] for s in sig.values() if s.get(name) is not None]
    return None if not vals else any(v >= thr for v in vals)


def compare(items: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """``items``: {"id", "label": "positive"|"negative", "lists": {space: [asset scores desc]}, "lexical_unsupported_clear": bool|None}.  Leave-one-out nulls."""
    rows = []
    for it in items:
        null: Dict[str, List[float]] = {}
        for o in items:
            if o is it or o["label"] != "negative":
                continue
            for sp, sc in o["lists"].items():
                if sc:
                    null.setdefault(sp, []).append(sc[0])
        rows.append({"id": it["id"], "label": it["label"], "signals": signals(it, null), "lexical_unsupported_clear": it.get("lexical_unsupported_clear")})
    pos, neg = [r for r in rows if r["label"] == "positive"], [r for r in rows if r["label"] == "negative"]
    table = []
    for name, thrs in OPERATING_POINTS.items():
        for thr in thrs:
            fa = [r["id"] for r in pos if supported(r["signals"], name, thr) is False]
            und_p = [r["id"] for r in pos if supported(r["signals"], name, thr) is None]
            passed = [r["id"] for r in neg if supported(r["signals"], name, thr) is True]
            und_n = [r["id"] for r in neg if supported(r["signals"], name, thr) is None]
            table.append({"signal": name, "threshold": thr, "false_abstention": f"{len(fa)}/{len(pos)}", "false_abstained_ids": fa, "unsupported_pass": f"{len(passed)}/{len(neg)}", "unsupported_passed_ids": passed,
                          "undecided_positives": len(und_p), "undecided_negatives": len(und_n)})
    lex = [r for r in rows if r["lexical_unsupported_clear"] is not None]
    ref = {"signal": "lexical (M5-C reference)", "false_abstention": f"{sum(1 for r in lex if r['label'] == 'positive' and r['lexical_unsupported_clear'])}/{sum(1 for r in lex if r['label'] == 'positive')}",
           "unsupported_pass": f"{sum(1 for r in lex if r['label'] == 'negative' and not r['lexical_unsupported_clear'])}/{sum(1 for r in lex if r['label'] == 'negative')}"}
    return {"n_positive": len(pos), "n_negative": len(neg), "table": table, "reference": ref, "items": rows,
            "decision_rule": "a signal is a candidate default only if it falsely abstains on 0 positives of the FROZEN validation cases (count stated) and passes fewer negatives than the reference; this table is an exploration, not a calibration",
            "gate_default": "OFF (MultiConfig.support_gate = False); unchanged by this module"}


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def from_recorded() -> List[Dict[str, Any]]:
    items = []
    for tag, rel in RECORDED:
        p = ROOT / rel
        if not p.exists():
            continue
        for c in json.loads(p.read_text())["cases"]:
            sl = c.get("space_lists")
            if not sl:
                continue
            exp = c.get("expected_asset")
            items.append({"id": f"{tag}:{c['id']}", "label": "positive" if exp else "negative", "lists": asset_lists(sl), "text": c.get("text"),
                          "lexical_unsupported_clear": ((c.get("support_assessment") or {}).get("verdict") == "unsupported_clear") if c.get("support_assessment") else None,
                          "note": "label = the harness's own `expect` set before the run; positive means the target recording is in the corpus"})
    return items


def from_m6_records(d: Path) -> List[Dict[str, Any]]:
    """Normal-arm AV requests of an M6 run (they keep the per-space lists) labelled by the frozen manifest: positive = a gold recording exists, negative = an abstention control."""
    man = {c["id"]: c for c in json.loads((ROOT / "docs/sdd/omni/m6/manifest.json").read_text())["cases"]}
    items = []
    for p in sorted((Path(d) / "records").glob("*__normal.json")):
        r = json.loads(p.read_text())
        det = ((r["result"].get("channels") or {}).get("av") or {}).get("detail") or {}
        if not det.get("space_lists"):
            continue
        c = man[r["case"]]
        items.append({"id": r["case"], "label": "negative" if c["expected_abstain"] else "positive", "lists": asset_lists(det["space_lists"]), "lexical_unsupported_clear": None})
    return items


def markdown(res: Dict[str, Any]) -> str:
    lines = [f"positives {res['n_positive']}, negatives {res['n_negative']}; reference (lexical): false abstention {res['reference']['false_abstention']}, unsupported pass {res['reference']['unsupported_pass']}", "",
             "| signal | threshold | false abstention (positives) | unsupported pass (negatives) | undecided pos/neg |", "|---|---|---|---|---|"]
    for t in res["table"]:
        lines.append(f"| {t['signal']} | {t['threshold']} | {t['false_abstention']} | {t['unsupported_pass']} | {t['undecided_positives']}/{t['undecided_negatives']} |")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["recorded", "records"])
    ap.add_argument("--dir", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    items = from_recorded() if a.cmd == "recorded" else from_m6_records(Path(a.dir))
    res = compare(items)
    print(markdown(res))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
