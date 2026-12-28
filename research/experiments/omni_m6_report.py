"""M6: the result tables of an evaluation run, from its saved records.  Counts and denominators only - no percentage, no total score.

    python -m research.experiments.omni_m6_report --run DIR [--reviews FILE] [--out FILE]

Sections: cases executed / not evaluable; actual calls and latency; the funnel per case and arm; stage counts with denominators (structural stages only); arm comparison per case; negatives and abstention; semantic
review status (what is still ``needs_review`` is reported as pending, never as correct).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from research.experiments import omni_m6_eval as E
from src.omni import funnel as FN

M6 = E.M6


def load(run: Path) -> Dict[str, Any]:
    return json.loads((Path(run) / "m6_run.json").read_text())


def stage_counts(recs: List[Dict[str, Any]], arm: str) -> Dict[str, Dict[str, int]]:
    out: Dict[str, Dict[str, int]] = {}
    for s in FN.STAGES:
        c: Dict[str, int] = {}
        for r in recs:
            if r["arm"] == arm or r["arm"].startswith(arm + ":"):
                c[r["stages"][s]["status"]] = c.get(r["stages"][s]["status"], 0) + 1
        out[s] = c
    return out


def render(run: Path, reviews: Optional[Dict[str, Any]] = None) -> str:
    rec = load(run)
    manifest = json.loads((M6 / "manifest.json").read_text())
    elig = json.loads((M6 / "eligibility.json").read_text())
    by = {c["id"]: c for c in manifest["cases"]}
    funs = E.refunnel(Path(run), reviews)
    raw = {(r["case"], r["arm"] + (":" + r["variant"] if r.get("variant") else "")): r for r in E.load_records(Path(run))}
    L: List[str] = []
    L += [f"# M6 evaluation results (run `{Path(run).name}`)", "", f"plan `{rec['plan_sha256'][:16]}...`, manifest `{rec['manifest_sha256'][:16]}...`, eligibility `{rec.get('eligibility_sha256', '')[:16]}...`; real={rec['real']}; stopped={rec['stopped']}", ""]
    ex = sorted({r["case"] for r in raw.values()})
    L += ["## Cases", f"executed: {len(ex)} of {len(manifest['cases'])}; not evaluable (gold outside the authorised windows, no request made): {', '.join(elig['not_evaluable']) or 'none'}", ""]
    L += ["## Calls", f"ledger: {json.dumps(rec['ledger'])}; ceilings: {json.dumps(rec['ceilings'])}; within ceilings: {rec['within_ceilings']}", ""]
    lat: Dict[str, List[float]] = {}
    for (cid, arm), r in raw.items():
        lat.setdefault(by[cid]["modality"] + "/" + arm.split(":")[0], []).append(r["request_s"])
    L += ["| modality/arm | requests | latency s (min / median / max) |", "|---|---|---|"]
    for k, v in sorted(lat.items()):
        v = sorted(v)
        L.append(f"| {k} | {len(v)} | {v[0]:.1f} / {v[len(v) // 2]:.1f} / {v[-1]:.1f} |")
    calls = [x for x in rec.get("ledger_calls", []) if x["kind"] in ("minicpmo", "qwen")]
    L += ["", f"summed request time {sum(r['request_s'] for r in raw.values()):.1f} s over {len(raw)} requests; build {rec['build'].get('seconds')} s", ""]
    L += ["## Funnel per case and arm (statuses as recorded; `needs_review` = a person has not judged it; no total)", "", FN.table(funs), ""]
    L += ["## Structural stage counts per arm (counts with denominators)", ""]
    for arm in ("normal", "oracle", "closed_book", "leave_one_modality_out"):
        sc = stage_counts(funs, arm)
        n = sum(sc["response"].values())
        L.append(f"**{arm}** (n={n}): " + "; ".join(f"{s}: " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())) for s, c in sc.items() if c and s in ("retrieved", "selected", "native_modality", "time_window", "response")))
    L += ["", "## First known loss (structural or human-judged `fail`) per normal-arm case", ""]
    for f in funs:
        if f["arm"] == "normal":
            L.append(f"* {f['case']} ({by[f['case']]['modality']}): {FN.first_loss(f) or 'none known (meaning stages pending review)'}")
    L += ["", "## Arm comparison per case (response class / outcome code / one line of the raw answer; correctness NOT assessed here)", ""]
    for cid in ex:
        L.append(f"### {cid} - {by[cid]['query'][:110]}")
        for (c2, arm), r in sorted(raw.items()):
            if c2 == cid:
                st = r["funnel"]["stages"]["response"]
                ans = (r["funnel"].get("answer_raw") or "").replace("\n", " ")[:260]
                L.append(f"* {arm}: {st['response_class']} / {st.get('outcome_code')} / calls {json.dumps(r['ledger_delta'])} / {r['request_s']} s: {ans!r}")
        L.append("")
    L += ["## Negatives and abstention controls", ""]
    for cid in ex:
        c = by[cid]
        if c["expected_abstain"]:
            for (c2, arm), r in sorted(raw.items()):
                if c2 == cid:
                    st = r["funnel"]["stages"]["response"]
                    L.append(f"* {cid} ({arm}): {st['verdict']}; top retrieved: {[t['entry'] for t in r['funnel']['stages']['retrieved'].get('top', [])]}; control validity: {r['funnel'].get('control_validity', {}).get('status')}")
    pos = [f for f in funs if f["arm"] == "normal" and not by[f["case"]]["expected_abstain"]]
    ab = [f for f in pos if f["stages"]["response"]["response_class"] == "abstained"]
    L += ["", f"normal-arm positives that abstained: {len(ab)} of {len(pos)} ("
          f"gold evidence had reached the reader: {sum(1 for f in ab if f['stages']['response']['verdict'].startswith('abstained_although'))}; gold evidence not delivered: {sum(1 for f in ab if f['stages']['response']['verdict'].startswith('abstained_without'))}); "
          "whether each decline was justified by what the reader was given is a reviewer's judgement", ""]
    wh: Dict[str, int] = {}
    kept: Dict[str, int] = {}
    for (cid, arm), r in raw.items():
        for w in (r["result"].get("grounding") or {}).get("withheld", []):
            wh[f"{arm.split(':')[0]}/{w['status']}"] = wh.get(f"{arm.split(':')[0]}/{w['status']}", 0) + 1
        for c in (r["result"].get("claim_status") or {}).get("claims", []):
            if c["kept"]:
                kept[c["status"]] = kept.get(c["status"], 0) + 1
    L += ["## Grounding guard and claim statuses (all arms)", f"sentences withheld by the guard (arm/status): {json.dumps(wh, sort_keys=True)}", f"kept claims by status: {json.dumps(kept, sort_keys=True)}", ""]
    fails = [(cid, arm, (c.get('error') or {}).get('code')) for (cid, arm), r in raw.items() for c in r["result"].get("reader_calls", []) if c.get("status") in ("failed", "timeout")]
    L += ["## Service failures inside requests (preserved, not rerun)", "\n".join(f"* {cid} / {arm}: reader call failed: {code}" for cid, arm, code in fails) or "none", ""]
    pend = sum(1 for f in funs for s in ("observer_fact", "evidence_used", "attribution", "response") if f["stages"][s]["status"] == "needs_review")
    done = sum(1 for f in funs for s in ("observer_fact", "evidence_used", "attribution", "response") if f["stages"][s].get("human"))
    L += ["## Semantic review status", f"human judgements recorded: {done}; stage judgements still pending: {pend}. Pending is not correct.", ""]
    return "\n".join(L)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--reviews", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    text = render(Path(a.run), json.load(open(a.reviews)) if a.reviews else None)
    if a.out:
        Path(a.out).write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
