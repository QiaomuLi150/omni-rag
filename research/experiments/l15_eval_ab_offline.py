"""Offline old-versus-new retrieval comparison for a question set, on saved question vectors: no request, no model.

Arms, under the SAME floor, moment cap (3), packing budget (``PackConfig``) and vectors:
* ``old``      broad_notes_seed=True,  standalone_notes=False  (the behaviour before the evidence-selection change)
* ``new``      the candidate implementation as it is (broad notes cannot found a moment; standalone notes, at most 2, packed in the same token budget)
* ``new_cap3`` ``new`` limited to the best 3 blocks by score, timed and standalone together: a sensitivity check that the new arm does not win merely by receiving more blocks.
Reported per question and per arm, from what is actually in the model input (the packed units), NOT from retrieval candidates alone: reference speech coverage, reference notes selected versus in
the model input, reference frame in the model input, standalone notes (irrelevant ones on negative controls are listed), moments founded only by notes, timestamp provenance, citation
resolvability, packing (blocks, tokens, dropped, truncated, frames).  Improvements and regressions are listed per question and metric; nothing is combined into one score; nothing is tuned.

    python -m research.experiments.l15_eval_ab_offline --set SET.json --vectors question_vectors.npz --out DIR
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.lecturebench.staging import StagingIndex  # noqa: E402
from src.lectures import mvp, retriever as rt  # noqa: E402
from src.lectures.moments import AssembleConfig, Assembly  # noqa: E402
from src.lectures.packer import PackConfig, pack  # noqa: E402
from src.lectures.provenance import CorpusManifest  # noqa: E402
from src.lectures.reader import CITE_RE  # noqa: E402
from src.security.principals import Principal  # noqa: E402

ARMS = {"old": dict(cfg=AssembleConfig(broad_notes_seed=True), standalone=False), "new": dict(cfg=AssembleConfig(), standalone=True), "new_cap3": dict(cfg=AssembleConfig(), standalone=True, cap=3)}


def _ov(a0, a1, b0, b1):
    return max(0.0, min(a1, b1) - max(a0, b0))


def measure(q: Dict[str, Any], res, packed, cap_note: str = "") -> Dict[str, Any]:
    pd = packed.to_dict()
    sent = set(pd["units_sent"])
    gold = q["gold"]
    units = {u["unit_id"]: u for m in res.evidence for u in m["units"]}
    sp = [(u["t0"], u["t1"]) for uid, u in units.items() if uid in sent and u["kind"] == "transcript_window"]
    span = sum(b - a for a, b in gold["speech_spans_s"])
    cov = None
    if span:
        covered = 0.0
        for a, b in gold["speech_spans_s"]:
            pieces = sorted((max(t0, a), min(t1, b)) for t0, t1 in sp if _ov(t0, t1, a, b) > 0)
            end = -1e18
            for x, y in pieces:
                x = max(x, end)
                if y > x:
                    covered += y - x
                    end = y
        cov = round(min(1.0, covered / span), 3)
    gold_notes = set(gold["notes_sections_any_of"])
    notes_selected = {uid for uid, u in units.items() if u["kind"] == "notes_section"}
    notes_input = {uid for uid in notes_selected if uid in sent}
    frames_in_input = {f["unit_id"] for f in pd["frames"]}
    gold_frames = set(gold["board_frames_any_of"])
    moments = res.evidence
    timed = [m for m in moments if not m.get("standalone")]
    standalone = [m for m in moments if m.get("standalone")]
    blocks_in_input = {b["moment"] for b in packed.blocks}
    ids = [m["moment_id"] for m in moments]
    resolvable = len(set(ids)) == len(ids) and all(CITE_RE.fullmatch(f"[{i}]") for i in ids) and all(m["units"] for m in moments)
    prov = {"timed_moments": len(timed), "timed_with_timestamps": sum(1 for m in timed if m["t0"] is not None and m["t1"] is not None),
            "timed_founded_only_by_notes": sum(1 for m in timed if m.get("seed_kinds") == ["notes_section"]),
            "timed_founded_only_by_broad_notes": sum(1 for m in timed if m.get("seed_kinds") == ["notes_section"] and any(
                u["kind"] == "notes_section" and sum(b - a for a, b in (u.get("covered_spans") or [])) > AssembleConfig().max_span_s for u in m["units"])), "standalone_without_timestamps": sum(1 for m in standalone if m["t0"] is None and m["t1"] is None),
            "standalone_with_section_and_page": sum(1 for m in standalone if m["units"][0].get("section_title") and m["units"][0].get("page") is not None)}
    return {"ref_speech_coverage_in_input": cov, "ref_notes_selected": None if not gold_notes else bool(gold_notes & notes_selected), "ref_notes_in_model_input": None if not gold_notes else bool(gold_notes & notes_input),
            "ref_frame_in_model_input": None if not gold_frames else bool(gold_frames & frames_in_input), "standalone_notes": [m["moment_id"].split("@")[1] for m in standalone],
            "standalone_notes_in_model_input": [m["moment_id"].split("@")[1] for m in standalone if m["moment_id"] in blocks_in_input],
            "standalone_on_negative_control": ([m["moment_id"].split("@")[1] for m in standalone] if q["expected_abstain"] else None), "provenance": prov, "citation_ids_resolvable": resolvable,
            "blocks_selected": len(moments), "blocks_in_input": len(blocks_in_input), "text_tokens": pd["text_tokens"], "image_tokens": pd["image_tokens"], "total_input_tokens": pd["text_tokens"] + pd["image_tokens"],
            "frames_in_input": len(pd["frames"]),
            "composition_in_input": {"speech_units": sum(1 for uid, u in units.items() if uid in sent and u["kind"] == "transcript_window"), "notes_units": len(notes_input), "frames": len(pd["frames"]),
                                     "timed_blocks": sum(1 for m in timed if m["moment_id"] in blocks_in_input), "standalone_blocks": sum(1 for m in standalone if m["moment_id"] in blocks_in_input),
                                     "speech_seconds": round(sum(u["t1"] - u["t0"] for uid, u in units.items() if uid in sent and u["kind"] == "transcript_window"), 1)},
            "packer_dropped": [d["reason"] for d in pd["dropped"]], "packer_truncated_units": len(pd["truncated"]), "moments": [m["moment_id"].split("@")[1] for m in timed],
            "candidates_above_floor_by_kind": cap_note or None}


def compare(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, str]:
    out = {}
    for k in ("ref_speech_coverage_in_input", "ref_notes_selected", "ref_notes_in_model_input", "ref_frame_in_model_input"):
        x, y = a[k], b[k]
        if x is None or y is None:
            continue
        x, y = float(x), float(y)
        out[k] = "improved" if y > x + 1e-9 else ("regressed" if y < x - 1e-9 else "same")
    for k, label in (("standalone_notes_in_model_input", "standalone_notes_added"),):
        n = len(b[k]) - len(a[k])
        out[label] = f"+{n}" if n else "0"
    out["timed_moments_founded_only_by_notes"] = f"{a['provenance']['timed_founded_only_by_notes']} -> {b['provenance']['timed_founded_only_by_notes']}"
    out["timed_moments_founded_only_by_BROAD_notes"] = f"{a['provenance']['timed_founded_only_by_broad_notes']} -> {b['provenance']['timed_founded_only_by_broad_notes']}"
    out["text_tokens"] = f"{a['text_tokens']} -> {b['text_tokens']}"
    out["total_input_tokens"] = f"{a['total_input_tokens']} -> {b['total_input_tokens']}"
    return out


def run(qs: List[Dict[str, Any]], vecs: Dict[str, np.ndarray], root: Path) -> Dict[str, Any]:
    ex = mvp.lecture_exclusions(root)
    idx = StagingIndex.build(root, root / "_e1", Path(tempfile.mkdtemp()) / "i", exclude=lambda u: u.start_timestamp is not None and bool(mvp.interval_exclusion(ex, u.lecture_id, u.start_timestamp, u.end_timestamp)))
    man = CorpusManifest.read(root / "manifest.json")
    pr = Principal("d", frozenset({"course:ocw6006s20"}))
    out: Dict[str, Any] = {}
    try:
        for q in qs:
            v = np.asarray(vecs[q["id"]], dtype=np.float64)
            v = v / np.linalg.norm(v)
            row: Dict[str, Any] = {"category": q["category"], "control_subtype": q.get("control_subtype")}
            for name, kw in ARMS.items():
                r = rt.MomentRetriever(idx, rt.REAL_OMNI, man, kw["cfg"], floor=0.8, standalone_notes=kw["standalone"])
                res = r.search(q["question"], v, pr, ["ocw6006s20_l15"])
                if kw.get("cap"):
                    keep = sorted(res.assembly.moments, key=lambda m: -m.score)[: kw["cap"]]
                    ids = {m.moment_id for m in keep}
                    res.assembly = Assembly([m for m in res.assembly.moments if m.moment_id in ids], {k: u for k, u in res.assembly.evidence.items() if k in ids}, res.assembly.dropped, res.assembly.unplaced)
                    res.evidence = [m for m in res.evidence if m["moment_id"] in ids]
                packed = pack(res.assembly, PackConfig())
                row[name] = measure(q, res, packed)
                row[name]["candidates_above_floor_by_kind"] = {k: sum(1 for c in res.candidates if c.kind == k and c.relevance >= 0.8) for k in ("transcript_window", "notes_section", "keyframe")}
            row["old_to_new"] = compare(row["old"], row["new"])
            row["old_to_new_cap3"] = compare(row["old"], row["new_cap3"])
            out[q["id"]] = row
    finally:
        idx.close()
    summary: Dict[str, Any] = {}
    for cmpname in ("old_to_new", "old_to_new_cap3"):
        for metric in ("ref_speech_coverage_in_input", "ref_notes_selected", "ref_notes_in_model_input", "ref_frame_in_model_input"):
            vals = [r[cmpname][metric] for r in out.values() if metric in r[cmpname]]
            summary.setdefault(cmpname, {})[metric] = {"questions_compared": len(vals), **{k: vals.count(k) for k in ("improved", "same", "regressed")}}
    ctrl = {qid: r["new"]["standalone_on_negative_control"] for qid, r in out.items() if r["new"]["standalone_on_negative_control"] is not None}
    summary["negative_controls_given_standalone_notes_by_new"] = {k: v for k, v in ctrl.items() if v}
    summary["provenance_old"] = {"timed_founded_only_by_broad_notes_total": sum(r["old"]["provenance"]["timed_founded_only_by_broad_notes"] for r in out.values())}
    summary["provenance_new"] = {"timed_founded_only_by_notes_total_narrow_allowed": sum(r["new"]["provenance"]["timed_founded_only_by_notes"] for r in out.values()),
                                 "timed_founded_only_by_broad_notes_total": sum(r["new"]["provenance"]["timed_founded_only_by_broad_notes"] for r in out.values()),
                                 "standalone_all_without_timestamps": all(r["new"]["provenance"]["standalone_without_timestamps"] == len(r["new"]["standalone_notes"]) for r in out.values()),
                                 "all_citation_ids_resolvable": {a: all(r[a]["citation_ids_resolvable"] for r in out.values()) for a in ARMS}}
    def stat(arm, f):
        v = [f(r[arm]) for r in out.values()]
        return {"mean": round(sum(v) / len(v), 1), "max": max(v)}

    summary["delivered_budget_and_composition_per_arm"] = {arm: {"text_tokens": stat(arm, lambda m: m["text_tokens"]), "image_tokens": stat(arm, lambda m: m["image_tokens"]), "total_input_tokens": stat(arm, lambda m: m["total_input_tokens"]),
                                                                  "blocks_in_input": stat(arm, lambda m: m["blocks_in_input"]), "timed_blocks": stat(arm, lambda m: m["composition_in_input"]["timed_blocks"]),
                                                                  "standalone_blocks": stat(arm, lambda m: m["composition_in_input"]["standalone_blocks"]), "speech_units": stat(arm, lambda m: m["composition_in_input"]["speech_units"]),
                                                                  "speech_seconds": stat(arm, lambda m: m["composition_in_input"]["speech_seconds"]), "notes_units": stat(arm, lambda m: m["composition_in_input"]["notes_units"]),
                                                                  "frames": stat(arm, lambda m: m["composition_in_input"]["frames"])} for arm in ARMS}
    summary["equivalence_caveat"] = ("The three arms share the floor, the moment cap, PackConfig and the vectors, and are reported by the tokens and evidence ACTUALLY delivered, which differ. 'new_cap3' limits the new arm to its best 3 blocks by score, "
                                     "timed and standalone together: a useful control against winning by volume, but NOT equivalent to three temporal moments (a standalone notes block is not a moment and has no time span; the old arm's 3 are all timed moments).")
    summary["packing"] = {a: {"blocks_in_input_max": max(r[a]["blocks_in_input"] for r in out.values()), "text_tokens_max": max(r[a]["text_tokens"] for r in out.values()),
                               "questions_with_dropped_units": sum(1 for r in out.values() if r[a]["packer_dropped"]), "questions_with_truncated_units": sum(1 for r in out.values() if r[a]["packer_truncated_units"])} for a in ARMS}
    return {"per_question": out, "summary": summary}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", type=Path, required=True)
    ap.add_argument("--vectors", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--root", type=Path, default=ROOT / "data/lectures/ocw_6006_s2020")
    a = ap.parse_args(argv)
    qs = json.loads(a.set.read_text())["questions"]
    Z = np.load(a.vectors)
    rep = run(qs, dict(zip(Z["ids"].tolist(), Z["vectors"])), a.root)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "ab_report.json").write_text(json.dumps(rep, indent=1))
    lines = ["# Offline old-vs-new retrieval comparison (what is in the model input; no tuning; nothing combined)", "", "| id | category | ref speech old -> new | ref notes selected old -> new | ref notes IN INPUT old -> new | ref frame in input | standalone notes new (in input) | moments founded only by BROAD notes old -> new | tokens | negative-control standalone |", "|---|---|---|---|---|---|---|---|---|---|"]
    for qid, r in rep["per_question"].items():
        o, n = r["old"], r["new"]
        lines.append(f"| {qid} | {r['category']}{'/' + r['control_subtype'] if r['control_subtype'] else ''} | {o['ref_speech_coverage_in_input']} -> {n['ref_speech_coverage_in_input']} | {o['ref_notes_selected']} -> {n['ref_notes_selected']} | {o['ref_notes_in_model_input']} -> {n['ref_notes_in_model_input']} | "
                     f"{o['ref_frame_in_model_input']} -> {n['ref_frame_in_model_input']} | {n['standalone_notes']} ({n['standalone_notes_in_model_input']}) | {o['provenance']['timed_founded_only_by_broad_notes']} -> {n['provenance']['timed_founded_only_by_broad_notes']} | "
                     f"{o['text_tokens']} -> {n['text_tokens']} | {n['standalone_on_negative_control'] if n['standalone_on_negative_control'] else '-'} |")
    lines += ["", "## Actual delivered budget and evidence composition per arm (what reached the model input)", "", "| id | arm | text tok | image tok | total tok | blocks | timed | standalone | speech units (s) | notes units | frames |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for qid, r in rep["per_question"].items():
        for arm in ARMS:
            m = r[arm]
            c = m["composition_in_input"]
            lines.append(f"| {qid} | {arm} | {m['text_tokens']} | {m['image_tokens']} | {m['total_input_tokens']} | {m['blocks_in_input']} | {c['timed_blocks']} | {c['standalone_blocks']} | {c['speech_units']} ({c['speech_seconds']}) | {c['notes_units']} | {c['frames']} |")
    lines += ["", "Per-arm mean/max are in `ab_report.json` -> `summary.delivered_budget_and_composition_per_arm`.", "", "**" + rep["summary"]["equivalence_caveat"] + "**"]
    lines += ["", "Improvements and regressions are per question and per metric (`ab_report.json`, `old_to_new`, `old_to_new_cap3`); 'selected' is not 'in the model input': only the latter counts as delivered."]
    (a.out / "AB_REPORT.md").write_text("\n".join(lines))
    print(json.dumps(rep["summary"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
