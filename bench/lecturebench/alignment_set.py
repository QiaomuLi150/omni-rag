"""A small, independently reviewable set for the timestamp alignment (SDD 8.3): blinded annotator sheets, a hidden key, a validator and a scorer.

The CPU ingestion aligns every transcript window to a notes section (``align.py``).  92 to 98% of lecture time gets an anchor, which says nothing
about whether the anchor is the *right* one.  This module builds what a person needs to find out, without letting the system's answer leak:

* **anchor items**: for each notes section, *when does the lecturer start on it, when does he leave it, and does he cover it at all?*  (times on the
  lecture clock of the video; the captions, with timestamps, are the aid);
* **window items**: for a sample of transcript windows, *which section is being discussed (or none, or two)?*  The sample mixes a **random stratum**
  (the unbiased estimate), **boundary** windows (next to a predicted change of section), **off-anchor** windows and **low-confidence** windows (stress
  cases, reported separately); which stratum an item belongs to is not shown to the annotator.

Annotators A (everything) and B (an overlap of at least 30 items) work **independently**, each from their own folder; the sheets contain no system output
(no predicted time, label or confidence), which a test asserts.  The key (``_key/system_key.json``) stays with whoever scores.  ``score`` reports, against each annotator and against
the two together: anchor start error (median, p90, hits within 10 / 30 / 60 s), the *skipped-anchor false-claim rate* (the system gives a span to a
section the annotator says was never covered), window-label accuracy per stratum, off-anchor precision and recall, confidence calibration, and the
agreement of the annotators themselves (which sets the floor for any accuracy claim).

    python -m bench.lecturebench.alignment_set build --root data/lectures/ocw_6006_s2020 --out data/lectures/ocw_6006_s2020/_alignment_set
        -> annotators/A/ and annotators/B/ (hand each reviewer only their own folder), _key/system_key.json (never given to a reviewer)
    python -m bench.lecturebench.alignment_set score --out ... --annotations A_filled.csv [B_filled.csv]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.review_labels import cohen_kappa  # noqa: E402

SCHEMA = 1
COLUMNS = ["item_id", "item_type", "lecture_id", "title", "context", "window_start_s", "window_end_s", "covered", "start_s", "end_s", "section_id", "also_section_id", "annotator", "notes"]
NONE_LABEL, MULTIPLE_LABEL = "none", "multiple"
TOLERANCES = (10.0, 30.0, 60.0)
TARGET = {"median_s": 20.0, "p90_s": 60.0}                   # SDD 8.3 (the annotators' own disagreement sets the floor)


# ---------------------------------------------------------------------------
# building the package
# ---------------------------------------------------------------------------

def _load(root: Path, lecture: str) -> Dict[str, Any]:
    d = Path(root) / "_derived" / lecture
    units = [json.loads(l) for l in (d / "units.jsonl").read_text().splitlines() if l.strip()]
    align = json.loads((d / "alignment.json").read_text())
    return {"units": units, "align": align}


def _windows(units: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return sorted((u for u in units if u["kind"] == "transcript_window"), key=lambda u: u["start_timestamp"])


def sample_windows(units: Sequence[Dict[str, Any]], align: Dict[str, Any], per_lecture: int, rng: random.Random, strata_shares: Tuple[float, float, float, float] = (0.34, 0.33, 0.12, 0.21)
                   ) -> List[Tuple[Dict[str, Any], str]]:
    """(window unit, stratum), disjoint, fixed seed.  ``random`` is drawn first and uniformly from *all* windows (the unbiased estimate); then ``off_anchor``,
    ``low_confidence`` and ``boundary`` (next to a predicted change of section) from what is left; a shortfall is filled with ``filler`` windows, which the
    unbiased estimate does not use."""
    wins = _windows(units)
    labels = align["labels"]
    conf = align["confidence"]
    n = len(wins)
    boundary = [i for i in range(n) if (i > 0 and labels[i] != labels[i - 1]) or (i + 1 < n and labels[i] != labels[i + 1])]
    off = [i for i in range(n) if labels[i] is None]
    low = sorted(range(n), key=lambda i: conf[i])[: max(1, n // 5)]
    want = {"random": round(per_lecture * strata_shares[0]), "boundary": round(per_lecture * strata_shares[1]), "off_anchor": round(per_lecture * strata_shares[2])}
    want["low_confidence"] = per_lecture - sum(want.values())
    chosen: Dict[int, str] = {}
    everyone = list(range(n))
    rng.shuffle(everyone)
    for i in everyone[: want["random"]]:
        chosen[i] = "random"
    for name, pool in (("off_anchor", off), ("low_confidence", low), ("boundary", boundary)):
        cand = [i for i in pool if i not in chosen]
        rng.shuffle(cand)
        for i in cand[: want[name]]:
            chosen[i] = name
    for i in [i for i in everyone if i not in chosen][: max(0, min(per_lecture, n) - len(chosen))]:
        chosen[i] = "filler"
    return [(wins[i], s) for i, s in sorted(chosen.items())]


def anchor_rows(units: Sequence[Dict[str, Any]], annotator: str) -> List[Dict[str, Any]]:
    rows = []
    for u in sorted((u for u in units if u["kind"] == "notes_section"), key=lambda u: u["item_id"]):
        rows.append({"item_id": u["item_id"], "item_type": "anchor", "lecture_id": u["lecture_id"], "title": u.get("section_title", ""),
                     "context": (u.get("text") or "")[:400].replace("\n", " / "), "annotator": annotator})
    return rows


def window_rows(sample: Sequence[Tuple[Dict[str, Any], str]], annotator: str) -> List[Dict[str, Any]]:
    return [{"item_id": u["item_id"], "item_type": "window", "lecture_id": u["lecture_id"], "context": u["text"], "window_start_s": round(u["start_timestamp"], 1),
             "window_end_s": round(u["end_timestamp"], 1), "annotator": annotator} for u, _ in sample]


def build_package(root: Path, out: Path, lectures: Optional[Sequence[str]] = None, windows_per_lecture: int = 24, annotators: Sequence[str] = ("A", "B"), overlap_items: int = 36,
                  seed: int = 20261029) -> Dict[str, Any]:
    root, out = Path(root), Path(out)
    for a in annotators:                                       # an annotator's work is never overwritten by a rebuild
        sheet = out / "annotators" / a / f"annotator_{a}.csv"
        if sheet.exists() and any((r.get("covered") or r.get("start_s") or r.get("end_s") or r.get("section_id") or "").strip() for r in csv.DictReader(open(sheet, newline=""))):
            raise ValueError(f"{sheet} already holds annotations: not overwriting an annotator's work (build into a new folder, or move the filled sheet away first)")
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    lecs = sorted(lectures or [p.name for p in (root / "_derived").glob("*") if (p / "units.jsonl").exists()])
    all_rows: List[Dict[str, Any]] = []
    key: Dict[str, Any] = {"schema": SCHEMA, "seed": seed, "items": {}}
    sections: List[Dict[str, Any]] = []
    for lec in lecs:
        data = _load(root, lec)
        units, align = data["units"], data["align"]
        notes = sorted((u for u in units if u["kind"] == "notes_section"), key=lambda u: u["item_id"])
        for u in notes:
            spans = align["spans"].get(u["item_id"], [])
            key["items"][u["item_id"]] = {"type": "anchor", "lecture_id": lec, "system_covered": bool(spans), "system_spans": spans}
            sections.append({"lecture_id": lec, "section_id": u["item_id"], "title": u.get("section_title", ""), "excerpt": (u.get("text") or "")[:300].replace("\n", " / ")})
        sample = sample_windows(units, align, windows_per_lecture, rng)
        wins = _windows(units)
        index = {w["item_id"]: i for i, w in enumerate(wins)}
        for w, stratum in sample:
            i = index[w["item_id"]]
            key["items"][w["item_id"]] = {"type": "window", "lecture_id": lec, "stratum": stratum, "system_label": align["labels"][i] or NONE_LABEL, "system_confidence": align["confidence"][i]}
        all_rows += anchor_rows(units, "") + window_rows(sample, "")
    ids = [r["item_id"] for r in all_rows]
    overlap = sorted(rng.sample(ids, min(len(ids), max(overlap_items, 30))))
    sheets: Dict[str, List[str]] = {}
    for a in annotators:                                       # one self-contained folder per annotator; the key is kept apart (``_key/``), never next to a sheet
        mine = [dict(r, annotator=a) for r in all_rows if a == annotators[0] or r["item_id"] in set(overlap)]
        mine = sorted(mine, key=lambda r: (r["lecture_id"], 0 if r["item_type"] == "anchor" else 1, r["item_id"]))
        folder = out / "annotators" / a
        folder.mkdir(parents=True, exist_ok=True)
        with open(folder / f"annotator_{a}.csv", "w", newline="") as handle:
            w = csv.DictWriter(handle, fieldnames=COLUMNS)
            w.writeheader()
            for r in mine:
                w.writerow({c: r.get(c, "") for c in COLUMNS})
        with open(folder / "sections.csv", "w", newline="") as handle:
            w = csv.DictWriter(handle, fieldnames=["lecture_id", "section_id", "title", "excerpt"])
            w.writeheader()
            w.writerows(sections)
        (folder / "INSTRUCTIONS.md").write_text(INSTRUCTIONS)
        sheets[a] = [r["item_id"] for r in mine]
    (out / "_key").mkdir(exist_ok=True)
    (out / "_key" / "system_key.json").write_text(json.dumps(key, indent=1, sort_keys=True))
    manifest = {"schema": SCHEMA, "seed": seed, "lectures": lecs, "items": len(ids), "anchors": sum(1 for r in all_rows if r["item_type"] == "anchor"),
                "windows": sum(1 for r in all_rows if r["item_type"] == "window"), "overlap_items": len(overlap), "annotators": list(annotators),
                "strata": _count(key["items"].values()), "item_ids_sha256": hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest(),
                "sheet_sizes": {a: len(v) for a, v in sheets.items()}, "key_sha256": hashlib.sha256((out / "_key" / "system_key.json").read_bytes()).hexdigest()}
    (out / "alignment_set_manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True))
    return manifest


PILOT_WINDOWS_PER_LECTURE = 6


def build_pilot(root: Path, out: Path, **kw: Any) -> Dict[str, Any]:
    """A small pilot before the full set: every anchor and six windows per lecture, **both annotators on every item**, so that agreement, the instructions' clarity and the
    time a sheet takes are learned before the full 100 items are given out.  Same blinding as the full set; build into its own folder."""
    return build_package(root, out, windows_per_lecture=PILOT_WINDOWS_PER_LECTURE, overlap_items=10 ** 6, **kw)


def _count(items) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for it in items:
        if it["type"] == "window":
            out[it["stratum"]] = out.get(it["stratum"], 0) + 1
    return out


INSTRUCTIONS = """# Alignment annotation: instructions (independent reviewers)

You are labelling **when the lecturer talks about each section of the typed lecture notes**.  Work alone: do not discuss labels with the other
annotator and do not look at any system output (there is none in your sheet).  Use the video (play it, scrub it) and the timestamped captions.
Times are seconds on the video's clock (mm:ss is fine in `notes`, but write seconds in `start_s` / `end_s`).

Your sheet `annotator_<you>.csv` has two kinds of rows; fill the blank columns, keep every other column as it is.

**`item_type = anchor`** (one per notes section; the section's title and the start of its text are shown; the full list is in `sections.csv`):
* `covered`: `yes` if the lecturer talks about this section's content at any time in the lecture, `no` if never.
* `start_s`: the time he *begins* on it (first time the content is the subject, not just a passing mention).
* `end_s`: the time he *finishes* with it for the first time (he may come back later: say so in `notes`, with the times).
* If `covered` is `no`, leave `start_s` and `end_s` empty.

**`item_type = window`** (a stretch of speech, `window_start_s` to `window_end_s`; its captions are in `context`):
* `section_id`: the id of the section being discussed (from `sections.csv`), or `none` (not about any section: an aside, a question, housekeeping), or
  `multiple` (it spans two: put the second in `also_section_id`).

Anything you are unsure of: your best guess in the columns, and the word `unsure` in `notes`.  Do not leave an item blank.
"""


# ---------------------------------------------------------------------------
# reading and validating annotations
# ---------------------------------------------------------------------------

def _num(s: str) -> Optional[float]:
    s = (s or "").strip()
    if not s:
        return None
    if ":" in s:                                              # mm:ss tolerated
        m, sec = s.split(":", 1)
        return float(m) * 60 + float(sec)
    return float(s)


def load_annotations(path: Path, key: Dict[str, Any], durations: Optional[Dict[str, float]] = None, sections: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """(rows by item id, problems).  Problems are reported, never silently repaired."""
    rows: Dict[str, Dict[str, Any]] = {}
    problems: List[str] = []
    sections_set = set(sections or [])
    with open(path, newline="") as handle:
        reader = csv.DictReader(handle)
        missing = [c for c in COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            return {"rows": {}, "problems": [f"missing columns: {missing}"], "annotator": None}
        annotator = None
        for r in reader:
            iid = r["item_id"]
            annotator = annotator or r["annotator"]
            if iid not in key["items"]:
                problems.append(f"{iid}: not an item of this set")
                continue
            it = key["items"][iid]
            try:
                if it["type"] == "anchor":
                    cov = (r["covered"] or "").strip().lower()
                    s, e = _num(r["start_s"]), _num(r["end_s"])
                    if cov not in ("yes", "no"):
                        problems.append(f"{iid}: covered must be yes or no")
                        continue
                    if cov == "yes":
                        if s is None:
                            problems.append(f"{iid}: covered=yes needs start_s")
                            continue
                        if e is not None and e < s:
                            problems.append(f"{iid}: end_s before start_s")
                            continue
                        if durations and s > durations.get(it["lecture_id"], 1e12):
                            problems.append(f"{iid}: start_s after the end of the lecture")
                            continue
                    rows[iid] = {"type": "anchor", "covered": cov == "yes", "start_s": s, "end_s": e, "notes": r["notes"]}
                else:
                    sid, also = (r["section_id"] or "").strip(), (r["also_section_id"] or "").strip()
                    if not sid:
                        problems.append(f"{iid}: section_id is empty")
                        continue
                    if sections_set and sid not in sections_set | {NONE_LABEL, MULTIPLE_LABEL}:
                        problems.append(f"{iid}: unknown section id {sid!r}")
                        continue
                    if sid == MULTIPLE_LABEL and not also:
                        problems.append(f"{iid}: multiple needs also_section_id")
                        continue
                    rows[iid] = {"type": "window", "section_id": sid, "also": also or None, "notes": r["notes"]}
            except ValueError as exc:
                problems.append(f"{iid}: {exc}")
    return {"rows": rows, "problems": problems, "annotator": annotator}


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------

def _pct(v: Sequence[float], q: float) -> Optional[float]:
    if not v:
        return None
    s = sorted(v)
    return round(s[min(len(s) - 1, int(q * (len(s) - 1) + 0.5))], 1)


def _window_correct(system: str, ann: Dict[str, Any]) -> bool:
    return system == ann["section_id"] or (ann["section_id"] == MULTIPLE_LABEL and system == ann["also"]) or (ann["also"] is not None and system == ann["also"])


def score_against(key: Dict[str, Any], ann: Dict[str, Any]) -> Dict[str, Any]:
    """The system against one annotator (or against a consensus built from two)."""
    rows = ann["rows"]
    errors: List[float] = []
    false_claims = missed = covered_ann = covered_sys_and_ann = n_anchor = 0
    for iid, it in key["items"].items():
        if it["type"] != "anchor" or iid not in rows:
            continue
        n_anchor += 1
        a = rows[iid]
        spans = it["system_spans"]
        if a["covered"]:
            covered_ann += 1
            if spans:
                covered_sys_and_ann += 1
                errors.append(abs(min(s[0] for s in spans) - a["start_s"]))
            else:
                missed += 1
        elif spans:
            false_claims += 1
    not_covered = n_anchor - covered_ann
    strata: Dict[str, List[bool]] = {}
    off_tp = off_fp = off_fn = 0
    cal: List[Tuple[float, bool]] = []
    for iid, it in key["items"].items():
        if it["type"] != "window" or iid not in rows:
            continue
        a = rows[iid]
        ok = _window_correct(it["system_label"], a)
        strata.setdefault(it["stratum"], []).append(ok)
        cal.append((it["system_confidence"], ok))
        sys_none, ann_none = it["system_label"] == NONE_LABEL, a["section_id"] == NONE_LABEL
        off_tp += sys_none and ann_none
        off_fp += sys_none and not ann_none
        off_fn += (not sys_none) and ann_none
    cal.sort()
    buckets = []
    for k in range(0, len(cal), max(1, len(cal) // 4)):
        part = cal[k:k + max(1, len(cal) // 4)]
        buckets.append({"mean_confidence": round(sum(c for c, _ in part) / len(part), 3), "accuracy": round(sum(o for _, o in part) / len(part), 3), "n": len(part)})
    acc = lambda v: round(sum(v) / len(v), 3) if v else None
    out = {"annotator": ann.get("annotator"), "anchors": {"labelled": n_anchor, "covered_by_annotator": covered_ann, "start_error_s": {"n": len(errors), "median": _pct(errors, 0.5), "p90": _pct(errors, 0.9)},
                                                          "hit_rate": {f"within_{int(t)}s": round(sum(e <= t for e in errors) / len(errors), 3) if errors else None for t in TOLERANCES},
                                                          "missed_covered_anchors": missed, "skipped_anchor_false_claims": false_claims,
                                                          "skipped_anchor_false_claim_rate": round(false_claims / not_covered, 3) if not_covered else None, "annotator_says_never_covered": not_covered},
           "windows": {"labelled": sum(len(v) for v in strata.values()), "accuracy_by_stratum": {k: {"n": len(v), "accuracy": acc(v)} for k, v in sorted(strata.items())},
                       "accuracy_all_strata": acc([x for v in strata.values() for x in v]), "random_stratum_accuracy": acc(strata.get("random", [])),
                       "off_anchor": {"precision": round(off_tp / (off_tp + off_fp), 3) if off_tp + off_fp else None, "recall": round(off_tp / (off_tp + off_fn), 3) if off_tp + off_fn else None},
                       "calibration_by_confidence_quarter": buckets}}
    med = out["anchors"]["start_error_s"]["median"]
    p90 = out["anchors"]["start_error_s"]["p90"]
    out["meets_target"] = {"median_le_20s": None if med is None else med <= TARGET["median_s"], "p90_le_60s": None if p90 is None else p90 <= TARGET["p90_s"],
                           "caveat": "the target is a bar for the system against a human; the two annotators' own disagreement sets the floor"}
    return out


def agreement(key: Dict[str, Any], a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    """The two independent annotators on the items both filled."""
    common = sorted(set(a["rows"]) & set(b["rows"]))
    diffs, cov_a, cov_b, wa, wb = [], [], [], [], []
    for iid in common:
        ra, rb = a["rows"][iid], b["rows"][iid]
        if ra["type"] == "anchor":
            cov_a.append(str(ra["covered"]))
            cov_b.append(str(rb["covered"]))
            if ra["covered"] and rb["covered"]:
                diffs.append(abs(ra["start_s"] - rb["start_s"]))
        else:
            wa.append(ra["section_id"])
            wb.append(rb["section_id"])
    agree = lambda x, y: round(sum(p == q for p, q in zip(x, y)) / len(x), 3) if x else None
    return {"items_in_common": len(common), "anchor_start_difference_s": {"n": len(diffs), "median": _pct(diffs, 0.5), "p90": _pct(diffs, 0.9)},
            "covered_agreement": agree(cov_a, cov_b), "covered_kappa": cohen_kappa(cov_a, cov_b), "window_label_agreement": agree(wa, wb), "window_label_kappa": cohen_kappa(wa, wb),
            "disagreeing_windows": [i for i in common if a["rows"][i]["type"] == "window" and a["rows"][i]["section_id"] != b["rows"][i]["section_id"]]}


def consensus(key: Dict[str, Any], a: Dict[str, Any], b: Dict[str, Any], adjudicated: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Items on which the annotators agree (windows: same label; anchors: both covered with starts within 30 s or both not covered, start = the mean), plus adjudicated ones."""
    rows: Dict[str, Dict[str, Any]] = {}
    for iid in sorted(set(a["rows"]) & set(b["rows"])):
        ra, rb = a["rows"][iid], b["rows"][iid]
        if ra["type"] == "window" and ra["section_id"] == rb["section_id"] and ra["also"] == rb["also"]:
            rows[iid] = ra
        elif ra["type"] == "anchor":
            if not ra["covered"] and not rb["covered"]:
                rows[iid] = ra
            elif ra["covered"] and rb["covered"] and abs(ra["start_s"] - rb["start_s"]) <= 30.0:
                rows[iid] = {**ra, "start_s": (ra["start_s"] + rb["start_s"]) / 2.0}
    rows.update(adjudicated or {})
    return {"rows": rows, "problems": [], "annotator": "consensus"}


def score(key: Dict[str, Any], annotations: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    report: Dict[str, Any] = {"per_annotator": {str(a["annotator"]): score_against(key, a) for a in annotations}, "key_items": len(key["items"])}
    if len(annotations) >= 2:
        report["annotator_agreement"] = agreement(key, annotations[0], annotations[1])
        report["against_consensus"] = score_against(key, consensus(key, annotations[0], annotations[1]))
    return report


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["build", "pilot", "score"])
    ap.add_argument("--root", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--annotations", type=Path, nargs="*", default=[])
    ap.add_argument("--windows-per-lecture", type=int, default=24)
    a = ap.parse_args(argv)
    if a.command == "pilot":
        if not a.root:
            ap.error("--root is required for pilot")
        print(json.dumps(build_pilot(a.root, a.out), indent=1))
        return 0
    if a.command == "build":
        if not a.root:
            ap.error("--root is required for build")
        print(json.dumps(build_package(a.root, a.out, windows_per_lecture=a.windows_per_lecture), indent=1))
        return 0
    key = json.loads((a.out / "_key" / "system_key.json").read_text())
    sections = [r["section_id"] for r in csv.DictReader(open(a.out / "annotators" / "A" / "sections.csv"))]
    loaded = [load_annotations(p, key, sections=sections) for p in a.annotations]
    for p, l in zip(a.annotations, loaded):
        if l["problems"]:
            print(f"{p}: {len(l['problems'])} problem(s), first: {l['problems'][:5]}", file=sys.stderr)
    print(json.dumps(score(key, loaded), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
