"""A small, independently reviewable retrieval-label subset: authoring slots, a blinded evidence pool, reviewer sheets, aggregation into ``labels.Question`` records.

The question labels of LectureBench (``labels.py``) need three things that no tool may supply: **the question** (a person writes it, naturalistic or constructed), **which
pieces of evidence answer it** (a person judges, without knowing which retrieval method found the piece) and **which modalities it needs** (two people other than the
author judge, subset by subset).  This module prepares the work and then turns the filled sheets into records; it never fills a sheet.

* ``slots``: where question writers should write.  Naturalistic slots are spread over each lecture's thirds and say nothing about modalities; constructed slots sit on notes
  sections and ask for a question that needs more than one kind of evidence;
* ``pool``: for questions already written (``questions_in.jsonl``), candidate evidence **pooled from methods that do not use the embeddings under test** (lexical search over
  transcript windows and notes sections, the keyframes in time next to the best windows, the pieces the author pointed at, and random controls).  Each of two reviewers gets
  their own folder, the candidates in a different shuffled order, no source label and no score; the key stays with whoever aggregates;
* ``aggregate``: from the filled sheets: gold moments (candidates both reviewers call relevant, merged in time), the independent necessity judgements per question
  (``labels.necessity_report``), reviewer agreement (kappa on relevance, per source, per necessity subset), the random controls' false-positive rate (a check on the
  reviewers), disputes to adjudicate, and ``questions.reviewed.jsonl``.

The pool is a **pool**: evidence nobody put in it is presumed not relevant, so a retrieval method that finds a good piece the pool lacked is under-scored.  Once the first
retrieval arms have run, their top results for each question can be added (``--extra``) and only the new candidates need judging (label completion).

    python -m bench.lecturebench.retrieval_labels slots     --root data/lectures/ocw_6006_s2020 --out data/lectures/ocw_6006_s2020/_retrieval_labels
    python -m bench.lecturebench.retrieval_labels pool      --root ... --out ... --questions questions_in.jsonl [--extra extra_candidates.json]
    python -m bench.lecturebench.retrieval_labels aggregate --root ... --out ... --questions questions_in.jsonl --reviewers R1:name1 R2:name2
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.lecturebench import labels as lb  # noqa: E402
from bench.review_labels import cohen_kappa  # noqa: E402
from src.search.bm25 import BM25Model  # noqa: E402

SCHEMA = 1
SUBSETS = ("T", "N", "V", "TN", "TV", "NV", "TNV")
SUBSET_TEXT = {"T": "the speech transcript only", "N": "the typed lecture notes only", "V": "the board images (video frames, no sound) only", "TN": "transcript and notes",
               "TV": "transcript and board images", "NV": "notes and board images", "TNV": "transcript, notes and board images together"}
LEVELS = ("yes", "partial", "no")
DISPLAY = {"transcript_window": "speech", "notes_section": "notes", "keyframe": "board_frame"}
LECTURE_THIRDS = 3
NAT_PER_LECTURE = 4
CON_PER_LECTURE = 4
POOL_BM25_WINDOWS, POOL_BM25_NOTES, POOL_FRAMES_PER_WINDOW, POOL_RANDOM_WINDOWS, POOL_RANDOM_NOTES, POOL_RANDOM_FRAMES = 5, 3, 2, 2, 1, 2
POOL_POINTER_FRAMES = 6                 # frames from the stretch the author pointed at (evenly spread): a 3-minute stretch holds a hundred keyframes, too many to judge one by one

AUTHORING = """# Writing questions for LectureBench (authors)

You write questions; you do not look at any retrieval system. Two kinds, each in its own rows of `slots.csv`:

**naturalistic** rows: write the question a learner might ask while studying or revisiting this part of the lecture (any part within the time range). Do not choose it because
of a modality: do not look for something that is only on the board, or only in the notes. After writing, state the `source` (for example "my own question after watching",
"a question a student asked me", "a problem-set question") and answer `written_before_modality_inspection` with yes.
**constructed** rows: write a question that, in your view, cannot be answered from the speech, the notes or the board alone but needs at least two of them together (for example what the
lecturer says about a figure that exists only on the board). Say which modalities you believe it needs in `intended_modalities`. Your belief is not evidence: two other reviewers will test it.

For both: write the correct `gold_answer` from the lecture, the `lecture_id`, and where in the lecture the answer is (`intended_start_s`, `intended_end_s`, optional).
Avoid copying a phrase that only appears in one modality (a lexical leak makes the question answerable from text). Questions that the lecture does not answer belong in rows
of class U (say so in `class`). Fill `author` with your name. Save the answered rows as `questions_in.jsonl` fields via the template in the packet, one JSON object per line.
"""

REVIEW_INSTRUCTIONS = """# Reviewing retrieval labels (independent reviewers)

You judge; you do not write questions and you do not see how a retrieval system ranked anything. You work alone, from your own folder; do not discuss your answers with the other
reviewer until both sheets are in.

**judgements.csv**: each row is one piece of evidence for one question. Fill `relevant`: `yes` if the piece contains information needed to answer the question, `partial` if it
contains part of it or is clearly about the right thing without the needed detail, `no` if not. Speech and notes pieces show their text; board frames are files in `frames/`
(the time is in the file name and the `start_s` column). Judge the piece on its own, whatever other pieces say.

**necessity.csv**: for each question, seven rows. `sufficient` is `yes` if the question can be answered correctly, as the gold answer says, using ONLY the named evidence, `no` if
not. Use the whole lecture, not only the pieces in `judgements.csv`: the speech transcript (captions), the typed notes, and the board (watch the video muted, or look through the
keyframes). Be strict: `yes` means a learner with only that evidence gets the answer right.

**answer_check.csv**: is the gold answer correct and is the question answerable from the lecture at all?

Write notes where you hesitated. Nothing here is scored against you; disagreements are adjudicated later.
"""


# ---------------------------------------------------------------------------
# slots for question writers
# ---------------------------------------------------------------------------

def _units(root: Path, lecture: str) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in (Path(root) / "_derived" / lecture / "units.jsonl").read_text().splitlines() if l.strip()]


def _lectures(root: Path) -> List[str]:
    return sorted(p.name for p in (Path(root) / "_derived").glob("*") if (p / "units.jsonl").exists())


def make_slots(root: Path, seed: int = 20261101, nat: int = NAT_PER_LECTURE, con: int = CON_PER_LECTURE) -> List[Dict[str, Any]]:
    """Authoring slots, deterministic.  Naturalistic: ``nat`` per lecture, spread over the lecture's time (nothing about modalities).  Constructed: ``con`` per lecture, on notes
    sections that the alignment placed (so the lecture covers them), spread over the lecture."""
    rng = random.Random(seed)
    rows: List[Dict[str, Any]] = []
    for lec in _lectures(root):
        units = _units(root, lec)
        end = max((u.get("end_timestamp") or 0.0) for u in units)
        for k in range(nat):
            a = end * k / nat
            b = end * (k + 1) / nat
            t0 = a + rng.random() * (b - a) * 0.3
            rows.append({"slot_id": f"{lec}:nat:{k + 1:02d}", "lecture_id": lec, "origin": "naturalistic", "region_start_s": round(t0, 0), "region_end_s": round(min(end, t0 + (b - a) * 0.7), 0),
                         "region_hint": "any part of this stretch of the lecture"})
        placed = sorted((u for u in units if u["kind"] == "notes_section" and u.get("covered_spans")), key=lambda u: u["covered_spans"][0][0])
        picks = [placed[int(len(placed) * (k + rng.random() * 0.6) / con)] for k in range(con)] if placed else []
        for k, u in enumerate(dict.fromkeys(x["item_id"] for x in picks)):
            sec = next(x for x in placed if x["item_id"] == u)
            span = sec["covered_spans"][0]
            rows.append({"slot_id": f"{lec}:con:{k + 1:02d}", "lecture_id": lec, "origin": "constructed", "region_start_s": round(span[0], 0), "region_end_s": round(span[1], 0),
                         "region_hint": f"the lecturer's treatment of the notes section '{sec.get('section_title', '')}'"})
    return rows


AUTHOR_COLUMNS = ["slot_id", "lecture_id", "origin", "region_start_s", "region_end_s", "region_hint", "class", "question", "gold_answer", "intended_start_s", "intended_end_s",
                  "intended_modalities", "source", "written_before_modality_inspection", "author", "notes"]


def write_slots(root: Path, out: Path, **kw: Any) -> Dict[str, Any]:
    out = Path(out) / "authoring"
    out.mkdir(parents=True, exist_ok=True)
    rows = make_slots(root, **kw)
    with open(out / "slots.csv", "w", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=AUTHOR_COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({**{c: "" for c in AUTHOR_COLUMNS}, **r})
    (out / "AUTHORING.md").write_text(AUTHORING)
    return {"slots": len(rows), "by_origin": {o: sum(1 for r in rows if r["origin"] == o) for o in lb.ORIGINS}, "folder": str(out)}


def questions_from_slots(csv_path: Path) -> List[Dict[str, Any]]:
    """The filled ``slots.csv`` as ``questions_in.jsonl`` records (rows without a question are skipped)."""
    out = []
    for r in csv.DictReader(open(csv_path, newline="")):
        if not (r.get("question") or "").strip():
            continue
        flt = lambda x: float(x) if str(x or "").strip() else None
        out.append({"qid": r["slot_id"], "lecture_id": r["lecture_id"], "origin": r["origin"], "class": (r.get("class") or "").strip() or None, "question": r["question"].strip(),
                    "gold_answer": (r.get("gold_answer") or "").strip(), "intended_start_s": flt(r.get("intended_start_s")), "intended_end_s": flt(r.get("intended_end_s")),
                    "intended_modalities": (r.get("intended_modalities") or "").strip(), "source": (r.get("source") or "").strip(), "author": (r.get("author") or "").strip(),
                    "written_before_modality_inspection": (r.get("written_before_modality_inspection") or "").strip().lower() in ("yes", "true", "y", "1")})
    return out


# ---------------------------------------------------------------------------
# the pool
# ---------------------------------------------------------------------------

def _bm25_rank(texts: Sequence[str], query: str) -> List[int]:
    if not texts:
        return []
    model = BM25Model().fit(list(texts))
    q = model.encode_query(query)
    scores = []
    for i, t in enumerate(texts):
        d = model.encode_document(t)
        scores.append(sum(v * d.get(k, 0.0) for k, v in q.items()))
    return [i for i in sorted(range(len(texts)), key=lambda i: (-scores[i], i)) if scores[i] > 0]


def _nearest_frames(frames: Sequence[Dict[str, Any]], t: float, n: int) -> List[Dict[str, Any]]:
    return sorted(frames, key=lambda f: (abs(f["start_timestamp"] - t), f["item_id"]))[:n]


def build_pool(root: Path, questions: Sequence[Dict[str, Any]], extra: Optional[Dict[str, Sequence[str]]] = None, seed: int = 20261102) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Any]]:
    """Candidates per question: ``{qid: [{"cand_id", "kind", "lecture_id", "start_s", "end_s", "sources": [...]}, ...]}``.  Sources are for the key only."""
    pool: Dict[str, List[Dict[str, Any]]] = {}
    by_lecture = {l: _units(root, l) for l in {q["lecture_id"] for q in questions}}
    for q in questions:
        units = by_lecture[q["lecture_id"]]
        windows = sorted((u for u in units if u["kind"] == "transcript_window"), key=lambda u: u["start_timestamp"])
        notes = sorted((u for u in units if u["kind"] == "notes_section"), key=lambda u: u["item_id"])
        frames = sorted((u for u in units if u["kind"] == "keyframe"), key=lambda u: u["start_timestamp"])
        rng = random.Random(f"{seed}:{q['qid']}")
        cands: Dict[str, Dict[str, Any]] = {}

        def add(u: Dict[str, Any], source: str) -> None:
            c = cands.setdefault(u["item_id"], {"cand_id": u["item_id"], "kind": u["kind"], "lecture_id": u["lecture_id"],
                                                 "start_s": u.get("start_timestamp"), "end_s": u.get("end_timestamp"), "sources": []})
            if source not in c["sources"]:
                c["sources"].append(source)

        text_q = q["question"]
        win_rank = _bm25_rank([u["text"] for u in windows], text_q)
        for i in win_rank[:POOL_BM25_WINDOWS]:
            add(windows[i], "lexical_transcript")
        for i in _bm25_rank([u.get("searchable_text") or u.get("text") or "" for u in notes], text_q)[:POOL_BM25_NOTES]:
            add(notes[i], "lexical_notes")
        for i in win_rank[:2]:
            mid = (windows[i]["start_timestamp"] + windows[i]["end_timestamp"]) / 2
            for f in _nearest_frames(frames, mid, POOL_FRAMES_PER_WINDOW):
                add(f, "frames_near_lexical_window")
        a, b = q.get("intended_start_s"), q.get("intended_end_s")
        if a is not None and b is not None:
            for u in windows:
                if u["start_timestamp"] < b and (u.get("end_timestamp") or u["start_timestamp"]) > a:
                    add(u, "author_pointer")
            inside = [f for f in frames if f["start_timestamp"] < b and (f.get("end_timestamp") or f["start_timestamp"]) > a]
            step = max(1, len(inside) // POOL_POINTER_FRAMES)
            for f in inside[::step][:POOL_POINTER_FRAMES]:
                add(f, "author_pointer")
            for u in notes:
                if any(s[0] < b and s[1] > a for s in (u.get("covered_spans") or [])):
                    add(u, "author_pointer")
        for u in rng.sample(windows, min(POOL_RANDOM_WINDOWS, len(windows))):
            add(u, "random_control")
        for u in rng.sample(notes, min(POOL_RANDOM_NOTES, len(notes))):
            add(u, "random_control")
        for u in rng.sample(frames, min(POOL_RANDOM_FRAMES, len(frames))):
            add(u, "random_control")
        index = {u["item_id"]: u for u in units}
        for item_id in (extra or {}).get(q["qid"], []):
            if item_id in index:
                add(index[item_id], "extra")
        pool[q["qid"]] = list(cands.values())
    stats = {"questions": len(pool), "candidates": sum(len(v) for v in pool.values()), "by_source": {}}
    for v in pool.values():
        for c in v:
            for s in c["sources"]:
                stats["by_source"][s] = stats["by_source"].get(s, 0) + 1
    return pool, stats


JUDGE_COLUMNS = ["qid", "lecture_id", "question", "cand_id", "cand_type", "start_s", "end_s", "content", "relevant", "notes"]
NECESSITY_COLUMNS = ["qid", "question", "gold_answer", "subset", "using_only", "sufficient", "notes"]
ANSWER_COLUMNS = ["qid", "question", "gold_answer", "answer_correct", "answerable", "notes"]


def _content(u: Dict[str, Any], frame_file: Optional[str]) -> str:
    if u["kind"] == "keyframe":
        return f"see {frame_file}"
    text = (u.get("text") or "").replace("\n", " / ")
    return text[:900]


def write_reviewer_sheets(root: Path, out: Path, questions: Sequence[Dict[str, Any]], pool: Dict[str, List[Dict[str, Any]]], reviewers: Sequence[str] = ("R1", "R2"), seed: int = 20261103) -> Dict[str, Any]:
    root, out = Path(root), Path(out)
    units = {u["item_id"]: u for l in {q["lecture_id"] for q in questions} for u in _units(root, l)}
    qmap = {q["qid"]: q for q in questions}
    key: Dict[str, Any] = {"schema": SCHEMA, "seed": seed, "questions": {q["qid"]: {k: q.get(k) for k in ("lecture_id", "origin", "author", "source", "intended_modalities")} for q in questions},
                           "candidates": {qid: {c["cand_id"]: c["sources"] for c in v} for qid, v in pool.items()}}
    sizes: Dict[str, int] = {}
    for r in reviewers:                                           # a reviewer's work is never overwritten by a rebuild
        existing = out / "reviewers" / r / "judgements.csv"
        if existing.exists() and any((row.get("relevant") or "").strip() for row in _read_csv(existing)):
            raise ValueError(f"{existing} already holds judgements: not overwriting a reviewer's work (build into a new folder, or move the filled sheets away first)")
    for r in reviewers:
        folder = out / "reviewers" / r
        shutil.rmtree(folder / "frames", ignore_errors=True)
        (folder / "frames").mkdir(parents=True, exist_ok=True)
        rng = random.Random(f"{seed}:{r}")
        rows: List[Dict[str, Any]] = []
        for qid in sorted(pool):
            q = qmap[qid]
            cands = list(pool[qid])
            rng.shuffle(cands)
            for c in cands:
                u = units[c["cand_id"]]
                frame_file = None
                if c["kind"] == "keyframe":
                    frame_file = f"frames/{q['lecture_id']}_t{int(round(u['start_timestamp'])):05d}s.jpg"
                    src = root / u["image_path"]
                    if not (folder / frame_file).exists():
                        shutil.copy(src, folder / frame_file)
                rows.append({"qid": qid, "lecture_id": q["lecture_id"], "question": q["question"], "cand_id": hashlib.sha256(f"{seed}:{r}:{c['cand_id']}".encode()).hexdigest()[:10],
                             "cand_type": DISPLAY.get(c["kind"], c["kind"]), "start_s": "" if c["start_s"] is None else round(c["start_s"], 1), "end_s": "" if c["end_s"] is None else round(c["end_s"], 1),
                             "content": _content(u, frame_file), "relevant": "", "notes": "", "_real": c["cand_id"]})
        key.setdefault("candidate_ids", {})[r] = {row["cand_id"]: row["_real"] for row in rows}
        with open(folder / "judgements.csv", "w", newline="") as handle:
            w = csv.DictWriter(handle, fieldnames=JUDGE_COLUMNS, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        with open(folder / "necessity.csv", "w", newline="") as handle:
            w = csv.DictWriter(handle, fieldnames=NECESSITY_COLUMNS)
            w.writeheader()
            for qid in sorted(pool):
                for s in SUBSETS:
                    w.writerow({"qid": qid, "question": qmap[qid]["question"], "gold_answer": qmap[qid].get("gold_answer", ""), "subset": s, "using_only": SUBSET_TEXT[s], "sufficient": "", "notes": ""})
        with open(folder / "answer_check.csv", "w", newline="") as handle:
            w = csv.DictWriter(handle, fieldnames=ANSWER_COLUMNS)
            w.writeheader()
            for qid in sorted(pool):
                w.writerow({"qid": qid, "question": qmap[qid]["question"], "gold_answer": qmap[qid].get("gold_answer", ""), "answer_correct": "", "answerable": "", "notes": ""})
        (folder / "INSTRUCTIONS.md").write_text(REVIEW_INSTRUCTIONS)
        sizes[r] = len(rows)
    (out / "_key").mkdir(parents=True, exist_ok=True)
    (out / "_key" / "pool_key.json").write_text(json.dumps(key, indent=1, sort_keys=True))
    return {"reviewers": list(reviewers), "judgement_rows_each": sizes, "key_sha256": hashlib.sha256((out / "_key" / "pool_key.json").read_bytes()).hexdigest()}


# ---------------------------------------------------------------------------
# aggregation
# ---------------------------------------------------------------------------

def _read_csv(path: Path) -> List[Dict[str, str]]:
    return list(csv.DictReader(open(path, newline="")))


def _yn(v: str) -> Optional[bool]:
    v = (v or "").strip().lower()
    return True if v in ("yes", "y", "true", "1") else False if v in ("no", "n", "false", "0") else None


def load_reviewer(folder: Path, key: Dict[str, Any], reviewer: str) -> Dict[str, Any]:
    """One reviewer's filled sheets, mapped back to real candidate ids (the problems found are returned, nothing is guessed)."""
    problems: List[str] = []
    mapping = key["candidate_ids"][reviewer]
    rel: Dict[Tuple[str, str], str] = {}
    for r in _read_csv(Path(folder) / "judgements.csv"):
        level = (r.get("relevant") or "").strip().lower()
        if level not in LEVELS:
            problems.append(f"{reviewer}: {r['qid']} {r['cand_id']}: relevant must be one of {LEVELS}, got {level!r}")
            continue
        rel[(r["qid"], mapping[r["cand_id"]])] = level
    nec: Dict[str, Dict[str, bool]] = {}
    for r in _read_csv(Path(folder) / "necessity.csv"):
        v = _yn(r.get("sufficient", ""))
        if v is None:
            problems.append(f"{reviewer}: {r['qid']} {r['subset']}: sufficient must be yes or no")
            continue
        nec.setdefault(r["qid"], {})[r["subset"]] = v
    ans: Dict[str, Dict[str, Optional[bool]]] = {}
    for r in _read_csv(Path(folder) / "answer_check.csv"):
        ans[r["qid"]] = {"answer_correct": _yn(r.get("answer_correct", "")), "answerable": _yn(r.get("answerable", ""))}
    return {"relevance": rel, "necessity": nec, "answers": ans, "problems": problems}


def merge_spans(spans: Sequence[Tuple[float, float]], gap_s: float = 0.0) -> List[Tuple[float, float]]:
    out: List[List[float]] = []
    for a, b in sorted(spans):
        if out and a - out[-1][1] <= gap_s:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def infer_class(minimal_sets: Sequence[str]) -> str:
    """A provisional class from what the reviewers found sufficient (the writer's own class, when given, wins): several modalities needed together -> X, the board -> V,
    the notes -> N, otherwise S.  Temporal (T), multi-lecture (M) and query-by-media (Q) questions need their own fields and are never inferred."""
    if any(len(m) > 1 for m in minimal_sets):
        return "X"
    if minimal_sets == ["V"]:
        return "V"
    if minimal_sets == ["N"]:
        return "N"
    return "S"


def aggregate(root: Path, out: Path, questions: Sequence[Dict[str, Any]], reviewers: Dict[str, str]) -> Dict[str, Any]:
    """``reviewers``: folder name (R1) -> the reviewer's id as it will appear in the labels (a name).  Needs both sheets of every reviewer."""
    root, out = Path(root), Path(out)
    key = json.loads((out / "_key" / "pool_key.json").read_text())
    loaded = {r: load_reviewer(out / "reviewers" / r, key, r) for r in reviewers}
    problems = [p for v in loaded.values() for p in v["problems"]]
    units = {u["item_id"]: u for l in {q["lecture_id"] for q in questions} for u in _units(root, l)}
    names = sorted(loaded)
    rel_pairs: List[Tuple[str, str]] = []
    by_source: Dict[str, List[Tuple[str, str]]] = {}
    controls = {"judged": 0, "relevant": 0}
    disputes: List[Dict[str, Any]] = []
    records: List[lb.Question] = []
    for q in questions:
        qid = q["qid"]
        cands = key["candidates"].get(qid, {})
        relevant_spans: List[Tuple[float, float]] = []
        kinds: set = set()
        for cand, sources in cands.items():
            levels = [loaded[r]["relevance"].get((qid, cand)) for r in names]
            if any(l is None for l in levels):
                continue
            if len(names) >= 2:
                rel_pairs.append((levels[0], levels[1]))
                for s in sources:
                    by_source.setdefault(s, []).append((levels[0], levels[1]))
            if sources == ["random_control"]:
                controls["judged"] += 1
                controls["relevant"] += sum(1 for l in levels if l == "yes") > 0
            if all(l == "yes" for l in levels):
                u = units[cand]
                kinds.add(u["kind"])
                relevant_spans += [(u["start_timestamp"], u.get("end_timestamp") or u["start_timestamp"] + 1.0)] if u["kind"] != "notes_section" else [tuple(s) for s in u.get("covered_spans", [])]
            elif len(set(levels)) > 1 and "yes" in levels:
                disputes.append({"qid": qid, "cand": cand, "levels": dict(zip(names, levels))})
        necessity = {reviewers[r]: loaded[r]["necessity"].get(qid, {}) for r in names}
        a_ok = [loaded[r]["answers"].get(qid, {}) for r in names]
        answerable = all(x.get("answerable") is True for x in a_ok) and all(x.get("answer_correct") is True for x in a_ok)
        moments = [lb.GoldMoment(q["lecture_id"], a, b) for a, b in merge_spans(relevant_spans, gap_s=15.0)]
        rep = lb.necessity_report(lb.Question(qid=qid, klass="X", question="", lecture_ids=[q["lecture_id"]], annotator=q.get("author", ""), necessity=necessity))
        minimal = rep["minimal_sets"]
        cons = rep.get("consensus", {})
        transcript_sufficient = bool(cons["T"]) if "T" in cons else None
        klass = q.get("class") or infer_class(minimal)
        required = sorted({lb.CODE_KINDS[c] for m in minimal for c in m if c in lb.CODE_KINDS}) or sorted(kinds)
        needed = sorted({c for m in minimal for c in m if c != "T"}) if transcript_sufficient is False else []
        modalities = [{"V": "board_image", "N": "notes"}[c] for c in needed if c in ("V", "N")]
        records.append(lb.Question(qid=qid, klass=klass if answerable else "U", question=q["question"], lecture_ids=[q["lecture_id"]], gold_answer=q.get("gold_answer", "") if answerable else "",
                                   gold_moments=moments if answerable else [], required_kinds=required if answerable else [], answerable=answerable, annotator=q.get("author", ""),
                                   blind_to_system=True, transcript_sufficient=transcript_sufficient, necessary_modalities=modalities,
                                   origin=q.get("origin", ""), source=q.get("source", ""),
                                   written_before_modality_inspection=q.get("written_before_modality_inspection") if q.get("origin") == "naturalistic" else None, necessity=necessity))
    kappa = lambda pairs: cohen_kappa([a for a, _ in pairs], [b for _, b in pairs]) if pairs else None
    report = {"questions": len(records), "reviewers": reviewers, "problems": problems,
              "relevance_agreement": {"pairs": len(rel_pairs), "agreement": round(sum(a == b for a, b in rel_pairs) / len(rel_pairs), 3) if rel_pairs else None, "kappa": kappa(rel_pairs),
                                      "by_source": {s: {"pairs": len(v), "agreement": round(sum(a == b for a, b in v) / len(v), 3)} for s, v in sorted(by_source.items())}},
              "random_control_false_positive_rate": round(controls["relevant"] / controls["judged"], 3) if controls["judged"] else None,
              "necessity_agreement": lb.necessity_agreement(records), "relevance_disputes_to_adjudicate": disputes,
              "pool_caveat": "evidence outside the pool is presumed not relevant: add the retrieval arms' top results (--extra) and judge only the new ones",
              "strata": {s: sum(lb.stratum(r) == s for r in records) for s in lb.STRATA}, "label_problems": lb.validate_set(records)}
    (out / "questions.reviewed.jsonl").write_text("\n".join(json.dumps(r.to_dict(), sort_keys=True) for r in sorted(records, key=lambda x: x.qid)))
    (out / "retrieval_labels_report.json").write_text(json.dumps(report, indent=1, sort_keys=True))
    return report


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["slots", "pool", "aggregate"])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--questions", type=Path, help="questions_in.jsonl (pool, aggregate)")
    ap.add_argument("--extra", type=Path, help="pool: {qid: [item ids]} from retrieval arms, to be judged in a later round")
    ap.add_argument("--reviewers", nargs="*", default=["R1:R1", "R2:R2"], help="folder:id pairs (aggregate)")
    a = ap.parse_args(argv)
    if a.command == "slots":
        print(json.dumps(write_slots(a.root, a.out), indent=1))
        return 0
    questions = [json.loads(l) for l in Path(a.questions).read_text().splitlines() if l.strip()]
    if a.command == "pool":
        extra = json.loads(Path(a.extra).read_text()) if a.extra else None
        pool, stats = build_pool(a.root, questions, extra)
        res = write_reviewer_sheets(a.root, a.out, questions, pool)
        print(json.dumps({**stats, **res}, indent=1))
        return 0
    reviewers = dict(x.split(":", 1) for x in a.reviewers)
    rep = aggregate(a.root, a.out, questions, reviewers)
    print(json.dumps({k: rep[k] for k in ("questions", "problems", "relevance_agreement", "random_control_false_positive_rate", "strata", "label_problems")}, indent=1))
    return 0 if not rep["problems"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
