"""What E1's vectors say about cross-modal retrieval, computed offline with numpy (no Qdrant, no server).

Weak labels come from the alignment: a notes section has *covered spans* on the lecture clock; a keyframe is *relevant* to a section when its time falls
inside a span, a transcript window when it overlaps one.  They are only as good as the alignment (unvalidated until the annotated set exists), so
every number here is a **lower bound on usefulness, not a retrieval accuracy**.

For each query (the title of a notes section; the first line of that section that looks like something written on a board):

* **text -> image**: rank the lecture's keyframes by cosine; **precision@10** (the share of the top 10 inside the section's spans) against the random
  expectation (the share of the lecture's frames that are relevant), hit@10 and MRR;
* **text -> text**: the same over transcript windows (the ceiling: same modality);
* **query -> notes**: does the right notes section rank first among the lecture's sections (a board-text query is the informative case);
* **image -> notes**: for each frame inside a section's spans, does the right section rank first among the lecture's sections.

**Distinct moments, not frames.**  A section spans many frames and neighbouring frames of one board look alike, so ten frames from one minute are one finding, not ten.
The primary numbers are therefore over **distinct lecture moments** (``metrics.distinct_moments``): precision@3, recall@5 and hit@3 of the moments the ranking
produces, against the section's covered spans (merged into gold moments), with their **random baselines** (the same measure on random rankings of the same frames, seeded);
next to them the **duplicate-frame rate** of the top ten (the share that repeats a moment already represented: temporal; and visual: a near-identical picture by dHash,
Hamming <= 4) and the **temporal IoU** of the top moments against the section's spans.  The frame-level precision@10 stays as a secondary view; it is never the only metric.

Pre-registered reading (``OMNI_E1_REQUEST.md`` §5, revised before any vector existed): text -> image is **usable** when mean **moment precision@3** is at least
``max(0.30, 3 x random)``, **weak** between ``1.5 x random`` and that, otherwise **not usable as is** (and the design turns to OCR text on frames before any
further visual work).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):      # these tools run on a shared host: no numpy thread storm (set before numpy is imported)
    os.environ.setdefault(_var, os.environ.get("MMR_CV_THREADS", "2"))

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.lecturebench import metrics as mt  # noqa: E402
from bench.lecturebench.labels import GoldMoment  # noqa: E402

K = 10
RANKED_DEPTH = 60
RANDOM_TRIALS = 100
RANDOM_DEPTH = 40
DHASH_NEAR = 4
USABLE_MIN_PRECISION = 0.30
USABLE_LIFT = 3.0
WEAK_LIFT = 1.5


def random_hit_at_k(n: int, r: int, k: int) -> float:
    """Probability that at least one of ``r`` relevant items is among ``k`` drawn at random from ``n``."""
    if r <= 0:
        return 0.0
    k = min(k, n)
    if n - r < k:
        return 1.0
    return 1.0 - math.comb(n - r, k) / math.comb(n, k)


def random_mrr(n: int, r: int) -> float:
    """Expected reciprocal rank of the first relevant item under a random ranking."""
    if r <= 0 or n <= 0:
        return 0.0
    total = 0.0
    denom = math.comb(n, r)
    for rank in range(1, n - r + 2):
        total += (1.0 / rank) * math.comb(n - rank, r - 1) / denom
    return total


def _unit(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=-1, keepdims=True)
    return m / np.where(n == 0, 1.0, n)


def load_vectors(out: Path) -> Dict[str, Dict[str, Any]]:
    res = {}
    for group in ("text", "image", "query"):
        f = Path(out) / f"vectors_{group}.npz"
        if f.exists():
            z = np.load(f, allow_pickle=False)
            res[group] = {"ids": z["ids"].tolist(), "lecture": z["lecture"].tolist(), "vectors": _unit(z["vectors"].astype(np.float64))}
    return res


def load_units(root: Path) -> Dict[str, Dict[str, Any]]:
    units = {}
    for f in sorted((Path(root) / "_derived").glob("*/units.jsonl")):
        for line in f.read_text().splitlines():
            if line.strip():
                u = json.loads(line)
                units[u["item_id"]] = u
    return units


def _in_spans(t0: float, t1: float, spans: Sequence[Sequence[float]], whole: bool = False) -> bool:
    return any((s[0] <= t0 < s[1]) if whole else (t0 < s[1] and t1 > s[0]) for s in spans)        # half-open: a frame at a span's end belongs to the next one


def gold_from_spans(lecture: str, spans: Sequence[Sequence[float]], gap_s: float = mt.DISTINCT_GAP_S) -> List[GoldMoment]:
    """A section's covered spans as gold moments: spans closer than ``gap_s`` are one moment (the same rule that merges retrieved hits)."""
    merged: List[List[float]] = []
    for a, b in sorted((float(x[0]), float(x[1])) for x in spans):
        if merged and a - merged[-1][1] <= gap_s:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return [GoldMoment(lecture, a, b) for a, b in merged]


def hamming_hex(a: str, b: str) -> int:
    return bin(int(a, 16) ^ int(b, 16)).count("1")


def visual_duplicate_rate(hashes: Sequence[Optional[str]], near: int = DHASH_NEAR) -> Optional[float]:
    """Of the frames in a ranked list (best first), the share that is a near-identical picture (dHash within ``near`` bits) of a frame ranked above it."""
    known = [h for h in hashes if h]
    if not known:
        return None
    dup = sum(1 for i, h in enumerate(known) if any(hamming_hex(h, g) <= near for g in known[:i]))
    return dup / len(known)


def random_moment_baseline(hits: Sequence[mt.Hit], gold: Sequence[GoldMoment], rng: np.random.RandomState, trials: int = RANDOM_TRIALS, depth: int = RANDOM_DEPTH) -> Dict[str, float]:
    """The moment metrics a random ranking of the same units would get (mean over ``trials`` seeded shuffles, looking at the first ``depth``)."""
    acc: Dict[str, List[float]] = {"precision@3": [], "recall@5": [], "hit@3": []}
    n = len(hits)
    for _ in range(trials):
        order = rng.permutation(n)[:depth]
        r = mt.moment_metrics([hits[i] for i in order], gold, ks=(3, 5))
        acc["precision@3"].append(r["precision@3"])
        acc["recall@5"].append(r["recall@5"])
        acc["hit@3"].append(float(r["hit@3"]))
    return {k: float(np.mean(v)) for k, v in acc.items()}


def analyse(root: Path, out: Path) -> Dict[str, Any]:
    vec = load_vectors(out)
    units = load_units(root)
    if not {"text", "image", "query"} <= set(vec):
        raise ValueError("vectors_text / vectors_image / vectors_query are required")
    index = {g: {i: n for n, i in enumerate(v["ids"])} for g, v in vec.items()}
    lectures = sorted({u["lecture_id"] for u in units.values()})
    per_query: List[Dict[str, Any]] = []
    image_to_notes: List[Dict[str, Any]] = []
    rng = np.random.RandomState(20261029)
    for lec in lectures:
        frames = [i for i in vec["image"]["ids"] if units[i]["lecture_id"] == lec]
        windows = [i for i in vec["text"]["ids"] if units[i]["lecture_id"] == lec and units[i]["kind"] == "transcript_window"]
        notes = [i for i in vec["text"]["ids"] if units[i]["lecture_id"] == lec and units[i]["kind"] == "notes_section"]
        if not frames or not notes:
            continue
        F = vec["image"]["vectors"][[index["image"][i] for i in frames]]
        Wm = vec["text"]["vectors"][[index["text"][i] for i in windows]] if windows else np.zeros((0, F.shape[1]))
        Nm = vec["text"]["vectors"][[index["text"][i] for i in notes]]
        frame_hits = [mt.Hit(i, "keyframe", lec, units[i]["start_timestamp"], units[i].get("end_timestamp", units[i]["start_timestamp"] + 1.0)) for i in frames]
        window_hits = [mt.Hit(i, "transcript_window", lec, units[i]["start_timestamp"], units[i]["end_timestamp"]) for i in windows]
        frame_hash = [(units[i].get("provenance") or {}).get("dhash") for i in frames]
        for qid in (i for i in vec["query"]["ids"] if units.get(i.split(":", 2)[2], {}).get("lecture_id") == lec):
            _, qkind, nid = qid.split(":", 2)
            spans = units[nid].get("covered_spans") or []
            if not spans:
                continue
            q = vec["query"]["vectors"][index["query"][qid]]
            rel_f = np.array([_in_spans(units[i]["start_timestamp"], units[i]["start_timestamp"], spans, whole=True) for i in frames])
            rel_w = np.array([_in_spans(units[i]["start_timestamp"], units[i]["end_timestamp"], spans) for i in windows]) if windows else np.zeros(0, bool)
            row: Dict[str, Any] = {"query": qid, "qkind": qkind, "lecture_id": lec, "notes_id": nid}
            gold = gold_from_spans(lec, spans)
            for name, M, rel, pool in (("text_to_image", F, rel_f, frame_hits), ("text_to_text", Wm, rel_w, window_hits)):
                if rel.sum() == 0 or len(rel) == 0:
                    continue
                order = np.argsort(-(M @ q))
                top = rel[order][:K]
                first = int(np.argmax(rel[order])) + 1 if rel.any() else None
                n, r = len(rel), int(rel.sum())
                ranked = [pool[j] for j in order[:RANKED_DEPTH]]
                moments = mt.moment_metrics(ranked, gold)
                baseline = random_moment_baseline(pool, gold, rng)
                row[name] = {"precision@10": float(top.mean()), "hit@10": bool(top.any()), "mrr": 1.0 / first if first else 0.0, "n": n, "relevant": r,
                             "random_precision@10": r / n, "random_hit@10": random_hit_at_k(n, r, K), "random_mrr": random_mrr(n, r),
                             "moment": {**{k: moments[k] for k in ("precision@1", "precision@3", "precision@5", "recall@3", "recall@5", "hit@3", "duplicate_rate@10", "top1_moment_iou", "set_iou@3")},
                                        "gold_moments": len(gold), "random": baseline,
                                        "visual_duplicate_rate@10": visual_duplicate_rate([frame_hash[j] for j in order[:K]]) if name == "text_to_image" else None}}
            order = np.argsort(-(Nm @ q))
            row["query_to_notes"] = {"rank_of_right_section": int([notes[j] for j in order].index(nid)) + 1, "n_sections": len(notes), "random_top1": 1.0 / len(notes)}
            per_query.append(row)
        for nid in notes:
            spans = units[nid].get("covered_spans") or []
            for i in frames:
                if _in_spans(units[i]["start_timestamp"], units[i]["start_timestamp"], spans, whole=True):
                    order = np.argsort(-(Nm @ vec["image"]["vectors"][index["image"][i]]))
                    image_to_notes.append({"frame": i, "lecture_id": lec, "rank_of_right_section": int([notes[j] for j in order].index(nid)) + 1, "n_sections": len(notes)})
    return summarise(per_query, image_to_notes)


def _mean(v: Sequence[float]) -> Optional[float]:
    return round(float(np.mean(v)), 4) if len(v) else None


def summarise(per_query: Sequence[Dict[str, Any]], image_to_notes: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    rep: Dict[str, Any] = {"weak_label_caveat": "labels come from the unvalidated alignment: these are lower bounds on usefulness, not retrieval accuracies", "queries": len(per_query)}
    for name in ("text_to_image", "text_to_text"):
        rows = [q[name] for q in per_query if name in q]
        by_kind = {}
        for kind in sorted({q["qkind"] for q in per_query}):
            sub = [q[name] for q in per_query if q["qkind"] == kind and name in q]
            if sub:
                by_kind[kind] = {"n": len(sub), "precision@10": _mean([s["precision@10"] for s in sub]), "random_precision@10": _mean([s["random_precision@10"] for s in sub])}
        mom = [r["moment"] for r in rows]
        rep[name] = {"n": len(rows), "moment": {
            "primary": "distinct lecture moments: the frames' near-duplicates are one finding",
            "precision@3": _mean([m["precision@3"] for m in mom]), "random_precision@3": _mean([m["random"]["precision@3"] for m in mom]),
            "recall@5": _mean([m["recall@5"] for m in mom]), "random_recall@5": _mean([m["random"]["recall@5"] for m in mom]),
            "hit@3": _mean([float(m["hit@3"]) for m in mom]), "random_hit@3": _mean([m["random"]["hit@3"] for m in mom]),
            "precision@1": _mean([m["precision@1"] for m in mom]), "recall@3": _mean([m["recall@3"] for m in mom]),
            "duplicate_rate@10": _mean([m["duplicate_rate@10"] for m in mom if m["duplicate_rate@10"] is not None]),
            "visual_duplicate_rate@10": _mean([m["visual_duplicate_rate@10"] for m in mom if m.get("visual_duplicate_rate@10") is not None]),
            "top1_moment_iou": _mean([m["top1_moment_iou"] for m in mom]), "set_iou@3": _mean([m["set_iou@3"] for m in mom]), "mean_gold_moments": _mean([m["gold_moments"] for m in mom])},
                     "frame_or_window_level (secondary)": True,
                     "precision@10": _mean([r["precision@10"] for r in rows]), "random_precision@10": _mean([r["random_precision@10"] for r in rows]),
                     "hit@10": _mean([float(r["hit@10"]) for r in rows]), "random_hit@10": _mean([r["random_hit@10"] for r in rows]),
                     "mrr": _mean([r["mrr"] for r in rows]), "random_mrr": _mean([r["random_mrr"] for r in rows]), "by_query_kind": by_kind,
                     "by_lecture": {lec: {"n": len(sub), "precision@10": _mean([s[name]["precision@10"] for s in sub]), "random_precision@10": _mean([s[name]["random_precision@10"] for s in sub])}
                                    for lec in sorted({q["lecture_id"] for q in per_query}) for sub in [[q for q in per_query if q["lecture_id"] == lec and name in q]] if sub}}
        p, rnd = rep[name]["precision@10"], rep[name]["random_precision@10"]
        rep[name]["lift_over_random"] = round(p / rnd, 2) if p is not None and rnd else None
        mp, mr = rep[name]["moment"]["precision@3"], rep[name]["moment"]["random_precision@3"]
        rep[name]["moment"]["lift_over_random"] = round(mp / mr, 2) if mp is not None and mr else None
    ti = rep["text_to_image"]
    mp, mr = ti["moment"]["precision@3"], ti["moment"]["random_precision@3"]
    if mp is None:
        verdict = "no data"
    elif mp >= max(USABLE_MIN_PRECISION, USABLE_LIFT * (mr or 0.0)):
        verdict = "usable"
    elif ti["moment"]["lift_over_random"] is not None and ti["moment"]["lift_over_random"] >= WEAK_LIFT:
        verdict = "weak"
    else:
        verdict = "not usable as is"
    rep["verdict_text_to_image"] = {"verdict": verdict, "metric": "distinct-moment precision@3",
                                    "rule": f"usable: moment precision@3 >= max({USABLE_MIN_PRECISION}, {USABLE_LIFT} x random); weak: lift >= {WEAK_LIFT}; else not usable as is",
                                    "frame_level_precision@10_for_reference": ti["precision@10"], "frame_level_lift": ti["lift_over_random"],
                                    "duplicate_rate@10": ti["moment"]["duplicate_rate@10"], "visual_duplicate_rate@10": ti["moment"]["visual_duplicate_rate@10"]}
    qn = [q["query_to_notes"] for q in per_query]
    rep["query_to_notes"] = {"n": len(qn), "top1": _mean([float(q["rank_of_right_section"] == 1) for q in qn]), "random_top1": _mean([q["random_top1"] for q in qn]),
                             "by_query_kind": {k: _mean([float(q["query_to_notes"]["rank_of_right_section"] == 1) for q in per_query if q["qkind"] == k]) for k in sorted({q["qkind"] for q in per_query})}}
    rep["image_to_notes"] = {"n": len(image_to_notes), "top1": _mean([float(r["rank_of_right_section"] == 1) for r in image_to_notes]),
                             "top3": _mean([float(r["rank_of_right_section"] <= 3) for r in image_to_notes]),
                             "random_top1": _mean([1.0 / r["n_sections"] for r in image_to_notes])}
    return rep


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="the E1 output folder (vectors_*.npz)")
    a = ap.parse_args(argv)
    rep = analyse(a.root, a.out)
    (a.out / "e1_analysis.json").write_text(json.dumps(rep, indent=1, sort_keys=True))
    print(json.dumps(rep, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
