"""LectureBench question labels: schema, validators, split by lecture, overlap subset, agreement, frozen hash (SDD 13.2, decision D8).

One JSON object per line.  Per question: class, question text, gold answer, gold **moments** (lecture, t0, t1), gold **required evidence
kinds**, gold notes section, answerability, difficulty and the annotator id.  Answers are written without seeing system output
(``blind_to_system`` must be true).  The split is **by lecture** and fixed before any tuning; a question spanning lectures goes to the
test split if any of its lectures is there.  Two independent annotators label an overlapping subset (>= 25% of the questions and >= 30,
stratified by class and lecture); the agreement report (Cohen's kappa on answerability and class, IoU of the gold spans, Jaccard of the
required kinds) is computed from the two files.  ``freeze`` writes the hashes that a run must quote.
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.review_labels import cohen_kappa  # noqa: E402

SCHEMA_VERSION = 1
CLASSES = ("S", "V", "N", "X", "T", "M", "Q", "U")
KINDS = ("transcript_window", "keyframe", "notes_section", "slide_page", "doc_passage", "image_asset")
DIFFICULTY = ("easy", "medium", "hard")
QUERY_MEDIA = ("image", "audio", "video")
NECESSARY_MODALITIES = ("board_image", "notes", "slide", "audio_nonspeech", "speaker_voice", "video_motion", "query_media")
ORIGINS = ("naturalistic", "constructed")
EVIDENCE_CODES = "TNVA"                        # transcript (speech), notes, board frames / slides, non-speech audio
CODE_KINDS = {"T": "transcript_window", "N": "notes_section", "V": "keyframe", "A": "audio_event"}
MIN_NECESSITY_REVIEWERS = 2
STRATA = ("multimodal_necessary", "naturalistic", "single_modality", "constructed_unverified", "unassigned", "unanswerable")
# a question's required kinds must contain one of these sets
REQUIRED_ANY_OF: Dict[str, Tuple[Tuple[str, ...], ...]] = {
    "S": (("transcript_window",),), "V": (("keyframe",), ("slide_page",)), "N": (("notes_section",),),
    "X": (("transcript_window", "keyframe"), ("transcript_window", "slide_page"), ("transcript_window", "notes_section")),
    "T": (("transcript_window",),), "M": (("transcript_window",), ("notes_section",)), "Q": (("transcript_window",), ("notes_section",), ("keyframe",)), "U": (),
}


@dataclass
class GoldMoment:
    lecture_id: str
    t0: float
    t1: float


@dataclass
class Question:
    qid: str
    klass: str
    question: str
    lecture_ids: List[str]
    gold_answer: str = ""
    gold_moments: List[GoldMoment] = field(default_factory=list)
    required_kinds: List[str] = field(default_factory=list)
    gold_notes_section: Optional[str] = None
    answerable: bool = True
    difficulty: str = "medium"
    annotator: str = ""
    blind_to_system: bool = False
    transcript_sufficient: Optional[bool] = None  # the annotator's judgement: could the question be answered correctly from the speech transcript alone?
    necessary_modalities: List[str] = field(default_factory=list)   # what the answer actually needs beyond the transcript: board image, notes, audio (tone, a sound), video motion
    origin: str = ""                             # naturalistic | constructed (see the module docstring)
    source: str = ""                             # naturalistic: where the question came from (a learner prompt, a problem set, ...); constructed: who or what designed it
    written_before_modality_inspection: Optional[bool] = None   # naturalistic only: the author did not pick the question because of a modality
    necessity: Dict[str, Dict[str, bool]] = field(default_factory=dict)  # reviewer id -> {"T": answerable from the transcript alone?, "N": ..., "V": ..., "TN": ..., "TNV": ...}
    query_media: Optional[str] = None            # class Q: image | audio | video
    query_media_path: Optional[str] = None
    split: Optional[str] = None
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["schema"] = SCHEMA_VERSION
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Question":
        d = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        d["gold_moments"] = [GoldMoment(**m) if isinstance(m, dict) else m for m in d.get("gold_moments", [])]
        return cls(**d)


def canonical(subset: str) -> str:
    """The evidence subset ``"VT"`` written in the fixed order ``"TV"``."""
    return "".join(c for c in EVIDENCE_CODES if c in set(subset))


def necessity_report(q: Question, min_reviewers: int = MIN_NECESSITY_REVIEWERS, codes: str = "TNV") -> Dict[str, Any]:
    """What the independent reviewers (everyone but the author) found about the question.

    ``verified``: at least ``min_reviewers`` reviewers judged every single modality and the whole set, they agree on all of them, no single modality suffices and the whole
    set does.  ``minimal_sets``: the smallest subsets all of which reviewers call sufficient (e.g. ``["TV"]``: the transcript and the board together, neither alone).
    ``disputed``: subsets on which reviewers disagree (a disputed question is not verified)."""
    reviewers = {r: {canonical(k): bool(v) for k, v in j.items()} for r, j in q.necessity.items() if r and r != q.annotator}
    singles = [c for c in codes]
    full = canonical(codes)
    out: Dict[str, Any] = {"reviewers": len(reviewers), "verified": False, "status": "unverified", "minimal_sets": [], "disputed": [], "consensus": {}, "reason": ""}
    if len(reviewers) < min_reviewers:
        out["reason"] = f"{len(reviewers)} independent reviewer(s), {min_reviewers} needed"
        return out
    required = singles + [full]
    missing = sorted({k for j in reviewers.values() for k in required if k not in j})
    if missing:
        out["reason"] = f"every reviewer must judge {required}; missing {missing}"
        return out
    keys = sorted({k for j in reviewers.values() for k in j}, key=lambda k: (len(k), k))
    consensus: Dict[str, bool] = {}
    for k in keys:
        vals = {j[k] for j in reviewers.values() if k in j}
        if len(vals) > 1:
            out["disputed"].append(k)
        else:
            consensus[k] = vals.pop()
    out["consensus"] = consensus
    suff = [k for k, v in consensus.items() if v]
    out["minimal_sets"] = [k for k in suff if not any(set(o) < set(k) for o in suff)]
    if out["disputed"]:
        out["status"] = "disputed"
        out["reason"] = f"reviewers disagree on {out['disputed']}"
        return out
    if any(consensus.get(c) for c in singles):
        out["status"] = "single_modality"
        out["reason"] = "a single modality suffices: " + ", ".join(c for c in singles if consensus.get(c))
        return out
    if not consensus.get(full):
        out["status"] = "insufficient"
        out["reason"] = "reviewers agree that even all the modalities together do not answer it"
        return out
    out["verified"] = True
    out["status"] = "verified_multimodal"
    return out


def stratum(q: Question) -> str:
    """Which part of the evaluation the question belongs to (the strata never mix in the primary comparison)."""
    if q.klass == "U" or not q.answerable:
        return "unanswerable"
    if q.origin == "naturalistic":
        return "naturalistic"
    if q.origin == "constructed":
        status = necessity_report(q)["status"]
        return {"verified_multimodal": "multimodal_necessary", "single_modality": "single_modality"}.get(status, "constructed_unverified")
    return "unassigned"


def validate(q: Question, durations: Optional[Dict[str, float]] = None) -> List[str]:
    p: List[str] = []
    w = q.qid or "<no qid>"
    if not q.qid:
        p.append("qid is required")
    if q.klass not in CLASSES:
        p.append(f"{w}: class must be one of {CLASSES}")
        return p
    if not q.question.strip():
        p.append(f"{w}: empty question")
    if not q.annotator.strip():
        p.append(f"{w}: annotator id is required")
    if not q.blind_to_system:
        p.append(f"{w}: the answer must be written without seeing system output (blind_to_system)")
    if q.difficulty not in DIFFICULTY:
        p.append(f"{w}: difficulty must be one of {DIFFICULTY}")
    if not q.lecture_ids:
        p.append(f"{w}: lecture_ids is required")
    for k in q.required_kinds:
        if k not in KINDS:
            p.append(f"{w}: unknown evidence kind {k!r}")
    for m in q.gold_moments:
        if m.lecture_id not in q.lecture_ids:
            p.append(f"{w}: gold moment in {m.lecture_id}, not among the question's lectures")
        if not (0 <= m.t0 < m.t1):
            p.append(f"{w}: gold moment needs 0 <= t0 < t1")
        if durations and m.lecture_id in durations and m.t1 > durations[m.lecture_id] + 1.0:
            p.append(f"{w}: gold moment ends after the lecture ({m.t1} > {durations[m.lecture_id]})")
    if q.klass == "U":
        if q.answerable:
            p.append(f"{w}: class U is unanswerable")
        if q.gold_moments or q.required_kinds:
            p.append(f"{w}: an unanswerable question has no gold moments or required kinds")
        return p
    if not q.answerable:
        p.append(f"{w}: only class U is unanswerable")
    if not q.gold_answer.strip():
        p.append(f"{w}: gold answer is required")
    if not q.gold_moments:
        p.append(f"{w}: at least one gold moment is required")
    options = REQUIRED_ANY_OF[q.klass]
    if options and not any(set(o) <= set(q.required_kinds) for o in options):
        p.append(f"{w}: class {q.klass} needs required_kinds containing one of {[list(o) for o in options]}")
    if q.klass == "T" and len(q.gold_moments) < 2:
        p.append(f"{w}: a temporal question needs at least two gold moments (the order is the answer)")
    if q.klass == "M" and len({m.lecture_id for m in q.gold_moments}) < 2:
        p.append(f"{w}: a multi-lecture question needs gold moments in at least two lectures")
    if q.origin not in ORIGINS:
        p.append(f"{w}: origin must be one of {ORIGINS} (a naturalistic question is not chosen for a modality; a constructed one is designed to need several)")
    elif not q.source.strip():
        p.append(f"{w}: source is required (where a naturalistic question came from, or who designed a constructed one)")
    elif q.origin == "naturalistic" and q.written_before_modality_inspection is not True:
        p.append(f"{w}: a naturalistic question is written without choosing a modality; if it was chosen for one, its origin is constructed")
    for reviewer, judged in q.necessity.items():
        if reviewer == q.annotator:
            p.append(f"{w}: necessity judged by its own author ({reviewer}): reviewers must be independent of the author")
        for k, v in judged.items():
            if not k or any(c not in EVIDENCE_CODES for c in k) or not isinstance(v, bool):
                p.append(f"{w}: necessity entry {k!r} for {reviewer} must be a subset of {EVIDENCE_CODES} with a true/false value")
    if q.klass == "Q" and (q.query_media not in QUERY_MEDIA or not q.query_media_path):
        p.append(f"{w}: a query-by-media question needs query_media ({QUERY_MEDIA}) and its path")
    if q.klass != "Q" and q.query_media:
        p.append(f"{w}: only class Q carries query media")
    # the guard against collapsing into transcript search: every answerable question says whether speech alone would do, and the classes that exist to
    # test the other modalities must not be answerable from speech
    if q.transcript_sufficient is None:
        p.append(f"{w}: transcript_sufficient must be judged (true or false) for an answerable question")
    elif q.klass in ("V", "X", "Q") and q.transcript_sufficient:
        p.append(f"{w}: class {q.klass} is not a cross-modal question if the transcript alone answers it (relabel it S, or rewrite it)")
    elif q.klass == "S" and q.transcript_sufficient is False:
        p.append(f"{w}: an S question is answered from speech: transcript_sufficient must be true")
    if q.transcript_sufficient is False and not q.necessary_modalities:
        p.append(f"{w}: name the necessary_modalities when the transcript is not sufficient")
    for m in q.necessary_modalities:
        if m not in NECESSARY_MODALITIES:
            p.append(f"{w}: unknown necessary modality {m!r}")
    return p


def validate_set(questions: Sequence[Question], durations: Optional[Dict[str, float]] = None) -> List[str]:
    problems: List[str] = []
    seen: set = set()
    for q in questions:
        if q.qid in seen:
            problems.append(f"{q.qid}: duplicate qid")
        seen.add(q.qid)
        problems.extend(validate(q, durations))
    return problems


def assign_split(lecture_ids: Sequence[str], dev_fraction: float = 0.6, seed: int = 20240601) -> Dict[str, str]:
    """Deterministic dev/test split of the lectures (before any tuning).  At least one lecture on each side when there are two or more."""
    ids = sorted(set(lecture_ids))
    order = sorted(ids, key=lambda l: hashlib.sha256(f"{seed}:{l}".encode()).hexdigest())
    n_dev = max(1, min(len(ids) - 1, round(dev_fraction * len(ids)))) if len(ids) > 1 else len(ids)
    return {l: ("dev" if i < n_dev else "test") for i, l in enumerate(order)}


def apply_split(questions: Sequence[Question], lecture_split: Dict[str, str]) -> None:
    for q in questions:
        sides = {lecture_split[l] for l in q.lecture_ids}
        q.split = "test" if "test" in sides else "dev"       # a question touching a test lecture never leaks into dev


def overlap_subset(questions: Sequence[Question], fraction: float = 0.25, minimum: int = 30, seed: int = 7) -> List[str]:
    """Question ids for the second annotator: at least ``fraction`` and ``minimum`` of the set, stratified by (class, first lecture)."""
    target = min(len(questions), max(minimum, -(-int(fraction * 1000 * len(questions)) // 1000)))
    strata: Dict[Tuple[str, str], List[Question]] = {}
    for q in sorted(questions, key=lambda x: x.qid):
        strata.setdefault((q.klass, q.lecture_ids[0]), []).append(q)
    rng = random.Random(seed)
    for lst in strata.values():
        rng.shuffle(lst)
    chosen: List[str] = []
    keys = sorted(strata)
    while len(chosen) < target and any(strata[k] for k in keys):          # round-robin over strata so every class and lecture is represented
        for k in keys:
            if strata[k] and len(chosen) < target:
                chosen.append(strata[k].pop().qid)
    return sorted(chosen)


def moment_iou(a: Sequence[GoldMoment], b: Sequence[GoldMoment]) -> float:
    """IoU of two annotators' gold spans: intersection / union of the time covered, per lecture, summed."""
    inter = union = 0.0
    for lecture in {m.lecture_id for m in a} | {m.lecture_id for m in b}:
        def merged(ms):
            out: List[List[float]] = []
            for s, e in sorted((m.t0, m.t1) for m in ms if m.lecture_id == lecture):
                if out and s <= out[-1][1]:
                    out[-1][1] = max(out[-1][1], e)
                else:
                    out.append([s, e])
            return out
        ma, mb = merged(a), merged(b)
        la, lb = sum(e - s for s, e in ma), sum(e - s for s, e in mb)
        i = sum(max(0.0, min(e1, e2) - max(s1, s2)) for s1, e1 in ma for s2, e2 in mb)
        inter += i
        union += la + lb - i
    return inter / union if union else 1.0


def agreement(a: Sequence[Question], b: Sequence[Question]) -> Dict[str, Any]:
    """Two independent annotations of the same questions: kappa on answerability and class, IoU of gold spans, Jaccard of required kinds."""
    bm = {q.qid: q for q in b}
    pairs = [(q, bm[q.qid]) for q in a if q.qid in bm]
    ya = [str(x.answerable) for x, _ in pairs]
    yb = [str(y.answerable) for _, y in pairs]
    ca = [x.klass for x, _ in pairs]
    cb = [y.klass for _, y in pairs]
    both = [(x, y) for x, y in pairs if x.answerable and y.answerable]
    ious = [moment_iou(x.gold_moments, y.gold_moments) for x, y in both]
    jac = [len(set(x.required_kinds) & set(y.required_kinds)) / max(1, len(set(x.required_kinds) | set(y.required_kinds))) for x, y in both]
    mean = lambda v: round(sum(v) / len(v), 4) if v else None
    ta = [str(x.transcript_sufficient) for x, y in both]
    tb = [str(y.transcript_sufficient) for x, y in both]
    return {"questions_compared": len(pairs), "transcript_sufficient_kappa": cohen_kappa(ta, tb), "answerability_kappa": cohen_kappa(ya, yb), "answerability_agreement": mean([float(p == q) for p, q in zip(ya, yb)]),
            "class_kappa": cohen_kappa(ca, cb), "class_agreement": mean([float(p == q) for p, q in zip(ca, cb)]), "moment_iou_mean": mean(ious),
            "moment_iou_below_half": [x.qid for (x, _), i in zip(both, ious) if i < 0.5], "required_kinds_jaccard_mean": mean(jac),
            "disagreements": sorted(x.qid for x, y in pairs if x.answerable != y.answerable or x.klass != y.klass)}


def necessity_agreement(questions: Sequence[Question]) -> Dict[str, Any]:
    """How well the independent reviewers agree on what each subset of the evidence can answer: per subset, the share of questions where two reviewers (the first two, in
    name order) gave the same judgement and Cohen's kappa; and the share of questions on which they agree on every subset.  This is the floor under any 'multimodal-necessary' claim."""
    per: Dict[str, List[Tuple[str, str]]] = {}
    whole: List[bool] = []
    for q in questions:
        rev = sorted(r for r in q.necessity if r != q.annotator)
        if len(rev) < 2:
            continue
        a, b = ({canonical(k): bool(v) for k, v in q.necessity[r].items()} for r in rev[:2])
        common = sorted(set(a) & set(b), key=lambda k: (len(k), k))
        for k in common:
            per.setdefault(k, []).append((str(a[k]), str(b[k])))
        whole.append(all(a[k] == b[k] for k in common) if common else False)
    out = {k: {"n": len(v), "agreement": round(sum(x == y for x, y in v) / len(v), 3), "kappa": cohen_kappa([x for x, _ in v], [y for _, y in v])} for k, v in sorted(per.items(), key=lambda kv: (len(kv[0]), kv[0]))}
    return {"questions": len(whole), "agree_on_every_subset": round(sum(whole) / len(whole), 3) if whole else None, "by_subset": out}


def design_check(questions: Sequence[Question], second: Sequence[Question] = (), target: int = 150, min_multimodal: int = 40, min_naturalistic: int = 40) -> Dict[str, Any]:
    """Progress against the D8 design: size, unanswerable share, class and lecture coverage, overlap share, and the two strata of the evaluation.

    ``primary_gate_ready``: enough verified multimodal-necessary questions to make the primary comparison meaningful, and enough naturalistic ones for the regression guard.
    The share of naturalistic questions that independent reviewers found to need more than the transcript is reported, not required: a naturalistic set is allowed to be
    mostly answerable from speech (that is what learners ask); the claim that the other modalities help rests on the multimodal-necessary stratum."""
    n = len(questions)
    u = sum(q.klass == "U" for q in questions)
    overlap = len({q.qid for q in second} & {q.qid for q in questions})
    strata = {name: sum(stratum(q) == name for q in questions) for name in STRATA}
    nat = [q for q in questions if stratum(q) == "naturalistic"]
    judged = [q for q in nat if necessity_report(q)["reviewers"] >= MIN_NECESSITY_REVIEWERS and not necessity_report(q)["disputed"]]
    more = [q for q in judged if necessity_report(q)["consensus"].get("T") is False]
    author_non_tr = [q for q in questions if q.klass != "U" and q.transcript_sufficient is False]
    lectures = sorted({l for q in questions for l in q.lecture_ids})
    mm = [q for q in questions if stratum(q) == "multimodal_necessary"]
    mm_lectures = sorted({q.lecture_ids[0] for q in mm})
    return {"feasibility_only": True, "note_sample": "40 verified multimodal-necessary and 40 naturalistic questions are feasibility targets, not a confirmatory sample: see metrics.required_pairs / detectable_difference for what they can detect (optimistic: lecture clustering is ignored)",
            "questions": n, "target": target, "unanswerable_share": round(u / n, 3) if n else None, "unanswerable_ok": bool(n) and u / n >= 0.10,
            "strata": strata, "multimodal_necessary_lectures": mm_lectures,
            "naturalistic_judged_by_independent_reviewers": len(judged), "naturalistic_needing_more_than_transcript": len(more),
            "naturalistic_share_needing_more_than_transcript": round(len(more) / len(judged), 3) if judged else None,
            "author_judged_not_transcript_sufficient": len(author_non_tr),
            "single_modality": strata["single_modality"], "constructed_unverified": strata["constructed_unverified"], "unassigned": strata["unassigned"],
            "primary_gate_ready": strata["multimodal_necessary"] >= min_multimodal and len(mm_lectures) >= 2 and strata["naturalistic"] >= min_naturalistic,
            "note_primary_gate": f"needs at least {min_multimodal} verified multimodal-necessary questions from at least two lectures and {min_naturalistic} naturalistic ones; "
                                 "a constructed question counts only after two independent reviewers agree that no single modality answers it",
            "by_class": {c: sum(q.klass == c for q in questions) for c in CLASSES}, "lectures": lectures,
            "overlap_questions": overlap, "overlap_share": round(overlap / n, 3) if n else None, "overlap_ok": overlap >= 30 and n > 0 and overlap / n >= 0.25}


def write(path: Path, questions: Iterable[Question]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as handle:
        for q in sorted(questions, key=lambda x: x.qid):
            handle.write(json.dumps(q.to_dict(), sort_keys=True) + "\n")


def read(path: Path) -> List[Question]:
    return [Question.from_dict(json.loads(line)) for line in Path(path).read_text().splitlines() if line.strip()]


def freeze(path: Path, durations: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
    """Validate and write ``<path>.frozen.json`` with the file hash; refuses to freeze a set with problems."""
    qs = read(path)
    problems = validate_set(qs, durations)
    if problems:
        raise ValueError("not frozen; fix first:\n  " + "\n  ".join(problems[:40]))
    info = {"sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(), "questions": len(qs), "schema": SCHEMA_VERSION}
    Path(str(path) + ".frozen.json").write_text(json.dumps(info, indent=1))
    return info


def template(klass: str, lecture_id: str, qid: str) -> Dict[str, Any]:
    """A blank, valid-shaped record for an annotator to fill (it does not validate until filled)."""
    q = Question(qid=qid, klass=klass, question="", lecture_ids=[lecture_id], answerable=klass != "U", annotator="", blind_to_system=False)
    return q.to_dict()
