"""The retrieval-label subset: authoring slots, a blinded pool independent of the embeddings, reviewer sheets, aggregation into labels with independent necessity."""

import csv
import json

import pytest

from bench.lecturebench import labels as lb
from bench.lecturebench import retrieval_labels as rl
from src.lectures import ingest_cpu as ic
from tests.lectures_fixtures import make_corpus


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    r = make_corpus(tmp_path_factory.mktemp("rl") / "c", lectures=("L1", "L2"), seconds=480)
    assert ic.ingest(r)["all_done"]
    return r


QUESTIONS = [
    {"qid": "q1", "lecture_id": "L1", "origin": "constructed", "class": "X", "question": "How does the hash table handle a collision with chaining?", "gold_answer": "chains", "intended_start_s": 30.0, "intended_end_s": 100.0,
     "intended_modalities": "TV", "source": "designed", "author": "author1", "written_before_modality_inspection": False},
    {"qid": "q2", "lecture_id": "L1", "origin": "naturalistic", "class": None, "question": "Why is merge sort recursion done on halves?", "gold_answer": "divide and conquer", "intended_start_s": None, "intended_end_s": None,
     "intended_modalities": "", "source": "a learner's own question", "author": "author2", "written_before_modality_inspection": True},
    {"qid": "q3", "lecture_id": "L2", "origin": "constructed", "class": "U", "question": "What is the date of the final exam?", "gold_answer": "", "intended_start_s": None, "intended_end_s": None, "intended_modalities": "",
     "source": "designed", "author": "author1", "written_before_modality_inspection": False},
]


def test_slots_are_deterministic_cover_every_lecture_and_say_nothing_about_modalities_for_naturalistic_rows(root, tmp_path):
    a, b = rl.make_slots(root), rl.make_slots(root)
    assert a == b and {r["lecture_id"] for r in a} == {"L1", "L2"}
    assert sum(r["origin"] == "naturalistic" for r in a) == 2 * rl.NAT_PER_LECTURE and 0 < sum(r["origin"] == "constructed" for r in a) <= 2 * rl.CON_PER_LECTURE
    nat = [r for r in a if r["origin"] == "naturalistic"]
    assert all("modal" not in r["region_hint"] and "board" not in r["region_hint"] and "notes" not in r["region_hint"] for r in nat)
    assert all(r["region_start_s"] < r["region_end_s"] for r in a) and len({r["slot_id"] for r in a}) == len(a)
    res = rl.write_slots(root, tmp_path)
    assert res["slots"] == len(a) and (tmp_path / "authoring" / "slots.csv").exists() and "Do not choose it because" in (tmp_path / "authoring" / "AUTHORING.md").read_text()


def test_filled_slots_become_question_records(root, tmp_path):
    rl.write_slots(root, tmp_path)
    path = tmp_path / "authoring" / "slots.csv"
    rows = list(csv.DictReader(open(path)))
    rows[0].update({"question": "What is a collision?", "gold_answer": "two keys, one slot", "source": "my question", "written_before_modality_inspection": "yes", "author": "ann", "intended_start_s": "10", "intended_end_s": "60"})
    with open(path, "w", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=rl.AUTHOR_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    qs = rl.questions_from_slots(path)
    assert len(qs) == 1 and qs[0]["qid"] == rows[0]["slot_id"] and qs[0]["written_before_modality_inspection"] is True and qs[0]["intended_start_s"] == 10.0 and qs[0]["author"] == "ann"


def test_the_pool_comes_from_methods_that_do_not_use_the_embeddings_and_includes_controls_and_the_authors_pointer(root):
    pool, stats = rl.build_pool(root, QUESTIONS)
    assert set(pool) == {"q1", "q2", "q3"} and pool == rl.build_pool(root, QUESTIONS)[0]
    sources = {s for v in pool.values() for c in v for s in c["sources"]}
    assert {"lexical_transcript", "random_control", "author_pointer"} <= sources and "dense" not in " ".join(sources)
    q1 = pool["q1"]
    pointed = [c for c in q1 if "author_pointer" in c["sources"]]
    assert pointed and all(c["start_s"] is None or c["start_s"] < 100.0 for c in pointed if c["kind"] != "notes_section")
    assert sum(1 for c in pointed if c["kind"] == "keyframe") <= rl.POOL_POINTER_FRAMES
    assert any(c["sources"] == ["random_control"] for c in q1), "random controls estimate how often a reviewer calls an irrelevant piece relevant"
    assert len({c["cand_id"] for c in q1}) == len(q1) and {c["kind"] for c in q1} <= {"transcript_window", "notes_section", "keyframe"}
    extra, _ = rl.build_pool(root, QUESTIONS, extra={"q2": [pool["q1"][0]["cand_id"]]})
    assert any("extra" in c["sources"] for c in extra["q2"]) or pool["q1"][0]["cand_id"] in {c["cand_id"] for c in extra["q2"]}


def test_reviewer_sheets_are_blinded_independently_ordered_and_the_key_stays_apart(root, tmp_path):
    pool, _ = rl.build_pool(root, QUESTIONS)
    res = rl.write_reviewer_sheets(root, tmp_path, QUESTIONS, pool)
    assert res["judgement_rows_each"]["R1"] == res["judgement_rows_each"]["R2"] == sum(len(v) for v in pool.values())
    r1 = list(csv.DictReader(open(tmp_path / "reviewers" / "R1" / "judgements.csv")))
    r2 = list(csv.DictReader(open(tmp_path / "reviewers" / "R2" / "judgements.csv")))
    text = (tmp_path / "reviewers" / "R1" / "judgements.csv").read_text()
    for forbidden in ("lexical", "random_control", "author_pointer", "frames_near", "score", "bm25"):
        assert forbidden not in text.lower().replace("see frames/", ""), forbidden
    assert [r["cand_id"] for r in r1] != [r["cand_id"] for r in r2], "each reviewer has their own order and their own candidate codes"
    assert {r["cand_type"] for r in r1} <= {"speech", "notes", "board_frame"} and all(r["relevant"] == "" for r in r1)
    frames = [r for r in r1 if r["cand_type"] == "board_frame"]
    assert frames and all((tmp_path / "reviewers" / "R1" / r["content"].replace("see ", "")).exists() for r in frames)
    nec = list(csv.DictReader(open(tmp_path / "reviewers" / "R2" / "necessity.csv")))
    assert len(nec) == 7 * 3 and {r["subset"] for r in nec} == set(rl.SUBSETS) and all(r["sufficient"] == "" for r in nec)
    key = json.loads((tmp_path / "_key" / "pool_key.json").read_text())
    assert "lexical_transcript" in json.dumps(key) and not (tmp_path / "reviewers" / "R1" / "_key").exists()
    assert "alone" in (tmp_path / "reviewers" / "R1" / "INSTRUCTIONS.md").read_text()


def fill(tmp_path, key, reviewer, rule, necessity, answers=("yes", "yes")):
    folder = tmp_path / "reviewers" / reviewer
    mapping = key["candidate_ids"][reviewer]
    rows = list(csv.DictReader(open(folder / "judgements.csv")))
    for r in rows:
        r["relevant"] = rule(r["qid"], mapping[r["cand_id"]], r)
    with open(folder / "judgements.csv", "w", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=rl.JUDGE_COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    nrows = list(csv.DictReader(open(folder / "necessity.csv")))
    for r in nrows:
        r["sufficient"] = necessity(r["qid"], r["subset"])
    with open(folder / "necessity.csv", "w", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=rl.NECESSITY_COLUMNS)
        w.writeheader()
        w.writerows(nrows)
    arows = list(csv.DictReader(open(folder / "answer_check.csv")))
    for r in arows:
        r["answer_correct"], r["answerable"] = ("no", "no") if r["qid"] == "q3" else answers
    with open(folder / "answer_check.csv", "w", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=rl.ANSWER_COLUMNS)
        w.writeheader()
        w.writerows(arows)


def test_filled_sheets_aggregate_into_labels_with_independent_necessity_gold_moments_and_agreement(root, tmp_path):
    pool, _ = rl.build_pool(root, QUESTIONS)
    rl.write_reviewer_sheets(root, tmp_path, QUESTIONS, pool)
    key = json.loads((tmp_path / "_key" / "pool_key.json").read_text())
    units = {u["item_id"]: u for l in ("L1", "L2") for u in rl._units(root, l)}

    def relevant(qid, cand, row):
        if qid != "q1":
            return "no"
        u = units[cand]
        return "yes" if u["kind"] != "notes_section" and 40 <= (u["start_timestamp"] or 0) < 70 else "no"

    disagreed = []

    def relevant_r2(qid, cand, row):
        got = relevant(qid, cand, row)
        if got == "yes" and not disagreed:
            disagreed.append(cand)
            return "partial"                                                                  # one disagreement
        return got

    both_need = lambda qid, s: "yes" if qid == "q1" and s in ("TV", "TNV") else ("yes" if qid == "q2" and "T" in s else "no")
    fill(tmp_path, key, "R1", relevant, both_need)
    fill(tmp_path, key, "R2", relevant_r2, both_need)
    rep = rl.aggregate(root, tmp_path, QUESTIONS, {"R1": "reviewer_one", "R2": "reviewer_two"})
    assert rep["problems"] == [] and rep["questions"] == 3
    recs = {r.qid: r for r in lb.read(tmp_path / "questions.reviewed.jsonl")}
    q1 = recs["q1"]
    assert q1.klass == "X" and q1.origin == "constructed" and q1.annotator == "author1" and set(q1.necessity) == {"reviewer_one", "reviewer_two"}
    assert lb.stratum(q1) == "multimodal_necessary" and lb.necessity_report(q1)["minimal_sets"] == ["TV"], "the author's intention is confirmed only because two other people agreed"
    assert q1.gold_moments and all(40 <= m.t0 and m.t1 <= 120 for m in q1.gold_moments) and "keyframe" in q1.required_kinds and "transcript_window" in q1.required_kinds
    assert q1.transcript_sufficient is False and q1.necessary_modalities == ["board_image"]
    q2 = recs["q2"]
    assert lb.stratum(q2) == "naturalistic" and q2.transcript_sufficient is True and q2.klass == "S" and q2.gold_moments == [], "nothing was marked relevant by both reviewers: no gold moments"
    q3 = recs["q3"]
    assert q3.klass == "U" and not q3.answerable and q3.gold_answer == "" and lb.stratum(q3) == "unanswerable"
    assert rep["relevance_agreement"]["pairs"] > 0 and rep["relevance_agreement"]["agreement"] < 1.0 and rep["relevance_disputes_to_adjudicate"]
    assert rep["necessity_agreement"]["agree_on_every_subset"] == 1.0 and rep["random_control_false_positive_rate"] == 0.0
    assert rep["strata"]["multimodal_necessary"] == 1 and rep["strata"]["naturalistic"] == 1
    assert (tmp_path / "retrieval_labels_report.json").exists() and "outside the pool" in rep["pool_caveat"]


def test_rebuilding_never_overwrites_a_reviewers_filled_sheet(root, tmp_path):
    pool, _ = rl.build_pool(root, QUESTIONS)
    rl.write_reviewer_sheets(root, tmp_path, QUESTIONS, pool)
    rl.write_reviewer_sheets(root, tmp_path, QUESTIONS, pool)                       # an empty sheet may be rebuilt
    key = json.loads((tmp_path / "_key" / "pool_key.json").read_text())
    fill(tmp_path, key, "R1", lambda qid, cand, row: "no", lambda qid, s: "no")
    before = (tmp_path / "reviewers" / "R1" / "judgements.csv").read_text()
    with pytest.raises(ValueError, match="not overwriting"):
        rl.write_reviewer_sheets(root, tmp_path, QUESTIONS, pool)
    assert (tmp_path / "reviewers" / "R1" / "judgements.csv").read_text() == before


def test_unfilled_cells_and_reviewing_ones_own_question_are_reported_not_guessed(root, tmp_path):
    pool, _ = rl.build_pool(root, QUESTIONS)
    rl.write_reviewer_sheets(root, tmp_path, QUESTIONS, pool)
    rep = rl.aggregate(root, tmp_path, QUESTIONS, {"R1": "reviewer_one", "R2": "reviewer_two"})
    assert rep["problems"] and any("relevant must be one of" in p for p in rep["problems"]) and any("sufficient must be yes or no" in p for p in rep["problems"])
    key = json.loads((tmp_path / "_key" / "pool_key.json").read_text())
    yes_no = lambda qid, s: "no"
    for r in ("R1", "R2"):
        fill(tmp_path, key, r, lambda qid, cand, row: "no", yes_no)
    own = rl.aggregate(root, tmp_path, QUESTIONS, {"R1": "author1", "R2": "reviewer_two"})
    assert any("necessity judged by its own author" in p for p in own["label_problems"]), "a reviewer who wrote the question cannot establish what it needs"
    assert rl.infer_class(["TV"]) == "X" and rl.infer_class(["V"]) == "V" and rl.infer_class(["N"]) == "N" and rl.infer_class(["T"]) == "S" and rl.infer_class([]) == "S"
    assert rl.merge_spans([(0, 10), (12, 20), (100, 110)], gap_s=5.0) == [(0, 20), (100, 110)]


def test_the_commands_run_end_to_end_on_the_fixture(root, tmp_path, capsys):
    assert rl.main(["slots", "--root", str(root), "--out", str(tmp_path)]) == 0
    qf = tmp_path / "q.jsonl"
    qf.write_text("\n".join(json.dumps(q) for q in QUESTIONS))
    assert rl.main(["pool", "--root", str(root), "--out", str(tmp_path), "--questions", str(qf)]) == 0
    out = capsys.readouterr().out
    assert '"judgement_rows_each"' in out
    assert rl.main(["aggregate", "--root", str(root), "--out", str(tmp_path), "--questions", str(qf)]) == 1, "unfilled sheets: a non-zero exit, nothing guessed"
