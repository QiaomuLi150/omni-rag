"""The staging harness on a planted world: each arm wins and loses exactly where the design says, access control holds, the report has the pieces the claim needs."""

import json

import numpy as np
import pytest

from bench import e1_embed as e1
from bench.lecturebench import labels as lb
from bench.lecturebench import staging as st
from src.lectures import ingest_cpu as ic
from src.lectures.schema import Kind, Unit
from src.security.principals import Principal
from tests.lectures_fixtures import make_corpus

DIM = st.DIM
TOPICS = 12
SLOT = 300.0
rng0 = np.random.RandomState(11)


def direction(label):
    """A unit direction derived from a hash of the label (nearby integer seeds of the Mersenne Twister give related streams)."""
    import hashlib

    seed = int.from_bytes(hashlib.sha256(f"direction:{label}".encode()).digest()[:4], "little")
    v = np.random.RandomState(seed).randn(DIM)
    return v / np.linalg.norm(v)


def world(scope="course:a", noise=0.15):
    rng = np.random.RandomState(5)
    units, vectors = [], {}
    common = dict(course_id="c", lecture_id="L1", source_id="L1", acl_scope=scope, asset_ids=["a"], license_keys=["k"])

    def jitter(d):
        v = d + noise * rng.randn(DIM) / np.sqrt(DIM) * np.sqrt(DIM) * 0.1
        return v / np.linalg.norm(v)

    for i in range(TOPICS):
        t0 = i * SLOT
        notes = Unit(item_id=f"L1:ns:p001s{i:02d}", kind=Kind.NOTES_SECTION, text=f"notestopic{i} definition of a concept", section_title=f"Topic {i}", page_number=1,
                     covered_spans=[(t0, t0 + SLOT)], **common)
        units.append(notes)
        vectors[notes.item_id] = jitter(direction(300 + i))
        for k in range(6):
            w = Unit(item_id=f"L1:tw:{int((t0 + k * 50) * 1000):09d}", kind=Kind.TRANSCRIPT_WINDOW, text=f"speechtopic{i} the lecturer explains a concept in part {k}",
                     start_timestamp=t0 + k * 50.0, end_timestamp=t0 + k * 50.0 + 45, transcript_source="provided_captions", **common)
            units.append(w)
            vectors[w.item_id] = jitter(direction(100 + i) + (0.8 * direction(500 + i) if k == 2 else 0))          # the minute the answer is in is distinguishable from its neighbours
            f = Unit(item_id=f"L1:kf:{int((t0 + k * 50 + 5) * 1000):09d}", kind=Kind.KEYFRAME, start_timestamp=t0 + k * 50.0 + 5, end_timestamp=t0 + k * 50.0 + 55, image_path="x.jpg", **common)
            units.append(f)
            vectors[f.item_id] = jitter(direction(200 + i) + (0.8 * direction(600 + i) if k == 2 else 0))
    return units, vectors


def judged(need):
    """Two independent reviewers: ``need`` is the minimal set of modalities that answers the question ('T', 'V', 'N', or 'TV')."""
    subsets = ["T", "N", "V", "TN", "TV", "NV", "TNV"]
    one = {k: set(need) <= set(k) for k in subsets}
    return {"r1": dict(one), "r2": dict(one)}


def questions():
    qs, vecs = [], {}

    def add(qid, klass, text, vec, required, i, suff, nec, gold=None, kind="naturalistic", need="T"):
        t0 = i * SLOT
        gold = gold or (t0 + 100.0, t0 + 155.0)                        # tight: the minute the answer is in (a whole-slot gold would match any window of the slot by time alone)
        qs.append(lb.Question(qid=qid, klass=klass, question=text, lecture_ids=["L1"], gold_answer="a", gold_moments=[lb.GoldMoment("L1", gold[0], gold[1])],
                              required_kinds=required, annotator="a", blind_to_system=True, transcript_sufficient=suff, necessary_modalities=nec,
                              origin=kind, source="fixture", written_before_modality_inspection=True if kind == "naturalistic" else None, necessity=judged(need)))
        vecs[text] = vec

    for i in range(TOPICS):
        speech, board = direction(100 + i) + 0.8 * direction(500 + i), direction(200 + i) + 0.8 * direction(600 + i)
        add(f"s{i}", "S", f"what is said about speechtopic{i}", speech, ["transcript_window"], i, True, [], kind="naturalistic", need="T")
        add(f"v{i}", "V", f"what is drawn on the board in case v{i}x", board, ["keyframe"], i, False, ["board_image"], kind="constructed", need="V")
        add(f"x{i}", "X", f"while speechtopic{i} is explained what is on the board", 0.5 * speech + 0.5 * board, ["transcript_window", "keyframe"], i, False, ["board_image"],
            kind="constructed", need="TV")
        add(f"n{i}", "N", f"what do the notes say notestopic{i}", direction(300 + i), ["notes_section"], i, False, ["notes"], gold=(i * SLOT, i * SLOT + SLOT), kind="constructed", need="N")
    return qs, vecs


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    units, vectors = world()
    idx = st.StagingIndex.build_from_arrays(units, vectors, tmp_path_factory.mktemp("stg") / "q")
    qs, vecs = questions()
    embed = lambda text: vecs[text] / np.linalg.norm(vecs[text])
    principal = Principal("alice", frozenset({"course:a"}))
    return idx, qs, embed, principal, units


def test_index_counts_and_scope_filter(built):
    idx, qs, embed, principal, units = built
    assert idx.count() == len(units) == TOPICS * 13
    q = qs[0]
    other = Principal("bob", frozenset({"course:b"}))
    for arm in st.ARMS:
        hits, delivered = idx.retrieve(arm, q.question, embed(q.question), other)
        assert hits == [] and delivered == [], f"{arm}: a principal without the scope sees nothing"
    dev = Principal("dev", frozenset({"*"}))
    assert idx.retrieve("B1_transcript", q.question, embed(q.question), dev)[0]
    with pytest.raises(ValueError):
        idx.retrieve("nope", q.question, embed(q.question), principal)


def test_each_arm_wins_and_loses_where_the_design_says(built):
    idx, qs, embed, principal, _ = built
    rep = st.evaluate(idx, qs, embed, principal, relevance=st.cosine_relevance(idx), floor=0.25)
    hit5 = lambda arm, klass: rep["by_arm_and_class"][arm][klass]["hit@5"]
    hit1 = lambda arm, klass: rep["by_arm_and_class"][arm][klass]["hit@1"]
    chance = lambda arm, klass: rep["chance_hit@5_by_arm_and_class"][arm][klass]
    assert hit5("B1_transcript", "S") == 1.0 and hit5("B4_visual", "V") == 1.0 and hit5("B2_notes", "N") == 1.0
    # an arm that has the wrong kind of evidence does no better than chance; and chance is itself large for notes (a lecture has few sections), which is why it is reported
    assert hit5("B1_transcript", "V") <= chance("B1_transcript", "V") + 0.3 and hit5("B4_visual", "S") <= chance("B4_visual", "S") + 0.3
    assert chance("B2_notes", "V") > 0.2 and chance("B1_transcript", "V") < chance("B2_notes", "V"), "a notes arm hits by chance far more often than a window arm"
    assert hit1("B2_notes", "V") < 0.3 and hit1("B2_notes", "S") < 0.3 and hit1("B2_notes", "N") == 1.0, "hit@1 separates what hit@5 blurs for notes"
    assert hit5("B3_transcript_notes", "S") == 1.0 and hit5("B3_transcript_notes", "N") == 1.0
    assert hit5("B1_transcript", "V") < hit5("B4_visual", "V") and hit5("B4_visual", "S") < hit5("B1_transcript", "S")
    for klass in ("S", "V", "X", "N"):
        assert hit5("full", klass) == 1.0, klass
    assert hit5("B5_unaligned", "S") == 1.0 and hit5("B5_unaligned", "V") < 1.0, "rank fusion buries the relevant frames of a visual question under the text channels' noise"


def test_moment_fusion_delivers_the_joint_evidence_that_unit_arms_do_not(built):
    idx, qs, embed, principal, _ = built
    rep = st.evaluate(idx, qs, embed, principal, relevance=st.cosine_relevance(idx), floor=0.25)
    comp = lambda arm: rep["by_arm_and_class"][arm]["X"]["all_required_kinds_delivered"]
    assert comp("full") == 1.0, "a moment brings the speech and the board of the same minute"
    assert comp("B1_transcript") == 0.0 and comp("B4_visual") == 0.0, "a unimodal arm cannot deliver both kinds a cross-modal question requires"
    assert rep["by_arm_and_class"]["full"]["X"]["localized"] == 1.0 and rep["by_arm_and_class"]["full"]["X"]["start_within_30s"] is not None
    assert rep["by_arm"]["full"]["completeness"] >= rep["by_arm"]["B5_unaligned"]["completeness"] - 1e-9


def test_without_a_calibrated_relevance_the_moment_arm_cannot_beat_rank_fusion(built):
    idx, qs, embed, principal, _ = built
    raw = st.evaluate(idx, qs, embed, principal, arms=("B5_unaligned", "full"))
    calibrated = st.evaluate(idx, qs, embed, principal, arms=("B5_unaligned", "full"), relevance=st.cosine_relevance(idx), floor=0.25)
    v = lambda rep, arm: rep["by_arm_and_class"][arm]["V"]["hit@5"]
    assert v(raw, "full") < v(raw, "B5_unaligned"), "rank fusion cannot tell an irrelevant candidate from a relevant one: the moment score then ranks noise first"
    assert v(calibrated, "full") == 1.0 and v(calibrated, "full") >= v(calibrated, "B5_unaligned"), "with a calibrated relevance (the reranker in production) the moments are right"


def test_report_has_the_stratified_ablation_and_the_transcript_guard(built):
    idx, qs, embed, principal, _ = built
    rep = st.evaluate(idx, qs, embed, principal, relevance=st.cosine_relevance(idx), floor=0.25)
    ab = rep["ablation_hit@5"]
    assert ab["stratified"] and ab["primary_multimodal_necessary"]["n"] == TOPICS and ab["naturalistic"]["n"] == TOPICS
    assert set(ab["primary_multimodal_necessary"]["vs_fixed"]) == {"B0_lexical", "B1_transcript", "B2_notes", "B3_transcript_notes", "B4_visual"}
    assert ab["primary_multimodal_necessary"]["vs_fixed"]["B4_visual"]["diff"] >= 0 and ab["primary_multimodal_necessary"]["vs_fixed"]["B1_transcript"]["wins"] >= 0
    assert ab["release_gate"]["passed"] is False and ab["release_gate"]["reads_oracle_best"] is False, "with this few questions and lectures the primary comparison cannot pass (and the unaligned arm finds the evidence)"
    assert "diagnostic_oracle_best" in ab and ab["synchronization_vs_unaligned"]["gating"] is False
    guard = rep["transcript_search_guard"]
    assert guard["strata"]["multimodal_necessary"] == TOPICS and guard["strata"]["single_modality"] == 2 * TOPICS and guard["strata"]["naturalistic"] == TOPICS and not guard["ok"], "40 verified questions are needed"
    json.dumps(rep)
    assert rep["by_arm"]["full"]["moments_precision@3"] is not None and rep["by_arm"]["full"]["moments_duplicate_rate@10"] is not None


def test_unanswerable_questions_are_skipped_and_the_index_rebuilds_cleanly(built, tmp_path):
    idx, qs, embed, principal, units = built
    u = lb.Question(qid="u", klass="U", question="what about quantum computing", lecture_ids=["L1"], answerable=False, annotator="a", blind_to_system=True)
    rep = st.evaluate(idx, qs + [u], lambda t: embed(t) if t in {q.question for q in qs} else direction(999), principal)
    assert rep["questions"] == len(qs)
    units2, vectors2 = world()
    again = st.StagingIndex.build_from_arrays(units2, vectors2, tmp_path / "again")
    assert again.count() == len(units2)
    again.close()
    assert st.StagingIndex.build_from_arrays(units2[:10], vectors2, tmp_path / "again").count() == 10, "rebuilding a staging index replaces it"


def test_rrf_is_the_production_formula():
    out = st.rrf({"a": ["x", "y", "z"], "b": ["y", "x"]}, {"a": 1.0, "b": 0.7}, k=60)
    assert [i for i, _ in out][:2] == ["x", "y"] and out[0][1] == pytest.approx(1 / 61 + 0.7 / 62) and out[1][1] == pytest.approx(1 / 62 + 0.7 / 61)


def test_the_staging_index_builds_from_the_runner_output_on_the_synthetic_course(tmp_path):
    root = make_corpus(tmp_path / "c", seconds=480)
    assert ic.ingest(root)["all_done"]
    plan = e1.build_plan(root, cfg=e1.PlanConfig(max_items={"text": 8, "image": 8, "query": 8, "probe2": 8, "probe4": 8}, probe_inputs=3))
    clock = e1._FakeClock()
    runner = e1.Runner(plan, tmp_path / "o", e1.SimulatedEmbedder(clock=clock), e1.GuardConfig(), e1.Env(clock=clock, sleep=clock.advance, loadavg=lambda: 1.0))
    assert runner.run_e1a()["passed"] and runner.run()["complete"]
    e1.assemble(plan, tmp_path / "o")
    idx = st.StagingIndex.build(root, tmp_path / "o", tmp_path / "idx")
    assert idx.count() == len(plan.by_group("text")) + len(plan.by_group("image"))
    p = Principal("p", frozenset({"course:fixturecourse"}))
    q = e1.SimulatedEmbedder._vec("anything", DIM)
    hits, delivered = idx.retrieve("full", "hash table collision", q, p, lecture_ids=["L1"])
    assert hits and delivered


def test_index_status_reports_what_is_indexed_what_is_missing_and_checks_the_wiring(tmp_path, capsys):
    root = make_corpus(tmp_path / "c", seconds=480)
    assert ic.ingest(root)["all_done"]
    plan = e1.build_plan(root, cfg=e1.PlanConfig(max_items={"text": 8, "image": 8, "query": 8, "probe2": 8, "probe4": 8}, probe_inputs=3))
    clock = e1._FakeClock()
    out = tmp_path / "o"
    runner = e1.Runner(plan, out, e1.SimulatedEmbedder(clock=clock), e1.GuardConfig(), e1.Env(clock=clock, sleep=clock.advance, loadavg=lambda: 1.0), gate={"L1:video": "needs_review"})
    assert runner.run_e1a()["passed"] and runner.run()["complete"]
    e1.assemble(plan, out)
    status = st.index_status(root, out, tmp_path / "idx", plan=plan)
    assert status["points"] == len(plan.by_group("text")) and status["e1a_passed"], "frames are gated: only text is indexed"
    assert status["embeddable_units_without_vector"]["L1"]["keyframe"] == len(plan.by_group("image")) and not status["ready_for_retrieval_experiment"]
    assert status["self_retrieval"]["checked"] > 0 and status["self_retrieval"]["failures"] == [] and status["isolation"]["shared_qdrant_touched"] is False and status["isolation"]["server_started"] is False
    assert (tmp_path / "idx.status.json").exists() and status["e1_output_matches_plan"]
    clock2 = e1._FakeClock()
    out2 = tmp_path / "o2"
    full = e1.Runner(plan, out2, e1.SimulatedEmbedder(clock=clock2), e1.GuardConfig(), e1.Env(clock=clock2, sleep=clock2.advance, loadavg=lambda: 1.0))
    assert full.run_e1a()["passed"] and full.run()["fully_complete"]
    e1.assemble(plan, out2)
    ok = st.index_status(root, out2, tmp_path / "idx2", plan=plan)
    assert ok["points"] == len(plan.by_group("text")) + len(plan.by_group("image")) and ok["ready_for_retrieval_experiment"] and ok["e1_output_matches_plan"]
    assert ok["self_retrieval"]["own_unit_first"] == ok["self_retrieval"]["checked"]
    z = dict(np.load(out2 / "vectors_text.npz", allow_pickle=False))
    z["content_hash"][0] = "stale"
    np.savez(out2 / "vectors_text.npz", **z)
    stale = st.index_status(root, out2, tmp_path / "idx3", plan=plan)
    assert stale["stale_vectors_not_indexed"] == 1 and not stale["ready_for_retrieval_experiment"], "a vector whose content hash no longer matches its unit is never indexed"
    assert st.main(["build", "--root", str(root), "--e1-out", str(out2), "--index", str(tmp_path / "idx4")]) == 1, "the default plan differs from this test's, so the output is not for the current plan"


def test_first_stage_failures_are_classified_from_the_staging_index(built):
    from bench.lecturebench import failures as fl

    idx, qs, embed, principal, _ = built
    rows = fl.collect(idx, qs, embed, principal, arms=("B1_transcript", "B4_visual", "full"), relevance=st.cosine_relevance(idx), floor=0.25)
    assert set(rows) == {"B1_transcript", "B4_visual", "full"} and all(len(v) == len(qs) for v in rows.values())
    cat = {arm: {r["qid"]: r["category"] for r in v} for arm, v in rows.items()}
    assert all(cat["B1_transcript"][f"s{i}"] == "success" for i in range(TOPICS)) and all(cat["B4_visual"][f"v{i}"] == "success" for i in range(TOPICS))
    assert all(cat["B1_transcript"][f"x{i}"] == "composition_failure" for i in range(TOPICS)), "a transcript-only arm finds the minute but cannot deliver the board"
    assert all(cat["B4_visual"][f"s{i}"] != "success" for i in range(TOPICS)), "the visual arm does not answer speech questions"
    assert all(c == "success" for c in cat["full"].values())
    rep = fl.analyse(rows["B1_transcript"])
    assert rep["counts"]["all"]["success"] == TOPICS and rep["counts"]["class:X"]["composition_failure"] == TOPICS
    prop = fl.rerank_proposal(rows["B1_transcript"], budget=50)
    assert prop["requests"] <= 50 and prop["addressable_questions"] == sum(1 for r in rows["B1_transcript"] if r["category"] == "ranking_failure")


def test_e1s_own_queries_become_weakly_labelled_questions_scored_with_no_further_request(tmp_path):
    from bench.lecturebench import failures as fl

    root = make_corpus(tmp_path / "c", seconds=480)
    assert ic.ingest(root)["all_done"]
    plan = e1.build_plan(root)
    clock = e1._FakeClock()
    out = tmp_path / "o"
    sim = e1.SimulatedEmbedder(clock=clock)
    runner = e1.Runner(plan, out, sim, e1.GuardConfig(), e1.Env(clock=clock, sleep=clock.advance, loadavg=lambda: 1.0))
    assert runner.run_e1a()["passed"] and runner.run()["fully_complete"]
    e1.assemble(plan, out)
    n_before = len(sim.requests)
    qs, embed = st.weak_label_questions(root, out)
    assert qs and all(q.klass == "W" and q.origin == "weak_label" and q.gold_moments and lb.stratum(q) == "unassigned" for q in qs)
    idx = st.StagingIndex.build(root, out, tmp_path / "idx")
    principal = Principal("p", frozenset({"course:fixturecourse"}))
    rep = st.evaluate(idx, qs, embed, principal, arms=("B1_transcript", "B2_notes", "B3_transcript_notes", "B4_visual", "B5_unaligned"))
    assert set(rep["by_arm"]) == {"B1_transcript", "B2_notes", "B3_transcript_notes", "B4_visual", "B5_unaligned"} and rep["questions"] == len(qs)
    assert rep["by_arm"]["B4_visual"]["moments_duplicate_rate@10"] is not None and rep["by_arm"]["B1_transcript"]["moments_precision@3"] is not None
    rows = fl.collect(idx, qs, embed, principal, arms=("B1_transcript", "B4_visual"))
    assert len(rows["B4_visual"]) == len(qs) and fl.analyse(rows["B4_visual"])["questions"] == len(qs)
    assert len(sim.requests) == n_before, "scoring E1's own queries sends nothing"


def test_the_lexical_baseline_uses_no_embedding_of_the_question(built):
    idx, qs, embed, principal, _ = built
    s0 = next(q for q in qs if q.qid == "s0")
    hits, _ = idx.retrieve("B0_lexical", s0.question, None, principal, lecture_ids=s0.lecture_ids)
    assert hits and hits[0].kind in ("transcript_window", "notes_section") and mt_matched(hits[0], s0), "BM25 alone finds the speech window whose words the question shares"
    rep = st.evaluate(idx, qs, embed, principal, arms=("B0_lexical", "B1_transcript"))
    assert rep["by_arm_and_class"]["B0_lexical"]["S"]["hit@5"] == 1.0
    assert rep["by_arm_and_class"]["B0_lexical"]["V"]["hit@5"] < 1.0, "a lexical baseline cannot see the board"


def mt_matched(hit, q):
    from bench.lecturebench import metrics as mt

    return bool(mt.matched_gold(hit, q.gold_moments))
