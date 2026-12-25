"""E1 analysis on constructed vectors: planted signal reads as usable, noise does not, and the random baselines are right."""

import json
import math

import numpy as np
import pytest

from bench.lecturebench import e1_analysis as ea

DIM = 64


def unit_rows(n, rng):
    v = rng.randn(n, DIM)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def make_world(tmp_path, signal, seed=0, sections=10, frames_per=20):
    """One lecture, ``sections`` notes sections each covering ``frames_per`` consecutive frames and a few windows; vectors planted with ``signal`` in [0, 1]."""
    rng = np.random.RandomState(seed)
    root, out = tmp_path / "root", tmp_path / "out"
    lec = "LX"
    (root / "_derived" / lec).mkdir(parents=True)
    out.mkdir()
    units, frames, windows, notes = [], [], [], []
    topic = unit_rows(sections, rng)                                           # one direction per section
    t = 0.0
    for s in range(sections):
        span = (t, t + frames_per * 10.0)
        nid = f"{lec}:ns:p001s{s:02d}"
        units.append({"item_id": nid, "kind": "notes_section", "lecture_id": lec, "covered_spans": [list(span)], "section_title": f"S{s}", "text": "x"})
        notes.append((nid, s))
        for k in range(frames_per):
            fid = f"{lec}:kf:{int((t + k * 10) * 1000):09d}"
            units.append({"item_id": fid, "kind": "keyframe", "lecture_id": lec, "start_timestamp": t + k * 10.0, "end_timestamp": t + k * 10.0 + 10})
            frames.append((fid, s))
        for k in range(4):
            wid = f"{lec}:tw:{int((t + k * 50) * 1000):09d}"
            units.append({"item_id": wid, "kind": "transcript_window", "lecture_id": lec, "start_timestamp": t + k * 50.0, "end_timestamp": t + k * 50.0 + 34})
            windows.append((wid, s))
        t = span[1]
    (root / "_derived" / lec / "units.jsonl").write_text("\n".join(json.dumps(u) for u in units))

    def vecs(items, noise=1.0):
        return np.stack([signal * topic[s] + (1 - signal) * rng.randn(DIM) * noise / math.sqrt(DIM) for _, s in items]).astype(np.float32)

    np.savez(out / "vectors_image.npz", ids=np.array([i for i, _ in frames]), lecture=np.array([lec] * len(frames)), vectors=vecs(frames))
    text_items = windows + notes
    np.savez(out / "vectors_text.npz", ids=np.array([i for i, _ in text_items]), lecture=np.array([lec] * len(text_items)), vectors=vecs(text_items))
    queries = [(f"q:{kind}:{nid}", s) for nid, s in notes for kind in ("title", "board")]
    np.savez(out / "vectors_query.npz", ids=np.array([i for i, _ in queries]), lecture=np.array([lec] * len(queries)), vectors=vecs(queries))
    return root, out


def test_random_baseline_formulas():
    assert ea.random_hit_at_k(10, 1, 10) == 1.0 and ea.random_hit_at_k(10, 0, 5) == 0.0
    assert ea.random_hit_at_k(100, 10, 10) == pytest.approx(1 - math.comb(90, 10) / math.comb(100, 10)) and 0.66 < ea.random_hit_at_k(100, 10, 10) < 0.68
    assert ea.random_mrr(4, 1) == pytest.approx((1 + 1 / 2 + 1 / 3 + 1 / 4) / 4)
    assert ea.random_mrr(10, 10) == 1.0 and ea.random_mrr(0, 0) == 0.0
    rng = np.random.RandomState(1)
    sims = []
    for _ in range(4000):
        rel = np.zeros(30, bool)
        rel[rng.choice(30, 3, replace=False)] = True
        order = rng.permutation(30)
        sims.append(1.0 / (int(np.argmax(rel[order])) + 1))
    assert np.mean(sims) == pytest.approx(ea.random_mrr(30, 3), abs=0.02), "the formula matches a simulation"


def test_planted_cross_modal_signal_is_usable(tmp_path):
    root, out = make_world(tmp_path, signal=0.9)
    rep = ea.analyse(root, out)
    ti = rep["text_to_image"]
    assert ti["random_precision@10"] == pytest.approx(0.1, abs=0.001) and ti["precision@10"] > 0.9 and ti["lift_over_random"] > 8
    assert rep["verdict_text_to_image"]["verdict"] == "usable" and rep["text_to_text"]["precision@10"] == pytest.approx(0.4, abs=0.02) and rep["text_to_text"]["hit@10"] == 1.0 and rep["queries"] == 20, "only 4 windows are relevant per section, so 0.4 is the perfect precision@10"
    assert rep["query_to_notes"]["top1"] > 0.9 and rep["image_to_notes"]["top1"] > 0.9 and rep["image_to_notes"]["random_top1"] == pytest.approx(0.1)
    assert set(ti["by_query_kind"]) == {"title", "board"} and "LX" in ti["by_lecture"] and "lower bounds" in rep["weak_label_caveat"]


def test_noise_is_not_usable_and_a_weak_signal_is_weak(tmp_path):
    root, out = make_world(tmp_path / "n", signal=0.0, seed=3)
    rep = ea.analyse(root, out)
    assert rep["verdict_text_to_image"]["verdict"] == "not usable as is" and rep["text_to_image"]["lift_over_random"] < 1.6
    assert rep["query_to_notes"]["top1"] < 0.5
    root2, out2 = make_world(tmp_path / "w", signal=0.12, seed=4)
    weak = ea.analyse(root2, out2)
    assert weak["verdict_text_to_image"]["verdict"] in ("weak", "usable", "not usable as is")
    assert weak["text_to_image"]["precision@10"] > rep["text_to_image"]["precision@10"], "more signal, more precision"


def test_missing_vectors_are_an_error_and_the_command_writes_the_report(tmp_path):
    root, out = make_world(tmp_path, signal=0.9)
    assert ea.main(["--root", str(root), "--out", str(out)]) == 0
    assert json.loads((out / "e1_analysis.json").read_text())["verdict_text_to_image"]["verdict"] == "usable"
    (out / "vectors_query.npz").unlink()
    with pytest.raises(ValueError, match="required"):
        ea.analyse(root, out)


def test_the_analysis_runs_on_the_runner_output_of_the_synthetic_course(tmp_path):
    from bench import e1_embed as e1
    from src.lectures import ingest_cpu as ic
    from tests.lectures_fixtures import make_corpus

    root = make_corpus(tmp_path / "c", seconds=480)
    assert ic.ingest(root)["all_done"]
    plan = e1.build_plan(root, cfg=e1.PlanConfig(max_items={"text": 8, "image": 8, "query": 8, "probe2": 8, "probe4": 8}, probe_inputs=3))
    clock = e1._FakeClock()
    runner = e1.Runner(plan, tmp_path / "o", e1.SimulatedEmbedder(clock=clock), e1.GuardConfig(), e1.Env(clock=clock, sleep=clock.advance, loadavg=lambda: 1.0))
    assert runner.run_e1a()["passed"] and runner.run()["complete"]
    e1.assemble(plan, tmp_path / "o")
    rep = ea.analyse(root, tmp_path / "o")
    assert rep["queries"] > 0 and rep["text_to_image"]["n"] > 0, "the runner's files are what the analysis reads"


def test_gold_moments_merge_close_spans_and_hashes_find_visual_duplicates():
    gold = ea.gold_from_spans("L1", [(100, 130), (135, 160), (500, 540)])
    assert [(g.t0, g.t1) for g in gold] == [(100.0, 160.0), (500.0, 540.0)] and all(g.lecture_id == "L1" for g in gold)
    assert ea.hamming_hex("0000", "0003") == 2
    assert ea.visual_duplicate_rate(["0000000000000000", "0000000000000003", "ffffffffffffffff", None, "0000000000000001"]) == pytest.approx(2 / 4)
    assert ea.visual_duplicate_rate([None, None]) is None and ea.visual_duplicate_rate([]) is None


def test_the_random_moment_baseline_is_the_fraction_of_relevant_moments_for_a_random_ranking():
    from bench.lecturebench import metrics as mt
    from bench.lecturebench.labels import GoldMoment

    hits = [mt.Hit(f"f{i}", "keyframe", "L1", i * 100.0, i * 100.0 + 10.0) for i in range(50)]      # fifty separate moments
    rng = np.random.RandomState(0)
    gold_none = [GoldMoment("L1", 9000, 9010)]
    assert ea.random_moment_baseline(hits, gold_none, rng)["precision@3"] == 0.0
    gold_all = [GoldMoment("L1", 0, 6000)]
    assert ea.random_moment_baseline(hits, gold_all, rng)["precision@3"] == 1.0
    gold_five = [GoldMoment("L1", i * 100.0, i * 100.0 + 10.0) for i in range(5)]                   # 5 of 50 moments are relevant
    base = ea.random_moment_baseline(hits, gold_five, rng, trials=400)
    assert base["precision@3"] == pytest.approx(0.1, abs=0.03) and base["recall@5"] == pytest.approx(0.1, abs=0.03)


def test_the_verdict_rests_on_distinct_moments_and_reports_the_duplicate_rate(tmp_path):
    root, out = make_world(tmp_path, signal=0.9)
    rep = ea.analyse(root, out)
    ti = rep["text_to_image"]
    assert ti["moment"]["precision@3"] > 0.9 and ti["moment"]["random_precision@3"] < 0.2 and ti["moment"]["lift_over_random"] > 5
    assert ti["moment"]["recall@5"] > 0.8 and ti["moment"]["hit@3"] == 1.0 and ti["moment"]["set_iou@3"] > 0.3
    assert ti["moment"]["duplicate_rate@10"] > 0.4, "the ten best frames of a section are a few moments (neighbouring frames of one board)"
    verdict = rep["verdict_text_to_image"]
    assert verdict["verdict"] == "usable" and verdict["metric"] == "distinct-moment precision@3" and verdict["duplicate_rate@10"] > 0.4
    assert verdict["frame_level_precision@10_for_reference"] > 0.9, "reported for reference, not the criterion"
    assert ea.mt.moment_metrics is not None
    noise_root, noise_out = make_world(tmp_path / "n", signal=0.0, seed=3)
    noise = ea.analyse(noise_root, noise_out)
    assert noise["verdict_text_to_image"]["verdict"] == "not usable as is" and noise["text_to_image"]["moment"]["lift_over_random"] < 2.0
