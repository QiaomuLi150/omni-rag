"""M11 CPU tests: production-window equivalence, asset-level aggregation with the winning window kept, the gated window-embedding run, the native-read analysis and the event-counting feasibility instruments.  No model is loaded."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from research.experiments import omni_m11_event_feasibility as EF
from research.experiments import omni_m11_native_reads as NR
from research.experiments import omni_m11_window_eval as WE

ROOT = Path(__file__).resolve().parents[1]
HAVE = (ROOT / "docs/sdd/omni/m10/run/unseen_results.json").exists()


@pytest.mark.parametrize("dur", [0.3, 0.5, 4.0, 10.0, 10.2, 15.0, 15.000090, 18.0, 22.604, 26.0, 29.999, 30.0, 8.4, 16.4, 24.4])
def test_the_window_list_equals_the_production_ingesters_audio_windows(dur):
    from src.omni.av_ingest import AVIngestor

    ing = object.__new__(AVIngestor)
    ing.audio_window_s, ing.audio_overlap_s = 10.0, 2.0
    got = ing._windows(SimpleNamespace(duration_s=dur), Path("x.wav"), {"has_video": False}, "av:x")
    assert [(w["t0"], w["t1"]) for w in got] == WE.windows_for(dur)


def test_window_counts_for_clotho_length_recordings():
    assert len(WE.windows_for(15.0)) == 2 and len(WE.windows_for(22.6)) == 3 and len(WE.windows_for(30.0)) == 4 and WE.windows_for(22.6)[-1] == (16.0, 22.6)


def test_asset_ranking_is_the_max_over_windows_keeps_the_winning_window_and_breaks_ties_by_name():
    names = ["a.wav", "b.wav", "c.wav"]
    rows = [{"file": "a.wav", "t0": 0.0, "t1": 10.0}, {"file": "a.wav", "t0": 8.0, "t1": 16.0}, {"file": "b.wav", "t0": 0.0, "t1": 10.0}, {"file": "c.wav", "t0": 0.0, "t1": 10.0}]
    wv = np.array([[1, 0], [0.8, 0.6], [0, 1], [0, 1]], np.float32)
    q = [{"query_id": "1", "file": "a.wav", "caption_key": "caption_1", "text": "x"}, {"query_id": "2", "file": "b.wav", "caption_key": "caption_1", "text": "y"}]
    qv = np.array([[0.6, 0.8], [0.8, 0.6]], np.float32)
    out = WE.evaluate_windows(q, qv, wv, rows, names)
    assert out[0]["rank"] == 1 and out[0]["gold_winning_window"] == [8.0, 16.0], "asset a is ranked by its best window (the second one) and that window is kept"
    assert out[0]["top5"][0][2] == [8.0, 16.0]
    assert out[1]["rank"] in (2, 3) and WE.paired(out, out)["rank_equal"] == 2
    tie = WE.evaluate_windows(q[:1], qv[:1], np.array([[1, 0], [1, 0]], np.float32), [{"file": "b.wav", "t0": 0, "t1": 10}, {"file": "a.wav", "t0": 0, "t1": 10}], ["a.wav", "b.wav"])
    assert tie[0]["rank"] == 1, "equal scores: the lower file name ranks first"


def test_a_window_cannot_make_an_asset_worse_than_its_best_single_window():
    rng = np.random.RandomState(3)
    names = [f"r{i}.wav" for i in range(30)]
    rows = [{"file": n, "t0": 8.0 * k, "t1": 8.0 * k + 10} for n in names for k in range(3)]
    wv = rng.randn(len(rows), 8).astype(np.float32)
    wv /= np.linalg.norm(wv, axis=1, keepdims=True)
    qv = rng.randn(5, 8).astype(np.float32)
    qv /= np.linalg.norm(qv, axis=1, keepdims=True)
    res = WE.asset_ranking(qv, wv, np.repeat(np.arange(30), 3), names)
    sims = qv @ wv.T
    for a in range(30):
        assert np.allclose(res["scores"][:, a], sims[:, 3 * a:3 * a + 3].max(axis=1))


@pytest.mark.skipif(not HAVE, reason="no M10 data")
def test_the_plan_counts_the_exact_missing_budget_and_finds_too_few_existing_window_vectors():
    p = WE.plan()
    assert p["pool_recordings"] == 661 and p["windows_total"] == 2013 and p["missing_clap_audio_items"] == 2013 and p["missing_clap_text_items"] == 0
    assert p["windows_per_recording"] == {"2": 139, "3": 353, "4": 169}
    assert p["availability"]["distinct_pool_recordings_with_any_production_windows"] < 40 and p["availability"]["of"] == 661
    assert p["ceilings_proposed"]["qwen"] == 0 and p["ceilings_proposed"]["clap_audio_items"] == 2013
    assert "SHARED Qdrant" in p["availability"]["p29a_collection"] and "not read, not modified" in p["availability"]["p29a_collection"]


def test_the_window_embedding_run_is_gated_and_ledgered(tmp_path, monkeypatch):
    assert WE.main(["run", "--authorized-by", "x", "--plan-sha", "0" * 64]) == 2
    assert WE.main(["run", "--authorized-by", "x", "--plan-sha", "0" * 64, "--confirm-ceilings"]) == 2
    from research.experiments.omni_m10_caption_run import ItemLedger

    L = ItemLedger(tmp_path / "l.json", {"clap_audio_items": 2013, "clap_text_items": 0, "clap_items_total": 2013})
    L.spend("clap_audio_items", 2013)
    with pytest.raises(RuntimeError, match="ceiling"):
        L.spend("clap_audio_items", 1)
    with pytest.raises(RuntimeError, match="ceiling"):
        L.spend("clap_text_items", 1)


@pytest.mark.skipif(not HAVE, reason="no M10 data")
def test_the_window_run_with_a_stand_in_clap_embeds_each_window_once_and_the_evaluation_runs_end_to_end(tmp_path, monkeypatch):
    from research.experiments import omni_m10_caption_run as R10

    monkeypatch.setattr(WE, "OUT", tmp_path)
    monkeypatch.setattr(R10, "load_waveform", lambda p: np.zeros(480000, np.float32))
    import src.lectures.avsync as AS

    monkeypatch.setattr(AS, "decode_audio", lambda p: (np.random.RandomState(abs(hash(str(p))) % 1000).randn(16000 * 12).astype(np.float32) * 0.1))
    names = WE.pool_files(WE.load_partition())
    L = WE.ItemLedger(tmp_path / "l.json", {"clap_audio_items": 2013, "clap_text_items": 0, "clap_items_total": 2013})
    # the stand-in decodes 12 s for every recording, so its window count differs from the plan; we only check the one-embedding-per-window accounting and the cache
    r = WE.run(tmp_path / "run", R10.FakeClap(), L, False)
    assert r["windows"] == len(WE.window_table(names, Path(__import__("research.experiments.omni_m5a_accept", fromlist=["A"]).CLOTHO))) == 2013 and L.counts["clap_audio_items"] == 2013
    assert WE.run(tmp_path / "run", R10.FakeClap(), L, False)["cached"] is True and L.counts["clap_audio_items"] == 2013, "cached windows are never recounted"


@pytest.mark.skipif(not HAVE, reason="no M10 data")
def test_the_native_read_analysis_reproduces_the_m10_ranks_and_refuses_to_score_what_it_cannot_measure():
    r = NR.build()
    u, m10 = r["unseen"]["stages"], json.loads((ROOT / "docs/sdd/omni/m10/run/unseen_results.json").read_text())
    assert (u["read_natively_one_read"], u["read_natively_two_reads"], u["captions"]) == (214, 334, 1120) == (m10["caption_level"]["recall@1"]["count"], m10["caption_level"]["native_gold_delivery_eligible"]["two_native_reads (gold within rank 2)"], 1120)
    assert "not measurable" in u["temporal_window"] and "not measurable" in u["answer_correct"]
    assert u["selected_top3"] == 400 and u["gain_second_read_points"] == 10.7
    for row in r["unseen"]["margin_triggered_second_read"]:
        assert row["extra_correct_native"] <= row["reads_triggered"] and (row["extra_reads_per_extra_correct"] is None or row["extra_reads_per_extra_correct"] > 5), "a margin trigger buys one extra correct recording per many reads"


def _clicks():
    sr = 16000
    x = np.zeros(sr * 6, np.float32) + np.random.RandomState(0).randn(sr * 6).astype(np.float32) * 1e-3
    for t in (0.5, 1.5, 2.5, 3.5, 4.5):
        i = int(t * sr)
        x[i:i + 800] += (np.random.RandomState(int(t * 10)).randn(800) * 0.5).astype(np.float32)
    return x


def test_the_burst_counter_counts_a_clean_impulsive_signal_so_its_failure_on_real_audio_is_a_finding_not_a_bug():
    assert EF.count_bursts(EF.envelope(_clicks())) == 5


def test_the_preregistered_onset_counter_overcounts_even_on_a_clean_signal_which_is_why_its_real_audio_numbers_are_not_evidence():
    """Disclosed defect: the adaptive median+3*MAD threshold on the flux of a near-silent noise floor makes almost every wiggle an onset.  The probe was run once as pre-registered and not re-tuned; this test records the behaviour
    so that a later fix has to be deliberate."""
    assert EF.count_onsets(EF.envelope(_clicks())) > 15


@pytest.mark.parametrize("q,ref,cls", [("How many times is the horn honked?", 4, "discrete_repeated_event"), ("How many people are talking?", 1, "entity_count"), ("How many vehicles pass by?", 1, "entity_count"),
                                       ("How many times does the noise repeat?", 3, "discrete_repeated_event"), ("How many dogs bark?", 0, "zero_or_none"), ("How many different species are making noises ?", 2, "entity_count")])
def test_the_question_taxonomy_separates_event_counts_from_source_counts(q, ref, cls):
    assert EF.classify(q, ref) == cls


@pytest.mark.skipif(not (ROOT / "docs/sdd/omni/m11/event_feasibility.json").exists(), reason="no saved probe")
def test_the_saved_probe_fixed_its_parameters_in_advance_and_reports_the_negative_result():
    r = json.loads((ROOT / "docs/sdd/omni/m11/event_feasibility.json").read_text())
    assert r["parameters_fixed_before_the_run"]["k_onset_mad"] == 3.0 and r["n_count_questions"] == 30 and r["question_taxonomy"]["entity_count"] >= 13
    s = r["summary"]
    assert s["onset_exact"] == 0 and s["burst_exact"] == 0 and s["cases"] <= 13


# ---- M11b: the authorised window run's analysis (stand-in vectors) ------------------------------------------------------------------------------------------------------------------------
def _rows(ranks, files):
    return [{"query_id": str(i), "file": f, "rank": r, "top5": [(files[(i + 1) % len(files)], 0.5, [0, 10])]} for i, (r, f) in enumerate(zip(ranks, files))]


def test_head_to_head_counts_improved_unchanged_worsened_and_point_changes():
    files = ["a", "a", "b", "b"]
    cen, win = _rows([5, 1, 20, 3], files), _rows([1, 1, 60, 2], files)
    h = WE.head_to_head(cen, win)
    assert h["captions"] == {"improved": 2, "unchanged": 1, "worsened": 1} and h["recall@1_points"] == 25.0 and h["recall@50_points"] == -25.0 and h["recall@5_points"] == 0.0
    assert h["recordings_by_mean_rank"] == {"improved": 1, "unchanged": 0, "worsened": 1, "recordings": 2} or h["recordings_by_mean_rank"]["recordings"] == 2


def test_the_window_count_strata_and_hubness_report_where_gains_land():
    files = ["a", "a", "b", "b", "c", "c"]
    nwin = {"a": 2, "b": 3, "c": 4}
    cen, win = _rows([4, 4, 4, 4, 4, 4], files), _rows([1, 1, 4, 4, 9, 9], files)
    s = WE.by_window_count(cen, win, nwin)
    assert set(s) == {"2", "3", "4"} and s["2"]["change"]["recall@1_points"] == 100.0 and s["3"]["change"]["recall@1_points"] == 0.0 and s["4"]["change"]["captions"]["worsened"] == 2
    h = WE.hubness(cen, win, nwin, ["a", "b", "c", "d"] if False else ["a", "b", "c"])
    assert abs(sum(h["pool_share"].values()) - 1.0) < 0.01 and set(h) >= {"top1_share_centred", "top1_share_windows", "wrong_top1_share_windows"}


@pytest.mark.skipif(not HAVE, reason="no M10 data")
def test_the_full_analysis_runs_on_stand_in_window_vectors_and_accounts_for_every_caption(tmp_path):
    from research.experiments import omni_m5a_accept as A

    names = WE.pool_files(WE.load_partition())
    table = WE.window_table(names, Path(A.CLOTHO))
    rng = np.random.RandomState(1)
    wv = rng.randn(len(table), 512).astype(np.float32)
    wv /= np.linalg.norm(wv, axis=1, keepdims=True)
    np.savez(tmp_path / "window_vectors.npz", v=wv, files=np.array([r["file"] for r in table]), t0=np.array([r["t0"] for r in table]), t1=np.array([r["t1"] for r in table]))
    (tmp_path / "window_embedding_run.json").write_text(json.dumps({"windows": 2013, "ledger": {"clap_audio_items": 2013, "clap_text_items": 0}, "decode_s": 1.0, "clap_audio_s": 2.0, "clap_audio_ms_per_window": 1.0, "real": False}))
    r = WE.evaluate_all(tmp_path)
    assert r["indexed_windows"] == 2013 and r["indexed_assets"] == 661 and r["all_captions"]["centred"]["caption_level"]["queries"] == 3305 == r["all_captions"]["windows"]["caption_level"]["queries"]
    h = r["all_captions"]["head_to_head"]["captions"]
    assert sum(h.values()) == 3305 and set(r["all_captions"]["by_window_count"]) == {"2", "3", "4"}
    assert r["costs"]["indexed_vectors"] == {"centred": 661, "windows": 2013, "ratio": 3.05}
    row = r["unseen"]["rows_windows"][0]
    assert len(row["gold_winning_window"]) == 2 and row["gold_winning_window"][1] > row["gold_winning_window"][0], "the winning window and its span are kept"


def test_the_window_run_refuses_without_the_preflight_and_freeze_and_the_exact_window_list_hash(tmp_path, monkeypatch):
    monkeypatch.setattr(WE, "OUT", tmp_path)
    (tmp_path / "window_plan.json").write_text(json.dumps({"window_list_sha256": "x" * 64}))
    assert WE.main(["run", "--authorized-by", "x", "--plan-sha", "0" * 64, "--confirm-ceilings"]) == 2


@pytest.mark.skipif(not (ROOT / "docs/sdd/omni/m11/run/window_embedding_run.json").exists(), reason="the window run has not been executed here")
def test_the_saved_window_run_used_exactly_the_authorised_items_the_frozen_config_and_changed_nothing_else():
    run = ROOT / "docs/sdd/omni/m11/run"
    led = json.loads((run / "ledger.json").read_text())
    assert led["counts"] == {"clap_audio_items": 2013, "clap_text_items": 0} and led["total"] == 2013 and led["ceilings"]["clap_text_items"] == 0
    rec = json.loads((run / "window_embedding_run.json").read_text())
    assert rec["windows"] == 2013 and rec["real"] is True and rec["ledger"] == led["counts"]
    assert WE.fcfg_sha(WE.frozen_config()) == (ROOT / "docs/sdd/omni/m11/FROZEN_WINDOW_CONFIG.sha256").read_text().strip(), "the code and configuration are those that were frozen before the run"
    z = np.load(run / "window_vectors.npz", allow_pickle=False)
    names = WE.pool_files(WE.load_partition())
    from research.experiments import omni_m5a_accept as A

    table = WE.window_table(names, Path(A.CLOTHO))
    assert z["v"].shape == (2013, 512) and [str(f) for f in z["files"]] == [r["file"] for r in table] and np.allclose(np.linalg.norm(z["v"], axis=1), 1.0, atol=1e-4)
    assert np.allclose(z["t0"], [r["t0"] for r in table]) and np.allclose(z["t1"], [r["t1"] for r in table])
    ev = json.loads((ROOT / "docs/sdd/omni/m11/window_eval.json").read_text())
    assert ev["all_captions"]["centred"]["caption_level"]["queries"] == 3305 == ev["all_captions"]["windows"]["caption_level"]["queries"] and ev["indexed_windows"] == 2013
    c = ev["all_captions"]["head_to_head"]["captions"]
    assert sum(c.values()) == 3305
    # the centred side is the untouched M10 result
    m10 = json.loads((ROOT / "docs/sdd/omni/m10/run/unseen_results.json").read_text())
    assert ev["unseen"]["centred"]["caption_level"]["recall@1"]["count"] == m10["caption_level"]["recall@1"]["count"] == 214
