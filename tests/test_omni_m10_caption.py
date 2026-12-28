"""M10 CPU tests: the pure-acoustic caption-to-audio evaluation implementation (stand-in CLAP, zero budget), its ledger, one-shot rules, ranking and metrics, and the preflight facts.  No CLAP checkpoint is loaded."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from research.experiments import omni_m10_caption_run as R

ROOT = Path(__file__).resolve().parents[1]
HAVE = (ROOT / "docs/sdd/omni/m9/caption_retrieval/partition.json").exists()


def test_the_authorised_ceilings_are_exactly_661_audio_3305_text_3966_total_and_zero_elsewhere():
    assert R.CEILINGS == {"clap_audio_items": 661, "clap_text_items": 3305, "clap_items_total": 3966, "qwen": 0, "minicpmo": 0, "embedding_service": 0, "reranker": 0, "shared_qdrant": 0}
    assert R.CEILINGS["clap_audio_items"] + R.CEILINGS["clap_text_items"] == R.CEILINGS["clap_items_total"]


def test_the_ledger_counts_items_persists_and_refuses_before_a_batch_that_would_pass_a_ceiling(tmp_path):
    L = R.ItemLedger(tmp_path / "l.json", R.CEILINGS)
    L.spend("clap_audio_items", 600)
    L.spend("clap_audio_items", 61)
    with pytest.raises(RuntimeError, match="ceiling"):
        L.spend("clap_audio_items", 1)
    L.spend("clap_text_items", 3305)
    with pytest.raises(RuntimeError, match="ceiling"):
        L.spend("clap_text_items", 1)
    assert R.ItemLedger(tmp_path / "l.json", R.CEILINGS).counts == {"clap_audio_items": 661, "clap_text_items": 3305}, "persisted: a new process starts from the saved counts"
    L2 = R.ItemLedger(tmp_path / "l2.json", {**R.CEILINGS, "clap_items_total": 10})
    L2.spend("clap_audio_items", 6)
    with pytest.raises(RuntimeError):
        L2.spend("clap_text_items", 5)


def test_the_excerpt_is_the_centred_ten_seconds_and_short_recordings_are_used_whole():
    x = np.arange(16000 * 25, dtype=np.float32)
    e = R.excerpt(x)
    assert len(e) == 160000 and e[0] == 16000 * 7.5 and e[-1] == 16000 * 17.5 - 1
    assert len(R.excerpt(x[:16000 * 4])) == 16000 * 4


def test_the_gold_rank_counts_higher_scores_and_breaks_ties_by_file_name_deterministically():
    names = ["b.wav", "a.wav", "c.wav", "d.wav"]
    s = np.array([0.5, 0.5, 0.9, 0.1], np.float32)
    assert R.gold_rank(s, 0, names) == 3 and R.gold_rank(s, 1, names) == 2 and R.gold_rank(s, 2, names) == 1 and R.gold_rank(s, 3, names) == 4


def test_macro_and_caption_level_summaries_treat_recordings_with_several_captions_transparently():
    rows = [{"file": "a", "rank": 1}, {"file": "a", "rank": 20}, {"file": "a", "rank": 60}, {"file": "b", "rank": 2}]
    m = R.macro(rows)
    assert m["recordings"] == 2 and m["captions"] == 4
    assert m["recall@1_macro"] == round((1 / 3 + 0) / 2, 4) and m["recall@5_macro"] == round((1 / 3 + 1) / 2, 4)
    assert m["recording_any_caption@1"] == {"count": 1, "of": 2} and m["recording_any_caption@5"] == {"count": 2, "of": 2}
    c = R.cap_metrics([r["rank"] for r in rows])
    assert c["recall@1"]["count"] == 1 and c["recall@50"]["count"] == 3 and c["native_gold_delivery_eligible"]["two_native_reads (gold within rank 2)"] == 2


def test_perfect_stand_in_vectors_give_rank_one_and_random_ones_give_chance_level(tmp_path):
    names = [f"r{i:03d}.wav" for i in range(40)]
    rng = np.random.RandomState(0)
    A = rng.randn(40, 16)
    A /= np.linalg.norm(A, axis=1, keepdims=True)
    q = [{"query_id": str(i), "file": names[i], "caption_key": "caption_1", "text": "x"} for i in range(40)]
    rows = R.evaluate(q, A.astype(np.float32), A.astype(np.float32), names)
    assert all(r["rank"] == 1 for r in rows)
    Q = rng.randn(40, 16)
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    ranks = [r["rank"] for r in R.evaluate(q, Q.astype(np.float32), A.astype(np.float32), names)]
    assert 10 < np.mean(ranks) < 30 and R.cap_metrics(ranks)["recall@50"]["count"] == 40


@pytest.mark.skipif(not HAVE, reason="no sealed caption partition")
def test_the_rehearsal_enforces_prototype_first_unseen_once_and_a_total_of_3966_items(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "load_waveform", lambda p: np.zeros(480000, np.float32) + (hash(str(p)) % 997) / 1000.0)
    monkeypatch.setattr(R, "OUT", tmp_path)
    m = R.load_partition()
    (tmp_path / "frozen_config.json").write_text(json.dumps({"x": 1}))
    sha = R.config_sha({"x": 1})
    out = tmp_path / "run"
    L = R.ItemLedger(out / "ledger.json", R.CEILINGS)
    with pytest.raises(SystemExit, match="only after the prototype"):
        R.run("unseen", out, R.FakeClap(), L, sha, False)
    p = R.run("prototype", out, R.FakeClap(), L, sha, False)
    assert p["ledger"] == {"clap_audio_items": 661, "clap_text_items": 2185} and p["caption_level"]["queries"] == 2185 and p["pool"] == 661
    again = R.run("prototype", out, R.FakeClap(), L, sha, False)
    assert again["ledger"] == p["ledger"] and again["latency"]["audio_embedding"].startswith("cached") and again["latency"]["text_embedding"].startswith("cached"), "cached vectors are never recounted or recomputed"
    u = R.run("unseen", out, R.FakeClap(), L, sha, False)
    assert u["ledger"] == {"clap_audio_items": 661, "clap_text_items": 3305} and sum(u["ledger"].values()) == 3966 and u["within_ceilings"]
    with pytest.raises(SystemExit, match="run ONCE"):
        R.run("unseen", out, R.FakeClap(), L, sha, False)
    assert {r["file"] for r in u["rows"]} <= {x["file"] for x in m["unseen"]["recordings"]} and len(u["rows"]) == 1120


@pytest.mark.skipif(not HAVE, reason="no sealed caption partition")
def test_the_real_run_refuses_a_wrong_config_hash_before_any_model_is_touched(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "OUT", tmp_path)
    (tmp_path / "frozen_config.json").write_text(json.dumps({"x": 1}))
    with pytest.raises(SystemExit, match="not the frozen configuration"):
        R.run("prototype", tmp_path / "run", R.FakeClap(), R.ItemLedger(tmp_path / "run" / "l.json", R.CEILINGS), "0" * 64, True)
    assert R.main(["run", "--partition", "prototype", "--authorized-by", "x", "--config-sha", "0" * 64]) == 2


@pytest.mark.skipif(not HAVE, reason="no sealed caption partition")
def test_the_pool_is_fixed_661_with_every_query_mapped_to_one_gold_and_no_text_shadow_in_the_representation():
    m = R.load_partition()
    names = R.pool_files(m)
    assert len(names) == 661 == len(set(names)) and names[:437] == sorted(names[:437]) and names[437:] == sorted(names[437:])
    qp, qu = R.queries(m, "prototype"), R.queries(m, "unseen")
    assert (len(qp), len(qu)) == (2185, 1120) and len({q["query_id"] for q in qp + qu}) == 3305
    assert all(q["file"] in set(names) for q in qp + qu)
    import inspect

    src = inspect.getsource(R.RealClap) + inspect.getsource(R.load_waveform)
    assert "keyword" not in src.lower() and "title" not in src.lower() and "file_name" not in src, "the encoders never see a keyword, title or file name"


@pytest.mark.skipif(not (ROOT / "docs/sdd/omni/m10/preflight.json").exists(), reason="no preflight saved")
def test_the_saved_preflight_verified_all_661_recordings_and_recorded_the_exposure():
    p = json.loads((ROOT / "docs/sdd/omni/m10/preflight.json").read_text())
    assert p["pool_size"] == 661 and p["problems"] == [] and p["all_cleared_with_hash_equal_to_both_records"] and p["unseen_sha256_equals_sealed_partition"]
    assert p["queries"] == {"prototype": 2185, "unseen": 1120} and all(r["captions"] == 5 and r["sha256"] for r in p["recordings"])
    e = p["exposure"]
    assert e["unseen_in_p29a_count"] == 224 and e["prototype_in_p29a_count"] == 437 and "not a never-evaluated set" in e["qualification"]


@pytest.mark.skipif(not (ROOT / "docs/sdd/omni/m10/run/unseen_results.json").exists(), reason="the retrieval evaluation has not been run here")
def test_the_saved_evaluation_used_exactly_the_authorised_items_the_frozen_config_and_one_run_per_partition():
    run = ROOT / "docs/sdd/omni/m10/run"
    led = json.loads((run / "ledger.json").read_text())
    assert led["counts"] == {"clap_audio_items": 661, "clap_text_items": 3305} and led["total"] == 3966
    frozen_sha = (ROOT / "docs/sdd/omni/m10/FROZEN_CONFIG.sha256").read_text().strip()
    p, u = (json.loads((run / f"{x}_results.json").read_text()) for x in ("prototype", "unseen"))
    assert p["config_sha256"] == u["config_sha256"] == frozen_sha and p["real"] and u["real"] and p["within_ceilings"] and u["within_ceilings"]
    assert (p["caption_level"]["queries"], u["caption_level"]["queries"], p["pool"], u["pool"]) == (2185, 1120, 661, 661)
    assert u["ledger"] == {"clap_audio_items": 661, "clap_text_items": 3305}
    assert all(1 <= r["rank"] <= 661 for r in p["rows"] + u["rows"])
    assert {r["file"] for r in p["rows"]}.isdisjoint({r["file"] for r in u["rows"]})
    assert u["latency"]["audio_embedding"].startswith("cached"), "the reserved run recomputed no audio vector"
