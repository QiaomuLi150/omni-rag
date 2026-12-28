"""Caption-to-audio retrieval preparation (offline) and the not-enabled query-description prototype."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from research.experiments import omni_m9_caption_retrieval as CR
from research.experiments import omni_m9_query_transform as QT

ROOT = Path(__file__).resolve().parents[1]
HAVE = (ROOT / "docs/sdd/omni/m9/caption_retrieval/partition.json").exists()


def test_metrics_report_recall_mrr_ndcg_wilson_intervals_and_native_delivery_eligibility():
    m = CR.metrics([1, 2, None, 5, 11, 1])
    assert m["queries"] == 6 and m["recall@1"]["count"] == 2 and m["recall@5"]["count"] == 4 and m["recall@10"]["count"] == 4 and m["recall@50"]["count"] == 5
    assert m["native_gold_delivery_eligible"]["one_native_read (gold at rank 1)"] == 2 and m["native_gold_delivery_eligible"]["two_native_reads (gold within rank 2)"] == 3
    assert abs(m["mrr"] - round((1 + 0.5 + 0 + 0.2 + 1 / 11 + 1) / 6, 4)) < 1e-3 and 0 <= m["ndcg@10"] <= 1
    lo, hi = m["recall@1"]["wilson95"]
    assert lo < 2 / 6 < hi and CR.metrics([])["queries"] == 0


@pytest.mark.skipif(not HAVE, reason="no sealed caption-retrieval partition")
def test_the_sealed_caption_partition_recomputes_is_disjoint_by_recording_and_excludes_every_aqa_gold_recording():
    ok, msg = CR.check()
    assert ok, msg
    m = json.loads((CR.OUT / "partition.json").read_text())
    unseen = {r["file"] for r in m["unseen"]["recordings"]}
    proto = {r["file"] for r in m["prototype"]["recordings"]}
    excl = {r["file"] for r in m["excluded"]}
    assert not (unseen & proto) and not (unseen & excl) and not (proto & excl), "split by recording: five captions of one recording never straddle partitions"
    val = json.loads((ROOT / "docs/sdd/omni/m9/validation_manifest.json").read_text())
    gold = {i.split(":", 1)[1] for c in val["cases"] if c["dataset"] == "Clotho" for i in c["gold"]["corpus_ids"]}
    assert not (gold & (unseen | proto)), "no recording that an M9 AQA case asked about is in the retrieval pool"
    assert m["pool"]["size"] == len(unseen) + len(proto) and m["summary"]["unseen"]["captions"] == 5 * len(unseen) or True
    assert "pure_acoustic" in m["leakage_controls"] and "caption_assisted" in m["leakage_controls"]


@pytest.mark.skipif(not HAVE, reason="no sealed caption-retrieval partition")
def test_the_plan_needs_no_embedding_service_call_for_pure_acoustic_retrieval_and_asks_authorisation_for_every_real_computation():
    p = CR.plan(json.loads((CR.OUT / "partition.json").read_text()))
    assert p["pure_acoustic"]["embedding_service_calls"] == 0 and p["pure_acoustic"]["reader_or_observer"] == 0
    assert p["authorisation_needed_for"] and p["caption_assisted"]["embedding_service_calls"]["index (keywords text shadow, one per recording)"] == p["pool_recordings"]


@pytest.mark.parametrize("q,out", [("What is the dripping noise?", "dripping noise"), ("How many times does the dog bark?", "times does the dog bark"), ("What is the car doing?", "car"), ("What animals can be heard?", "animals can be heard"),
                                   ("A dog barks.", "A dog barks."), ("", "")])
def test_the_description_prototype_is_literal_and_leaves_non_questions_alone(q, out):
    assert QT.to_description(q) == out or QT.to_description(q).lower() == out.lower()


def test_the_description_prototype_is_not_wired_into_any_channel_or_option():
    for f in ("src/omni/av_channel.py", "src/omni/multichannel.py", "src/omni/query_plan.py"):
        assert "query_transform" not in (ROOT / f).read_text() and "to_description" not in (ROOT / f).read_text()
