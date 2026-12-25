"""Frozen pools built from the local corpus equal the pools taken from the live index, so a stage needs no embedding or Qdrant request."""

import json
from pathlib import Path

import pytest

from bench import ab_plan, pool_offline, reader_replay

ROOT = Path(__file__).resolve().parents[1]
HAVE = reader_replay.FROZEN.exists() and (ROOT.parent / "data" / "vidore_cache" / "images").exists() and Path("/mnt/example/user/.cache/huggingface/datasets/vidore___vidore_v3_finance_en").exists()
pytestmark = pytest.mark.skipif(not HAVE, reason="local corpus or S0 snapshot not present")


def test_every_page_of_the_s0_pools_is_rebuilt_field_for_field_except_retrieval_scores():
    r = pool_offline.validate()
    assert r["equal"], r["fields_that_differ"]
    assert r["pages_compared"] > 200 and r["image_files_present"] == r["pages_compared"]


def test_the_requests_built_from_synthesized_pools_are_byte_identical_to_those_from_the_live_index(monkeypatch):
    monkeypatch.setenv("MMR_MEDIA_ROOTS", "/mnt/example/user/My___Proj/Production_Project")
    real = {k: v for k, v in reader_replay._load_frozen().items() if not v.get("synthesized")}
    stored = {r["case_id"]: r for r in map(json.loads, open(reader_replay.RESULTS / "long_reply_1" / "per_query.jsonl"))}
    ids = sorted(real)[:6]
    synth = {c: pool_offline.synth_record(c, stored[c], "long_reply_1") for c in ids}
    a = ab_plan.dry_run(ids, ("A", "B", "B2"), frozen=real)
    b = ab_plan.dry_run(ids, ("A", "B", "B2"), frozen=synth)
    for arm in ("A", "B", "B2"):
        for c in ids:
            fa, fb = ab_plan.ab_report.first_post(a[arm][c]), ab_plan.ab_report.first_post(b[arm][c])
            assert fa["payload"] == fb["payload"] and a[arm][c]["evidence"]["sha256"] == b[arm][c]["evidence"]["sha256"] and a[arm][c]["delivered"] == b[arm][c]["delivered"], (arm, c)


def test_a_page_missing_from_the_local_corpus_is_an_error_not_a_guess():
    with pytest.raises(KeyError):
        pool_offline.synth_record("x", {"ranked": ["99999999"], "delivered": ["99999999"]}, "long_reply_1")
