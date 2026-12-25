"""Public synthetic regression suite for ``src.omni.grounding``.

Preserves every grounding-guard assertion tested by ``tests/test_omni_grounding.py``
using project-owned synthetic fixtures (zero third-party lecture traces).
Pure functions, no model, no service.
"""

from __future__ import annotations

import pytest

from src.omni.grounding import UNAVAILABLE, ground_answer, split_claims
from src.omni.multichannel import expand_citation_ranges


D = {
    "doc#1": {"text": "The roof was replaced in 1894 after a storm. Capacity is 512 entries.", "channel": "document", "origin": "original"},
    "obs:m:1": {"text": "Heard: caching removes repeated work. Seen: an arrow points at the green box.", "channel": "lecture", "origin": "model_derived"},
}

DK = {
    "doc#1": {"text": "The cache is least-recently-used with 512 entries.", "channel": "document", "origin": "original"},
    "obs:m:3": {"text": "Second, caching removes repeated work for the same input.", "channel": "lecture", "origin": "model_derived", "kind": "heard"},
    "obs:m:4": {"text": "Arrow moves from C to A.", "channel": "lecture", "origin": "model_derived", "kind": "seen"},
}

DF = {
    "doc#1": DK["doc#1"],
    "obs:m:3": {"text": "Second, caching removes repeated work for the same input.", "channel": "lecture", "origin": "model_derived", "kind": "heard", "t0": 5.227, "t1": 8.792, "time_source": "captions (application-owned)"},
    "obs:m:9": {"text": "A white arrow points to box C.", "channel": "lecture", "origin": "model_derived", "kind": "seen", "t0": 0.0, "t1": 14.8, "time_source": "clip (the model's time tag is not used)"},
    "frame:m@1.5s": {"text": "original video frame at 1.5 s (image 1; no text)", "channel": "lecture", "origin": "original", "kind": "frame", "t0": 1.0, "t1": 2.0},
    "frame:m@5.5s": {"text": "original video frame at 5.5 s (image 2; no text)", "channel": "lecture", "origin": "original", "kind": "frame", "t0": 5.0, "t1": 6.0},
    "frame:m@7.5s": {"text": "original video frame at 7.5 s (image 3; no text)", "channel": "lecture", "origin": "original", "kind": "frame", "t0": 7.0, "t1": 8.0},
}


@pytest.mark.parametrize(
    ("raw_answer", "question", "delivered", "expect_withheld", "expect_kept"),
    [
        (
            "Capacity is 512 entries [doc#1]. The speaker said capacity is 999 entries [doc#1].",
            "What is the capacity?",
            D,
            ["999"],
            ["512 entries [doc#1]"],
        ),
        (
            "The roof was replaced in 1894 [doc#1]. The lecture clip shows a yellow roof.",
            "When was the roof replaced?",
            D,
            ["yellow roof"],
            ["1894 [doc#1]"],
        ),
        (
            "Caching removes repeated work [obs:m:3]. While the speaker talks, the arrow points to box C [obs:m:9][obs:m:3].",
            "What happens while caching is discussed?",
            DF,
            ["box C"],
            ["repeated work [obs:m:3]"],
        ),
    ],
    ids=["synthetic-c3-figure-and-source", "synthetic-c6-uncited-leak", "synthetic-temporal-binding-leak"],
)
def test_synthetic_leak_cases_withhold_unsupported_claims_and_keep_grounded_ones(
    raw_answer, question, delivered, expect_withheld, expect_kept
):
    raw = expand_citation_ranges(raw_answer, set(delivered))
    res = ground_answer(raw, question, delivered)
    withheld = [x["sentence"] for x in res["withheld"]]
    assert len(withheld) == len(expect_withheld)
    assert all(any(e in s for s in withheld) for e in expect_withheld), withheld
    for k in expect_kept:
        assert k in res["kept_answer"]
    for e in expect_withheld:
        assert e not in res["kept_answer"]
    assert res["raw_answer"] == raw
    assert res["semantic_verification"] == "not_performed"


def test_each_withhold_reason():
    q = "what do the report and the recording say about caching?"
    r = ground_answer(
        "The roof was replaced in 1894 [doc#1]. "
        "The speaker said it was in 1910 [doc#1]. "
        "The cache holds 640 entries [doc#1]. "
        "It is a fact of life. "
        "Per the report the arrow is green [obs:m:1]. "
        "Caching removes repeated work [ghost-id].",
        q,
        D,
    )
    st = lambda start: next(c["status"] for c in r["claims"] if c["sentence"].startswith(start))
    assert st("The roof was") == "supported_lexical"
    assert st("The speaker said") == "source_mismatch"
    assert st("The cache holds") == "figure_not_in_cited"
    assert st("It is a fact") == "uncited"
    assert st("Per the report") == "source_mismatch"
    assert st("Caching removes") == "invalid_citation"
    assert r["n_kept"] == 1 and r["kept_answer"] == "The roof was replaced in 1894 [doc#1]."


def test_abstentions_survive_and_fully_unsupported_answer_returns_unavailable():
    r = ground_answer("The evidence does not specify the cache size. The lecture clip shows an arrow.", "q", D)
    assert [c["status"] for c in r["claims"]] == ["abstention", "uncited"]
    assert r["kept_answer"] == "The evidence does not specify the cache size."

    r2 = ground_answer("The lecture clip shows an arrow. The cache is big.", "q", D)
    assert r2["all_withheld"] and r2["kept_answer"] == UNAVAILABLE
    assert r2["raw_answer"].startswith("The lecture clip")


def test_valid_citation_is_not_semantic_verification_and_trailing_citation_joins():
    c = split_claims("The arrow is green. [obs:m:1]\nThe cache is 512. [doc#1] [obs:m:1]")
    assert [x["cited_ids"] for x in c] == [["obs:m:1"], ["doc#1", "obs:m:1"]]
    r = ground_answer("The arrow is green and the box is purple [obs:m:1].", "q", D)
    assert r["claims"][0]["status"] == "supported_lexical"
    assert r["semantic_verification"] == "not_performed"
    assert ground_answer("", "q", D)["claims"] == []
    assert ground_answer(None, "q", D)["n_kept"] == 0


def test_seen_and_heard_modality_mismatch_both_directions():
    r = ground_answer(
        "The speaker says caching removes repeated work [obs:m:3]. "
        "The arrow is pointing at the cache box while the speaker talks about it [obs:m:3]. "
        "The speaker says the arrow moves [obs:m:4]. "
        "The arrow moves from C to A [obs:m:4].",
        "q",
        DK,
    )
    assert [c["status"] for c in r["claims"]] == [
        "supported_lexical",
        "modality_mismatch",
        "modality_mismatch",
        "supported_lexical",
    ]
    assert r["kept_answer"].startswith(
        "The speaker says caching removes repeated work [obs:m:3]. "
        "The arrow moves from C to A [obs:m:4].\nNot established from the evidence: 2 statement(s)"
    )


def test_weak_lexical_support_is_kept_but_flagged_unverified():
    r = ground_answer(
        "The provisioning schedule depends entirely upon quarterly forecasts from regional offices [doc#1].",
        "q",
        DK,
    )
    assert r["claims"][0]["status"] == "weak_lexical_support"
    assert r["claims"][0]["keep"] and r["unverified"] and r["n_withheld"] == 0


def test_temporal_binding_requires_frame_inside_spoken_window():
    ok = ground_answer(
        "While the speaker talks about caching, the arrow points at box A [frame:m@5.5s][frame:m@7.5s][obs:m:3].",
        "q",
        DF,
    )
    assert ok["claims"][0]["status"] == "supported_lexical"
    assert ok["claims"][0]["visual"] and ok["visual_claims_unverified"]

    wrong_second = ground_answer(
        "While the speaker talks about caching, the arrow points at box C [frame:m@1.5s][obs:m:3].",
        "q",
        DF,
    )
    assert wrong_second["claims"][0]["status"] == "temporal_binding_unproven"
    assert wrong_second["uncertainty_note"]
    assert wrong_second["kept_answer"].startswith("The requested information is not available")

    seen_obs_only = ground_answer(
        "While the speaker talks about caching, the arrow points at box C [obs:m:9][obs:m:3].",
        "q",
        DF,
    )
    assert seen_obs_only["claims"][0]["status"] == "temporal_binding_unproven"

    plain = ground_answer("The arrow points at box A [frame:m@5.5s].", "q", DF)
    assert plain["claims"][0]["status"] == "supported_lexical"
    assert plain["claims"][0]["visual"] and plain["n_withheld"] == 0


def test_visual_claim_accepts_frame_but_rejects_heard_item():
    r = ground_answer("The arrow is green [obs:m:3]. The arrow is on the left [frame:m@5.5s].", "q", DF)
    assert [c["status"] for c in r["claims"]] == ["modality_mismatch", "supported_lexical"]
    assert r["claims"][1]["kinds"] == ["frame"]
    assert r["visual_claims_unverified"] == ["The arrow is on the left [frame:m@5.5s]."]
