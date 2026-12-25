"""Public synthetic regression suite for ``src.omni.claims``.

Preserves every policy, negative-path, contradiction, modality-mismatch, and
annotation assertion tested by ``tests/test_omni_claims.py`` without loading
excluded third-party lecture traces.  Pure functions, no model, no service.
"""

from __future__ import annotations

import json
import re

import pytest

from src.omni import claims as C
from src.omni.grounding import ground_answer


# Project-owned synthetic fixtures (no third-party text or media).
DOC = {
    "doc1": {
        "text": "The cache expires entries after 90 seconds.",
        "channel": "document",
        "origin": "original",
        "kind": None,
    }
}
OBS = {
    "obs1": {
        "text": "The speaker said the box is green.",
        "channel": "av",
        "origin": "model_derived",
        "kind": "heard",
    },
    "obs2": {
        "text": "The speaker said the box is green.",
        "channel": "av",
        "origin": "model_derived",
        "kind": "heard",
    },
}

SYNTH_DELIVERED = {
    "doc:rb": {
        "text": "The runbook states the service retries twice within 30 seconds.",
        "channel": "document",
        "origin": "original",
        "kind": None,
    },
    "obs:h1": {
        "text": "The speaker says caching avoids repeating identical lookups.",
        "channel": "lecture",
        "origin": "model_derived",
        "kind": "heard",
    },
    "frame:s@4.0s": {
        "text": "original video frame at 4.0 s (image 1; no text)",
        "channel": "lecture",
        "origin": "original",
        "kind": "frame",
        "t0": 3.5,
        "t1": 4.5,
    },
}
SYNTH_REFERENCE_NOT_DELIVERED = {
    "obs:s1": {
        "text": "White arrow points to box A in the pipeline diagram.",
        "channel": "lecture",
        "origin": "model_derived",
        "kind": "seen",
    }
}


def row_for(sentence, cited, delivered, guard="supported_lexical", keep=True, visual=False, reference=None):
    g = {
        "claims": [
            {
                "sentence": sentence,
                "status": guard,
                "keep": keep,
                "valid_ids": cited,
                "kinds": [],
                "visual": visual,
                "reason": "synthetic-check",
            }
        ]
    }
    return C.assess(g, delivered, reference)["claims"][0]


def assess_guard_rows(rows, delivered, reference=None):
    return C.assess({"claims": rows}, delivered, reference)


def test_synthetic_f0_f1_withheld_visual_claims_get_neutral_insufficient_status():
    for sentence in (
        "The arrow points to box C [obs:h1].",
        "The arrow points to box A [obs:h1].",
    ):
        out = assess_guard_rows(
            [
                {
                    "sentence": sentence,
                    "status": "modality_mismatch",
                    "keep": False,
                    "valid_ids": ["obs:h1"],
                    "kinds": ["heard"],
                    "visual": True,
                    "reason": "visual claim cited heard item",
                }
            ],
            SYNTH_DELIVERED,
            SYNTH_REFERENCE_NOT_DELIVERED,
        )
        row = out["claims"][0]
        assert row["status"] == C.INSUFFICIENT
        assert row["withheld_by"] == "modality_mismatch"
        assert not row["kept"]
        assert any("not a perception check" in f for f in row["flags"])
        assert not row["can_assert_as_fact"]
        assert row["verification"] == "none"


def test_synthetic_f2_conflicting_visual_reading_is_reported_not_asserted_as_fact():
    out = assess_guard_rows(
        [
            {
                "sentence": "The runbook states the service retries twice within 30 seconds [doc:rb].",
                "status": "supported_lexical",
                "keep": True,
                "valid_ids": ["doc:rb"],
                "kinds": [],
                "visual": False,
                "reason": "ok",
            },
            {
                "sentence": "The arrow points to box C in the pipeline diagram [frame:s@4.0s].",
                "status": "supported_lexical",
                "keep": True,
                "valid_ids": ["frame:s@4.0s"],
                "kinds": ["frame"],
                "visual": True,
                "reason": "frame cited",
            },
        ],
        SYNTH_DELIVERED,
        SYNTH_REFERENCE_NOT_DELIVERED,
    )
    row = next(x for x in out["claims"] if "arrow" in x["sentence"])
    assert row["kept"]
    assert row["status"] == C.CONFLICTING
    assert row["status"] != C.CONTRADICTED
    assert not row["can_assert_as_fact"]
    assert row["verification"] == "none"
    assert "visual_claim" in row["flags"]
    assert any(
        c["kind"] == "identifier" and c["claim_values"] == ["C"] and "A" in c["item_values"]
        for c in row["conflicts"]
    )
    assert out["summary"][C.TEXT_ATTRIBUTED] == 1


def test_synthetic_f3_frame_citation_never_marks_visual_claim_as_verified_or_factual():
    out = assess_guard_rows(
        [
            {
                "sentence": "A box labeled Relay appears on the grey screen [frame:s@4.0s].",
                "status": "supported_lexical",
                "keep": True,
                "valid_ids": ["frame:s@4.0s"],
                "kinds": ["frame"],
                "visual": True,
                "reason": "frame cited",
            }
        ],
        SYNTH_DELIVERED,
    )
    row = out["claims"][0]
    assert row["kept"]
    assert row["status"] == C.VISUAL_UNVERIFIED
    assert not row["can_assert_as_fact"]
    assert row["verification"] == "none"
    assert row["basis"] and all(b["kind"] == "frame" for b in row["basis"])
    sanitized = (
        json.dumps({k: v for k, v in out.items() if k != "policy"})
        .replace("not verified", "")
        .replace("unverified", "")
        .lower()
        .replace("verification", "")
    )
    assert "verified" not in sanitized


def test_non_visual_attribution_and_model_heard_status_remain_distinct():
    out = assess_guard_rows(
        [
            {
                "sentence": "The runbook states the service retries twice within 30 seconds [doc:rb].",
                "status": "supported_lexical",
                "keep": True,
                "valid_ids": ["doc:rb"],
                "kinds": [],
                "visual": False,
                "reason": "ok",
            },
            {
                "sentence": "The speaker says caching avoids repeating identical lookups [obs:h1].",
                "status": "supported_lexical",
                "keep": True,
                "valid_ids": ["obs:h1"],
                "kinds": ["heard"],
                "visual": False,
                "reason": "ok",
            },
        ],
        SYNTH_DELIVERED,
    )
    rb, heard = out["claims"]
    assert rb["status"] == C.TEXT_ATTRIBUTED and rb["can_assert_as_fact"] and rb["verification"] == "lexical"
    assert heard["status"] == C.MODEL_OBSERVATION and not heard["can_assert_as_fact"]


def test_a_citation_or_hedging_never_upgrades_a_status():
    plain = row_for("The speaker said the box is green [obs1].", ["obs1"], OBS)
    hedged = row_for(
        "The speaker possibly said, it appears, that the box is probably green [obs1].",
        ["obs1"],
        OBS,
    )
    assert plain["status"] == hedged["status"] == C.MODEL_OBSERVATION
    assert not hedged["can_assert_as_fact"]
    weak = row_for(
        "Whales migrate across the ocean every winter season.",
        ["doc1"],
        DOC,
        guard="weak_lexical_support",
    )
    assert weak["status"] == C.INSUFFICIENT and weak["kept"]
    uncited = row_for(
        "The cache expires entries after 90 seconds, probably.",
        [],
        DOC,
        guard="uncited",
        keep=False,
    )
    assert uncited["status"] == C.INSUFFICIENT and uncited["withheld_by"] == "uncited"


def test_corroboration_among_model_readings_is_reported_without_upgrading_status():
    one = row_for("The speaker said the box is green [obs1].", ["obs1"], OBS)
    two = row_for("The speaker said the box is green [obs1][obs2].", ["obs1", "obs2"], OBS)
    assert two["status"] == one["status"] == C.MODEL_OBSERVATION
    assert two["verification"] == one["verification"] == "none"
    assert not two["can_assert_as_fact"]
    assert two["corroboration"]["model_derived_items"] == 2
    assert "does not change the status" in two["corroboration"]["note"]
    assert "corroboration" not in one


def test_only_text_attribution_can_assert_as_fact():
    ok = row_for("The cache expires entries after 90 seconds [doc1].", ["doc1"], DOC)
    assert ok["status"] == C.TEXT_ATTRIBUTED and ok["can_assert_as_fact"] and ok["verification"] == "lexical"
    for status in (C.MODEL_OBSERVATION, C.VISUAL_UNVERIFIED, C.CONTRADICTED, C.INSUFFICIENT):
        assert status != C.TEXT_ATTRIBUTED
    assert C.POLICY["can_assert_as_fact"].startswith("True only for text_attributed")


def test_abstention_is_classified_as_insufficient_evidence():
    ab = row_for("The recording does not specify the capacity.", [], {}, guard="abstention")
    assert ab["status"] == C.INSUFFICIENT and "is_an_abstention" in ab["flags"]


def test_conflict_detection_requires_shared_context_and_bidirectional_disagreement():
    assert C.find_conflicts(
        "The cache entries expire after 120 seconds in the pipeline.",
        "The cache entries expire after 90 seconds in the pipeline.",
    )[0]["kind"] == "figure"
    assert C.find_conflicts(
        "The arrow points to box C of the request pipeline diagram.",
        "White arrow points to box A of the request pipeline diagram.",
    )[0]["kind"] == "identifier"
    assert C.find_conflicts(
        "The red box labeled alpha holds the request pipeline queue.",
        "A green box holds the request pipeline queue.",
    )[0]["kind"] == "colour"
    assert C.find_conflicts("Expires after 120 seconds.", "The queue absorbs bursts after 90 seconds of load.") == []
    assert C.find_conflicts(
        "The arrow points to box C of the request pipeline diagram.",
        "Arrow at box C and box D of the request pipeline diagram.",
    ) == []
    assert C.find_conflicts(
        "The speaker says caching removes repeated work.",
        "Caching removes repeated work for the same input.",
    ) == []


def test_contradiction_against_delivered_original_text_is_withheld():
    delivered = {
        "doc1": {
            "text": "The cache holds 512 entries and expires entries after 90 seconds. It is cleared on redeployment.",
            "channel": "document",
            "origin": "original",
            "kind": None,
        }
    }
    g = ground_answer(
        "The cache expires entries after 90 seconds [doc1]. "
        "The cache is cleared when the service is redeployed, and entries expire after 120 seconds [doc1].",
        "How long do cache entries live?",
        delivered,
    )
    st = {c["sentence"][:30]: c["status"] for c in g["claims"]}
    assert "contradicted_by_source" in st.values() or "figure_not_in_cited" in st.values()
    assert g["withheld"] and "120" in g["withheld"][0]["sentence"] and "90 seconds" in g["kept_answer"]
    out = C.assess(g, delivered)
    assert any(c["status"] in (C.CONTRADICTED, C.INSUFFICIENT) and not c["kept"] for c in out["claims"])


def test_contradiction_catches_swapped_figure_present_elsewhere_in_same_source():
    delivered = {
        "doc1": {
            "text": "Entries expire after 90 seconds. A request times out after 120 seconds. The cache holds 512 entries.",
            "channel": "document",
            "origin": "original",
            "kind": None,
        }
    }
    g = ground_answer("Cache entries expire after 120 seconds [doc1].", "When do cache entries expire?", delivered)
    assert g["claims"][0]["status"] == "contradicted_by_source" and not g["claims"][0]["keep"]
    assert g["claims"][0]["conflicts"][0]["claim_values"] == ["120"]
    assert g["claims"][0]["conflicts"][0]["item_values"] == ["90"]
    assert C.assess(g, delivered)["claims"][0]["status"] == C.CONTRADICTED


def test_model_reading_conflict_is_kept_and_flagged_without_resolution():
    obs = {
        "obs1": {
            "text": "The speaker says the cache entries expire after 90 seconds in the pipeline.",
            "channel": "av",
            "origin": "model_derived",
            "kind": "heard",
        },
        "obs2": {
            "text": "The speaker says the cache entries expire after 120 seconds in the pipeline.",
            "channel": "av",
            "origin": "model_derived",
            "kind": "heard",
        },
    }
    r = row_for("The cache entries expire after 90 seconds in the pipeline [obs1].", ["obs1"], obs)
    assert r["status"] == C.CONFLICTING and r["status"] != C.CONTRADICTED
    assert r["kept"] and not r["can_assert_as_fact"]
    assert r["conflicts"][0]["against"] == "obs2"
    assert r["conflicts"][0]["against_origin"] == "model_derived"


def test_annotate_marks_only_non_attribution_claims():
    out = C.assess(
        {
            "claims": [
                {"sentence": "The runbook says 90 seconds [doc1].", "status": "supported_lexical", "keep": True, "valid_ids": ["doc1"], "kinds": [], "visual": False},
                {"sentence": "The arrow points at box C [frm1].", "status": "supported_lexical", "keep": True, "valid_ids": ["frm1"], "kinds": ["frame"], "visual": True},
            ]
        },
        {
            "doc1": {"text": "x", "channel": "document", "origin": "original", "kind": None},
            "frm1": {"text": "", "channel": "av", "origin": "original", "kind": "frame"},
        },
    )
    ans = "The runbook says 90 seconds [doc1]. The arrow points at box C [frm1]."
    marked = C.annotate(ans, out)
    assert marked.count("[visual reading, unverified]") == 1
    assert "[doc1] [" not in marked
    assert marked.startswith(ans.split(" The arrow")[0])


def test_asset_description_attribution_vs_non_description_modality_mismatch():
    delivered = {
        "av:synth@0-5": {
            "text": "A courtyard gate with a lantern above a shallow stone pond.",
            "channel": "av",
            "origin": "original",
            "kind": "description",
        }
    }
    g = ground_answer(
        "The description mentions a courtyard gate with a lantern above a shallow stone pond [av:synth@0-5].",
        "what does it show",
        delivered,
    )
    assert g["claims"][0]["keep"] and g["claims"][0]["status"] == "supported_lexical"
    assert C.assess(g, delivered)["claims"][0]["status"] == C.TEXT_ATTRIBUTED

    delivered_text = {"av:synth@0-5": dict(delivered["av:synth@0-5"], kind="text")}
    g2 = ground_answer(
        "The on-screen picture shows a courtyard gate with a lantern above a shallow stone pond [av:synth@0-5].",
        "what does it show",
        delivered_text,
    )
    assert g2["claims"][0]["status"] == "modality_mismatch"


def test_uncited_other_year_document_does_not_create_false_conflict():
    delivered = {
        "doc1": {"text": "Revenue rose by four percent in 2022 across all regions.", "channel": "document", "origin": "original", "kind": None},
        "doc2": {"text": "Revenue rose by five percent in 2021 across all regions.", "channel": "document", "origin": "original", "kind": None},
    }
    g = ground_answer("Revenue rose by four percent in 2022 across all regions [doc1].", "how did revenue change", delivered)
    assert g["claims"][0]["keep"] and g["claims"][0]["status"] == "supported_lexical"
    out = C.assess(g, delivered)
    assert out["claims"][0]["status"] == C.TEXT_ATTRIBUTED and not out["claims"][0]["conflicts"]


@pytest.mark.parametrize("colour", ["bright red square", "plain grey screen"])
def test_synthetic_frame_visual_claim_is_visual_unverified_not_insufficient(colour):
    delivered = {
        "av:clip1@0-4": {"text": "Title: grey screen test clip.", "channel": "av", "origin": "original", "kind": "description"},
        "frame:clip1@2.0s": {"text": "original frame at 2.0 s", "channel": "av", "origin": "original", "kind": "frame", "t0": 1.5, "t1": 2.5},
    }
    ans = (
        f"The clip title is grey screen test clip [av:clip1@0-4]. "
        f"The picture displays a {colour} [frame:clip1@2.0s]. "
        f"There is no evidence about the recording location."
    )
    g = ground_answer(ans, "What appears in the clip?", delivered)
    out = C.assess(g, delivered)
    vis = next(c for c in out["claims"] if colour in c["sentence"])
    title = next(c for c in out["claims"] if "grey screen test clip" in c["sentence"])
    ab = next(c for c in out["claims"] if "no evidence" in c["sentence"])
    assert vis["kept"] and vis["status"] == C.VISUAL_UNVERIFIED and not vis["can_assert_as_fact"]
    assert any("lexical_support_not_applicable" in f for f in vis["flags"])
    assert title["status"] == C.TEXT_ATTRIBUTED
    assert ab["status"] == C.INSUFFICIENT and ab["kept"]


def test_truncated_trailing_citation_does_not_withhold_supported_frame_sentence():
    delivered = {
        "av:clip2@0-4": {"text": "Title: blue screen test clip.", "channel": "av", "origin": "original", "kind": "description"},
        "obs:clip2:a": {"text": "Low-frequency buzzing tone.", "channel": "av", "origin": "model_derived", "kind": "heard"},
        "frame:clip2@00004.0s": {"text": "original frame at 4.0 s", "channel": "av", "origin": "original", "kind": "frame"},
    }
    raw = (
        "The title says blue screen test clip [av:clip2@0-4]. "
        "A low-frequency buzzing sound is heard [obs:clip2:a]. "
        "The clip shows a solid blue screen [frame:clip2@00004.0s] [frame:clip2@00004.0"
    )
    assert re.search(r"\[frame:[^\]\s]*$", raw.strip())
    g = ground_answer(raw, "Describe the clip.", delivered)
    out = C.assess(g, delivered)
    assert not g["withheld"], g["withheld"]
    row = next(c for c in out["claims"] if "solid blue screen" in c["sentence"])
    assert row["kept"] and row["status"] == C.VISUAL_UNVERIFIED
    assert "00004" not in json.dumps(g["claims"][-1]["figures"])


def test_uncited_overlap_kept_as_insufficient_while_invented_uncited_claim_is_withheld():
    delivered = {
        "obs:a": {"text": "Observed items include kettle whistling and turbine humming.", "channel": "av", "origin": "model_derived", "kind": "heard"},
        "obs:b": {"text": "Observed items include rain pattering on a tin roof.", "channel": "av", "origin": "model_derived", "kind": "heard"},
    }
    base_ans = (
        "No single observation confirms the outdoor weather. "
        "Other observations include kettle whistling, turbine humming, and rain pattering on a tin roof."
    )
    g = ground_answer(base_ans, "What sounds occur?", delivered)
    out = C.assess(g, delivered)
    ab = next(c for c in out["claims"] if "No single observation" in c["sentence"])
    sm = next(c for c in out["claims"] if "Other observations include" in c["sentence"])
    assert ab["kept"] and ab["status"] == C.INSUFFICIENT and "is_an_abstention" in ab["flags"]
    assert sm["kept"] and sm["status"] == C.INSUFFICIENT and not sm["can_assert_as_fact"]
    assert any("uncited_but_overlaps_delivered_text" in f for f in sm["flags"])
    assert sm["guard_status"] == "uncited_overlap"

    for invented in (
        "Nightingales usually sing at dawn during the spring breeding season across Europe.",
        "The recording was captured near Berlin in 2019 using a handheld microphone.",
    ):
        g_leak = ground_answer(base_ans + " " + invented, "What sounds occur?", delivered)
        assert any(w["sentence"].startswith(invented[:20]) and w["status"] == "uncited" for w in g_leak["withheld"])


def test_native_media_not_read_flag_and_source_metadata_level():
    delivered = {
        "av:synth-audio": {
            "text": "Title: Copper tea kettle boiling whistle.",
            "channel": "av",
            "origin": "original",
            "kind": "description",
            "media_read": False,
        }
    }
    g = ground_answer(
        "The recording features a copper tea kettle boiling whistle [av:synth-audio].",
        "What is in the recording?",
        delivered,
    )
    row = C.assess(g, delivered)["claims"][0]
    assert any(f.startswith("native_media_not_read") for f in row["flags"])
    assert row["status"] == C.INSUFFICIENT
    assert not row["can_assert_as_fact"]
    assert any(f.startswith("source_metadata_not_observation") for f in row["flags"])
    assert row["basis"][0]["evidence_level"] == "source_metadata"
