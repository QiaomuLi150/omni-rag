"""M5-A: the real-model smoke harness is rehearsed on the CPU and its ceilings and rights rules are enforced BEFORE a call is made.  No service is contacted."""

import json
from pathlib import Path

import pytest

from bench import omni_av_fakes as F
from research.experiments import omni_m5a_accept as A
from research.experiments import omni_m5a_smoke as S

pytestmark = pytest.mark.skipif(not A.available(), reason="needs the local Clotho benchmark copies")


def test_the_ledger_refuses_the_call_that_would_exceed_a_ceiling_before_it_is_sent():
    led = S.Ledger({"embedding": 2, "qwen": 1, "reranker": 0})
    calls = []

    class Inner:
        def embed_text(self, texts, instruction=None):
            calls.append("embed")

        def generate(self, *a, **k):
            calls.append("gen")

    p = S.CountingProvider(Inner(), led)
    p.embed_text(["a"])
    p.embed_text(["b"])
    with pytest.raises(S.CeilingExceeded):
        p.embed_text(["c"])
    assert calls == ["embed", "embed"] and led.counts["embedding"] == 2, "the third request was never sent"
    p.generate("x")
    with pytest.raises(S.CeilingExceeded):
        p.generate("y")
    with pytest.raises(S.Forbidden):
        p.rerank([], [])
    with pytest.raises(S.Forbidden):
        p.anything_else()
    with pytest.raises(S.CeilingExceeded):
        led.spend("shared_qdrant", "x")                                  # a kind with no ceiling has ceiling zero


def test_the_authorised_ceilings_are_exactly_those_of_the_owner_and_there_is_no_asr_option():
    assert S.CEILINGS == {"embedding": 70, "reranker": 0, "shared_qdrant": 0, "minicpmo": 6, "qwen": 8}
    assert all(S.EXPECTED[k] <= S.CEILINGS[k] for k in S.EXPECTED)
    with pytest.raises(SystemExit):
        S.main(["run", "--authorized-by", "x", "--confirm-ceilings", "--asr"])


def test_the_rights_check_excludes_the_msrvtt_clips_and_records_source_specific_restricted_rights_for_every_used_asset(tmp_path):
    F.make_synthetic_corpus(tmp_path)
    r = S.inspect_rights(tmp_path, A.CLOTHO)
    assert set(r["assets"]) == {a["name"] for a in S.OWNED_ASSETS + S.CLOTHO_ASSETS} and not (set(r["assets"]) & set(S.EXCLUDED_MSRVTT))
    assert "could not be established" in r["excluded"]["reason"] and len(r["excluded"]["files"]) == 5
    keys = {n: v["access"]["licence_key"] for n, v in r["assets"].items()}
    assert keys["005 - Opening a can of soup.wav"] == keys["Bird Song.wav"] == keys["Copper Tea Kettle, water, boil, whistle_1.wav"] == "CC0-1.0" and keys["20070128.turbine.wav"] == "CC-BY-3.0"
    assert "attribution required" in r["assets"]["20070128.turbine.wav"]["access"]["attribution"] and keys["beep_red.mp4"] == "OWNED"
    for n, v in r["assets"].items():
        a = v["access"]
        assert a["rights_status"] != "declared_research_use" and a["allowed_uses"] == ["retrieval", "model_processing", "fetch"] and "export" in a["restrictions"] and a["rights_source"] and a["basis"], n
    clotho = [v for n, v in r["assets"].items() if n.endswith(".wav")]
    assert all(v["evidence"]["sha256_matches_acquisition_provenance"] and v["evidence"]["sha256_matches_p29a_manifest"] and v["evidence"]["freesound_checked_live"] is False for v in clotho)


def test_an_asset_whose_hash_or_licence_cannot_be_matched_stops_the_run_before_anything_is_ingested(tmp_path, monkeypatch):
    F.make_synthetic_corpus(tmp_path)
    bad = tmp_path / "clotho_copy"
    bad.mkdir()
    for a in S.CLOTHO_ASSETS:
        (bad / a["name"]).write_bytes((A.CLOTHO / a["name"]).read_bytes())
    (bad / "Bird Song.wav").write_bytes(b"RIFF" + b"0" * 100)             # different bytes under a licensed name
    with pytest.raises(S.RightsNotEstablished, match="hash"):
        S.inspect_rights(tmp_path, bad)
    led = S.Ledger(S.CEILINGS)
    rec_dir = tmp_path / "out"
    with pytest.raises(S.RightsNotEstablished):
        S.execute(S._FakeProvider(), F.PerceivingMiniCPMo(), F.PerceivingAudioTransport(), F.FakeEmbedders(audio_text=False), rec_dir, led, clotho_dir=bad)
    assert sum(v for k, v in led.counts.items()) == 0 and not (rec_dir / "qdrant").exists(), "no service, no index, nothing"


def test_the_rehearsal_makes_exactly_the_intended_calls_and_none_of_the_forbidden_ones(tmp_path):
    rec = S.rehearse(tmp_path)
    assert rec["stopped"] is None and rec["within_ceilings"]
    assert {k: rec["ledger"][k] for k in S.EXPECTED} == S.EXPECTED, rec["ledger"]
    assert rec["ledger"]["reranker"] == 0 and rec["ledger"]["shared_qdrant"] == 0 and len(rec["queries"]) == 7 and rec["ingestion"]["segments"] == 18
    q3 = next(q for q in rec["queries"] if q["id"] == "Q3")
    assert q3["reader_budget"] == ["final_reader"] and q3["retrieved_native_modality"] == "video_segment", "the silent video needs no observer request"
    assert all(q["reader_budget"].count("observer") <= 1 and len(q["reader_budget"]) <= 2 for q in rec["queries"])
    assert (tmp_path / "qdrant").is_dir() and not any(c["kind"] == "shared_qdrant" for c in rec["ledger_calls"]), "the index is a local on-disk store"
    assert (tmp_path / "rights_record.json").exists()
    assert not any(n in json.dumps(rec["queries"]) for n in ("video7036", "video7366", "video7393", "video7406", "video7140")), "no MSR-VTT clip is in the run"


def test_the_rights_controls_leave_denied_and_unavailable_sources_inaccessible_at_no_model_cost_and_restore_the_record(tmp_path):
    rc = S.rehearse(tmp_path)["rights_controls"]
    assert rc["principal_without_scope"]["code"] == "AV_FORBIDDEN_SCOPE" and rc["principal_without_scope"]["ledger_delta"] == {}
    assert set(rc["export_attempts"].values()) == {"AV_USE_NOT_PERMITTED"}, "export stays disabled for every asset"
    assert rc["revoked_asset"]["search_excluded"] == ["AV_RIGHTS_BLOCKED"] and not rc["revoked_asset"]["revoked_asset_returned"] and rc["revoked_asset"]["observe"] == ["blocked", "AV_RIGHTS_BLOCKED"]
    assert rc["revoked_asset"]["fetch"] == "AV_RIGHTS_BLOCKED" and "minicpmo" not in rc["revoked_asset"]["ledger_delta"] and "qwen" not in rc["revoked_asset"]["ledger_delta"]
    assert rc["unavailable_asset"]["search_excluded"] == ["AV_ASSET_MISSING"] and rc["unavailable_asset"]["fetch"] == "AV_ASSET_MISSING" and rc["restored"] == {"asset_rights_status": "cleared", "path_restored": True}


def test_a_lower_ceiling_stops_the_run_at_the_first_violation_and_keeps_the_trace(tmp_path):
    led = S.Ledger({**S.CEILINGS, "embedding": 10})
    rec = S.execute(S._FakeProvider(), F.PerceivingMiniCPMo(), F.PerceivingAudioTransport(), F.FakeEmbedders(audio_text=False), tmp_path, led)
    assert rec["stopped"]["reason"] == "ceiling" and "embedding" in rec["stopped"]["message"] and led.counts["embedding"] == 10 and not rec["queries"]
    assert (tmp_path / "m5a_smoke.json").exists() and rec["within_ceilings"] and rec["rights"]


def test_the_real_run_refuses_without_the_explicit_authorisation_flags(capsys):
    assert S.main(["run", "--authorized-by", "someone"]) == 2
    assert "refused" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        S.main(["run", "--confirm-ceilings"])                            # no name: argparse refuses


def test_the_smoke_record_keeps_the_per_space_hit_lists_so_fusion_variants_can_be_recomputed_offline(tmp_path):
    rec = S.rehearse(tmp_path)
    for q in rec["queries"]:
        sl = q["space_lists"]
        assert sl and "dense_multimodal" in sl and all({"segment_id", "rank", "score"} <= set(h) for h in sl["dense_multimodal"]), q["id"]
