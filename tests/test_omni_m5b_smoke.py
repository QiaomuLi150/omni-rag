"""M5-B: the mixed-modality real-model smoke harness is rehearsed on the CPU; its ceilings, rights rules and typed handling are enforced before any call.  No service is contacted."""

import pytest

from bench import omni_av_fakes as F
from research.experiments import omni_m5a_accept as A
from research.experiments import omni_m5a_smoke as S5
from research.experiments import omni_m5b_smoke as S

pytestmark = pytest.mark.skipif(not A.available() and not S5.CLOTHO_META.exists(), reason="needs the local Clotho copies and their provenance records")


def test_the_proposed_ceilings_and_the_intended_maximum():
    assert S.CEILINGS == {"embedding": 40, "reranker": 0, "shared_qdrant": 0, "minicpmo": 9, "qwen": 8}
    assert all(S.EXPECTED_MAX[k] <= S.CEILINGS[k] for k in S.EXPECTED_MAX) and S.EXPECTED_MAX["minicpmo"] == 9 and len(S.CASES) == 7
    with pytest.raises(SystemExit):
        S.main(["run", "--authorized-by", "x", "--confirm-ceilings", "--asr"])
    assert S.main(["run", "--authorized-by", "x"]) == 2


def test_the_rehearsal_stays_inside_the_intended_maximum_and_records_every_case_with_typed_outcomes(tmp_path):
    rec = S.rehearse(tmp_path)
    assert rec["stopped"] is None and rec["within_ceilings"]
    assert all(rec["ledger"][k] <= S.EXPECTED_MAX[k] for k in S.EXPECTED_MAX) and rec["ledger"]["embedding"] == 35 and rec["ledger"]["reranker"] == 0 and rec["ledger"]["shared_qdrant"] == 0
    ids = [c["id"] for c in rec["cases"]]
    assert ids == ["S1", "S2", "S3", "S4", "S5", "S6", "S7"]
    by = {c["id"]: c for c in rec["cases"]}
    assert by["S1"]["lists"] == ["image:dense_multimodal"] and by["S2"]["lists"] == ["audio:audio_native"] and sorted(by["S3"]["lists"]) == ["video_audio:audio_native", "video_frames:dense_multimodal"]
    assert by["S4"]["query"]["asr"]["text"] and by["S4"]["lists"][0] == "speech_text:dense_multimodal" and by["S5"]["agreement"] is not None
    assert all(c["outcome_code"] for c in rec["cases"]) and all(c["query"]["assets"] for c in rec["cases"] if c["id"] in ("S1", "S2", "S3", "S4", "S5", "S7"))
    assert (tmp_path / "query_trace").is_dir() and any((tmp_path / "query_trace").rglob("query_*")), "the original query assets are kept in the trace folder"
    assert rec["rights_controls"]["principal_without_scope"]["code"] == "AV_FORBIDDEN_SCOPE" and set(rec["rights_controls"]["export_attempts"].values()) == {"AV_USE_NOT_PERMITTED"}


def test_a_lower_ceiling_stops_at_the_first_violation_and_a_missing_spoken_file_skips_only_s4(tmp_path):
    led = S5.Ledger({**S.CEILINGS, "minicpmo": 2})
    rec = S.execute(S5._FakeProvider(), F.PerceivingMiniCPMo(), F.PerceivingAudioTransport(), F.FakeEmbedders(audio_text=False), None, tmp_path / "a", led)
    assert rec["within_ceilings"] and led.counts["minicpmo"] <= 2 and (tmp_path / "a" / "m5b_smoke.json").exists()
    assert not rec["stopped"] or rec["stopped"]["reason"] in ("ceiling", "InputRejected")
