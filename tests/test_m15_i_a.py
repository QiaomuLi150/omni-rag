"""Offline M15-I-A acquisition/freeze and grading contract tests."""

from research.experiments import omni_m15_i_a as m


def test_m15i_fake_preflight_is_offline_and_passes():
    result = m.fake_preflight()
    assert result["status"] == "PASS"
    assert result["model_inference"] is False
    assert result["qdrant_writes"] == 0
    assert result["shared_service_calls"] == 0


def test_hotpot_grading_reports_em_and_token_f1_separately():
    exact = m.hotpot_grade("The Blue Whale", ["blue whale"])
    partial = m.hotpot_grade("blue animal", ["blue whale"])
    assert exact["em"] is True and exact["f1"] == 1.0
    assert partial["em"] is False and 0.0 < partial["f1"] < 1.0


def test_runtime_requests_do_not_contain_gold_or_target_filters():
    normal = m._base_request("Which city?")
    oracle = m._oracle_request("Which city?", [{"title": "A", "text": "Evidence."}])
    assert m.h._request_is_gold_blind(normal, normal["query"])
    assert m.h._request_is_gold_blind(oracle, oracle["query"])
    assert "source_context" not in normal
    assert "answer" not in oracle["source_context"]


def test_required_support_partial_loss_is_not_a_retrieval_miss():
    row = {"observed": {}, "grade": {"strict_correct": False}, "verification": {}}
    assert m._first_failure(row, {"required_support_candidate_coverage": 0.5}) == "REQUIRED_EVIDENCE_PARTIALLY_RETRIEVED"


def test_oracle_context_identity_is_stable_without_gold():
    support = [{"title": "A", "text": "One."}, {"title": "B", "text": "Two."}]
    left = m._oracle_request("Q", support)
    right = m._oracle_request("Q", support)
    assert left == right
    assert "gold" not in m._canonical(left).casefold()
