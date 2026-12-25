"""Deterministic M16-C audio evidence-budget tests."""

from api.schemas import RequestOptions
from src.gateway.evidence_selectors import evaluate_audio_evidence_budget


def _candidate(candidate_id: str, score: float, native_score: float) -> dict:
    return {
        "candidate_id": candidate_id,
        "score": score,
        "first_stage_scores": {"audio_native": native_score},
    }


def test_audio_policy_is_default_off_and_request_selectable():
    assert RequestOptions().enable_audio_adaptive_budget is False
    assert RequestOptions(enable_audio_adaptive_budget=True).enable_audio_adaptive_budget is True


def test_audio_policy_expands_only_on_low_native_margin_and_preserves_order():
    candidates = [_candidate("a", 0.1, 0.60), _candidate("b", 0.99, 0.57)]
    candidates.extend(_candidate(f"c{i}", 0.2, 0.20) for i in range(18))
    original_ids = [row["candidate_id"] for row in candidates]

    budget, reason = evaluate_audio_evidence_budget(candidates)

    assert budget == 10
    assert reason == "AUDIO_EXPANDED_LOW_TOP_MARGIN"
    assert [row["candidate_id"] for row in candidates] == original_ids


def test_audio_policy_uses_native_scores_not_unrelated_score_fields():
    candidates = [_candidate("a", 0.01, 0.80), _candidate("b", 0.99, 0.60)]
    candidates.extend(_candidate(f"c{i}", 0.2, 0.20) for i in range(18))
    budget, reason = evaluate_audio_evidence_budget(candidates)
    assert budget == 5
    assert reason == "AUDIO_COMPACT_HIGH_TOP_MARGIN"


def test_audio_policy_is_bounded_by_available_candidates():
    candidates = [_candidate("a", 0.1, 0.60), _candidate("b", 0.2, 0.59)]
    budget, _ = evaluate_audio_evidence_budget(candidates)
    assert budget == 2
    assert budget <= 10


def test_audio_policy_does_not_need_query_or_gold_fields():
    candidates = [
        {"candidate_id": "a", "first_stage_scores": {"audio_native": 0.55}},
        {"candidate_id": "b", "first_stage_scores": {"audio_native": 0.54}},
    ]
    candidates.extend({"candidate_id": f"c{i}", "first_stage_scores": {"audio_native": 0.20}} for i in range(18))
    budget, reason = evaluate_audio_evidence_budget(candidates)
    assert budget == 10
    assert reason == "AUDIO_EXPANDED_LOW_TOP_MARGIN"
