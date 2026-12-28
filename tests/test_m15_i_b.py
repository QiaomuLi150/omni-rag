"""Deterministic M15-I-B reader-contract audit checks."""

from research.experiments import omni_m15_i_b as m


def test_complete_support_coverage_requires_every_required_source():
    private = {
        "case": {"target_ids": ["a", "b"]},
    }
    rows = [{
        "case_id": "case",
        "required_support": {"first_stage_ranks": {"a": 1}},
        "selection": {"selected_ids": ["a"]},
    }]
    metrics = m._support_metrics(rows, private)
    assert metrics["candidate_pool_support_recall"]["successes"] == 1
    assert metrics["complete_support_coverage"]["@5"]["successes"] == 0
    assert metrics["at_least_one_support_coverage"]["@5"]["successes"] == 1


def test_citation_only_decoration_is_removed_before_hotpot_grading():
    graded = m._grade_response("Blue whale [source_1#c1]", ["blue whale"], ["source_1#c1"])
    assert graded["before_citation_strip"]["em"] is False
    assert graded["after_citation_strip"]["em"] is True
    assert graded["changed_by_intervention"] is True


def test_live_diagnostic_cannot_expand_beyond_four_pairs():
    try:
        m.live_diagnostic("test", cases=5)
    except ValueError as exc:
        assert "exactly four" in str(exc)
    else:
        raise AssertionError("live diagnostic accepted a budget above four pairs")
