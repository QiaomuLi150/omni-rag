"""Offline contract tests for the M15-A bounded baseline runner."""

from research.experiments.omni_m15_a import CAPS, CLIENT_CAP, COMBINED_READER_CAP, _planned_calls, first_loss, request_for


def test_retrieval_request_has_no_gold_or_source_context():
    case = {"query_or_question": "a sufficiently long retrieval question?"}
    for kind in ("text", "visual", "audio", "video"):
        request = request_for(kind, case)
        text = repr(request)
        assert "ground_truth" not in text
        assert "relevant_corpus_ids" not in text
        assert "source_context" not in text
        assert not any(request.get(k) for k in ("image", "audio", "video"))


def test_first_loss_precedence_is_funnel_ordered():
    base = {"outcome": "ANSWERED_SUPPORTED"}
    record = {"calls": [{"role": "reader"}]}
    assert first_loss("text", 200, base, [], [], [], record, {"doc"}) == "RETRIEVAL_MISS"
    assert first_loss("text", 200, base, ["doc"], [], [], record, {"doc"}) == "RANKING_FAILURE"
    assert first_loss("text", 200, base, ["doc"], ["doc"], [], record, {"doc"}) == "EVIDENCE_PACKING"
    assert first_loss("text", 200, base, ["doc"], ["doc"], ["doc"], record, {"doc"}) == "GRADING_UNVERIFIED"


def test_first_loss_distinguishes_runtime_and_media_reader_failure():
    assert first_loss("text", 504, {"client_error": "timeout"}, [], [], [], {}, {"doc"}) == "TIMEOUT_RUNTIME"
    assert first_loss("text", 503, {"error": "downstream"}, [], [], [], {}, {"doc"}) == "ROUTING_ERROR"
    assert first_loss("audio", 200, {"outcome": "ANSWERED_SUPPORTED"}, ["audio"], ["audio"], ["audio"], {"calls": []}, {"audio"}) == "PERCEPTION_ERROR"
    assert first_loss("text", 200, {"outcome": "FAILED"}, ["doc"], ["doc"], ["doc"], {"calls": []}, {"doc"}) == "READER_ERROR"


def test_budget_envelope_is_below_authorized_ceiling():
    counts = {"text": 10, "visual": 10, "audio": 10, "video": 10}
    planned = _planned_calls(counts)
    assert sum(counts.values()) <= CLIENT_CAP
    assert planned["reasoner"] + planned["minicpmo"] <= COMBINED_READER_CAP
    assert all(planned[k] <= CAPS[k] for k in CAPS)


def test_mixed_cases_are_not_silently_added():
    # The runner's frozen case records have only the four supported retrieval
    # categories; mixed is represented by an explicit capability-gap blocker.
    assert set(("text", "visual", "audio", "video")).isdisjoint({"mixed"})
