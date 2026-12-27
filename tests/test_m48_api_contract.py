"""The HTTP response carries the class of the result, and a failure is not reported as an abstention."""

from __future__ import annotations

from api.schemas import SearchResponse


def test_the_new_fields_have_defaults_for_older_producers():
    built = SearchResponse(request_id="r", status="ANSWERED", outcome="ANSWERED_SUPPORTED", answer="a",
                           controller_sufficient=True, stop_reason="EVIDENCE_SUFFICIENT")
    assert (built.outcome_class, built.degraded, built.degradations) == ("ANSWERED", False, [])
