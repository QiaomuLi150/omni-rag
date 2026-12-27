"""Reading citations out of a generated answer."""

import pytest

from src.agent.schemas import EvidenceCitation, SearchEvidence
from src.gateway.citations import declines_to_answer, parse_citations, strip_citations
from src.gateway.production_controller import ProductionMultimodalController

KNOWN = ["vidore_123", "p28f_text_point_46", "clotho_audio_472136ac", "MED-3626", "31715818", "user_image"]


def test_single_citation():
    parsed = parse_citations("Revenue rose 8% [vidore_123].", KNOWN)
    assert parsed.valid_ids == ["vidore_123"] and parsed.invalid_tokens == [] and parsed.attempted
    assert parsed.cleaned_answer == "Revenue rose 8% [vidore_123]."


def test_several_ids_in_one_bracket_are_all_accepted():
    """The format that used to be rejected outright."""
    answer = "The alarm was present [p28f_text_point_46, vidore_123, clotho_audio_472136ac]."
    parsed = parse_citations(answer, KNOWN)
    assert parsed.valid_ids == ["p28f_text_point_46", "vidore_123", "clotho_audio_472136ac"]
    assert parsed.cleaned_answer == "The alarm was present [p28f_text_point_46] [vidore_123] [clotho_audio_472136ac]."


@pytest.mark.parametrize(
    "answer",
    [
        "Yes [vidore_123; MED-3626]",
        "Yes [vidore_123 and MED-3626]",
        "Yes [vidore_123 MED-3626]",
        "Yes [vidore_123][MED-3626]",
        "Yes 【vidore_123，MED-3626】",
        "Yes [VIDORE_123, med-3626]",
    ],
)
def test_separators_brackets_and_case_variants(answer):
    assert parse_citations(answer, KNOWN).valid_ids == ["vidore_123", "MED-3626"]


def test_numeric_identifier():
    assert parse_citations("Supported [31715818]", KNOWN).valid_ids == ["31715818"]


def test_unknown_identifier_is_removed_and_reported():
    parsed = parse_citations("Answer [page_12] and more [vidore_123, doc_9].", KNOWN)
    assert parsed.valid_ids == ["vidore_123"]
    assert parsed.invalid_tokens == ["page_12", "doc_9"]
    assert "page_12" not in parsed.cleaned_answer and "doc_9" not in parsed.cleaned_answer
    assert parsed.cleaned_answer == "Answer and more [vidore_123]."


def test_ordinary_bracketed_prose_is_not_a_citation():
    parsed = parse_citations("The value [see the table above] was restated [sic].", KNOWN)
    assert not parsed.attempted
    assert parsed.cleaned_answer == "The value [see the table above] was restated [sic]."


def test_duplicate_citations_are_listed_once():
    parsed = parse_citations("A [vidore_123]. B [vidore_123, vidore_123].", KNOWN)
    assert parsed.valid_ids == ["vidore_123"]
    assert parsed.cleaned_answer == "A [vidore_123]. B [vidore_123]."


def test_answer_without_brackets():
    parsed = parse_citations("Revenue rose 8%.", KNOWN)
    assert not parsed.attempted and parsed.valid_ids == []


def test_strip_citations():
    assert strip_citations("Revenue rose 8% [vidore_123, MED-3626].") == "Revenue rose 8%."
    assert strip_citations("Kept [see above] text [user_image]") == "Kept [see above] text"


@pytest.mark.parametrize(
    "answer",
    [
        "Insufficient evidence is available to determine what was shown [p28f_text_point_46, vidore_123].",
        "[vidore_123] There is not enough information to answer the question.",
        "The provided evidence does not mention the warranty period [vidore_123].",
        "The evidence is insufficient to determine the date.",
        "I cannot determine the answer from the evidence [user_image].",
        "Unable to verify this from the supplied evidence.",
        "It is not possible to tell from the image [user_image].",
        "No relevant information was found in the evidence.",
        # The recorded live reply (2026-12-26, missing_fact_audio), then variants of its opening.
        "Sorry, I can't answer that question based on the audio provided. [av:a4f5723a1da16f59@00000000-00005000]",
        "I'm sorry, but I cannot determine that from the recording [user_audio].",
        "Unfortunately, the evidence does not mention the opening time.",
        "Sorry, I can\u2019t answer that from the evidence.",
    ],
)
def test_declined_answers_are_recognised(answer):
    assert declines_to_answer(answer)


@pytest.mark.parametrize(
    "answer",
    [
        "Revenue rose 8% [vidore_123].",
        "The evidence shows revenue rose 8% [vidore_123].",
        "No, the company did not repurchase shares [vidore_123].",
        "The chart cannot be read as a decline; it shows growth [user_image].",
        "Revenue rose 8%, although there is insufficient evidence about margins [vidore_123].",
        "Unfortunately, revenue fell 8% [vidore_123].",
        'The speaker says "Sorry, I can\'t answer that" at the start [user_audio].',
        "",
    ],
)
def test_real_answers_are_not_mistaken_for_refusals(answer):
    assert not declines_to_answer(answer)


# ---------------------------------------------------------------------------
# The controller's verifier
# ---------------------------------------------------------------------------

def _verify(answer):
    ids = ["p28f_text_point_46", "vidore_123"]
    citations = [EvidenceCitation(citation_id=i, evidence_id=i, source_name="doc", candidate_id=i) for i in ids]
    evidence = [SearchEvidence(evidence_id=i, candidate_id=i, source_id="doc", source_name="doc", modality="TEXT") for i in ids]
    controller = ProductionMultimodalController.__new__(ProductionMultimodalController)
    return controller._verify_answer(answer, citations, evidence)


def test_verifier_accepts_a_multi_id_bracket():
    ok, valid, reason, cleaned = _verify("Scanners were shown [p28f_text_point_46, vidore_123].")
    assert ok and reason == "VERIFIED"
    assert [c.candidate_id for c in valid] == ["p28f_text_point_46", "vidore_123"]
    assert all(c.citation_valid for c in valid)
    assert cleaned == "Scanners were shown [p28f_text_point_46] [vidore_123]."


def test_verifier_fails_closed_on_mixed_authorized_and_invented_identifiers():
    ok, valid, reason, cleaned = _verify("Scanners were shown [vidore_123, page_7].")
    assert not ok and valid == [] and reason == "INVALID_CITATIONS"
    assert "page_7" not in cleaned


def test_verifier_rejects_answers_with_only_invented_or_no_citations():
    assert _verify("Scanners were shown [page_7].")[:3] == (False, [], "INVALID_CITATIONS")
    assert _verify("Scanners were shown.")[:3] == (False, [], "NO_CITATIONS")
    assert _verify("   ")[:3] == (False, [], "EMPTY_ANSWER")
