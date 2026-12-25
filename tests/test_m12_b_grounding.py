"""M12-B deterministic grounding and citation mutations.

No test in this module constructs a model client or calls a service.
"""

from __future__ import annotations

import pytest

from src.agent.controller import AgentController
from src.agent.schemas import EvidenceCitation
from src.omni.grounding import ground_answer


PAGE = {
    "page:chart": {
        "text": "page image of a chart titled Russians Overwhelmingly Support Policies; 83% approve",
        "channel": "document",
        "origin": "original",
        "kind": "page_image",
    }
}

NUMERIC = {
    "doc:finqa": {
        "text": "Net revenues from debt securities and loans were $1,947 million; total net revenues were $7,018 million.",
        "channel": "document",
        "origin": "original",
        "kind": None,
    }
}

GOOD = (
    "Net revenues from debt securities and loans were $1,947 million [doc:finqa]. "
    "Total net revenues were $7,018 million [doc:finqa]. "
    "The share was (1,947 / 7,018) × 100 = 27.7% [doc:finqa]."
)


def test_document_chart_title_is_not_recording_metadata():
    answer = 'According to the chart titled "Russians Overwhelmingly Support Policies," 83% approve [page:chart].'
    result = ground_answer(answer, "What percentage approve?", PAGE, typed_attribution=True)
    assert not result["withheld"]
    assert "83%" in result["kept_answer"]
    assert result["claims"][0]["metadata_as_perception"] is False


def test_audio_metadata_attribution_remains_withheld():
    audio = {
        "obs:audio": {
            "text": "a steady hum",
            "channel": "av",
            "origin": "model_derived",
            "kind": "heard",
        }
    }
    result = ground_answer("The recording's title says it is a steady hum [obs:audio].", "what is heard", audio, typed_attribution=True)
    assert [w["status"] for w in result["withheld"]] == ["attribution_mismatch"]


@pytest.mark.parametrize(
    ("mutation", "expected_status"),
    [
        ("31.2%", "figure_not_in_cited"),
        ("(1,111 / 7,018)", "figure_not_in_cited"),
        ("(7,018 / 1,947) × 100 = 27.7%", "figure_not_in_cited"),
        ("27.7 million", "figure_not_in_cited"),
        ("27.7429%", "figure_not_in_cited"),
        ("(1,947 / 7,018) × 100 = 27.7% [unrelated]", "invalid_citation"),
    ],
)
def test_numeric_mutations_are_not_fully_verified(mutation: str, expected_status: str):
    mutated = GOOD.replace("(1,947 / 7,018) × 100 = 27.7%", mutation)
    result = ground_answer(mutated, "What share of total net revenues came from debt securities and loans?", NUMERIC, derived=True)
    last = result["claims"][-1]
    assert last["keep"] is False
    assert last["status"] == expected_status
    assert "27.7" not in (last.get("derived_figures") or {})


def test_valid_derived_figure_survives_with_explicit_qualification():
    result = ground_answer(GOOD, "What share of total net revenues came from debt securities and loans?", NUMERIC, derived=True)
    last = result["claims"][-1]
    assert last["keep"] is True
    assert last["support_layers"]["arithmetic_consistency"] == "verified"
    assert last["support_layers"]["operand_selection"] == "not_performed"
    assert "choice of figures was not" in result["kept_answer"]


class _ExplodingGateway:
    def generate(self, *args, **kwargs):
        raise AssertionError("citation validation must not call a model")


def test_invalid_citation_cleanup_is_offline_and_preserves_valid_markers():
    controller = AgentController(gateway=_ExplodingGateway())
    valid = [EvidenceCitation(citation_id="c1", evidence_id="ev1", source_name="doc.txt")]
    cleaned, active = controller.validate_citations("Supported claim [c1]. Fabricated claim [c99].", valid)
    assert cleaned == "Supported claim [c1]. Fabricated claim ."
    assert [c.citation_id for c in active] == ["c1"]


def test_invalid_citation_cleanup_cannot_turn_an_unsupported_claim_into_grounded_text():
    delivered = {"doc:a": {"text": "The supported value is 7.", "channel": "document", "origin": "original", "kind": None}}
    result = ground_answer("The supported value is 7 [doc:a]. Fabricated value is 99 [doc:missing].", "what value?", delivered)
    assert result["kept_answer"] == "The supported value is 7 [doc:a]."
    assert result["claims"][-1]["status"] == "invalid_citation" and result["claims"][-1]["keep"] is False
    assert result["all_withheld"] is False and result["n_withheld"] == 1
