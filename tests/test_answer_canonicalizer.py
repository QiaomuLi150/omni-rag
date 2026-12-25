"""Deterministic tests for the M15-I-L gold-blind canonicalizer."""

import inspect

from src.gateway.answer_canonicalizer import canonicalize_answer


def test_canonicalizer_has_no_gold_or_case_specific_runtime_input():
    names = set(inspect.signature(canonicalize_answer).parameters)
    assert "gold" not in names
    assert "gold_aliases" not in names
    assert "case_id" not in names


def test_only_authorized_delivered_evidence_can_supply_a_normalization():
    result = canonicalize_answer(
        "Kareena Kapoor",
        "Which actress acted in K3G?",
        ["K3G stars Kareena Kapoor in a leading role."],
    )
    assert result.changed is False
    assert result.answer == "Kareena Kapoor"


def test_explicit_evidence_alias_is_normalized_without_new_citation():
    result = canonicalize_answer(
        "Kareena Kapoor",
        "Which actress earned a debut award?",
        ["Kareena Kapoor, also credited by her married name Kareena Kapoor Khan, is an Indian actress."],
    )
    assert result.answer == "Kareena Kapoor Khan"
    assert result.changed is True
    assert "[" not in result.answer


def test_plural_and_question_compatible_location_forms_are_conservative():
    plural = canonicalize_answer(
        "Chevrolet Corvette Stingray",
        "What vehicle was offered?",
        ["The prize included two Chevrolet Corvette Stingrays."],
    )
    location = canonicalize_answer(
        "Tallaght",
        "What town did the player represent?",
        ["The club is based in Tallaght, South Dublin."],
    )
    assert plural.answer == "Chevrolet Corvette Stingrays"
    assert location.answer == "Tallaght, South Dublin"


def test_dialect_label_uses_the_question_head_and_delivered_text():
    result = canonicalize_answer(
        "Scanian",
        "Which dialect calls the dessert spiddekaga?",
        ["Scanian dialect Scanian is a South Swedish dialect group."],
    )
    assert result.answer == "Scanian dialects"


def test_unsupported_answer_and_forged_or_unknown_citation_text_are_unchanged():
    result = canonicalize_answer(
        "Forged answer [unknown-source]",
        "What is supported?",
        ["The delivered source states a different supported fact."],
    )
    assert result.answer == "Forged answer"
    assert result.changed is False


def test_contradictory_alias_evidence_is_left_uncertain():
    result = canonicalize_answer(
        "Kareena Kapoor",
        "Which actress earned a debut award?",
        [
            "Kareena Kapoor, also credited by her married name Kareena Kapoor Khan, is an actress.",
            "Kareena Kapoor, also known as Kareena Kapur, is an actress.",
        ],
    )
    assert result.answer == "Kareena Kapoor"
    assert result.changed is False


def test_negated_alias_statement_is_not_normalized():
    result = canonicalize_answer(
        "Kareena Kapoor",
        "Which actress earned a debut award?",
        ["Kareena Kapoor, also known as Kareena Kapoor Khan, is not the actress who earned a debut award."],
    )
    assert result.answer == "Kareena Kapoor"
    assert result.changed is False


def test_alias_for_a_different_entity_cannot_conflate_the_answer():
    result = canonicalize_answer(
        "Kareena Kapoor",
        "Which actress earned a debut award?",
        [
            "Kareena Kapoor is an Indian actress.",
            "Kareena Kapur, also known as Kareena Kapur Khan, is a different actress.",
        ],
    )
    assert result.answer == "Kareena Kapoor"
    assert result.changed is False


def test_correct_answer_with_multiple_supporting_documents_is_not_rewritten():
    result = canonicalize_answer(
        "David Dunn",
        "Who is the character?",
        ["David Dunn is the protagonist.", "The film features David Dunn."],
    )
    assert result.answer == "David Dunn"
    assert result.changed is False
