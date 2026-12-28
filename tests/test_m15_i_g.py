"""Deterministic M15-I-G runner and isolation checks."""

import json

from research.experiments import omni_m15_i_g as ig
from src.gateway.typed_answer_contract import CONTRACT_ANSWER_CITATIONS, CONTRACT_ANSWER_ONLY


def test_typed_prompts_are_gold_blind_and_citation_scoped():
    answer_prompt = ig._typed_prompt("Which entity?", "Source title: A\nAda is named.", CONTRACT_ANSWER_ONLY, [])
    citation_prompt = ig._typed_prompt("Which entity?", "Source title: A\nAda is named.", CONTRACT_ANSWER_CITATIONS, ["authorized_id"])
    for prompt in (answer_prompt, citation_prompt):
        assert "ground_truth" not in prompt and "answer_aliases" not in prompt and "supporting_facts" not in prompt
    assert "authorized_id" in citation_prompt
    assert "citations" not in answer_prompt.split("Return a JSON object", 1)[1].split("The answer", 1)[0]


def test_contract_stats_distinguish_valid_missing_and_invalid_citations():
    valid = ig._contract_stats(json.dumps({"answer": "Ada", "citations": ["authorized"], "status": "answered"}), CONTRACT_ANSWER_CITATIONS, ["authorized"])
    missing = ig._contract_stats(json.dumps({"answer": "Ada", "citations": [], "status": "answered"}), CONTRACT_ANSWER_CITATIONS, ["authorized"])
    invalid = ig._contract_stats(json.dumps({"answer": "Ada", "citations": ["forged"], "status": "answered"}), CONTRACT_ANSWER_CITATIONS, ["authorized"])
    assert valid["schema_valid"] and valid["citation_authorized"]
    assert missing["missing_citation"] and not missing["schema_valid"]
    assert invalid["invalid_citation"] and not invalid["schema_valid"]


def test_answer_only_contract_has_no_citation_authorization_claim():
    stats = ig._contract_stats(json.dumps({"answer": "Ada", "status": "answered"}), CONTRACT_ANSWER_ONLY, [])
    assert stats["schema_valid"] is True
    assert stats["citation_authorized"] is None


def test_direct_budget_and_case_shape_are_bounded():
    assert ig.MAX_CASES == 12
    assert ig.MAX_GENERATIONS == 36
    assert ig.CANARY_CASES == 2


def test_public_result_does_not_include_raw_response_text():
    result = ig._public_result(
        case_id="case", case_type="bridge", arm="B_typed_answer_only", prompt="private prompt", evidence="private evidence",
        raw="private response", result=None, answer="private answer", status="answered",
        stats={"schema_valid": True, "grade": {"em": False, "f1": 0.0}}, elapsed_ms=1.0, call_index=1,
    )
    serialized = json.dumps(result)
    assert "private prompt" not in serialized
    assert "private evidence" not in serialized
    assert "private response" not in serialized
    assert "private answer" not in serialized
