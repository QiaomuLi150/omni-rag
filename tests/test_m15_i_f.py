"""Deterministic M15-I-F evaluator-contract tests."""

from types import SimpleNamespace

from research.experiments import omni_m15_i_f as mf


def test_minimal_prompt_has_no_gold_or_evaluator_labels():
    prompt = mf._minimal_prompt("Which entity is named?", "Source title: A\nThe entity is Ada.")
    assert "Ada" in prompt
    assert mf.MINIMAL_INSTRUCTION in prompt
    assert "gold" not in prompt.lower()
    assert "supporting_facts" not in prompt


def test_gold_isolation_allows_answer_in_authentic_evidence():
    prompt = mf._minimal_prompt("Which entity is named?", "Source title: A\nThe entity is Ada.")
    result = mf._gold_isolation("Which entity is named?", ["Ada"], prompt)
    assert result["prompt_gold_blind"] is True
    assert result["unexpected_alias_digest_count"] == 0


def test_gold_isolation_rejects_evaluator_material_outside_evidence():
    prompt = "User Question: Which entity?\n\nProvided Passages:\nSource title: A\nEvidence.\n\nGold answer: Ada"
    result = mf._gold_isolation("Which entity?", ["Ada"], prompt)
    assert result["prompt_gold_blind"] is False
    assert result["unexpected_alias_digest_count"] == 1


def test_prompt_parts_preserve_question_and_evidence_boundaries():
    captured = mf._minimal_prompt("What is the answer?", "Source title: A\nA passage.")
    captured = captured.replace("Provided Passages:", "Verified Evidence Blocks:")
    question, evidence = mf._prompt_parts(captured.replace("\n\nAnswer the question", "\n\nUse only the citation IDs supplied in the evidence blocks."))
    assert question == "What is the answer?"
    assert evidence == "Source title: A\nA passage."


def test_official_grade_strips_only_authorized_citation_tokens():
    grade = mf._official_grade("Ada [d1]", ["Ada"], ["d1"])
    assert grade["em"] is True
    invalid = mf.ib._strip_known_citations("Unsupported claim [not-authorized].", ["d1"])
    assert "Unsupported claim" in invalid
    assert "Ada" not in invalid


def test_substring_signal_is_not_semantic_correctness():
    grade = {"em": False, "f1": 0.5, "gold_substring_signal": True}
    assert mf._syntax_category("Ada was not the answer.", grade) == "GOLD_SUBSTRING_SIGNAL_NOT_SEMANTICALLY_VERIFIED"


def test_selection_interleaves_six_bridge_and_six_comparison():
    cases = [{"case_id": f"b{n}", "type": "bridge"} for n in range(6)] + [{"case_id": f"c{n}", "type": "comparison"} for n in range(6)]
    selected = mf._selection_cases(cases)
    assert len(selected) == 12
    assert [row["type"] for row in selected[:4]] == ["bridge", "comparison", "bridge", "comparison"]
    assert sum(row["type"] == "bridge" for row in selected) == 6
    assert sum(row["type"] == "comparison" for row in selected) == 6


def test_generation_public_record_is_hash_only():
    result = SimpleNamespace(model="fake", backend="vllm", finish_reason="stop", prompt_tokens=4, completion_tokens=2, latency_ms=3.0)
    row = mf._generation_public(result, "private prompt", "private answer", {"em": False, "f1": 0.0, "gold_substring_signal": False}, "INCORRECT_OR_UNKNOWN", 3.0, 1)
    assert "private" not in str(row)
    assert row["prompt_chars"] == len("private prompt")
    assert row["answer_chars"] == len("private answer")
