"""Offline M16-N canonical-answer release and scorer compatibility tests."""

import json

import pytest

from research.experiments.m16k_forensics import official_list_em, official_list_f1
from research.experiments.m16n_offline_release import replay
from src.gateway.typed_answer_contract import (
    ANSWERED,
    CONTRACT_ANSWER_CITATIONS,
    INSUFFICIENT_EVIDENCE,
    TypedContractError,
    parse,
)


def _typed(answer, citations=("d1",), status=ANSWERED):
    return parse(
        json.dumps({"answer": answer, "citations": list(citations), "status": status}),
        CONTRACT_ANSWER_CITATIONS,
        ["d1", "d2"],
    )


def test_typed_contract_keeps_multi_value_answer_content_without_gold_knowledge():
    value = _typed("12; 18", ("d1",))
    assert value.answer == "12; 18"
    assert value.citations == ("d1",)


@pytest.mark.parametrize(
    "payload",
    [
        {"answer": "", "citations": ["d1"], "status": ANSWERED},
        {"answer": "wrong", "citations": [], "status": INSUFFICIENT_EVIDENCE},
        {"answer": ["a", "b"], "citations": ["d1"], "status": ANSWERED},
        {"answer": "a", "citations": ["forged"], "status": ANSWERED},
    ],
)
def test_empty_invalid_malformed_and_unauthorized_outputs_fail_closed(payload):
    with pytest.raises(TypedContractError):
        parse(json.dumps(payload), CONTRACT_ANSWER_CITATIONS, ["d1", "d2"])


def test_official_scorer_sees_canonical_value_but_not_attached_citation():
    assert official_list_em("blue", ["blue"]) == 1.0
    assert official_list_em("blue [d1]", ["blue"]) == 0.0
    assert official_list_em("12", ["12"]) == 1.0
    assert official_list_em("12; 18", ["12", "18"]) == 0.0
    assert official_list_f1("12", ["12", "18"]) == 0.5


def test_offline_replay_releases_citations_without_model_calls(tmp_path):
    live = tmp_path / "live" / "cases"
    live.mkdir(parents=True)
    (live / "q1.json").write_text(
        json.dumps(
            {
                "qid": "q1",
                "state": "completed",
                "http_status": 200,
                "response": {
                    "answer": "blue [d1]",
                    "outcome": "ANSWERED_SUPPORTED",
                    "abstained": False,
                    "telemetry": {"typed_contract": {"enabled": True, "status": "answered", "citations": ["d1"]}},
                },
            }
        )
    )
    (live / "q2.json").write_text(
        json.dumps(
            {
                "qid": "q2",
                "state": "completed",
                "http_status": 200,
                "response": {
                    "answer": "Unable to answer request: insufficient evidence.",
                    "outcome": "ABSTAINED_NO_EVIDENCE",
                    "abstained": True,
                    "telemetry": {"typed_contract": {"enabled": True, "status": "insufficient_evidence", "citations": []}},
                },
            }
        )
    )
    evaluator = tmp_path / "evaluator.jsonl"
    evaluator.write_text(
        "\n".join(
            [
                json.dumps({"qid": "q1", "question": "q", "answers": [{"answer": "blue"}]}),
                json.dumps({"qid": "q2", "question": "q", "answers": [{"answer": "red"}]}),
            ]
        )
        + "\n"
    )
    output = tmp_path / "replay.jsonl"
    summary = replay(tmp_path / "live", evaluator, output)
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert summary["records"] == 2
    assert summary["model_calls"] == 0
    assert summary["formatting_only_false_negatives_repaired"] == 1
    assert summary["canonical_em"] == 1
    assert rows[0]["canonical_answer"] == "blue"
    assert rows[0]["reconstructed_typed"]["citations"] == ["d1"]
    assert rows[1]["classification"] == "ABSTAINED_NO_PRODUCED_ANSWER"
