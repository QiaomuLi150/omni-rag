"""CPU-only contracts for M16-K official scoring and stage attribution."""

from research.experiments.m16k_forensics import (
    extract_leading_answer,
    official_list_em,
    official_list_f1,
    score_case,
)


def test_official_list_scoring_is_order_insensitive_and_normalizes_numbers():
    assert official_list_em(["two", "Alice"], ["Alice", "2"]) == 1.0
    assert official_list_f1(["two"], ["2"]) == 1.0


def test_diagnostic_answer_extraction_does_not_change_historical_raw_score():
    raw = "Yes, the evidence supports this conclusion [text:s1]."
    assert extract_leading_answer(raw) == "yes"


def test_first_loss_requires_complete_support_before_reader_attribution():
    gold = {
        "qid": "q1",
        "split": "independent_held_out",
        "question": "Does the image show the item in the text?",
        "question_type": "Compose(ImageQ,TextQ)",
        "required_modalities": ["image", "text"],
        "answers": [{"answer": "yes"}],
        "supporting_context": [
            {"doc_id": "img1", "doc_part": "image"},
            {"doc_id": "txt1", "doc_part": "text"},
        ],
    }
    response = {
        "outcome": "ANSWERED_SUPPORTED",
        "status": "ANSWERED",
        "abstained": False,
        "answer": "Yes [text:txt1]",
        "evidence": [],
        "citations": [],
        "telemetry": {
            "multimodal_channel_stats": {
                "text": {"candidate_ids": ["text:txt1"]},
                "visual": {"candidate_ids": ["image:img1"]},
                "_fusion": {"candidate_ids": ["text:txt1"]},
            },
            "reader_dispatches": [{
                "terminal_state": "COMPLETED",
                "evidence_contract": {
                    "selected_evidence_ids": ["text:txt1"],
                    "delivered_canonical_evidence_ids": ["text:txt1"],
                },
            }],
        },
    }
    row = {"state": "completed", "http_status": 200, "arm": "cross_source", "qid": "q1", "response": response}
    result = score_case(row, gold)
    assert result["first_loss"] == "RRF_FUSION"
    assert result["stages"]["stage_complete"]["channel_union"] is True
    assert result["stages"]["stage_complete"]["delivered"] is False
