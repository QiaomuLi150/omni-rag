from __future__ import annotations

import json

from research.experiments.post_m16p_aa import body as aa_body
from research.experiments.post_m16p_aa import summarize_historical
from research.experiments.post_m16p_diagnostic import old_scored_retrieved_ids, stage_ids
from research.experiments.post_m16p_reader_diagnostic import body as reader_body


def _telemetry():
    return {
        "evidence_candidate_ids": ["table:t1", "image:i2"],
        "multimodal_channel_stats": {
            "text": {"candidate_ids": ["table:t1"]},
            "visual": {"candidate_ids": ["image:i2"]},
            "_fusion": {"candidate_ids": ["table:t1", "image:i2"]},
        },
        "retrieval_trace": {
            "fusion": [{"candidate_id": "table:t1"}, {"candidate_id": "image:i2"}],
            "reranker": {
                "output_candidate_ids": ["table:t1", "image:i2"],
                "output_ranks": {"table:t1": 1, "image:i2": 2},
                "output_scores": {"table:t1": {"rerank_score": 0.9}, "image:i2": {"rerank_score": 0.8}},
            },
            "evidence_selection": {"selected_ids": ["table:t1", "image:i2"], "delivered_ids": ["table:t1", "image:i2"]},
        },
    }


def test_canonical_stages_use_cross_source_trace_when_public_evidence_is_empty():
    response = {"telemetry": _telemetry(), "evidence": []}
    assert old_scored_retrieved_ids(response) == set()
    assert stage_ids(response["telemetry"], "fused") == {"table:t1", "image:i2"}
    assert stage_ids(response["telemetry"], "reranked") == {"table:t1", "image:i2"}
    assert stage_ids(response["telemetry"], "selected") == {"table:t1", "image:i2"}


def test_diagnostic_requests_keep_gold_out_of_ordinary_body():
    row = {"qid": "q1", "question": "query"}
    ordinary = aa_body(row)
    assert ordinary["retrieval_only"] is True
    assert "evidence_replay_ids" not in ordinary["request_options"]
    assert reader_body(row, ["image:i1"])["request_options"]["evidence_replay_ids"] == ["image:i1"]
    assert "gold" not in json.dumps(ordinary).lower()


def test_historical_summary_detects_repeat_variation_without_raw_text(tmp_path):
    records = []
    for repeat, ids in ((1, ["image:i1", "image:i2"]), (2, ["image:i2", "image:i1"]), (3, ["image:i1", "image:i2"])):
        records.append({
            "qid": "q1", "repeat": repeat, "request_sha256": "req", "response": {"telemetry": {
                "retrieval_trace": {"reranker": {
                    "input_candidate_ids": ids,
                    "output_candidate_ids": ids,
                    "output_scores": {item: {"rerank_score": 0.5} for item in ids},
                }},
                "evidence_candidate_ids": ids,
            }},
        })
    path = tmp_path / "records.jsonl"
    path.write_text("\n".join(json.dumps(value) for value in records) + "\n")
    summary = summarize_historical(path)
    assert summary["question_count"] == 1
    assert summary["request_hash_identical_questions"] == 1
    assert summary["reranker_output_variation_questions"] == 1
    assert summary["reader_generations"] == 0
