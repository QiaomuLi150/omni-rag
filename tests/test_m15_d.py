"""Offline contract tests for the M15-D DocVQA benchmark runner."""

from research.experiments.omni_m15_d import CASE_COUNT, CAPS, COMBINED_READER_CAP, DISTRACTOR_COUNT, INDEX_COUNT, _first_loss, _rank_metrics, request_for


def test_retrieval_request_is_gold_blind_and_source_unattached():
    request = request_for({"query_or_question": "what is the total shown in the document?"})
    text = repr(request).lower()
    assert "ground_truth" not in text
    assert "relevant_corpus_ids" not in text
    assert "source_asset_path" not in text
    assert "corpus_scope" in request and request["corpus_scope"] == "m15d_docvqa"


def test_frozen_counts_fit_the_isolated_index_and_live_caps():
    assert CASE_COUNT == 30 and DISTRACTOR_COUNT == 50 and INDEX_COUNT == 80
    assert CASE_COUNT <= 40
    assert CAPS["embedding"] >= CASE_COUNT
    assert CAPS["reranker"] >= CASE_COUNT
    assert CAPS["qdrant"] >= CASE_COUNT
    assert CAPS["reasoner"] + CAPS["minicpmo"] == COMBINED_READER_CAP


def test_retrieval_metrics_use_target_rank_only():
    assert _rank_metrics(["wrong", "m15d_docvqa:gold#p1"], "m15d_docvqa:gold#p1", "gold")["mrr@10"] == 0.5
    assert _rank_metrics(["wrong"], "m15d_docvqa:gold#p1", "gold")["hit@10"] == 0.0


def test_first_loss_preserves_funnel_order():
    body = {"outcome": "ANSWERED_SUPPORTED"}
    assert _first_loss(200, body, [], [], [], "target", "source", {"label": "INCORRECT"}) == "RETRIEVAL_MISS"
    assert _first_loss(200, body, ["target"], [], [], "target", "source", {"label": "INCORRECT"}) == "SELECTION_FAILURE"
    assert _first_loss(200, body, ["target"], ["target"], [], "target", "source", {"label": "INCORRECT"}) == "EVIDENCE_DELIVERY_FAILURE"
    assert _first_loss(200, body, ["target"], ["target"], ["target"], "target", "source", {"label": "INCORRECT"}) == "ANSWER_GRADING_FAILURE"


def test_runtime_cap_has_no_minicpm_path_for_docvqa():
    assert CAPS["minicpmo"] == 0
