"""Deterministic M15-G8 benchmark-integrity and grading tests."""

from research.experiments import omni_m15_g8 as g8


def test_g8_inventory_does_not_promote_source_distinct_exposed_rows():
    rows = [
        {
            "task_family": "RETRIEVAL_ENABLED_DOCUMENT_QA",
            "local_case_count": 10,
            "source_distinct_count": 10,
            "authentic_label_type": ["answer_aliases"],
            "validation_status": "PRIOR_EXPOSED_DIAGNOSTIC",
        },
        {
            "task_family": "TEXT_RETRIEVAL",
            "local_case_count": 20,
            "source_distinct_count": 20,
            "authentic_label_type": ["relevant_corpus_scores"],
            "validation_status": "AVAILABLE_HISTORICAL_RETRIEVAL_ONLY",
        },
    ]
    audit = g8.eligibility_audit(rows)
    assert audit["eligible_qa_case_count"] == 0
    assert audit["decision"] == "NO_ELIGIBLE_SOURCE_DISTINCT_QA"
    assert audit["counts_by_category"] == {"PRIOR_EXPOSED_DIAGNOSTIC": 10, "RETRIEVAL_ONLY": 20}


def test_g8_explicitly_eligible_qa_row_can_enter_audit():
    row = {
        "task_family": "TEXT_RAG_QA",
        "local_case_count": 3,
        "source_distinct_count": 3,
        "authentic_label_type": ["numeric_or_text_answer"],
        "validation_status": "ELIGIBLE_NEW_DEVELOPMENT",
    }
    audit = g8.eligibility_audit([row])
    assert audit["eligible_qa_case_count"] == 3
    assert audit["eligible_qa_rows"][0]["eligible_for_m15_g8"] is True


def test_g8_gold_leakage_rejects_gold_fields_and_target_injection():
    clean = {"query": "What is the total?", "scope": "isolated"}
    assert g8.gold_leakage_check(clean, clean["query"], ["42"])["gold_blind"] is True
    leaked = {**clean, "filters": {"target_page": "page-1"}, "gold_answer": "42"}
    result = g8.gold_leakage_check(leaked, clean["query"], ["42"])
    assert result["gold_blind"] is False
    assert "gold_answer" in result["forbidden_fields"]
    assert result["target_injection"] is True


def test_g8_question_overlap_does_not_count_as_gold_leakage():
    request = {"query": "What is 42?", "scope": "isolated"}
    assert g8.gold_leakage_check(request, request["query"], ["42"])["gold_blind"] is True


def test_g8_task_family_metrics_stay_separate():
    matrix = g8.task_family_matrix([
        {"task_family": "TEXT_RAG_QA", "datasets": ["FinQA"], "eligibility_reason": "eligible", "eligible_for_m15_g8": True},
        {"task_family": "TEXT_RETRIEVAL", "datasets": ["NFCorpus"], "eligibility_reason": "relevance only", "eligible_for_m15_g8": False},
    ])
    assert matrix["families"][0]["primary_metric"] == "strict_correctness_and_task_appropriate_score"
    assert matrix["families"][1]["primary_metric"] == "recall_hit_mrr_ndcg"


def test_g8_exact_and_unverified_grading():
    exact = g8.score_qa_answer("42", ["42"], "TEXT_RAG_QA")
    assert exact["status"] == "GRADED"
    assert exact["strict_correct"] is True
    unknown = g8.score_qa_answer("42", [], "TEXT_RAG_QA")
    assert unknown == {"status": "UNVERIFIED", "strict_correct": None, "anls": None, "reason": "no_authentic_gold_aliases"}


def test_g8_failure_classifier_does_not_invent_missing_stages():
    assert g8.classify_first_failure({"routing_ok": True}) == "UNVERIFIED"
    assert g8.classify_first_failure({"routing_ok": True, "retrieval_target_present": False}) == "RETRIEVAL_MISS"
    assert g8.classify_first_failure({"routing_ok": True, "retrieval_target_present": True, "retrieved_relevant": True, "selected_relevant": False}) == "RERANKING_LOSS"
    assert g8.classify_first_failure({"routing_ok": True, "retrieval_target_present": True, "selected_relevant": True, "delivered_relevant": False}) == "NATIVE_EVIDENCE_DELIVERY_FAILURE"
    assert g8.classify_first_failure({"routing_ok": True, "retrieval_target_present": True, "selected_relevant": True, "delivered_relevant": True, "reader_invoked": True, "correct": False}) == "READER_INCORRECT"


def test_g8_reader_trace_is_privacy_aware():
    trace = g8.reader_stage_observation({
        "route": "QWEN_TEXT",
        "reader_input_fingerprint": "a" * 64,
        "reader_input_fingerprint_status": "RECORDED",
        "prompt": "private question",
        "source_text": "private source",
    })
    assert trace["reader_input_fingerprint"] == "a" * 64
    assert trace["raw_prompt_recorded"] is False
    assert trace["raw_source_text_recorded"] is False
    assert "prompt" not in trace
    assert "source_text" not in trace


def test_g8_fake_provider_preflight_has_no_shared_calls():
    result = g8.fake_provider_preflight()
    assert result["status"] == "PASS"
    assert result["shared_service_calls"] == 0
    assert result["model_inference"] is False
    assert result["qdrant_writes"] == 0


def test_g8_live_gate_refuses_empty_manifest(tmp_path):
    manifest = {
        "schema": "test",
        "eligible_case_count": 0,
        "cases": [],
        "block_reason": "no eligible cases",
    }
    manifest["manifest_sha256"] = g8.digest(manifest)
    g8._write(tmp_path / "frozen_qa_manifest.json", manifest)
    result = g8.live(tmp_path, "test")
    assert result["status"] == "BLOCKED_NO_ELIGIBLE_QA"
    assert result["gateway_requests"] == 0
    assert result["no_real_model_inference"] is True
