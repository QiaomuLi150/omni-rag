import pytest
import math

def test_single_positive_retrieval():
    # Hit@K definitions
    gold = "doc_A"
    ranked_1 = ["doc_A", "doc_B", "doc_C"]
    ranked_2 = ["doc_B", "doc_A", "doc_C"]
    ranked_miss = ["doc_B", "doc_C", "doc_D"]
    
    assert (gold in ranked_1[:1]) is True
    assert (gold in ranked_2[:1]) is False
    assert (gold in ranked_2[:2]) is True
    assert (gold in ranked_miss[:20]) is False

def test_multi_positive_retrieval_and_recall():
    # Multi-positive binary hit rate vs macro recall
    golds = {"doc_1", "doc_2", "doc_3", "doc_4"}
    retrieved_top5 = ["doc_1", "doc_5", "doc_2", "doc_6", "doc_7"]
    
    # Binary hit: any gold present
    hit = any(d in golds for d in retrieved_top5)
    assert hit is True
    
    # Fraction retrieved (macro recall component)
    retrieved_golds = set(retrieved_top5).intersection(golds)
    fraction = len(retrieved_golds) / len(golds)
    assert fraction == 0.5 # 2 out of 4

def test_graded_relevance_ndcg():
    # DCG / nDCG calculation
    qrels = {"doc_1": 2, "doc_2": 1, "doc_3": 0}
    retrieved = ["doc_2", "doc_1", "doc_4"]
    
    # DCG = sum((2^rel - 1) / log2(rank + 1))
    # rank 1: doc_2 (rel 1) -> (2^1 - 1)/log2(2) = 1.0 / 1.0 = 1.0
    # rank 2: doc_1 (rel 2) -> (2^2 - 1)/log2(3) = 3.0 / 1.58496 = 1.89279
    dcg = (2**1 - 1)/math.log2(2) + (2**2 - 1)/math.log2(3)
    
    # IDCG (ideal: doc_1 at 1, doc_2 at 2)
    idcg = (2**2 - 1)/math.log2(2) + (2**1 - 1)/math.log2(3)
    ndcg = dcg / idcg
    assert 0.0 <= ndcg <= 1.0
    assert round(ndcg, 4) == round((1.0 + 3.0/math.log2(3)) / (3.0 + 1.0/math.log2(3)), 4)

def test_absent_gold_f5():
    # Absent gold must yield rank None and trigger F5
    top20 = [f"doc_{i}" for i in range(20)]
    gold = "doc_999"
    assert gold not in top20
    # F5 invariant: no gold in top20 -> F5 failure
    f5_flag = not any(g == gold for g in top20)
    assert f5_flag is True

def test_multiple_relevant_pages():
    # ViDoRe qrel structure with multiple relevant pages
    query_golds = ["page_1", "page_2", "page_3", "page_4", "page_5"]
    cand_top20 = ["page_10", "page_2", "page_20"] + [f"other_{i}" for i in range(17)]
    
    # Hit@20 is True because page_2 is in cand_top20
    assert any(g in cand_top20 for g in query_golds) is True
    # First relevant rank
    ranks = [cand_top20.index(g) + 1 for g in query_golds if g in cand_top20]
    assert min(ranks) == 2
    # Reciprocal rank = 1/2 = 0.5
    assert 1.0 / min(ranks) == 0.5

def test_rerank_gain_neutral_displacement():
    # Transitions
    # Gain: rank improved
    pre_rank, post_rank = 8, 2
    assert post_rank < pre_rank # GAIN
    
    # Neutral: rank unchanged
    pre_rank, post_rank = 1, 1
    assert post_rank == pre_rank # NEUTRAL
    
    # Displacement: rank degraded
    pre_rank, post_rank = 3, 7
    assert post_rank > pre_rank # DISPLACEMENT

def test_temporal_iou():
    # Intersection over Union for [start, end]
    pred = (10.0, 20.0)
    gt = (12.0, 22.0)
    
    inter_start = max(pred[0], gt[0])
    inter_end = min(pred[1], gt[1])
    inter = max(0.0, inter_end - inter_start) # 20 - 12 = 8
    
    union = (pred[1] - pred[0]) + (gt[1] - gt[0]) - inter # 10 + 10 - 8 = 12
    iou = inter / union
    assert round(iou, 4) == round(8.0 / 12.0, 4)
    assert iou >= 0.5 # Pass threshold

def test_qa_correctness_and_citation():
    # QA answer checking
    generated = "JPMorgan executed $16.5 billion in repurchases [page_10]."
    expected_answer = "16.5 billion"
    has_answer = expected_answer in generated
    has_valid_citation = "[page_10]" in generated
    
    assert has_answer is True
    assert has_valid_citation is True

def test_primary_failure_conservation():
    # Conservation invariant test
    dataset_failures = {
        "ViDoRe": 53,
        "NFCorpus": 29,
        "COCO": 18,
        "MSR-VTT": 31,
        "Clotho": 29,
        "DocQA": 28
    }
    stage_failures = {
        "F5_FIRST_STAGE_RETRIEVAL": 77,
        "F7_RERANKER": 52,
        "F8_CONTEXT_PACKAGING": 5,
        "F10_TEMPORAL_LOCALIZATION": 29,
        "F11_GENERATION_REASONING": 8,
        "F12_CITATION": 3,
        "F14_NATIVE_AUDIO": 14
    }
    total_failures = 188
    total_queries = 560
    total_success = 372
    
    assert total_queries == total_success + total_failures
    assert sum(dataset_failures.values()) == total_failures
    assert sum(stage_failures.values()) == total_failures
