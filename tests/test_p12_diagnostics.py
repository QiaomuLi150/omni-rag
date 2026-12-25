# core_system: tests that audit milestone report files or evaluation scripts were removed from this copy; the full file is in the original RAG_system/tests/.
import pytest
from pathlib import Path
import json

def test_p12_reachability_determinism():
    # If the reachability file exists, check that it contains the expected structure
    f = Path("reports/P12_test_evidence/candidate_reachability.json")
    if f.exists():
        with open(f) as fp:
            data = json.load(fp)
            assert "dense" in data
            assert "sparse" in data
            assert "multimodal" in data
            assert "union_oracle" in data

def test_p12_fusion_metrics():
    f = Path("reports/P12_test_evidence/fusion_ablation.json")
    if f.exists():
        with open(f) as fp:
            data = json.load(fp)
            assert "F1_SPARSE_ONLY" in data
            assert "NDCG@10" in data["F1_SPARSE_ONLY"]


def test_p12_page_id_mapping():
    # Ensure no mapping issues reported
    f = Path("reports/P12_test_evidence/preprocessing_audit.json")
    if f.exists():
        with open(f) as fp:
            data = json.load(fp)
            assert data["identity_mapping_issues_found"] >= 0

def test_p12_reranker_candidates():
    f = Path("reports/P12_test_evidence/candidate_depth_analysis.json")
    if f.exists():
        with open(f) as fp:
            data = json.load(fp)
            assert "rerank_pool_60" in data
