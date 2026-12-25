"""
tests/test_p26_adaptive_completion.py

Milestone P26 Reliability and Boundary Safety Tests:
1. Infinite expansion prevention & loop guards
2. Duplicate candidate deduplication
3. Strict document boundary protection (no cross-filing contamination)
4. Malformed page index robustness
5. Deadline exhaustion protection (ESCALATION_SKIPPED_DEADLINE)
6. Bounded evidence context ceilings (no huge prompts or OOM)
7. Graceful fallback on expansion failure (PAGE_EXPANSION_FAILED)
"""

import unittest
from unittest.mock import MagicMock, patch
import pytest

from src.gateway.production_controller import (
    ProductionMultimodalController,
    ProductionRoute,
    COMPARISON_PATTERN,
)


class TestP26AdaptiveCompletion(unittest.TestCase):

    def setUp(self):
        self.ctrl = ProductionMultimodalController()

    def test_adaptive_k_trigger_signals(self):
        """Test that low confidence triggers escalation while confident top match does not."""
        # Low top-1 score -> triggers
        cands_low = [{"score": 0.51, "source_id": "doc1", "page": 10}]
        trig, reason = self.ctrl._evaluate_adaptive_k_trigger(cands_low, "What was revenue?", 10.0)
        self.assertTrue(trig)
        self.assertIn("LOW_TOP1_CONFIDENCE", reason)

        # High top-1 score without scatter -> fast path
        cands_high = [{"score": 0.95, "source_id": "doc1", "page": 10}]
        trig, reason = self.ctrl._evaluate_adaptive_k_trigger(cands_high, "What was revenue?", 10.0)
        self.assertFalse(trig)
        self.assertEqual(reason, "CONFIDENT_FAST_PATH")

        # High top-1 score with high multi-document scatter and comparison query -> triggers
        cands_scatter = [{"score": 0.92, "source_id": f"bank_{i}", "page": i} for i in range(6)]
        trig, reason = self.ctrl._evaluate_adaptive_k_trigger(cands_scatter, "Compare Bank A versus Bank B", 10.0)
        self.assertTrue(trig)
        self.assertIn("MULTI_DOC_SCATTER", reason)

    def test_deadline_exhaustion_guard(self):
        """Test that when remaining request budget is < 2.0s, escalation is skipped."""
        cands = [{"score": 0.50, "source_id": "doc1", "page": 10}]
        trig, reason = self.ctrl._evaluate_adaptive_k_trigger(cands, "Low score query", 1.2)
        self.assertFalse(trig)
        self.assertEqual(reason, "ESCALATION_SKIPPED_DEADLINE")

    def test_expansion_skips_when_deadline_insufficient(self):
        """Test that neighbor expansion is skipped if remaining budget < 1.5s."""
        cands = [{"id": "c1", "source_id": "doc1", "page": 10, "content": "text"}]
        merged, meta = self.ctrl._expand_document_page_neighbors(cands, remaining_budget_sec=1.1)
        self.assertEqual(meta["status"], "EXPANSION_SKIPPED_DEADLINE")
        self.assertEqual(len(merged), 1)

    def test_page_expansion_boundary_guards(self):
        """Test that page expansion never expands p < 1 and never crosses source document boundaries."""
        mock_client = MagicMock()
        mock_engine = MagicMock()
        mock_engine.client = mock_client
        self.ctrl.document_search_engine = mock_engine

        # Page 1 anchor: only p+1 (page 2) should be queried, p=0 must be skipped
        cands = [{"id": "c1", "source_id": "bank_2024", "page": 1, "content": "page 1 text"}]
        mock_client.scroll.return_value = ([], None)

        merged, meta = self.ctrl._expand_document_page_neighbors(cands, remaining_budget_sec=10.0)

        # Verify scroll calls: only page 2 must be queried, page 0 should never be queried
        queried_pages = []
        for call in mock_client.scroll.call_args_list:
            flt = call[1].get("scroll_filter") or call[0][1]
            for cond in flt.must:
                if cond.key == "page_number":
                    queried_pages.append(cond.match.value)

        self.assertNotIn(0, queried_pages)
        self.assertNotIn(-1, queried_pages)
        if queried_pages:
            self.assertEqual(queried_pages, [2])

    def test_duplicate_loop_and_id_deduplication(self):
        """Test that if neighbor page is already in candidate pool, it is never duplicated."""
        mock_client = MagicMock()
        mock_engine = MagicMock()
        mock_engine.client = mock_client
        self.ctrl.document_search_engine = mock_engine

        # Candidate pool already has page 10 and page 11 from the same document
        cands = [
            {"id": "c10", "source_id": "doc1", "page": 10, "content": "p10 text"},
            {"id": "c11", "source_id": "doc1", "page": 11, "content": "p11 text"},
        ]

        merged, meta = self.ctrl._expand_document_page_neighbors(cands, remaining_budget_sec=10.0)

        # Page 11 is already in seen_doc_pages, so scroll should not be called for page 11
        for call in mock_client.scroll.call_args_list:
            flt = call[1].get("scroll_filter")
            for cond in flt.must:
                if cond.key == "page_number":
                    self.assertNotEqual(cond.match.value, 11)

    def test_malformed_page_indexes_robustness(self):
        """Test that non-integer, None, or string pages do not cause unhandled crashes."""
        cands = [
            {"id": "c1", "source_id": "doc1", "page": "invalid_page", "content": "text"},
            {"id": "c2", "source_id": "doc2", "page": None, "content": "text"},
            {"id": "c3", "source_id": None, "page": 5, "content": "text"},
        ]
        # Should execute cleanly without raising exception
        merged, meta = self.ctrl._expand_document_page_neighbors(cands, remaining_budget_sec=10.0)
        self.assertIsInstance(merged, list)
        self.assertEqual(len(merged), 3)

    def test_bounded_evidence_context_ceilings(self):
        """Test that evidence assembly strictly respects max_evidence_segments ceiling."""
        large_candidate_pool = [
            {"id": f"c_{i}", "source_id": f"doc_{i}", "page": i, "content": f"text {i}", "rerank_score": 1.0 - i*0.01}
            for i in range(30)
        ]
        evidence, citations = self.ctrl._assemble_evidence(
            large_candidate_pool, ProductionRoute.QWEN_TEXT, max_segments=5
        )
        self.assertEqual(len(evidence), 5)
        self.assertEqual(len(citations), 5)

        # Test diagnostic budget 7 and 10
        ev_7, _ = self.ctrl._assemble_evidence(large_candidate_pool, ProductionRoute.QWEN_TEXT, max_segments=7)
        self.assertEqual(len(ev_7), 7)
        ev_10, _ = self.ctrl._assemble_evidence(large_candidate_pool, ProductionRoute.QWEN_TEXT, max_segments=10)
        self.assertEqual(len(ev_10), 10)

    def test_graceful_fallback_on_scroll_failure(self):
        """Test that if Qdrant scroll raises an exception, the system catches it and continues."""
        mock_client = MagicMock()
        mock_client.scroll.side_effect = RuntimeError("Qdrant connection dropped")
        mock_engine = MagicMock()
        mock_engine.client = mock_client
        self.ctrl.document_search_engine = mock_engine

        cands = [{"id": "c1", "source_id": "doc1", "page": 5, "content": "anchor text"}]
        merged, meta = self.ctrl._expand_document_page_neighbors(cands, remaining_budget_sec=10.0)

        self.assertEqual(meta["status"], "PAGE_EXPANSION_FAILED")
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["id"], "c1")


if __name__ == "__main__":
    unittest.main()
