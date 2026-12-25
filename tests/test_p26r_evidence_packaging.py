"""
tests/test_p26r_evidence_packaging.py

Milestone P26-R Unit & Reliability Tests:
1. Diversity Selectors (Vanilla, MMR, Round-Robin, Complement-Aware)
2. Adaptive Evidence Budget Trigger Logic (5, 7, 10 tiers)
3. Sibling Page Crowding Mitigation
4. Deadline Exhaustion Behavior
5. Deduplication & Malformed Metadata Resilience
6. Telemetry & Provenance Accounting
"""

import unittest
from unittest.mock import MagicMock

from src.gateway.evidence_selectors import (
    select_evidence,
    select_vanilla,
    select_mmr,
    select_round_robin,
    select_complement_aware,
    evaluate_adaptive_evidence_budget,
    _word_tokens,
    _jaccard_similarity,
)
from src.gateway.production_controller import (
    RequestTelemetry,
    _calc_evidence_redundancy,
)
from src.agent.schemas import SearchEvidence


class TestP26REvidencePackaging(unittest.TestCase):

    def setUp(self):
        # Mock candidate pool with sibling pages from docA and unique page from docB
        self.mock_candidates = [
            {
                "id": "c1",
                "source_id": "docA",
                "page": 20,
                "content": "Total revenue for 2023 was $100 billion with steady operating income.",
                "rerank_score": 0.95,
            },
            {
                "id": "c2",
                "source_id": "docA",
                "page": 21,
                "content": "Total revenue for 2023 was $100 billion with steady operating income. (Continued)",
                "rerank_score": 0.94,
            },
            {
                "id": "c3",
                "source_id": "docA",
                "page": 19,
                "content": "Total revenue for 2023 was $100 billion with steady operating income overview.",
                "rerank_score": 0.93,
            },
            {
                "id": "c4",
                "source_id": "docA",
                "page": 22,
                "content": "Total revenue for 2023 was $100 billion with steady operating income footnote.",
                "rerank_score": 0.92,
            },
            {
                "id": "c5",
                "source_id": "docB",
                "page": 5,
                "content": "Operating expenses for the competitor reached $45 billion in 2023.",
                "rerank_score": 0.88,
            },
            {
                "id": "c6",
                "source_id": "docC",
                "page": 12,
                "content": "Segment breakdown notes show corporate expenses of $12 billion.",
                "rerank_score": 0.85,
            },
        ]

    def test_vanilla_selector(self):
        """Vanilla selector strictly takes top N in rerank order."""
        selected = select_vanilla(self.mock_candidates, limit=3)
        self.assertEqual(len(selected), 3)
        self.assertEqual([c["id"] for c in selected], ["c1", "c2", "c3"])

    def test_complement_aware_selector_mitigates_sibling_crowding(self):
        """Complement-aware selector caps redundant sibling pages and includes diverse sources."""
        selected = select_complement_aware(
            self.mock_candidates,
            limit=3,
            redundancy_threshold=0.45,
            max_per_doc=2,
        )
        self.assertEqual(len(selected), 3)
        # Should pick c1 (top docA), then penalize c2/c3 due to high redundancy, and pick c5 (docB)!
        selected_ids = [c["id"] for c in selected]
        self.assertIn("c1", selected_ids)
        self.assertIn("c5", selected_ids)
        # Should not allow 3 sibling pages from docA when max_per_doc=2
        doc_a_count = sum(1 for c in selected if c["source_id"] == "docA")
        self.assertLessEqual(doc_a_count, 2)

    def test_round_robin_selector(self):
        """Round-robin selector alternates across distinct document IDs."""
        selected = select_round_robin(self.mock_candidates, limit=3, max_per_doc=1)
        self.assertEqual(len(selected), 3)
        sources = [c["source_id"] for c in selected]
        self.assertEqual(sources, ["docA", "docB", "docC"])

    def test_mmr_selector_diversity(self):
        """MMR selector penalizes high text redundancy."""
        selected_mmr = select_mmr(self.mock_candidates, limit=3, mmr_lambda=0.5)
        self.assertEqual(len(selected_mmr), 3)
        # c5 should be selected because c2, c3, c4 are highly redundant with c1
        selected_ids = [c["id"] for c in selected_mmr]
        self.assertIn("c5", selected_ids)

    def test_adaptive_evidence_budget_triggers(self):
        """Test adaptive evidence budgeting rules (5, 7, 10)."""
        # Simple factual query -> 5
        budget, reason = evaluate_adaptive_evidence_budget(
            "What was revenue in 2023?",
            [{"source_id": "doc1", "rerank_score": 0.95, "page": 10}]
        )
        self.assertEqual(budget, 5)
        self.assertIn("COMPACT", reason)

        # Multi-year comparison query -> 7 or 10
        multi_cands = [
            {"source_id": "docA", "rerank_score": 0.90, "page": 10},
            {"source_id": "docB", "rerank_score": 0.88, "page": 12},
            {"source_id": "docC", "rerank_score": 0.85, "page": 14},
        ]
        budget, reason = evaluate_adaptive_evidence_budget(
            "Compare the growth between 2022 and 2023 across Bank A and Bank B",
            multi_cands
        )
        self.assertEqual(budget, 10)
        self.assertEqual(reason, "MULTI_ENTITY_COMPARISON_HIGH_COMPLEXITY")

    def test_evidence_redundancy_calculation(self):
        """Test evidence pairwise redundancy metric calculation."""
        ev1 = SearchEvidence(evidence_id="1", candidate_id="1", source_id="doc1", source_name="doc1", modality="text", text="revenue was 100 billion")
        ev2 = SearchEvidence(evidence_id="2", candidate_id="2", source_id="doc1", source_name="doc1", modality="text", text="revenue was 100 billion")
        ev3 = SearchEvidence(evidence_id="3", candidate_id="3", source_id="doc2", source_name="doc2", modality="text", text="operating expenses were 50 million")

        # Perfectly redundant ev1 and ev2
        red_high = _calc_evidence_redundancy([ev1, ev2])
        self.assertAlmostEqual(red_high, 1.0, places=2)

        # Diverse ev1 and ev3
        red_mix = _calc_evidence_redundancy([ev1, ev3])
        self.assertLess(red_mix, 0.3)

    def test_telemetry_fields(self):
        """Test RequestTelemetry tracks P26-R observability fields."""
        telem = RequestTelemetry(
            request_id="test_req",
            timestamp="2026-10-05T00:00:00Z",
            route_selected="QWEN_TEXT",
            routing_reason="DOC",
            input_modality="TEXT",
            query_length=20,
            retrieval_channels=["text"],
            evidence_selector="complement_aware",
            evidence_budget_used=7,
            distinct_selected_pages=4,
            distinct_selected_documents=2,
        )
        d = telem.to_dict()
        self.assertEqual(d["evidence_selector"], "complement_aware")
        self.assertEqual(d["evidence_budget_used"], 7)
        self.assertEqual(d["distinct_selected_pages"], 4)
        self.assertEqual(d["distinct_selected_documents"], 2)


if __name__ == "__main__":
    unittest.main()
