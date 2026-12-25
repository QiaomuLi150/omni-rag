"""Deterministic P30B identity, citation, and media-provenance invariants."""

from src.agent.schemas import EvidenceCitation, SearchEvidence
from src.gateway.canonical_evidence import CanonicalEvidence, canonical_candidate_id
from src.gateway.hierarchical_router import L0DeterministicRouter
from src.gateway.production_controller import ProductionMultimodalController, ProductionRoute


def test_canonical_identity_fails_closed_and_roundtrips_to_token():
    assert canonical_candidate_id({"item_id": "vidore_123"}) == "vidore_123"
    evidence = CanonicalEvidence.from_candidate({"candidate_id": "audio_abc", "modality": "AUDIO"})
    assert evidence.citation_token == "[audio_abc]"
    try:
        canonical_candidate_id({"page": 12})
    except ValueError:
        pass
    else:
        raise AssertionError("missing persistent candidate identity must fail closed")


def test_rrf_merges_by_canonical_identity_and_preserves_tracks():
    controller = ProductionMultimodalController.__new__(ProductionMultimodalController)
    fused = controller._rrf_fusion({
        "dense": [{"id": "vidore_123", "candidate_id": "vidore_123", "content": "text", "score": 0.9}],
        "sparse": [{"id": "vidore_123", "candidate_id": "vidore_123", "content": "", "score": 4.2}],
    })
    assert len(fused) == 1
    assert fused[0]["candidate_id"] == "vidore_123"
    assert fused[0]["retrieval_tracks"] == ["dense", "sparse"]
    assert fused[0]["first_stage_ranks"] == {"dense": 1, "sparse": 1}
    assert fused[0]["dense_score"] == 0.9
    assert fused[0]["sparse_score"] == 4.2


def test_video_timestamps_and_citation_identity_survive_evidence_packaging():
    controller = ProductionMultimodalController.__new__(ProductionMultimodalController)
    controller.max_evidence_segments = 5
    evidence, citations = controller._assemble_evidence([
        {
            "id": "video7036_seg_0000",
            "candidate_id": "video7036_seg_0000",
            "source_id": "video7036",
            "modality": "VIDEO_SEGMENT",
            "content": "segment",
            "start_ms": 1200,
            "end_ms": 5300,
            "first_stage_ranks": {"video": 1},
            "retrieval_tracks": ["video"],
        }
    ], ProductionRoute.MINICPM_AV)
    assert evidence[0].candidate_id == "video7036_seg_0000"
    assert evidence[0].citation_token == "[video7036_seg_0000]"
    assert evidence[0].start_timestamp == 1.2
    assert evidence[0].end_timestamp == 5.3
    assert citations[0].candidate_id == evidence[0].candidate_id


def test_verifier_accepts_delivered_id_and_rejects_unknown_id():
    controller = ProductionMultimodalController.__new__(ProductionMultimodalController)
    citations = [EvidenceCitation(
        citation_id="vidore_123",
        evidence_id="vidore_123",
        source_name="doc",
        candidate_id="vidore_123",
        citation_token="[vidore_123]",
    )]
    evidence = [SearchEvidence(
        evidence_id="vidore_123",
        candidate_id="vidore_123",
        source_id="doc",
        source_name="doc",
        modality="PDF_PAGE",
    )]
    ok, valid, reason, cleaned = controller._verify_answer("Answer [vidore_123]", citations, evidence)
    assert ok and reason == "VERIFIED" and valid[0].citation_valid is True
    bad, valid_bad, reason_bad, cleaned_bad = controller._verify_answer(
        "Answer [page_12]", citations, evidence
    )
    assert bad is False and valid_bad == [] and reason_bad == "INVALID_CITATIONS"
    assert "page_12" not in cleaned_bad


def test_router_does_not_treat_management_as_visual_but_man_is_visual():
    router = L0DeterministicRouter()
    _, text_route, text_reason, text_channels, _, _ = router.evaluate(
        "What drove robust growth in Morgan Stanley Wealth Management in 2024?"
    )
    assert text_route == ProductionRoute.QWEN_TEXT
    assert text_reason == "L0_OBSERVABLE_PURE_TEXT_DOCUMENT"
    assert text_channels == ["text_dense", "bm25"]

    _, visual_route, _, visual_channels, _, _ = router.evaluate(
        "What is the man doing in the image?"
    )
    assert visual_route == ProductionRoute.QWEN_IMAGE
    assert visual_channels == ["visual_dense", "text_dense"]
