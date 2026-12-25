"""CPU-only contracts for the M16-J evaluation integration."""

from types import SimpleNamespace

from src.gateway.production_controller import ProductionMultimodalController, ProductionRoute


def _text_candidate(candidate_id="text:t1", source_id="text-source"):
    return {
        "candidate_id": candidate_id,
        "source_id": source_id,
        "modality": "TEXT",
        "content": "authorized text evidence",
        "score": 0.9,
        "first_stage_rank": 1,
        "first_stage_scores": {"text": 0.9},
        "retrieval_tracks": ["text"],
        "metadata": {},
    }


def _visual_candidate(candidate_id="image:i1", source_id="image-source"):
    return {
        "candidate_id": candidate_id,
        "source_id": source_id,
        "modality": "IMAGE",
        "content": "",
        "image_path": "/approved/i1.jpg",
        "score": 0.8,
        "first_stage_rank": 1,
        "first_stage_scores": {"visual": 0.8},
        "retrieval_tracks": ["visual"],
        "metadata": {},
    }


def _plan(linkage_mode="cross_source"):
    return {
        "enabled": True,
        "requested_modalities": ["text", "visual"],
        "retrieval_channels": ["text", "visual"],
        "scopes": {"text": "m16j_mmqa_text", "visual": "m16j_mmqa_visual"},
        "source_filters": {},
        "per_channel_k": 2,
        "max_candidates": 4,
        "reader_evidence_budget": 2,
        "require_all_modalities": True,
        "linkage_mode": linkage_mode,
        "rerank": True,
    }


def test_cross_source_linkage_is_evaluation_gated(monkeypatch):
    monkeypatch.delenv("MMR_M16J_EVAL", raising=False)
    normalized, error = ProductionMultimodalController._normalize_multimodal_plan(_plan())
    assert normalized is None
    assert error == "M16J_CROSS_SOURCE_EVAL_ONLY"

    monkeypatch.setenv("MMR_M16J_EVAL", "1")
    monkeypatch.setenv("MMR_M16J_TEXT_SCOPE", "m16j_mmqa_text")
    monkeypatch.setenv("MMR_M16J_VISUAL_SCOPE", "m16j_mmqa_visual")
    normalized, error = ProductionMultimodalController._normalize_multimodal_plan(_plan())
    assert error is None
    assert normalized["linkage_mode"] == "cross_source"


def test_cross_source_fusion_preserves_distinct_authorized_sources(monkeypatch):
    monkeypatch.setenv("MMR_M16J_EVAL", "1")
    controller = object.__new__(ProductionMultimodalController)
    controller._multimodal_filters = lambda filters, plan: dict(filters or {})
    controller._retrieve_scoped_text_channel = lambda *args, **kwargs: [_text_candidate()]
    controller._retrieve_media_visual_channel = lambda *args, **kwargs: [_visual_candidate()]
    controller.corpus_registry = SimpleNamespace(
        resolve=lambda scope: SimpleNamespace(collection_name=f"collection:{scope}")
    )

    candidates, info = controller._retrieve_multimodal_plan("question", _plan(), {}, 30.0)

    assert {candidate["source_id"] for candidate in candidates} == {"text-source", "image-source"}
    assert info["multimodal_missing_modalities"] == []
    assert info["multimodal_linked_source_id"] is None
    fusion_stats = info["multimodal_channel_stats"]["_fusion"]
    assert fusion_stats["candidate_ids"]
    assert fusion_stats["candidate_ranks"]


def test_linked_source_mode_remains_the_default():
    normalized, error = ProductionMultimodalController._normalize_multimodal_plan({
        "requested_modalities": ["text", "visual"],
        "retrieval_channels": ["text", "visual"],
        "scopes": {"text": "nfcorpus_dev_p30c", "visual": "vidore_dev"},
    })
    assert error is None
    assert normalized["linkage_mode"] == "linked_source"


def test_isolated_evidence_replay_preserves_requested_order():
    controller = object.__new__(ProductionMultimodalController)
    candidates = [_text_candidate("text:first"), _text_candidate("text:second")]

    evidence, _ = controller._assemble_evidence(
        candidates,
        ProductionRoute.QWEN_IMAGE,
        max_segments=2,
        fixed_candidate_ids=["text:second", "text:first"],
    )

    assert [item.candidate_id for item in evidence] == ["text:second", "text:first"]
