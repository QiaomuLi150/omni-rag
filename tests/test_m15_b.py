"""CPU-only contract tests for the M15-B benchmark and opt-in plan."""

from types import SimpleNamespace

from fastapi.testclient import TestClient

from api import dependencies as api_dependencies
from api.admission import global_admission_controller
from api.main import app
from api.schemas import SearchRequest
from bench.omni_fakes import FakeController
from src.agent.service import SearchAgent
from src.gateway.multimodal_plan import candidate_modalities, linked_source_for, prioritize_required_modalities
from src.gateway import production_controller
from src.gateway.production_controller import ProductionMultimodalController


def _visual_candidate(cid="page-1", source="doc-1"):
    return {
        "id": cid,
        "candidate_id": cid,
        "source_id": source,
        "modality": "PDF_PAGE",
        "content": "source-native page text",
        "image_path": "/approved/page-1.png",
        "score": 0.9,
        "first_stage_rank": 1,
        "first_stage_scores": {"visual": 0.9},
        "first_stage_ranks": {"visual": 1},
        "retrieval_tracks": ["visual"],
        "metadata": {},
    }


def test_m15b_plan_is_explicit_and_gold_blind():
    req = SearchRequest(
        query="what does the page show",
        request_options={
            "multi_modal_plan": {
                "requested_modalities": ["text", "visual"],
                "retrieval_channels": ["visual"],
                "scopes": {"visual": "vidore_dev"},
                "per_channel_k": 4,
            }
        },
    )
    plan = req.request_options.multi_modal_plan
    assert plan is not None
    assert plan.requested_modalities == ["text", "visual"]
    assert "ground_truth" not in req.model_dump_json()
    assert "relevant_corpus_ids" not in req.model_dump_json()


def test_m15b_candidate_keeps_linked_text_visual_identity():
    controller = object.__new__(ProductionMultimodalController)
    candidate = controller._annotate_multimodal_candidate(_visual_candidate(), "visual", "p11_vidore_v3_v0001")
    assert candidate_modalities(candidate) == {"text", "visual"}
    assert linked_source_for([candidate], {"text", "visual"}) == "doc-1"
    assert candidate["metadata"]["m15b_collection"] == "p11_vidore_v3_v0001"
    assert candidate["metadata"]["content_origin"] != "model_derived"


def test_m15b_unlinked_modalities_do_not_count_as_mixed_support():
    text = {"candidate_id": "t1", "source_id": "doc-a", "channel": "text", "modality": "TEXT", "content": "x"}
    visual = _visual_candidate(source="doc-b")
    assert linked_source_for([text, visual], {"text", "visual"}) is None


def test_m15b_plan_retrieval_is_bounded_and_records_channel_collection():
    controller = object.__new__(ProductionMultimodalController)
    controller.corpus_registry = SimpleNamespace(
        resolve=lambda scope: SimpleNamespace(collection_name="p11_vidore_v3_v0001")
    )
    controller._retrieve_media_visual_channel = lambda *args, **kwargs: [_visual_candidate()]
    controller._rrf_fusion = ProductionMultimodalController._rrf_fusion.__get__(controller)
    plan = {
        "requested_modalities": ["text", "visual"],
        "retrieval_channels": ["visual"],
        "scopes": {"visual": "vidore_dev"},
        "source_filters": {},
        "per_channel_k": 1,
        "max_candidates": 2,
        "reader_evidence_budget": 2,
        "require_all_modalities": True,
    }
    candidates, info = controller._retrieve_multimodal_plan("page", plan, {}, 5.0)
    assert len(candidates) == 1
    assert info["multimodal_linked_source_id"] == "doc-1"
    assert info["multimodal_missing_modalities"] == []
    assert info["multimodal_channel_stats"]["visual"]["collection"] == "p11_vidore_v3_v0001"


def test_m15b_prioritization_preserves_required_modalities_before_filler():
    visual = _visual_candidate()
    text = {"candidate_id": "t1", "source_id": "doc-1", "channel": "text", "modality": "TEXT", "content": "x"}
    ordered = prioritize_required_modalities([visual, text], ["text", "visual"], 2)
    assert {ordered[0]["candidate_id"], ordered[1]["candidate_id"]} == {"page-1", "t1"}


def test_m15b_actual_search_route_forwards_opt_in_plan_to_controller(monkeypatch):
    """The production HTTP route carries the plan without constructing providers."""
    fake = FakeController()
    monkeypatch.setattr(api_dependencies, "_agent_instance", SearchAgent.__new__(SearchAgent))
    monkeypatch.setattr(production_controller, "_controller_instance", fake)
    global_admission_controller.reset()
    try:
        with TestClient(app, raise_server_exceptions=False) as client:
            response = client.post(
                "/v1/search",
                json={
                    "query": "what does the linked video show",
                    "request_options": {
                        "multi_modal_plan": {
                            "requested_modalities": ["text", "video"],
                            "retrieval_channels": ["video"],
                            "scopes": {"video": "msrvtt_dev"},
                            "per_channel_k": 2,
                            "max_candidates": 4,
                            "reader_evidence_budget": 2,
                            "require_all_modalities": True,
                        }
                    },
                },
            )
        assert response.status_code == 200, response.text
        assert len(fake.calls) == 1
        plan = fake.calls[0]["multi_modal_plan"]
        assert plan["requested_modalities"] == ["text", "video"]
        assert plan["scopes"] == {"video": "msrvtt_dev"}
    finally:
        global_admission_controller.reset()
