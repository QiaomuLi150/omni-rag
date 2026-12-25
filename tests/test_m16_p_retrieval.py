from src.gateway.production_controller import m16p_retrieval_budget


def _plan(per_channel_k=10, max_candidates=12):
    return {"per_channel_k": per_channel_k, "max_candidates": max_candidates}


def test_m16p_allocation_is_default_off(monkeypatch):
    monkeypatch.delenv("MMR_M16P_MODALITY_AWARE_RETRIEVAL", raising=False)
    assert m16p_retrieval_budget(_plan(), "visual") == (10, 12, False)
    assert m16p_retrieval_budget(_plan(), "text") == (10, 12, False)


def test_m16p_default_off_preserves_unusual_existing_budgets(monkeypatch):
    monkeypatch.delenv("MMR_M16P_MODALITY_AWARE_RETRIEVAL", raising=False)
    assert m16p_retrieval_budget(_plan(per_channel_k=64, max_candidates=80), "visual") == (64, 80, False)


def test_m16p_allocation_increases_visual_depth_only(monkeypatch):
    monkeypatch.setenv("MMR_M16P_MODALITY_AWARE_RETRIEVAL", "1")
    assert m16p_retrieval_budget(_plan(), "visual") == (20, 20, True)
    assert m16p_retrieval_budget(_plan(), "text") == (10, 20, True)


def test_m16p_allocation_is_bounded_and_reversible(monkeypatch):
    monkeypatch.setenv("MMR_M16P_MODALITY_AWARE_RETRIEVAL", "1")
    monkeypatch.setenv("MMR_M16P_VISUAL_K", "999")
    monkeypatch.setenv("MMR_M16P_MAX_CANDIDATES", "999")
    assert m16p_retrieval_budget(_plan(per_channel_k=5, max_candidates=2), "visual") == (20, 40, True)
    monkeypatch.setenv("MMR_M16P_MODALITY_AWARE_RETRIEVAL", "0")
    assert m16p_retrieval_budget(_plan(per_channel_k=5, max_candidates=2), "visual") == (5, 2, False)
