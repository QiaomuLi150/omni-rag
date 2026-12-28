"""CPU-only M16-T cross-source selector tests."""

from src.gateway.evidence_selectors import select_cross_source
from src.gateway.production_controller import _m16t_cross_source_selector_flag
from research.experiments import m16s_native_packaging_acceptance as m16s


def _candidate(candidate_id, source_name, modality, rank, image_path=None, content=""):
    value = {
        "candidate_id": candidate_id,
        "source_id": source_name,
        "source_name": source_name,
        "modality": modality,
        "rerank_rank": rank,
        "content": content,
    }
    if image_path is not None:
        value["image_path"] = image_path
    return value


def test_relationship_can_recover_lower_ranked_complement_without_gold_ids(tmp_path):
    alice = tmp_path / "alice.jpg"
    bob = tmp_path / "bob.jpg"
    alice.write_bytes(b"alice")
    bob.write_bytes(b"bob")
    selected, diagnostics = select_cross_source(
        [
            _candidate("table:roster", "Roster", "TABLE", 1, content="Roster of Alice and Carol"),
            _candidate("image:bob", "Bob", "IMAGE", 2, str(bob)),
            _candidate("image:alice", "Alice", "IMAGE", 3, str(alice)),
        ],
        query="which image and table support the answer",
        required_modalities={"image", "table"},
        limit=3,
        native_image_limit=2,
    )
    assert [item["candidate_id"] for item in selected[:2]] == ["table:roster", "image:alice"]
    assert diagnostics["selected"][1]["reason"] == "explicit_source_relationship"
    assert diagnostics["selected"][1]["related_to"] == ["table:roster"]


def test_selector_enforces_five_blocks_native_feasibility_and_image_cap(tmp_path):
    candidates = []
    for index in range(7):
        image = tmp_path / f"{index}.jpg"
        image.write_bytes(b"image")
        candidates.append(_candidate(f"image:{index}", f"Entity {index}", "IMAGE", index + 1, str(image)))
    candidates.append(_candidate("image:missing", "Missing", "IMAGE", 8, str(tmp_path / "missing.jpg")))
    selected, diagnostics = select_cross_source(
        candidates,
        required_modalities={"image"},
        limit=12,
        native_image_limit=2,
    )
    assert len(selected) == 2
    assert len({item["candidate_id"] for item in selected}) == 2
    assert any(row["reason"] == "image_payload_limit" for row in diagnostics["capacity_refusals"])
    assert any(row["reason"] == "native_image_not_feasible" for row in diagnostics["excluded"])


def test_m16t_selector_is_default_off(monkeypatch):
    monkeypatch.delenv("MMR_M16T_CROSS_SOURCE_SELECTOR", raising=False)
    monkeypatch.delenv("MMR_M16T_EVAL", raising=False)
    assert _m16t_cross_source_selector_flag() is False
    monkeypatch.setenv("MMR_M16T_CROSS_SOURCE_SELECTOR", "1")
    assert _m16t_cross_source_selector_flag() is False
    monkeypatch.setenv("MMR_M16T_EVAL", "1")
    assert _m16t_cross_source_selector_flag() is True


def test_m16s_primary_and_aa_workload_ceilings_are_independent():
    budget = {}
    for _ in range(m16s.MAX_PRIMARY_GENERATIONS):
        m16s.reserve_workload_slot(budget, "primary", m16s.MAX_PRIMARY_GENERATIONS)
    for _ in range(m16s.MAX_AA_GENERATIONS):
        m16s.reserve_workload_slot(budget, "aa", m16s.MAX_AA_GENERATIONS)
    assert budget == {"primary_started": 300, "aa_started": 20}
    try:
        m16s.reserve_workload_slot(budget, "primary", m16s.MAX_PRIMARY_GENERATIONS)
    except RuntimeError as exc:
        assert "primary_started" in str(exc)
    else:
        raise AssertionError("primary lane exceeded its configured ceiling")
