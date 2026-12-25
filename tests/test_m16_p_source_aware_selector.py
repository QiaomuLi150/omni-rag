from src.gateway.evidence_selectors import select_source_aware
from src.gateway.production_controller import _m16p_source_aware_selector_flag


def _candidate(cid, source, modality, score, rank, image_path=None):
    value = {
        "candidate_id": cid,
        "source_id": source,
        "modality": modality,
        "rerank_score": score,
        "rerank_rank": rank,
        "content": f"{modality} content {cid}",
    }
    if image_path is not None:
        value["image_path"] = image_path
    return value


def test_source_aware_selector_preserves_text_and_feasible_image_with_reasons(tmp_path):
    image = tmp_path / "source.jpg"
    image.write_bytes(b"fixture")
    selected, diagnostics = select_source_aware(
        [
            _candidate("text:t1", "source-1", "TEXT", 0.90, 1),
            _candidate("text:t1", "source-1", "TEXT", 0.89, 2),
            _candidate("image:i1", "source-1", "IMAGE", 0.88, 3, str(image)),
            _candidate("image:i2", "source-2", "IMAGE", 0.87, 4, str(tmp_path / "missing.jpg")),
        ],
        query="image table answer",
        required_modalities={"text", "visual"},
        limit=5,
        native_image_limit=1,
    )
    assert [item["candidate_id"] for item in selected] == ["text:t1", "image:i1"]
    assert any(item["reason"] == "duplicate_stable_candidate_identity" for item in diagnostics["excluded"])
    assert any(item["reason"] == "native_image_not_feasible" for item in diagnostics["excluded"])
    assert diagnostics["selected"][1]["reason"] == "required_modality_image"


def test_source_aware_selector_enforces_image_cap_and_five_block_limit(tmp_path):
    candidates = []
    for index in range(7):
        path = tmp_path / f"{index}.jpg"
        path.write_bytes(b"fixture")
        candidates.append(_candidate(f"image:i{index}", f"source-{index}", "IMAGE", 1.0 - index / 100, index + 1, str(path)))
    selected, diagnostics = select_source_aware(
        candidates,
        required_modalities={"visual"},
        limit=9,
        native_image_limit=1,
    )
    assert len(selected) <= 5
    assert sum("image:" in item["candidate_id"] for item in selected) == 1
    assert any(item["reason"] == "image_payload_limit" for item in diagnostics["capacity_refusals"])


def test_source_aware_selector_isolated_flag_is_off_by_default(monkeypatch):
    monkeypatch.delenv("MMR_M16P_SOURCE_AWARE_SELECTOR", raising=False)
    monkeypatch.setenv("MMR_M16J_EVAL", "1")
    assert _m16p_source_aware_selector_flag() is False

    monkeypatch.setenv("MMR_M16P_SOURCE_AWARE_SELECTOR", "1")
    monkeypatch.delenv("MMR_M16J_EVAL", raising=False)
    assert _m16p_source_aware_selector_flag() is False
