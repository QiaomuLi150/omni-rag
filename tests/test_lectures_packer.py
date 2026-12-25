"""Token packing: the image formula, budgets, resizing before dropping, and that every cut is reported."""

import pytest

from src.lectures import moments as mo, packer as pk
from src.lectures.schema import Kind
from tests.test_lectures_moments import F, N, W, lecture


def test_image_token_rule_matches_the_measured_sizes():
    assert pk.image_tokens(640, 360) == 220 + pk.IMAGE_SPECIAL_TOKENS
    assert pk.image_tokens(768, 432) == 336 + pk.IMAGE_SPECIAL_TOKENS
    assert pk.image_tokens(1024, 576) == 576 + pk.IMAGE_SPECIAL_TOKENS
    assert pk.image_tokens(1700, 2200) == 3667, "the one size measured on the served model"


def _assembly(n=3):
    wins, frames, notes = lecture()
    store = mo.UnitStore(wins + frames + notes)
    cands = [(wins[2], 0.9), (wins[8], 0.8), (wins[14], 0.7)][:n]
    return mo.assemble(cands, store, mo.AssembleConfig(max_frames=3)), wins, frames, notes


def test_a_normal_pack_fits_keeps_citation_tokens_and_reports_nothing_dropped():
    asm, *_ = _assembly()
    packed = pk.pack(asm, lecture_titles={"L": "Lecture L"})
    assert packed.total_tokens <= pk.PackConfig().available and not packed.degraded
    assert [b["moment"] for b in packed.blocks] == [m.moment_id for m in asm.moments]
    assert all(b["text"].startswith(f"[{b['moment']}] Lecture L, ") for b in packed.blocks)
    assert 0 < len(packed.frames) <= 8 and all(f.tokens == pk.image_tokens(f.width, f.height) for f in packed.frames)
    assert packed.to_dict()["degraded"] is False


def test_a_tight_budget_shrinks_frames_then_drops_with_a_reason():
    asm, *_ = _assembly()
    tight = pk.PackConfig(context=pk.PackConfig().answer + pk.PackConfig().scaffold + pk.PackConfig().safety + 900)
    packed = pk.pack(asm, tight)
    assert packed.total_tokens <= tight.available
    assert packed.dropped and {d["reason"] for d in packed.dropped} <= {"IMAGE_BUDGET", "TEXT_BUDGET", "MAX_IMAGES"} and packed.degraded
    one_frame_room = pk.PackConfig(context=pk.PackConfig().answer + pk.PackConfig().scaffold + pk.PackConfig().safety + 600)
    sized = pk.pack(asm, one_frame_room, image_size=lambda p: (1024, 576))
    assert sized.frames and all(f.width <= 768 for f in sized.frames)


def test_text_cap_truncates_the_far_speech_first_and_says_so():
    wins, frames, notes = lecture()
    for w in wins:
        w.text = "word " * 400                                           # ~2,000 chars per window
    asm = mo.assemble([(wins[2], 0.9)], mo.UnitStore(wins + frames + notes))
    packed = pk.pack(asm, pk.PackConfig(text_cap=700))
    assert packed.text_tokens <= 700 and (packed.truncated or packed.dropped)
    assert any("…" in b["text"] for b in packed.blocks) or packed.dropped


def test_max_images_is_enforced_and_extra_frames_are_listed():
    asm, *_ = _assembly()
    packed = pk.pack(asm, pk.PackConfig(max_images=2))
    assert len(packed.frames) == 2 and any(d["reason"] == "MAX_IMAGES" for d in packed.dropped)
    assert len({f.moment for f in packed.frames}) >= 2, "round-robin: not all frames from the best moment"
