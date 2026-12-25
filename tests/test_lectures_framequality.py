"""Frame-quality diagnostics on synthetic chalkboards with known content: ink mask, registration, writing / erasing, uncaptured change, resolution."""

import json

import cv2
import numpy as np
import pytest

from src.lectures import framequality as fq
from src.lectures import ingest_cpu as ic
from tests.lectures_fixtures import make_corpus

W, H = 640, 360
WORDS = ["alpha", "beta", "T(n)", "O(n log n)", "hash", "table", "merge", "sort", "F(i)", "S(i,j)", "base", "topo", "order", "relax", "DAG", "bowling", "B(i)", "max"]


def board(seed=0, lines=8, upto=None, erase=None):
    """A dark board with ``lines`` lines of chalk text (deterministic from ``seed``); ``upto`` limits how many are written, ``erase`` blanks a rectangle."""
    rng = np.random.RandomState(seed)
    img = np.full((H, W, 3), 38, np.uint8)
    cv2.rectangle(img, (6, 6), (W - 7, H - 7), (150, 150, 150), 2)                  # the board frame: strong corners for the registration
    for k in range(lines if upto is None else upto):
        text = " ".join(rng.choice(WORDS, 4))
        cv2.putText(img, text, (30 + int(rng.randint(0, 40)), 45 + 38 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (235, 235, 235), 2, cv2.LINE_AA)
    if erase:
        x0, y0, x1, y1 = erase
        img[y0:y1, x0:x1] = 38
    return img


def moved(img, dx=25, dy=12, scale=1.1):
    M = np.float32([[scale, 0, dx], [0, scale, dy]])
    return cv2.warpAffine(img, M, (W, H), borderValue=(38, 38, 38))


def reg():
    return fq.Registrar()


def test_chalk_is_ink_a_shirt_and_a_colour_are_not():
    chalk = board(1)
    ink, bd = fq.ink_mask(chalk)
    assert ink.sum() > 1500 and bd.mean() > 0.5
    noisy = chalk.copy()
    cv2.rectangle(noisy, (400, 150), (520, 360), (210, 210, 210), -1)
    cv2.line(noisy, (60, 340), (300, 340), (40, 40, 230), 3)
    ink2, _ = fq.ink_mask(noisy)
    inside = ink2[150:360, 400:520].sum()
    assert inside < 0.02 * ink.sum(), "a large pale shape is not chalk"
    assert ink.sum() > fq.ink_mask(board(1, upto=0))[0].sum() + 1000, "the text adds ink to the bare board (whose bright frame counts as a little ink in every frame)"
    s = fq.frame_stats(chalk)
    assert s.ink_fraction > 0.003 and s.stroke_heights and 0.3 < s.board_fraction <= 1.0


def test_registration_recovers_a_pan_and_zoom_and_classifies_the_change():
    base = board(2, upto=8)
    r = reg()
    same = fq.compare(base, moved(base), r)
    assert same["kind"] == "same_state" and same["inliers"] >= 20 and same["scale"] == pytest.approx(1 / 1.1, abs=0.03)
    written = fq.compare(board(2, upto=5), moved(board(2, upto=8)), r)
    assert written["kind"] == "writing" and written["added_share_of_later_ink"] >= 0.1
    erased = fq.compare(board(2, upto=8), moved(board(2, upto=8, erase=(0, 150, 640, 360))), r)
    assert erased["kind"] == "erase" and erased["removed_share_of_earlier_ink"] >= 0.1
    rewrite = fq.compare(board(2, upto=8, erase=(0, 0, 640, 150)), moved(board(2, upto=8, erase=(0, 230, 640, 360))), r)
    assert rewrite["kind"] in ("rewrite", "writing", "erase"), "both halves differ"
    different = fq.compare(board(2), board(99), r)
    assert different["kind"] == "rewrite", "the same board frame with entirely different writing: registered, and a rewrite"
    featureless = np.full((H, W, 3), 90, np.uint8)
    assert fq.compare(board(2), featureless, r)["kind"] == "unregistered", "nothing to register on: unknown, not 'changed'"


def test_frame_report_counts_registered_pairs_redundancy_and_confirmed_changes(tmp_path):
    seq = [board(3, upto=4), moved(board(3, upto=4), 10, 5, 1.05), moved(board(3, upto=7), 20, 8, 1.0), moved(board(3, upto=7), 5, 2, 1.08), np.full((H, W, 3), 90, np.uint8)]
    paths = []
    for i, f in enumerate(seq):
        p = tmp_path / f"f{i}.jpg"
        cv2.imwrite(str(p), f)
        paths.append(p)
    rep = fq.frame_report(paths)
    assert rep["frames"] == 5 and rep["pairs"] == 4 and rep["image_sizes"] == [(640, 360)]
    assert rep["pair_outcomes"].get("same_state", 0) >= 2 and rep["pair_outcomes"].get("writing", 0) == 1 and rep["pair_outcomes"].get("unregistered", 0) == 1
    assert rep["registered_pairs"] == 3 and rep["registered_share"] == 0.75 and rep["state_changes_confirmed"] == 1
    assert rep["redundant_share_of_registered"] == pytest.approx(2 / 3, abs=0.01)
    assert rep["stroke_height_px"]["median"] and rep["stroke_height_px"]["count"] > 20


def test_resolution_note_uses_the_measured_token_rule():
    r = fq.resolution_note(640, 360, 14)
    assert r["as_sent"]["tokens"] == 230 and r["upscaled_1024x576"]["tokens"] == 586
    assert r["patches_per_stroke_height_as_sent"] == pytest.approx(0.44, abs=0.01) and "sub-patch" in r["note"]
    assert "note" not in fq.resolution_note(640, 360, None)


def _video(path, frames_at):
    """``frames_at``: a function second -> image; 10 fps."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (W, H))
    for i in range(int(40 * 10)):
        writer.write(frames_at(i / 10.0))
    writer.release()


def test_writing_between_kept_frames_is_flagged_and_unregistered_intervals_are_unknown(tmp_path):
    kept = []
    for t, img in ((0.0, board(4, upto=3)), (20.0, board(4, upto=8))):
        p = tmp_path / f"k{int(t)}.jpg"
        cv2.imwrite(str(p), img)
        kept.append((t, p))
    growing = tmp_path / "growing.mp4"
    _video(growing, lambda s: board(4, upto=3 if s < 8 else 8))                      # five lines appear at 8 s, between the kept frames at 0 s and 20 s
    rep = fq.uncaptured_changes(growing, kept, duration=40.0)
    assert rep["flagged"] >= 1 and rep["examples"][0]["after_kept_frame_s"] == 0.0 and rep["examples"][0]["kind"] in ("writing", "rewrite")
    static = tmp_path / "static.mp4"
    _video(static, lambda s: board(4, upto=3 if s < 20 else 8))                      # the writing happens exactly at the second kept frame: nothing missed
    ok = fq.uncaptured_changes(static, kept, duration=40.0)
    assert ok["flagged"] == 0 and ok["registered"] >= 1
    other = tmp_path / "other.mp4"
    _video(other, lambda s: board(4, upto=3) if s < 8 else np.full((H, W, 3), 90, np.uint8))   # nothing to register on in between: cannot be compared
    unknown = fq.uncaptured_changes(other, kept, duration=40.0)
    assert unknown["flagged"] == 0 and unknown["unregistered"] >= 1


def test_contact_sheet_and_analyse_lecture_end_to_end(tmp_path):
    cv2.imwrite(str(tmp_path / "a.jpg"), board(5))
    sheet = tmp_path / "s" / "sheet.jpg"
    fq.contact_sheet([tmp_path / "a.jpg"] * 5, sheet)
    assert sheet.exists() and cv2.imread(str(sheet)).shape[0] == 2 * 180
    root = make_corpus(tmp_path / "c", seconds=120)
    assert ic.ingest(root)["all_done"]
    rep = fq.analyse_lecture(root, "L1", sheet_dir=tmp_path / "sheets")
    assert rep["frames"]["frames"] > 3 and rep["resolution"]["as_sent"]["size"] == [160, 90] and "uncaptured" in rep
    assert (tmp_path / "sheets" / "L1_sample_frames.jpg").exists()
    json.dumps(rep)
