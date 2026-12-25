"""Keyframe selection: stable frames, change frames, duplicate removal, spans; on small synthetic videos."""

import cv2
import numpy as np
import pytest

from src.lectures import keyframes as kf
from src.lectures.schema import Kind


def _video(path, scenes, fps=10, size=(160, 90), pan=()):
    """Scenes: list of (seconds, pattern id).  ``pan`` = list of (t0, t1) during which the picture slides sideways."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    t = 0.0
    for dur, pid in scenes:
        for _ in range(int(dur * fps)):
            img = np.full((size[1], size[0], 3), 30, np.uint8)
            rng = np.random.RandomState(pid)
            for _ in range(6):                      # a fixed pattern of rectangles per scene id
                x, y = rng.randint(0, size[0] - 30), rng.randint(0, size[1] - 20)
                cv2.rectangle(img, (x, y), (x + 28, y + 16), tuple(int(c) for c in rng.randint(80, 255, 3)), -1)
            if any(a <= t < b for a, b in pan):
                img = np.roll(img, int((t * 40) % size[0]), axis=1)
            writer.write(img)
            t += 1.0 / fps
    writer.release()


def test_dhash_and_hamming_basics():
    a = np.tile(np.arange(64, dtype=np.uint8) * 4, (36, 1))
    assert kf.hamming(kf.dhash(a), kf.dhash(a)) == 0
    assert kf.hamming(kf.dhash(a), kf.dhash(a[:, ::-1])) > 20


def test_a_static_video_gives_one_frame_and_scene_changes_give_more(tmp_path):
    static = tmp_path / "static.mp4"
    _video(static, [(30, 1)])
    frames, stats = kf.extract(static, tmp_path / "f1")
    assert len(frames) == 1 and frames[0].reason == "interval" and frames[0].span_end == pytest.approx(stats["duration_s"], abs=0.5)

    changing = tmp_path / "changing.mp4"
    _video(changing, [(15, 1), (15, 2), (15, 3)])
    frames, stats = kf.extract(changing, tmp_path / "f2")
    times = [f.t for f in frames]
    assert len(frames) >= 3 and times == sorted(times)
    assert any(0 <= t < 5 for t in times) and any(15 <= t < 20 for t in times) and any(30 <= t < 35 for t in times), "every scene has a frame near its start"


def test_a_revisited_scene_is_kept_again_because_the_last_kept_frame_differs(tmp_path):
    p = tmp_path / "revisit.mp4"
    _video(p, [(12, 1), (12, 2), (12, 1)])
    frames, _ = kf.extract(p, tmp_path / "f")
    hashes = [f.dhash for f in frames]
    assert any(kf.hamming(hashes[0], h) <= 4 for h in hashes[2:]), "the third scene looks like the first"
    assert max(f.t for f in frames) >= 24, "and it is not dropped as a duplicate of the first"


def test_spans_tile_the_lecture_without_gaps_or_overlap(tmp_path):
    p = tmp_path / "tile.mp4"
    _video(p, [(10, 1), (10, 2), (10, 3)])
    frames, stats = kf.extract(p, tmp_path / "f")
    for a, b in zip(frames, frames[1:]):
        assert a.span_end == pytest.approx(b.t)
    assert frames[-1].span_end == pytest.approx(stats["duration_s"], abs=0.5)


def test_a_camera_pan_does_not_produce_a_burst_of_frames(tmp_path):
    p = tmp_path / "pan.mp4"
    _video(p, [(40, 1)], pan=[(10, 20)])
    frames, _ = kf.extract(p, tmp_path / "f")
    assert len(frames) <= 8, "a pan of 10 s must not give a frame per second"
    assert all(f.stable for f in frames if f.reason == "change")


def test_units_are_valid_stable_and_carry_provenance(tmp_path):
    p = tmp_path / "u.mp4"
    _video(p, [(10, 1), (10, 2)])
    frames, _ = kf.extract(p, tmp_path / "f")
    units = kf.keyframe_units(frames, "lec1", "c", "course:c", ["lec1:video"], ["CC-BY-NC-SA-4.0"], media_path="lec1/lecture.mp4")
    assert all(u.validate() == [] and u.kind == Kind.KEYFRAME for u in units)
    assert units[0].item_id == "lec1:kf:000000000" and units[0].provenance["parser"] == "keyframes/1"


def test_unreadable_video_is_an_error_not_an_empty_result(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    with pytest.raises(RuntimeError):
        kf.probe_video(bad)


def test_budget_raises_the_change_threshold_for_a_constantly_changing_view():
    rng = np.random.RandomState(0)
    probes = [kf.Probe(float(i), int(rng.randint(0, 2 ** 62)) << 1 | int(rng.randint(0, 2)), 0.5) for i in range(600)]   # unrelated hashes every second
    loose = kf.select(probes, 600.0, kf.KeyframeConfig(max_per_minute=1000))
    frames, bits = kf.select_budgeted(probes, 600.0, kf.KeyframeConfig(max_per_minute=5))
    assert len(loose) > 150 and len(frames) <= 60 and bits > 14
    assert [f.t for f in frames] == sorted(f.t for f in frames) and frames[-1].span_end == 600.0
    still, bits_still = kf.select_budgeted(probes[:30], 30.0, kf.KeyframeConfig(max_per_minute=1000))
    assert bits_still == 14, "no change when already within budget"
