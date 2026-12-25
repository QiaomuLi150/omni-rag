"""Offline tests for the synthetic P2 media generator and its validators (CPU only; no model, no service).

The narration clips these tests may fabricate are signal fixtures, never speech and never labels.  The slow end-to-end build is opt-in: P2_MEDIA_E2E=1.
"""
import json
import math
import os
import random
import re
import tempfile
from pathlib import Path

import numpy as np
import pytest

from bench import p2_media as m


def test_timeline_highlight_is_2_5s_from_the_first_word_of_the_anchor_clip():
    rnd = random.Random(7)
    for _ in range(20):
        durs = {sid: rnd.uniform(1.0, 9.0) for sid in m.NARRATION}                 # any recorded lengths
        tl = m.timeline(durs)
        says = {s["id"]: s for s in tl["says"]}
        assert tl["highlights"]["s3B"] == pytest.approx([says["N05"]["t0"], says["N05"]["t0"] + 2.5])
        assert tl["highlights"]["s3C"] == pytest.approx([says["N07"]["t0"], says["N07"]["t0"] + 2.5])
        assert tl["highlights"]["s3B"][1] <= says["N06"]["t0"] + 1e-9               # the first outline is over before the next clip starts
        starts = [s["t0"] for s in tl["says"]]
        assert starts == sorted(starts)
        assert all(a["t1"] <= b["t0"] + 1e-9 for a, b in zip(tl["says"], tl["says"][1:]))


def test_any_clip_phase_samples_at_least_two_frames_inside_a_2_5s_outline():
    for start in np.arange(40.0, 41.0, 0.05):                                      # the outline window
        for phase in np.arange(0.0, 1.0, 0.05):                                    # the reader's clip start offset: frame at the middle of each 1 s step
            mids = [phase + k + 0.5 for k in range(60)]
            assert sum(1 for t in mids if start <= t < start + m.HL_S) >= 2


def test_tones_are_220_880_440_and_the_second_is_the_highest():
    peaks = []
    for hz in m.TONES_HZ:
        y = m.tone(hz)
        spec = np.abs(np.fft.rfft(y))
        peaks.append(float(np.fft.rfftfreq(len(y), 1 / m.SR)[spec.argmax()]))
    assert [round(p) for p in peaks] == [220, 880, 440]
    assert int(np.argmax(peaks)) == 1


def test_detector_sees_the_outline_when_it_is_there_and_not_when_it_is_not():
    import cv2

    with tempfile.TemporaryDirectory() as d:
        b = Path(d)
        (b / "slides").mkdir()
        for s in ("s3", "s3B", "s3C"):
            m.render(s).im.save(b / "slides" / f"{s}.png")
        for size, interp in (((768, 432), cv2.INTER_AREA), ((448, 251), cv2.INTER_LINEAR)):
            refs = {s: m._ref(s, size, b, interp) for s in ("s3", "s3B", "s3C")}
            for s in ("s3", "s3B", "s3C"):
                got, d0, d1 = m.classify(m._ref(s, size, b, interp), refs)
                assert got == s and d0 < d1


def test_the_shipped_content_keeps_each_fact_in_its_channel():
    ch = {f"slide:{s}": " ".join(m.render(s).texts) for s in m.STATES}
    ch["handout"] = " ".join(t for t, _ in m.HANDOUT)
    ch.update({f"speech:{k}": v for k, v in m.NARRATION.items()})
    for fid, (_, _, rx) in m.FACTS.items():
        hits = {k for k, v in ch.items() if re.search(rx, v, re.I)}
        assert hits <= m.FACT_HOME[fid], (fid, hits)
    nums = set(re.findall(r"\d+(?:\.\d+)?", ch["handout"]))
    assert nums == {"0.75"}
    assert not any(re.search(r"\b[BC]\b", v) for v in m.NARRATION.values())      # the narrator never says the chain letters ("A" is also the article, so only B and C are tested)


def test_leak_patterns_catch_known_leaks():
    leaks = {"F1": "the table has 13 slots", "F2": "the load factor limit is 0.75", "F5": "the second tone is higher", "F6": "this is chain B", "F7": "it grows to forty-three",
             "F8": "open addressing works best below a load factor of 0.5", "F4": "an arrow labelled +3", "F3": "the tallest bar is slot 8"}
    for fid, text in leaks.items():
        assert re.search(m.FACTS[fid][2], text, re.I), fid


def test_forty_three_is_not_a_common_growth_rule_from_thirteen():
    def next_prime(n):
        while any(n % p == 0 for p in range(2, int(n ** 0.5) + 1)):
            n += 1
        return n
    guesses = {next_prime(math.ceil(13 * f)) for f in (1.5, 2, 2.5, 3, 3.5, 4, 5)}
    assert m.NEW_SIZE not in guesses


def test_view_assignment_never_gives_one_verifier_two_views_of_a_question():
    qs = [{"id": f"P2-0{i}", "category": c} for i, c in enumerate(["text-sufficient", "notes-required", "frame-required", "frame-required", "AV-required", "AV-required", "insufficient-evidence", "answerable-but-withheld"], 1)]
    tasks = m.assign_views(qs)
    assert tasks == m.assign_views(qs)                                              # deterministic
    for q in qs:
        mine = [t for t in tasks if t["question_id"] == q["id"]]
        assert {t["view"] for t in mine} == set(m.REQUIRED_VIEWS[q["category"]])
        per_verifier = {}
        for t in mine:
            per_verifier.setdefault(t["verifier"], []).append(t["view"])
        assert all(len(v) == 1 for v in per_verifier.values())
        if len(m.REQUIRED_VIEWS[q["category"]]) == 2:
            assert all(t["single_verifier"] for t in mine)
    assert len({t["task"] for t in tasks}) == len(tasks)


def test_packet_refuses_a_scaffold_build(tmp_path):
    (tmp_path / "MANIFEST.json").write_text(json.dumps({"status": "scaffold: narration is a SILENT STAND-IN"}))
    with pytest.raises(SystemExit, match="scaffold"):
        m.packet(tmp_path, tmp_path / "out", tmp_path / "q.json")


@pytest.mark.skipif(os.environ.get("P2_MEDIA_E2E") != "1", reason="slow: builds the video (about 40 s)")
def test_end_to_end_scaffold_builds_deterministically_and_validates(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    m.build(a), m.build(b)
    assert m.sha(a / "p2_hash_tables_synthetic.mp4") == m.sha(b / "p2_hash_tables_synthetic.mp4")
    assert m.sha(a / "handout.pdf") == m.sha(b / "handout.pdf")
    assert m.validate(a)["all_automated_ok"]
