"""The speech fixture and the prepared joint-AV test, exercised offline with placeholder audio (tones standing in for a person's recordings: a code check only)."""

import json
import wave
from pathlib import Path

import numpy as np
import pytest

from research.experiments import live_compat4 as lc4
from src.lectures import avsync, synth_speech_course as sp


@pytest.fixture(scope="module")
def course(tmp_path_factory):
    audio = tmp_path_factory.mktemp("rec")
    for k in range(1, 5):                                  # PLACEHOLDER: 3 s tones, one pitch per sentence
        t = np.arange(int(3.0 * sp.SR)) / sp.SR
        x = (0.3 * np.sin(2 * np.pi * (300 + 100 * k) * t)).astype(np.float32)
        with wave.open(str(audio / f"s{k}.wav"), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(sp.SR)
            w.writeframes((x * 32767).astype(np.int16).tobytes())
    root = tmp_path_factory.mktemp("spk") / "c"
    tl = sp.build(root, audio, placeholder=True)
    return root, tl


def test_the_fixture_times_the_diagram_to_the_recordings_and_no_text_names_the_sentence(course):
    root, tl = course
    segs = tl["segments"]
    assert [s["target"] for s in segs] == list(sp.TARGETS) and all(abs((s["t1"] - s["t0"]) - 4.0) < 0.05 for s in segs) and segs[0]["t0"] == 0.0 and segs[1]["t0"] == segs[0]["t1"]
    assert tl["placeholder_audio"] and "code only" in tl["note"] or "placeholder" in tl["note"]
    vtt = (root / "SPK1" / "captions.vtt").read_text()
    assert sp.SENTENCES[1] in vtt and "arrow" not in vtt.lower() and "green" not in vtt.lower()
    clip = avsync.assemble_clip(root / "SPK1" / "lecture.mp4", 0.0, segs[-1]["t1"], root / "_av", "SPK1")
    assert len(clip.steps) >= 15 and clip.tokens < 6000
    import cv2

    for s in segs:                                          # the picture at the middle of each segment shows the arrow above that segment's box
        cap = cv2.VideoCapture(str(root / "SPK1" / "lecture.mp4"))
        cap.set(cv2.CAP_PROP_POS_MSEC, (s["t0"] + s["t1"]) / 2 * 1000)
        ok, frame = cap.read()
        cap.release()
        assert ok
        col = {"A": 115, "B": 255, "C": 395, "D": 535}[s["target"]]
        assert frame[100:140, col - 25:col + 25].max() > 200, "a bright arrow sits above the target box"


def test_questions_need_both_modalities_and_the_controls_strip_exactly_one(course):
    root, tl = course
    clip = avsync.assemble_clip(root / "SPK1" / "lecture.mp4", 0.0, 8.0, root / "_av2", "SPK1")
    c = lc4.conditions(clip, sp.QUESTIONS[0]["question"])
    kinds = lambda p: {part["type"] for m in p["messages"] for part in m["content"]}
    assert kinds(c["joint"]) >= {"image_url", "audio_url"} and "audio_url" not in kinds(c["video_only"]) and "image_url" not in kinds(c["audio_only"])
    assert "image_url" in kinds(c["video_only"]) and "audio_url" in kinds(c["audio_only"])
    assert len(c["joint"]["messages"]) == len(clip.steps), "per-message layout: each step carries its own frame and audio"
    assert lc4.correct("The arrow points at box A, which is green.", ("a", "green")) and not lc4.correct("It points at the box labelled B (orange)", ("a", "green"))
    assert lc4.correct("The queue absorbs bursts", ("queue", "burst")) and not lc4.correct("something else", ("queue", "burst"))


def test_the_harness_runs_end_to_end_against_the_mock_and_refuses_the_real_endpoint_without_authorization(course, tmp_path, capsys):
    root, tl = course
    assert lc4.main(["--course", str(root), "--out", str(tmp_path / "o"), "--dry-run"]) == 0
    ledger = json.loads((tmp_path / "o" / "live_compat4_ledger.json").read_text())
    assert len(ledger) == 6 and {(r["question"], r["condition"]) for r in ledger} == {(q, c) for q in ("q1", "q2") for c in ("joint", "audio_only", "video_only")}
    verdict = json.loads((tmp_path / "o" / "live_compat4_verdict.json").read_text())
    assert verdict["NATIVE_JOINT_SHOWN"] is False and verdict["placeholder_audio"], "placeholder audio can never show anything about the model"
    assert lc4.main(["--course", str(root), "--out", str(tmp_path / "o2")]) == 2 and "authorized-by" in capsys.readouterr().err
    out = lc4.run(root, lambda payload: "Box A, green. The queue absorbs bursts.", "t")
    assert out["verdict"]["joint_correct_of_2"] == 2 and out["verdict"]["controls_correct_of_4"] == 4 and not out["verdict"]["NATIVE_JOINT_SHOWN"], "a model that answers everything shows leakage, not joint use"


def test_the_qwen_test_harness_runs_against_a_stub_measures_everything_and_refuses_the_real_server_unauthorized(tmp_path, capsys):
    from bench import live_qwen_tv as lq

    assert lq.main(["--out", str(tmp_path / "o")]) == 2 and "authorized-by" in capsys.readouterr().err
    assert lq.main(["--out", str(tmp_path / "o"), "--dry-run"]) == 0
    rows = json.loads((tmp_path / "o" / "live_qwen_tv_ledger.json").read_text())
    assert len(rows) == lq.MAX_REQUESTS == 8 and sum(1 for r in rows if r["frames_sent"] == 0) == 4 and all(r["within_8192"] for r in rows)
    summ = json.loads((tmp_path / "o" / "live_qwen_tv_summary.json").read_text())
    assert summ["pairs"] == 4 and "NOT audio understanding" in summ["claim"] and summ["failures"] == []
    by = {r["qid"]: r for r in rows}
    assert by["board-hash"]["packed_tokens_estimate"] == by["board-hash-NOFRAMES"]["packed_tokens_estimate"], "same evidence in both arms of a pair"
    assert all(r["prompt_tokens_actual"] == 1000 and r["packed_tokens_estimate"] > 0 and "clipping" in r for r in rows)
    assert lq.support("The board has m = 5 slots", "m = 5 slots appears on the board has") == 1.0 and lq.support("Paris is in France", "the board") == 0.0


def test_the_recording_check_accepts_speech_like_audio_and_rejects_a_steady_tone_silence_and_a_missing_file(tmp_path):
    def write(name, x):
        with wave.open(str(tmp_path / name), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(sp.SR)
            w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())

    t = np.arange(int(4 * sp.SR)) / sp.SR
    rng = np.random.RandomState(0)
    syll = (0.5 + 0.5 * np.sign(np.sin(2 * np.pi * 3 * t))) * (0.3 * rng.randn(len(t)))        # bursts of noise at a syllable rate with pauses: loudness varies
    for k in (1, 2, 3):
        write(f"s{k}.wav", syll)
    write("s4.wav", 0.3 * np.sin(2 * np.pi * 440 * t))                                       # a steady tone
    rep = sp.check_recordings(tmp_path)
    assert not rep["ok"] and [f["problems"] for f in rep["files"][:3]] == [[], [], []] and "not speech-like (steady)" in rep["files"][3]["problems"]
    write("s4.wav", 0.0 * t)
    assert "too quiet (below -45 dBFS)" in sp.check_recordings(tmp_path)["files"][3]["problems"]
    (tmp_path / "s4.wav").unlink()
    assert "missing recording s4" in sp.check_recordings(tmp_path)["files"][3]["problems"][0]
    write("s4.wav", syll)
    assert sp.check_recordings(tmp_path)["ok"]


def test_the_sync_check_passes_on_the_fixture_whatever_the_sentence_durations_and_catches_a_misaligned_clip(tmp_path):
    audio = tmp_path / "rec"
    audio.mkdir()
    durations = [2.3, 3.7, 2.9, 4.4]                      # sentences of different, non-integer lengths
    for k, d in enumerate(durations, 1):
        t = np.arange(int(d * sp.SR)) / sp.SR
        x = (0.3 * np.sin(2 * np.pi * (300 + 90 * k) * t) * (0.6 + 0.4 * np.sign(np.sin(2 * np.pi * 3 * t)))).astype(np.float32)
        with wave.open(str(audio / f"s{k}.wav"), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(sp.SR)
            w.writeframes((x * 32767).astype(np.int16).tobytes())
    root = tmp_path / "c"
    tl = sp.build(root, audio, placeholder=True)
    assert [round(s["speech_t1"] - s["speech_t0"], 2) for s in tl["segments"]] == durations and tl["segments"][-1]["t1"] == pytest.approx(sum(durations) + 4.0, abs=0.01)
    clip = avsync.assemble_clip(root / "SPK1" / "lecture.mp4", 0.0, tl["segments"][-1]["t1"], root / "_av", "SPK1")
    rep = lc4.verify_sync(root, clip, tl)
    end = tl["segments"][-1]["t1"]                                                       # 17.3 s: the last 0.3 s is the closing half-second pad
    assert rep["ok"] and rep["frames_checked"] == len(clip.steps) and rep["speech_steps"] > 0
    # policy since the corrective cycle (avsync.assemble_clip): a trailing sliver shorter than half a step is dropped, so the clip ends at the last WHOLE step; the dropped part is silence only
    assert abs(clip.steps[-1].t1 - int(end)) < 1e-6 and 0 < end - clip.steps[-1].t1 < 0.5 and clip.steps[-1].t1 >= tl["segments"][-1]["speech_t1"], "the sliver is dropped and no speech is lost"
    assert all(abs((s.t1 - s.t0) - 1.0) < 1e-6 for s in clip.steps), "every step is a whole step, exactly as long as its audio"
    shifted = json.loads(json.dumps(tl))
    for g in shifted["segments"]:
        g["t0"] += 1.5
        g["t1"] += 1.5
        g["speech_t0"] += 1.5
        g["speech_t1"] += 1.5
    with pytest.raises(avsync.AVError):
        lc4.verify_sync(root, clip, shifted)
    clip2 = avsync.assemble_clip(root / "SPK1" / "lecture.mp4", 0.0, tl["segments"][-1]["t1"], root / "_av2", "SPK1")
    import shutil

    other = root / "_av2" / Path(clip2.steps[3].audio_path).name
    shutil.copy(clip2.steps[5].audio_path, other)
    with pytest.raises(avsync.AVError, match="differs from the source"):
        lc4.verify_sync(root, clip2, tl)
    (tmp_path / "o").mkdir()
    out = lc4.run(root, lambda payload: "x", "t", tmp_path / "o")
    assert (tmp_path / "o" / "live_compat4_sync_check.json").exists() and out["verdict"]["placeholder_audio"]


def test_the_sync_check_still_exercises_the_silent_pads_with_half_second_steps(tmp_path):
    """With one-second steps no step lies wholly inside a 0.5 s pad any more (the trailing-sliver rule dropped the only one), so the 'audio is silent in the pads' check is covered here with 0.5 s steps
    on sentences whose edges fall on half seconds (the arrow changes exactly at a step edge, never at a step's middle)."""
    audio = tmp_path / "rec"
    audio.mkdir()
    for k, d in enumerate([2.5, 3.5, 3.0, 4.0], 1):
        t = np.arange(int(d * sp.SR)) / sp.SR
        x = (0.3 * np.sin(2 * np.pi * (300 + 90 * k) * t) * (0.6 + 0.4 * np.sign(np.sin(2 * np.pi * 3 * t)))).astype(np.float32)
        with wave.open(str(audio / f"s{k}.wav"), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(sp.SR)
            w.writeframes((x * 32767).astype(np.int16).tobytes())
    root = tmp_path / "c"
    tl = sp.build(root, audio, placeholder=True)
    clip = avsync.assemble_clip(root / "SPK1" / "lecture.mp4", 0.0, tl["segments"][-1]["t1"], root / "_av", "SPK1", step_s=0.5)
    rep = lc4.verify_sync(root, clip, tl)
    assert rep["ok"] and rep["speech_steps"] > 0 and rep["pad_steps"] > 0 and abs(clip.steps[-1].t1 - tl["segments"][-1]["t1"]) < 1e-6
