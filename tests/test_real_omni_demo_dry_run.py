"""The REAL-OMNI demo script and the small-course embedding script, end to end against simulated servers (plumbing only: no real model and no real vector)."""

import json
from pathlib import Path

import pytest

from bench import embed_course, real_omni_demo
from src.lectures import synth_speech_course as sp
from tests.test_live_compat4_and_speech_course import course as _course  # noqa: F401  (the placeholder-tone speech course fixture)


def test_embed_course_and_the_demo_run_against_simulated_servers_within_their_budgets(_course, tmp_path, capsys, monkeypatch):
    from src.lectures import mvp

    # This legacy script drives the toy speech course, whose moments are single 2-4 s sentences. The real-lecture minimum (mvp.MIN_CLIP_S = 6 s: a shorter excerpt is not worth a native audio-video
    # request) would make the script skip the audio-video request, so only here is the minimum lowered to keep the script's plumbing and call-count coverage; the minimum itself is tested below.
    monkeypatch.setattr(mvp, "MIN_CLIP_S", 2.0)
    root, tl = _course
    assert embed_course.main(["--root", str(root), "--out", str(tmp_path / "e1"), "--max-requests", "4", "--dry-run"]) == 0
    rep = json.loads((tmp_path / "e1" / "embed_course_report.json").read_text())
    assert rep["requests_used"] <= 3 and rep["written"]["text"] >= 4 and rep["written"]["image"] >= 2 and not rep["failed"]
    assert embed_course.main(["--root", str(root), "--out", str(tmp_path / "e2")]) == 2
    assert real_omni_demo.main(["--course", str(root), "--e1-out", str(tmp_path / "e1"), "--out", str(tmp_path / "o"), "--dry-run"]) == 0
    out = json.loads((tmp_path / "o" / "real_omni_demo.json").read_text())
    assert out["calls"]["calls"] == {"embedding": ["embed_text"] * 2, "qwen": ["generate"] * 2, "minicpmo": ["minicpmo"] * 2}
    r = out["results"][0]
    assert r["av"]["mode"] == "AV_JOINT_NATIVE" and r["av"]["request"]["audio_parts"] == r["av"]["request"]["images"] > 0 and r["answer"]["citations"]
    printed = capsys.readouterr().out
    assert "TF_FALLBACK" in printed and "native joint audio-video" in printed
    assert real_omni_demo.main(["--course", str(root), "--e1-out", str(tmp_path / "e1"), "--out", str(tmp_path / "o2")]) == 2


def test_the_visual_first_evaluation_script_runs_against_stubs_within_its_call_counts(_course, tmp_path):
    from bench import visual_first_eval as vfe

    root, tl = _course
    assert embed_course.main(["--root", str(root), "--out", str(tmp_path / "e1"), "--max-requests", "4", "--dry-run"]) == 0
    assert vfe.main(["--course", str(root), "--e1-out", str(tmp_path / "e1"), "--out", str(tmp_path / "o"), "--dry-run"]) == 0
    res = json.loads((tmp_path / "o" / "visual_first_eval.json").read_text())
    calls = res["summary"]["calls"]
    assert calls["embedding"] == ["embed_text"] and calls["qwen"].count("generate") == 7 and calls["minicpmo"] == ["minicpmo"] * 2
    assert [r["route"] for r in res["rows"]] == ["visual_first"] * 3 + ["text_first"]
    assert all(r["verifier_reply"] == "[1]" for r in res["rows"][:3]) and vfe.main(["--course", str(root), "--e1-out", str(tmp_path / "e1"), "--out", str(tmp_path / "o2")]) == 2


def test_the_replay_run_re_runs_reading_only_with_three_qwen_requests(_course, tmp_path):
    from bench import visual_first_eval as vfe

    root, tl = _course
    assert embed_course.main(["--root", str(root), "--out", str(tmp_path / "e1"), "--max-requests", "4", "--dry-run"]) == 0
    assert vfe.main(["--course", str(root), "--e1-out", str(tmp_path / "e1"), "--out", str(tmp_path / "o"), "--dry-run"]) == 0
    assert vfe.main(["--course", str(root), "--e1-out", str(tmp_path / "e1"), "--out", str(tmp_path / "o2"), "--dry-run", "--replay-verifier", str(tmp_path / "o" / "visual_first_eval.json"), "--only-visual"]) == 0
    res = json.loads((tmp_path / "o2" / "visual_first_eval.json").read_text())
    assert res["summary"]["calls"] == {"embedding": [], "qwen": ["generate"] * 3, "minicpmo": []} and [r["route"] for r in res["rows"]] == ["visual_first"] * 3


def _toy_pipeline(root, tmp_path):
    """The legacy demo's pipeline on the toy course with simulated servers; returns (pipe, embed, idx, budgets, av_calls)."""
    import numpy as np

    from bench import e1_embed as e1
    from src.lectures import avsync

    assert embed_course.main(["--root", str(root), "--out", str(tmp_path / "e1"), "--max-requests", "4", "--dry-run"]) == 0
    sim = e1.SimulatedEmbedder()

    class Prov:
        def embed_text(self, texts, instruction=None):
            return type("E", (), {"vectors": [sim._vec(texts[0], 2048).tolist()]})()

        def generate(self, prompt, media=None, max_tokens=160, **kw):
            import re

            tag = re.search(r"like \[([^\]]+)\]", prompt).group(1)
            return type("G", (), {"text": f"(stub) The arrow points at box A [{tag}].", "model": "stub", "prompt_tokens": 1})()

    pipe, embed, idx, budgets = real_omni_demo.build(root, tmp_path / "e1", Prov(), avsync.MockMiniCPMo(), 4, 4, 4, tmp_path / "work")
    return pipe, embed, idx, budgets


def test_a_moment_shorter_than_the_minimum_clip_sends_nothing_to_the_audio_video_server(_course, tmp_path):
    """The toy course's moments are 2-4 s, under the 6 s minimum. Intended policy: no :8004 request is made. Under the provisional policy the answer falls back to Qwen text+frames and the
    record says why; the legacy 'both' policy refuses (ExcludedInterval) rather than sending a clip it considers too short. Nothing is weakened: the exclusion and minimum rules are unchanged."""
    from src.lectures import mvp

    root, tl = _course
    pipe, embed, idx, (emb_b, qwen_b, av_b) = _toy_pipeline(root, tmp_path)
    q = "What did the speaker say while the arrow pointed at the second box?"
    try:
        assert mvp.MIN_CLIP_S == 6.0
        with pytest.raises(mvp.ExcludedInterval, match="no excerpt of at least 6 s"):
            pipe.ask(q, embed(q))
        assert av_b.log == [], "no audio-video request was made"

        class Pix:
            def verify(self, frames, condition):
                return [len(frames) - 1] if frames else []

        pipe.policy, pipe.verifier = "provisional", Pix()
        a = pipe.ask(q, embed(q))
        pol = a.reader["policy"]
        assert a.av is None and av_b.log == [] and pol["chosen"] == "qwen_text_frames" and "TF_FALLBACK" in pol["fallback"]
        assert any("no excerpt of at least 6 s" in f for f in pol["failures"]) and "original audio" in pol["missing_modalities"], "the fallback and its reason are recorded, not silent"
        assert a.answer["citations"], "the Qwen answer is still cited"
    finally:
        idx.close()
