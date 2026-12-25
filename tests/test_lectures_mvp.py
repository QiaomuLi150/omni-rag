"""E4: the staging MVP end to end in its modes, with every label saying what is real and what is simulated."""

import json
from pathlib import Path

import pytest

from src.lectures import mvp

REAL_ROOT = Path(__file__).resolve().parents[1] / "data/lectures/ocw_6006_s2020"


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    pipe, embed, idx = mvp.build_synthetic_omni(tmp_path_factory.mktemp("mvp"))
    yield pipe, embed
    idx.close()


def test_synthetic_omni_answers_a_cross_modal_question_with_valid_citations_and_joint_av(synthetic):
    pipe, embed = synthetic
    q = "how many slots does the hash table drawn on the board have, and why do the chains stay short?"
    ans = pipe.ask(q, embed(q))
    a = ans.answer
    assert ans.mode == "SYNTHETIC-OMNI" and a["simulated"] and a["grounded"] and not a["invalid_citations"] and not a["uncited_sentences"]
    assert "m = 5 slots" in a["text"] and "load factor below one" in a["text"], "the board-only fact and the speech-only fact are both in the answer"
    cite = a["citations"][0]
    assert cite["t0"] <= 10 and cite["t1"] >= 20 and {"keyframe", "transcript_window", "notes_section"} <= set(ans.retrieval["moments"][0]["kinds"])
    assert all(s["asset_ids"] and s["source_page"] for s in cite["sources"])
    av = ans.av
    assert av["mode"] == "AV_JOINT_NATIVE" and av["simulated"] and not av["validated_on_real_endpoint"]
    assert av["request"]["images"] == av["request"]["audio_parts"] == av["request"]["steps"] > 0 and not av["cited_times_outside_clip"]
    assert av["clip"]["t0"] >= cite["t0"] - 1 and av["clip"]["t1"] <= cite["t1"] + 1, "the audio-video clip is the retrieved moment"
    text = ans.render()
    for must in ("SIMULATED", "validated on real endpoint: False", "CITATIONS:"):
        assert must in text
    json.dumps(ans.to_dict(), default=str)


def test_a_speech_question_and_an_unanswerable_one(synthetic):
    pipe, embed = synthetic
    q = "what does the lecturer say about push and pop on a stack"
    ans = pipe.ask(q, embed(q))
    assert ans.answer["grounded"] and ans.answer["citations"][0]["t0"] >= 28 and "constant time" in ans.answer["text"]
    none = pipe.ask("what is the capital of france", embed("what is the capital of france"))
    assert none.answer["grounded"], "whatever it says is either abstention or cited evidence that was retrieved"


def test_real_omni_refuses_until_its_prerequisites_hold(tmp_path):
    with pytest.raises(mvp.Blocked) as e:
        mvp.build_real_omni(tmp_path, tmp_path, tmp_path / "i", "", 0)
    msg = str(e.value)
    assert "REAL-OMNI is not available yet" in msg and "no real frame vectors" in msg and "authorization" in msg and ("cleared" in msg or "no licence audit" in msg)
    assert mvp.main(["demo", "--mode", "real-omni", "--root", str(tmp_path)]) == 3


@pytest.mark.skipif(not (REAL_ROOT / "_e1" / "vectors_text.npz").exists(), reason="needs the real E1 text vectors on this machine")
def test_real_text_mode_uses_real_vectors_and_says_it_is_not_cross_modal(tmp_path):
    pipe, queries, idx = mvp.build_real_text(REAL_ROOT, REAL_ROOT / "_e1", tmp_path / "idx")
    try:
        assert len(queries) >= 40 and pipe.retriever.has_frames is False
        q = next(t for t in sorted(queries) if "hash" in t.lower())
        ans = pipe.ask(q, queries[q])
        assert ans.mode == "REAL-TEXT" and ans.answer["simulated"] and ans.answer["grounded"] and ans.answer["citations"]
        assert any("not a cross-modal one" in c for c in ans.retrieval["caveats"]) and "no frame vectors" in ans.labels["retrieval"].lower() and ans.labels["evaluation"].startswith("none")
        assert all(m["lecture_id"].startswith("ocw6006s20") for m in ans.retrieval["moments"]) and ans.av is None
        assert all(s["source_page"].startswith("https://ocw.mit.edu") for c in ans.answer["citations"] for s in c["sources"] if s["source_page"])
        free = pipe.ask("what is a collision in hashing", None)
        assert free.retrieval["channels_used"] == ["bm25"], "free text without an embedder uses the lexical channel only"
    finally:
        idx.close()


def _real_style_root(tmp_path):
    """The synthetic course laid out like the real corpus + E1 output (text and frame vectors in E1's file format) and a licence audit that clears its video."""
    import numpy as np

    from src.lectures import synth_course as sc
    from src.lectures.schema import Kind

    root = sc.build(tmp_path / "course")
    units = mvp.load_units(root)
    sim = sc.SimConcept()
    vec = sim.vectors_for(units)
    out = root / "_e1"
    out.mkdir()
    for group, kinds in (("text", (Kind.TRANSCRIPT_WINDOW, Kind.NOTES_SECTION)), ("image", (Kind.KEYFRAME,))):
        us = [u for u in units if u.kind in kinds]
        np.savez(out / f"vectors_{group}.npz", ids=np.array([u.item_id for u in us]), lecture=np.array([u.lecture_id for u in us]), content_hash=np.array([u.content_hash for u in us]),
                 vectors=np.stack([vec[u.item_id] for u in us]).astype(np.float32))
    return root, out, sim


def _clear_video(root):
    from datetime import datetime, timezone

    (root / "license_audit.json").write_text(json.dumps({"audited_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "assets": [{"asset_id": "SYN1:video", "status": "cleared", "reasons": []}]}))


def test_real_frame_vectors_plug_into_the_existing_pipeline_only_when_the_video_is_cleared(tmp_path):
    from src.lectures import synth_course as sc

    root, out, sim = _real_style_root(tmp_path)
    with pytest.raises(mvp.Blocked, match="not cleared|no licence audit"):
        mvp.build_real_text(root, out, tmp_path / "i0")
    assert "not cleared" in " ".join(mvp.real_omni_blockers(root, out)) or "no licence audit" in " ".join(mvp.real_omni_blockers(root, out))
    _clear_video(root)
    assert mvp.real_omni_blockers(root, out) == []

    class Prov:                                         # a stand-in for the shared servers: records what it is asked, returns the answer the evidence supports
        def __init__(self):
            self.calls = []

        def embed_text(self, texts, instruction=None):
            self.calls.append(("embed", texts[0]))
            return type("E", (), {"vectors": [sim.text(texts[0], "q").tolist()]})()

        def generate(self, prompt, media=None, max_tokens=160, **kw):
            self.calls.append(("generate", len(media or [])))
            tag = __import__("re").search(r"\[(SYN1@\d+-\d+)\]", prompt).group(1)
            assert all(Path(m).exists() for m in (media or []))
            return type("G", (), {"text": f"The board shows m = 5 slots [{tag}].", "model": "stub", "prompt_tokens": 500})()

    from pathlib import Path

    prov = Prov()
    pipe, embed, idx, budget = mvp.build_real_omni(root, out, tmp_path / "i1", "owner", 2, provider=prov, scope=sc.ACL_SCOPE, floor=0.85)
    try:
        assert pipe.retriever.has_frames and pipe.mode == "REAL-OMNI"
        q = "how many slots does the hash table drawn on the board have"
        ans = pipe.ask(q, embed(q))
        assert ans.mode == "REAL-OMNI" and not ans.answer["simulated"] and ans.answer["grounded"] and ans.answer["citations"]
        assert "dense_image" in ans.retrieval["channels_used"] and "keyframe" in ans.retrieval["moments"][0]["kinds"]
        assert [c[0] for c in prov.calls] == ["embed", "generate"] and prov.calls[1][1] >= 1, "one embedding and one generation, with the frames attached"
        assert budget.log == ["embed_text", "generate"] and budget.left == 0
        with pytest.raises(mvp.BudgetExhausted):
            pipe.ask(q, embed(q))
    finally:
        idx.close()
    with pytest.raises(mvp.Blocked, match="authorization"):
        mvp.build_real_omni(root, out, tmp_path / "i2", "", 0, provider=prov)


class _Av:
    """A native audio-video adapter stub for the policy tests (records what it was asked)."""

    def __init__(self, text=None, fail=False):
        self.text, self.fail, self.asked = text, fail, 0
        self.layout, self.transport = "per_message", None

    def answer(self, clip, question):
        from src.lectures import avsync

        self.asked += 1
        if self.fail:
            raise avsync.AVError("endpoint down")
        text = self.text or f"The speaker explained it [t={avsync.clock(clip.steps[1].t0)}]."
        req = {"steps": len(clip.steps), "images": len(clip.steps), "audio_parts": len(clip.steps), "tags": [f"[t={avsync.clock(s.t0)}]" for s in clip.steps]}
        return avsync.AVResult(text, AV_MODE, False, True, req, 0.1, avsync.cited_times(text))


AV_MODE = "AV_JOINT_NATIVE"


def test_the_provisional_policy_routes_by_route_and_never_drops_a_modality_silently(synthetic):
    pipe, embed = synthetic
    q_text = "how many slots does the hash table drawn on the board have, and why do the chains stay short?"
    pipe.policy = "provisional"
    try:
        a = pipe.ask(q_text, embed(q_text))
        assert a.answer["mode"] != AV_MODE and a.reader["policy"]["chosen"] == "qwen_text_frames" and a.av is None and a.reader["policy"]["degraded"] == []
        class Pix:
            def verify(self, frames, condition):
                return [len(frames) - 1] if frames else []
        pipe.verifier = Pix()
        pipe.av = _Av()
        q_vis = "What did the speaker say while the arrow pointed at the second box?"
        a = pipe.ask(q_vis, None)
        pol = a.reader["policy"]
        assert pol["selected_model"] == "MiniCPM-o" and pol["fallback"] is None and "original audio (waveform)" in pol["delivered_modalities"] and pol["images_delivered"] >= 0
        assert "lecture notes" not in pol["delivered_modalities"] and "speech (transcript)" not in pol["delivered_modalities"] and "lecture notes" in pol["retrieved_but_not_sent_to_the_model"], "the audio-video request carries only the clip: notes and transcript text are retrieved but not sent"
        assert pol["missing_modalities"] == ["lecture notes"]
        assert "original audio" in pol["required_modalities"] and "board/visual" in pol["required_modalities"]
        assert pol["chosen"] == "native_av" and pol["wants_native_av"] and a.av and a.answer["mode"] == AV_MODE and "unvalidated" in pol["name"]
        assert a.answer["citations"] and a.answer["citations"][0].get("via_time_tag"), "a time tag inside a delivered moment cites that moment, with its sources"
        pipe.av = _Av(text="It was said at [t=9:59].")
        out_of_range = pipe.ask(q_vis, None).answer
        assert not out_of_range["citations"], "a time tag outside every delivered moment cites nothing"
        pipe.av = _Av(fail=True)
        a = pipe.ask(q_vis, None)
        pol = a.reader["policy"]
        assert pol["fallback"] and "TF_FALLBACK" in pol["fallback"] and "original audio (waveform)" not in pol["delivered_modalities"] and "original audio" in pol["missing_modalities"], "what was not delivered is logged"
        assert pol["chosen"] == "qwen_text_frames" and any("endpoint down" in f for f in pol["failures"]) and any("TF_FALLBACK" in d for d in pol["degraded"]), "the fallback is stated, not silent"
        pipe.av = None
        assert any("not configured" in d for d in pipe.ask(q_vis, None).reader["policy"]["degraded"])

        class Boom:
            def read(self, *a, **k):
                raise RuntimeError("model down")
        keep = pipe.reader
        pipe.reader = Boom()
        a = pipe.ask(q_text, embed(q_text))
        assert a.answer["abstained"] and a.reader["policy"]["failures"] and a.reader["mode"] == "abstained-after-failure"
        pipe.reader = keep
    finally:
        pipe.policy, pipe.verifier, pipe.av = "both", None, None


def test_one_individually_cleared_lecture_is_enough_and_others_are_never_searched(tmp_path):
    import numpy as np
    from datetime import datetime, timezone

    from bench import e1_embed as e1
    from src.lectures import ingest_cpu as ic
    from tests.lectures_fixtures import make_corpus

    root = make_corpus(tmp_path / "c", lectures=("L1", "L2"), seconds=240)
    assert ic.ingest(root)["all_done"]
    units = mvp.load_units(root)
    rng = np.random.RandomState(0)
    out = root / "_e1"
    out.mkdir()

    def write(lectures):
        for group, kinds in (("text", ("transcript_window", "notes_section")), ("image", ("keyframe",))):
            us = [u for u in units if u.kind.value in kinds and (group == "text" or u.lecture_id in lectures)]
            v = rng.randn(len(us), 2048).astype(np.float32)
            np.savez(out / f"vectors_{group}.npz", ids=np.array([u.item_id for u in us]), lecture=np.array([u.lecture_id for u in us]), content_hash=np.array([u.content_hash for u in us]), vectors=v)

    def audit(cleared):
        (root / "license_audit.json").write_text(json.dumps({"audited_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                                                             "assets": [{"asset_id": f"{l}:video", "status": "cleared" if l in cleared else "needs_review", "reasons": ["why"]} for l in ("L1", "L2")]}))

    write({"L1"})
    audit({"L1"})
    assert mvp.lecture_clearance(root)[0] == ["L1"] and set(mvp.lecture_clearance(root)[1]) == {"L2"}
    assert mvp.real_omni_blockers(root, out) == [], "L1 alone is enough"
    assert any("L2" in b for b in mvp.real_omni_blockers(root, out, ["L2"])), "asking for an uncleared lecture is refused"
    write({"L1", "L2"})
    assert any("frame vectors of uncleared lectures" in b for b in mvp.real_omni_blockers(root, out)), "a frame vector of an uncleared lecture blocks everything"
    with pytest.raises(mvp.Blocked, match="not cleared"):
        mvp.build_real_text(root, out, tmp_path / "ix")
    write({"L1"})

    class Prov:
        def embed_text(self, texts, instruction=None):
            return type("E", (), {"vectors": [rng.randn(2048).tolist()]})()

        def generate(self, prompt, media=None, max_tokens=160, **kw):
            return type("G", (), {"text": "ok", "model": "stub", "prompt_tokens": 1})()

    pipe, embed, idx, budget = mvp.build_real_omni(root, out, tmp_path / "ii", "owner", 4, provider=Prov(), scope="course:fixturecourse")
    try:
        assert pipe.lecture_ids == ["L1"] and "L1" in pipe.labels["lectures"]
        ans = pipe.ask("what is on the board", embed("x"))
        assert {m["lecture_id"] for m in ans.retrieval["moments"]} <= {"L1"}
    finally:
        idx.close()


def test_native_av_is_skipped_with_a_recorded_fallback_when_under_six_seconds_remain_and_the_assembled_media_is_revalidated(synthetic):
    import dataclasses

    from src.lectures import avsync

    pipe, embed = synthetic
    q_vis = "What did the speaker say while the arrow pointed at the second box?"

    class Pix:
        def verify(self, frames, condition):
            return [len(frames) - 1] if frames else []

    pipe.policy, pipe.verifier, pipe.av = "provisional", Pix(), _Av()
    real = avsync.assemble_clip_segments
    try:
        pipe.exclusions = {"SYN1": [(0.0, 100.0, "privacy: excluded")]}                    # everything retrieved lies inside a reviewed excluded interval
        with pytest.raises(mvp.ExcludedInterval, match="nothing was sent to any model"):
            pipe.ask(q_vis, None)                                                            # refused BEFORE any reader or audio-video request (the pre-inference guard)
        assert pipe.av.asked == 0, "no audio-video request is made"

        pipe.exclusions = {}
        pipe.av_windows = {"SYN1": [(40.0, 43.0)]}                                           # the only approved window is 3 s: under the 6 s minimum, though nothing is excluded
        a = pipe.ask(q_vis, None)
        pol = a.reader["policy"]
        assert a.av is None and pipe.av.asked == 0, "no audio-video request is made"
        assert pol["chosen"] == "qwen_text_frames" and "TF_FALLBACK" in pol["fallback"] and any("not sent" in f for f in pol["failures"]), "the fallback and the reason are recorded"
        assert "original audio" in pol["missing_modalities"]
        pipe.av_windows = {}

        pipe.exclusions = {"SYN1": [(45.0, 50.0, "privacy: excluded")]}                    # the planned clip is clear of it ...
        def shifted(*a, **k):                                                                  # ... but the media as assembled is not: one step really lies in the excluded interval
            c = real(*a, **k)
            return dataclasses.replace(c, steps=[dataclasses.replace(c.steps[0], t0=45.0, t1=46.0)] + c.steps[1:])
        avsync.assemble_clip_segments = shifted
        pipe.av = _Av()
        a = pipe.ask(q_vis, None)
        assert pipe.av.asked == 0 and any("assembled clip" in f for f in a.reader["policy"]["failures"]), "the assembled boundaries are checked, not only the configured ones"

        avsync.assemble_clip_segments = real
        pipe.av = _Av()
        a = pipe.ask(q_vis, None)
        assert pipe.av.asked == 1 and a.reader["policy"]["chosen"] == "native_av", "with no overlap the clip is sent as before"
    finally:
        avsync.assemble_clip_segments = real
        pipe.exclusions, pipe.policy, pipe.verifier, pipe.av = {}, "both", None, None
