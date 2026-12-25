"""Visual-first retrieval: routing from wording, the candidate pool, the one-request verification, resolution to times and the join with synchronized speech, with a stub that looks at pixels."""

import numpy as np
import pytest

from bench import embed_course
from bench.lecturebench.staging import StagingIndex
from src.lectures import mvp, reader as rd, retriever as rt, synth_speech_course as sp, visual_first as vf
from src.lectures.moments import AssembleConfig
from src.lectures.provenance import CorpusManifest
from src.security.principals import Principal
from tests.test_live_compat4_and_speech_course import course as _course  # noqa: F401


@pytest.mark.parametrize("q,route", [
    ("What did the speaker say while the arrow pointed at the blue box?", "visual_first"),
    ("What did the lecturer explain when the diagram showed the red square?", "visual_first"),
    ("What is said at the moment the graph is drawn on the board?", "visual_first"),
    ("Which box was the arrow pointing at while the speaker talked about caching?", "text_first"),
    ("What does the lecturer say about hash tables?", "text_first"),
    ("What did the speaker say when she mentioned the queue?", "text_first"),
    ("What is written on the board while the lecturer explains collisions?", "text_first"),
])
def test_routing_from_wording_alone(q, route):
    plan = vf.classify_query(q)
    assert plan.route == route and plan.heuristic and plan.reason
    assert (plan.visual_condition is not None) == (route == "visual_first")


def test_the_condition_is_the_temporal_clause_not_the_whole_question():
    assert vf.classify_query("What did the speaker say while the arrow pointed at the blue box?").visual_condition == "the arrow pointed at the blue box"


class FakeIndex:
    def __init__(self, n):
        from src.lectures.schema import Kind, Unit

        self.units = {f"L:kf:{i:09d}": Unit(item_id=f"L:kf:{i:09d}", kind=Kind.KEYFRAME, course_id="c", lecture_id="L", source_id="s", start_timestamp=float(i), end_timestamp=float(i + 1),
                                           image_path=f"f{i}.jpg", asset_ids=["a"], license_keys=["k"], acl_scope="course:c") for i in range(n)}
        rng = np.random.RandomState(0)
        self.vec = {k: v / np.linalg.norm(v) for k, v in ((k, rng.randn(16)) for k in self.units)}


def test_the_pool_is_everything_when_small_and_half_embedding_half_even_sample_when_large():
    p = Principal("p", frozenset({"course:c"}))
    small = vf.frame_pool(FakeIndex(6), None, p, None, k=8)
    assert [u.start_timestamp for u in small] == [0, 1, 2, 3, 4, 5]
    idx = FakeIndex(100)
    qvec = idx.vec["L:kf:000000042"]
    pool = vf.frame_pool(idx, qvec, p, None, k=8)
    times = [u.start_timestamp for u in pool]
    assert len(pool) == 8 and 42 in times and times == sorted(times), "the embedding's best frame is in"
    assert max(b - a for a, b in zip(times, times[1:])) < 40 and times[0] < 15 and times[-1] > 70, "and the even sample covers the whole lecture, so a weak embedding cannot hide the right frame"
    assert vf.frame_pool(idx, qvec, Principal("x", frozenset({"course:other"})), None, 8) == []


def test_the_qwen_verifier_sends_one_request_with_numbered_images_and_parses_the_list(tmp_path):
    class Prov:
        def __init__(self, reply):
            self.reply, self.calls = reply, []

        def generate(self, prompt, media=None, max_tokens=40, **kw):
            self.calls.append((prompt, media))
            return type("G", (), {"text": self.reply})()

    idx = FakeIndex(5)
    frames = list(idx.units.values())
    v = vf.QwenFrameVerifier(Prov("[2, 4]"), tmp_path)
    assert v.verify(frames, "the arrow pointed at the blue box") == [1, 3] and len(v.provider.calls) == 1 and len(v.provider.calls[0][1]) == 5
    assert "the arrow pointed at the blue box" in v.provider.calls[0][0] and "image 1 first" in v.provider.calls[0][0]
    assert vf.QwenFrameVerifier(Prov("The matching images are [3] because"), tmp_path).verify(frames, "x") == [2]
    assert vf.QwenFrameVerifier(Prov("[]"), tmp_path).verify(frames, "x") == [] and vf.QwenFrameVerifier(Prov("none"), tmp_path).verify(frames, "x") == []
    assert vf.QwenFrameVerifier(Prov("[0, 9, 2]"), tmp_path).verify(frames, "x") == [1], "numbers outside 1..n are ignored"


class PixelVerifier(vf.FrameVerifier):
    """A stand-in for the vision model that looks at pixels: confirms the frames whose arrow sits above the box whose colour the condition names (test code only)."""

    BOX = {"red": 395, "green": 115, "blue": 535, "orange": 255}

    def __init__(self, root):
        self.root, self.calls = root, 0

    def verify(self, frames, condition):
        import cv2

        self.calls += 1
        colour = next(c for c in self.BOX if c in condition)
        out = []
        for i, u in enumerate(frames):
            img = cv2.imread(str(self.root / u.image_path))
            if img[100:140, self.BOX[colour] - 25:self.BOX[colour] + 25].max() > 200:
                out.append(i)
        return out


@pytest.fixture(scope="module")
def pipe(_course, tmp_path_factory):
    root, tl = _course
    out = tmp_path_factory.mktemp("e1")
    assert embed_course.main(["--root", str(root), "--out", str(out), "--dry-run"]) == 0
    idx = StagingIndex.build(root, out, tmp_path_factory.mktemp("idx"))
    retr = rt.MomentRetriever(idx, rt.REAL_OMNI, CorpusManifest.read(root / "manifest.json"), AssembleConfig(pad_s=0.5, cluster_gap_s=1.0, min_overlap_s=1.0), floor=0.0)
    verifier = PixelVerifier(root)
    p = mvp.Pipeline(retr, root, rd.SimulatedReader(), Principal("p", frozenset({"course:synspeech"})), "REAL-OMNI (test)", {}, verifier=verifier)
    yield p, tl, verifier
    idx.close()


@pytest.mark.parametrize("colour,sentence_idx", [("blue", 2), ("orange", 3), ("red", 0), ("green", 1)])
def test_a_visual_anchor_resolves_to_the_synchronized_sentence_for_every_target_and_time(pipe, colour, sentence_idx):
    p, tl, verifier = pipe
    q = f"What did the speaker say while the arrow pointed at the {colour} box?"
    ans = p.ask(q, np.random.RandomState(1).randn(2048))          # the question vector is irrelevant here: the frames decide
    mom = ans.retrieval["moments"][0]
    seg = tl["segments"][sentence_idx]
    assert mom["t0"] < seg["speech_t1"] and mom["t1"] > seg["speech_t0"], "the moment overlaps the sentence spoken while that arrow is shown"
    texts = " ".join(u["text"] for u in mom["units"] if u["kind"] == "transcript_window")
    assert sp.SENTENCES[sentence_idx].split(",")[0] in texts or sp.SENTENCES[sentence_idx][:20] in texts
    assert ans.retrieval["channels_used"] == ["frame_pool", "visual_verify"] and "route: visual_first" in ans.retrieval["caveats"][0]
    kf = [u for u in mom["units"] if u["kind"] == "keyframe"]
    assert kf and all("visual_verify" in u["found_by"] for u in kf), "only confirmed frames are delivered, and provenance records how they were found"
    assert ans.answer["grounded"] and ans.answer["citations"]


def test_text_first_questions_are_unchanged_and_a_verifier_that_confirms_nothing_falls_back(pipe):
    p, tl, verifier = pipe
    before = verifier.calls
    ans = p.ask("Which box was the arrow pointing at while the speaker talked about caching?", np.random.RandomState(2).randn(2048))
    assert verifier.calls == before and "route: text_first" in ans.retrieval["caveats"][0] and "dense_image" in ans.retrieval["channels_used"], "no verification call for a text-first question"

    class Nothing(vf.FrameVerifier):
        def verify(self, frames, condition):
            return []

    p.verifier = Nothing()
    ans = p.ask("What did the speaker say while the arrow pointed at the blue box?", np.random.RandomState(3).randn(2048))
    assert "fell back to text-first" in ans.retrieval["caveats"][0] and ans.retrieval["moments"]
    p.verifier = None
    assert "no frame verifier is configured" in p.ask("What did the speaker say while the arrow pointed at the blue box?", None).retrieval["caveats"][0]


def test_the_reader_is_told_what_the_delivered_frames_were_confirmed_to_show_and_a_replay_reuses_recorded_decisions(pipe):
    p, tl, verifier = pipe
    from src.lectures.packer import pack

    q = "What did the speaker say while the arrow pointed at the blue box?"
    res = p.retriever.search_visual_first(q, None, p.principal, "the arrow pointed at the blue box", verifier)
    prompt = rd.build_prompt(q, pack(res.assembly), res.visual_condition)
    assert 'selected because they show: "the arrow pointed at the blue box"' in prompt and "confirmed by a vision-language model" in prompt
    assert "selected because" not in rd.build_prompt(q, pack(res.assembly))
    pool = vf.frame_pool(p.retriever.index, None, p.principal, None)
    n = verifier.verify(pool, "the arrow pointed at the blue box")
    replay = vf.ReplayVerifier({"the arrow pointed at the blue box": [i + 1 for i in n]}, {"the arrow pointed at the blue box": str([i + 1 for i in n])})
    assert replay.verify(pool, "the arrow pointed at the blue box") == n and replay.verify(pool, "something else") == [] and replay.last_reply is None
