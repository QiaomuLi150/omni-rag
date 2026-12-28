"""M4.1 acceptance scorer and the fixture lecture backend (CPU, no service)."""

from pathlib import Path

import pytest

from research.experiments import omni_m41_accept as acc
from src.omni.fixture_lecture import FixtureLectureService

CASES = {c["id"]: c for c in acc.fixture_cases()}
KINDS = {"doc#1": ("document", None), "obs:m:1": ("lecture", "heard"), "obs:m:2": ("lecture", "seen")}


def resp(answer, cited, outcome="answered", coverage=None, withheld=(), raw=None, observed=True):
    entries = [{"entry_id": i, "channel": c, "origin": "model_derived" if k else "original", "notes": {"kind": k, "caption_check": "consistent", "echo_suspect": False, "question_overlap": 0.0}, "locator": {"t0": 5.0, "t1": 6.0}}
               for i, (c, k) in KINDS.items() if observed or not k]
    import re

    def ids_of(sentence):
        return [i for i in re.findall(r"\[([^\]\s]+)\]", sentence)]

    claims = [{"keep": True, "text_without_citations": re.sub(r"\[[^\]]*\]", "", x).strip(), "valid_ids": ids_of(x), "sentence": x} for x in re.split(r"(?<=\.)\s+", answer) if x.strip()]
    return {"outcome": outcome, "answer": answer, "evidence": {"manifest": {"entries": entries}},
            "native": {"answer_raw": raw or answer, "citations": {"items": [{"id": c, "valid": True} for c in cited]}, "coverage": coverage or {"document": "native", "lecture": "native"},
                       "grounding": {"claims": claims, "withheld": list(withheld), "n_kept": len(claims), "n_withheld": len(withheld)}, "reader_budget": {"made": ["observer", "final_reader"]}}}


FULL = "The runbook says LRU with 512 entries [doc#1]. The speaker says caching removes repeated work [obs:m:1]. The arrow points at the green box [obs:m:2]."


def test_the_full_arm_needs_each_fact_cited_from_the_source_that_can_have_it():
    r = acc.score_fixture(CASES["F0_all_sources"], 200, resp("The runbook says least-recently-used with 512 entries [doc#1]. The speaker says caching removes repeated work [obs:m:1]. The arrow points at the green box [obs:m:2].", ["doc#1", "obs:m:1", "obs:m:2"]))
    assert r["passed"] and r["class"] == "full_cross_modal" and r["native_av_used"]
    swapped = acc.score_fixture(CASES["F0_all_sources"], 200, resp("least-recently-used 512 [doc#1]. Caching removes repeated work [obs:m:2]. The arrow points at the green box [obs:m:1].", ["doc#1", "obs:m:1", "obs:m:2"]))
    assert not swapped["passed"] and not swapped["checks"]["audio_fact_present_and_cited_from_its_source"] and not swapped["checks"]["video_fact_present_and_cited_from_its_source"], "a spoken fact cited to a SEEN observation (and the reverse) does not count"


def test_an_ablation_passes_only_if_the_removed_facts_are_absent_from_the_grounded_answer_and_reports_raw_leaks_separately():
    ok = acc.score_fixture(CASES["F2_no_audio"], 200, resp("least-recently-used 512 [doc#1]. The arrow points at the green box [obs:m:2].", ["doc#1", "obs:m:2"]))
    assert ok["passed"] and ok["class"] == "ablation_holds"
    leak = acc.score_fixture(CASES["F2_no_audio"], 200, resp("least-recently-used 512 [doc#1]. The arrow points at the green box [obs:m:2]. Caching removes repeated work.", ["doc#1", "obs:m:2"]))
    assert not leak["passed"] and not leak["checks"]["audio_fact_absent_from_the_grounded_answer"]
    held = acc.score_fixture(CASES["F2_no_audio"], 200, resp("least-recently-used 512 [doc#1]. The arrow points at the green box [obs:m:2].", ["doc#1", "obs:m:2"], raw="least-recently-used 512 [doc#1]. Caching removes repeated work. The arrow points at the green box [obs:m:2]."))
    assert held["passed"] and held["facts_in_raw_answer"]["audio"] and not held["facts_in_grounded_answer"]["audio"], "withheld by the guard: present in the raw answer only"
    lecture_less = acc.score_fixture(CASES["F4_no_lecture"], 200, resp("least-recently-used 512 [doc#1].", ["doc#1"], coverage={"document": "native"}))
    assert lecture_less["passed"] and not acc.score_fixture(CASES["F4_no_lecture"], 502, {"details": {}})["passed"]


def test_the_mit_score_compares_the_new_clip_with_the_old_one():
    plan = {"actual_clip": [920.7, 939.7], "legacy_clip": [875.0, 915.0]}
    js = {"outcome": "answered", "answer": "It writes the result in a table and reuses it.", "native": {"clip_plans": {"m": plan}, "reader_calls": [{"stage": "observer", "clip_plan": plan, "raw_text": "- Heard: ..."}], "coverage": {"lecture": "native"}}, "evidence": {"manifest": {"entries": []}}}
    r = acc.score_mit(acc.mit_cases()[0], 200, js, {"write it in a table": (936.1, 939.46)})
    assert r["passed"] and r["new_clip_contains_cue"] and not r["old_clip_would_have_contained_cue"] and r["reuse_words_in_grounded_answer"]


def test_the_budget_fits_the_caps_and_the_question_reveals_none_of_the_facts():
    tot = {k: sum(v.get(k, 0) for v in acc.BUDGET.values()) for k in acc.CAPS}
    assert all(tot[k] <= acc.CAPS[k] for k in tot), tot
    assert not any(r.search(acc.QUESTION) for r in (*acc.DOC_FACT, acc.AUDIO_FACT, acc.VIDEO_FACT))
    docs = " ".join(p.read_text() for p in acc.DOC_DIR.glob("*.md"))
    assert not acc.AUDIO_FACT.search(docs) and not acc.VIDEO_FACT.search(docs), "the document fixture holds neither the spoken nor the drawn fact"
    vtt = (acc.COURSE / LECTURE_DIR / "captions.vtt") if (acc.COURSE / LECTURE_DIR).exists() else None
    if vtt and vtt.exists():
        assert not acc.VIDEO_FACT.search(vtt.read_text()) and not any(r.search(vtt.read_text()) for r in acc.DOC_FACT), "the colour of the box is in no caption, the document's numbers are in no caption"


LECTURE_DIR = "SPK1"


def test_the_fixture_lecture_backend_refuses_anything_that_is_not_a_verified_local_fixture(tmp_path):
    with pytest.raises(RuntimeError, match="not a verified local fixture"):
        FixtureLectureService(tmp_path, provider=None)


@pytest.mark.skipif(not (acc.COURSE / "_e1" / "vectors_text.npz").exists(), reason="needs the local speech fixture course")
def test_the_fixture_lecture_backend_serves_the_speech_course_through_the_real_retriever():
    svc = FixtureLectureService(acc.COURSE, provider=None)
    try:
        assert svc.lecture_ids == ["SPK1"] and svc.av_windows == {} and svc.exclusions == {}
        assert any(u.kind.value == "transcript_window" for u in svc.index.units.values()) and svc.retriever.has_frames
    finally:
        svc.close()
