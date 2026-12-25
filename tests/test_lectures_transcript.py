"""Caption parsing, sentence rebuilding and transcript windows."""

import pytest

from src.lectures import transcript as tr
from src.lectures.schema import Kind

VTT = """WEBVTT

00:00:00.000 --> 00:00:01.479
[SQUEAKING]

00:00:01.479 --> 00:00:02.958
[RUSTLING]

00:00:12.613 --> 00:00:14.030
JASON KU: Good
morning, everybody.

00:00:14.030 --> 00:00:17.010
STUDENT: Morning--

00:00:17.010 --> 00:00:19.000
JASON KU: My name's Jason Ku.
Welcome to

00:00:19.000 --> 00:00:21.000
6.006. Let's get started
with a <c>problem</c>.
"""


def test_cues_are_parsed_with_times_and_tags_removed():
    cues = tr.parse_vtt(VTT)
    assert len(cues) == 6 and cues[2].start == pytest.approx(12.613) and cues[2].end == pytest.approx(14.030)
    assert cues[2].text == "JASON KU: Good morning, everybody."
    assert cues[5].text == "6.006. Let's get started with a problem."


def test_nonspeech_tags_and_speaker_labels_are_split_off_and_sentences_cross_cues():
    s = tr.sentences_from_cues(tr.parse_vtt(VTT))
    texts = [x.text for x in s]
    assert texts[0] == "Good morning, everybody." and s[0].speaker == "Jason Ku"
    assert texts[1] == "Morning--" and s[1].speaker == "Student"
    assert any(t.startswith("My name's Jason Ku.") for t in texts)
    assert all("SQUEAKING" not in t for t in texts)
    # a sentence that spans two cues starts in the first and ends in the second
    welcome = next(x for x in s if x.text.startswith("Welcome to"))
    assert 17.0 <= welcome.start <= 19.5 and 19.0 <= welcome.end <= 21.0


def test_sentence_times_are_ordered_and_inside_the_cues():
    s = tr.sentences_from_cues(tr.parse_vtt(VTT))
    assert all(x.start <= x.end for x in s)
    assert all(a.start <= b.start for a, b in zip(s, s[1:]))
    assert s[0].start >= 12.6 and s[-1].end <= 21.0


def _sentences(n=40, dur=4.0):
    return [tr.Sentence(f"Sentence number {i} says something.", i * dur, i * dur + dur - 0.5, "Jason Ku") for i in range(n)]


def test_windows_are_about_the_target_overlap_and_cover_everything():
    s = _sentences()
    w = tr.make_windows(s, target_s=30, max_s=45, overlap_s=6)
    assert all(28 <= (x.end - x.start) <= 45 for x in w[:-1])
    assert w[0].first_sentence == 0 and w[-1].last_sentence == len(s) - 1
    covered = set()
    for x in w:
        covered |= set(range(x.first_sentence, x.last_sentence + 1))
    assert covered == set(range(len(s))), "no sentence is left out"
    for a, b in zip(w, w[1:]):
        assert b.start > a.start and b.start < a.end, "consecutive windows overlap and advance"
        assert (a.end - b.start) <= 12, "the overlap is about 6 s, not a whole window"


def test_a_sentence_longer_than_the_maximum_stands_alone_and_progress_is_guaranteed():
    s = [tr.Sentence("Long one.", 0.0, 60.0), tr.Sentence("Short.", 61.0, 63.0)]
    w = tr.make_windows(s, 30, 45, 6)
    assert len(w) >= 2 and w[0].last_sentence == 0
    assert tr.make_windows([], 30, 45, 6) == []


def test_windows_become_valid_units_with_stable_ids():
    w = tr.make_windows(_sentences(12), 30, 45, 6)
    units = tr.window_units(w, "lec1", "course1", "course:course1", ["lec1:transcript_vtt"], ["CC-BY-NC-SA-4.0"])
    assert all(u.validate() == [] for u in units) and all(u.kind == Kind.TRANSCRIPT_WINDOW for u in units)
    assert units[0].item_id == "lec1:tw:000000000"
    again = tr.window_units(w, "lec1", "course1", "course:course1", ["lec1:transcript_vtt"], ["CC-BY-NC-SA-4.0"])
    assert [u.item_id for u in units] == [u.item_id for u in again]


def test_empty_or_tag_only_captions_give_no_sentences():
    assert tr.sentences_from_cues(tr.parse_vtt("WEBVTT\n\n00:00:00.000 --> 00:00:01.000\n[MUSIC]\n")) == []


def test_text_without_sentence_ends_still_gives_bounded_windows():
    cues = [tr.Cue(float(i * 3), float(i * 3 + 3), "we look at hash table collision chaining bucket load") for i in range(40)]      # 120 s, no capitals, no punctuation
    sentences = tr.sentences_from_cues(cues)
    assert len(sentences) > 3 and all(s.end - s.start <= tr.MAX_SENTENCE_S + 1e-6 for s in sentences)
    windows = tr.make_windows(sentences)
    assert len(windows) >= 3 and all(w.end - w.start <= 45.0 + 1e-6 for w in windows)
    assert windows[0].start == 0.0 and windows[-1].end == pytest.approx(120.0, abs=0.5)
    assert sum(len(s.text.split()) for s in sentences) == 40 * 9, "no word is lost or duplicated by the split"
