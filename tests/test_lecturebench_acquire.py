"""OCW acquisition: page parsers on small fixtures, the licence gate, hashing and reuse, all with a fake fetcher (no network)."""

import json
from pathlib import Path

import pytest

from bench.lecturebench import acquire_ocw as ao
from src.lectures.provenance import CorpusManifest

LICENSE_OK = '<script type="application/ld+json">{"license": "https://creativecommons.org/licenses/by-nc-sa/4.0/"}</script>'
GALLERY = '<a href="/courses/6-006-introduction-to-algorithms-spring-2020/resources/lecture-1-algorithms-and-computation/">L1</a><a href="/courses/6-006-x/resources/lecture-15-dp-part-1/">L15</a>'
LECTURE = (f'<title>Lecture 1: Algorithms and Computation | Intro | MIT OpenCourseWare</title>{LICENSE_OK}'
           '<a data-x="https://archive.org/download/MIT6_006S20_lec01/MIT6_006S20_lec01_300k.mp4">v</a>'
           '<a data-t="/courses/6-006-introduction-to-algorithms-spring-2020/abc123_captions_en.vtt">c</a>'
           '<a data-p="/courses/6-006-introduction-to-algorithms-spring-2020/abc123_MIT6_006S20_lec01_xyzXYZ12345.pdf">p</a>'
           '<iframe src="https://www.youtube.com/embed/AbCdEfGhIjK"></iframe>')
NOTES = '<a href="/courses/6-006-introduction-to-algorithms-spring-2020/aaa_MIT6_006S20_lec1.pdf">notes</a>'
COURSE = LICENSE_OK + '<a class="course-info-instructor">Erik Demaine</a><a class="course-info-instructor">Jason Ku</a>'


def test_parsers():
    assert ao.lecture_slugs(GALLERY) == {1: "/courses/6-006-introduction-to-algorithms-spring-2020/resources/lecture-1-algorithms-and-computation/",
                                         15: "/courses/6-006-x/resources/lecture-15-dp-part-1/"}
    info = ao.parse_lecture_page(LECTURE)
    assert info["title"] == "Lecture 1: Algorithms and Computation" and info["video"].endswith("_300k.mp4") and info["vtt"].endswith(".vtt") and info["vtt"].startswith(ao.BASE)
    assert info["transcript_pdf"].endswith("xyzXYZ12345.pdf") and info["youtube_id"] == "AbCdEfGhIjK"
    assert ao.parse_notes_page(NOTES).endswith("aaa_MIT6_006S20_lec1.pdf") and ao.parse_notes_page("<p>none</p>") is None
    assert ao.declared_license(LECTURE) == "https://creativecommons.org/licenses/by-nc-sa/4.0/" and ao.declared_license("<p/>") is None
    assert ao.instructors(COURSE) == ["Erik Demaine", "Jason Ku"]


class Fake:
    def __init__(self, lecture_page=LECTURE, course=COURSE):
        self.pages = {ao.BASE + ao.GALLERY: GALLERY.replace("/courses/6-006-x/", ao.COURSE + "/"), ao.BASE + ao.COURSE + "/": course,
                      ao.BASE + ao.COURSE + "/resources/lecture-1-algorithms-and-computation/": lecture_page,
                      ao.BASE + ao.COURSE + "/resources/mit6_006s20_lec1/": NOTES}
        self.files = 0
        self.calls = []

    def __call__(self, url, dest=None):
        self.calls.append(url)
        if dest is not None:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(f"bytes of {url}".encode())
            self.files += 1
            return b"", {"etag": "e", "last_modified": None, "content_type": "x", "final_url": url}
        return self.pages[url].encode(), {}


def test_acquire_writes_files_hashes_and_attribution_then_reuses_them(tmp_path):
    fake = Fake()
    m = ao.acquire([1], tmp_path / "out", fetch=fake, pause=0)
    assert {a.role for a in m.assets} == {"video", "transcript_vtt", "transcript_pdf", "notes_pdf"} and fake.files == 4
    assert m.validate() == [] and m.verify_files(tmp_path / "out") == []
    video = next(a for a in m.assets if a.role == "video")
    assert video.license == "CC-BY-NC-SA-4.0" and "youtube:AbCdEfGhIjK" in video.notes and "Jason Ku" in video.notes and "NonCommercial" in video.attribution
    assert "noncommercial" in m.purpose
    again = Fake()
    m2 = ao.acquire([1], tmp_path / "out", fetch=again, pause=0)
    assert again.files == 0 and [a.sha256 for a in m2.assets] == [a.sha256 for a in m.assets], "files already present and verified are not downloaded again"


def test_licence_gate_and_missing_links_stop_the_fetch(tmp_path):
    with pytest.raises(ao.AcquireError, match="course page"):
        ao.acquire([1], tmp_path / "a", fetch=Fake(course="<p>no licence</p>"), pause=0)
    with pytest.raises(ao.AcquireError, match="licence not declared"):
        ao.acquire([1], tmp_path / "b", fetch=Fake(lecture_page=LECTURE.replace("by-nc-sa", "by-nd")), pause=0)
    with pytest.raises(ao.AcquireError, match="no transcript_vtt"):
        ao.acquire([1], tmp_path / "c", fetch=Fake(lecture_page=LECTURE.replace(".vtt", ".txt")), pause=0)
    with pytest.raises(ao.AcquireError, match="not in the gallery"):
        ao.acquire([2], tmp_path / "d", fetch=Fake(), pause=0)
    fake = Fake(course="<p>no licence</p>")
    with pytest.raises(ao.AcquireError):
        ao.acquire([1], tmp_path / "e", fetch=fake, pause=0)
    assert fake.files == 0, "nothing is downloaded when the licence check fails"
