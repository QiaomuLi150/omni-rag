"""The video review packet: what must be viewed and heard, deterministic and not steerable; the status of the recorded review; nothing is ever decided here."""

import json
import wave

import numpy as np
import pytest

from bench.lecturebench import video_review as vr
from src.lectures import licensecheck as lc
from src.lectures import transcript as tr
from tests.lectures_fixtures import make_corpus


def test_sample_times_cover_the_edges_and_every_stretch_deterministically():
    a = vr.sample_times(3000.0, "seed-1", unusual=[1200.0, 2000.0])
    assert a == vr.sample_times(3000.0, "seed-1", unusual=[1200.0, 2000.0]) and a != vr.sample_times(3000.0, "seed-2", unusual=[1200.0, 2000.0])
    times = [x["t"] for x in a]
    assert times == sorted(times) and len(times) >= lc.MIN_SAMPLED_TIMES and times[0] == 0.0 and times[-1] >= 2990.0
    stretches = [x for x in a if x["why"].startswith("random")]
    assert len(stretches) == vr.N_STRATA, "one random time in each equal stretch of the interior"
    lo, hi = 30.0, 3000.0 - 40.0
    width = (hi - lo) / vr.N_STRATA
    for k, x in enumerate(stretches):
        assert lo + k * width <= x["t"] <= lo + (k + 1) * width
    assert {x["why"] for x in a if "unlike" in x["why"]} and sum("unlike" in x["why"] for x in a) == 2
    short = vr.sample_times(40.0, "s")
    assert [x["t"] for x in short] == sorted(x["t"] for x in short) and all(0 <= x["t"] <= 40.0 for x in short)


def test_unusual_times_pick_the_shots_that_differ_most_and_keep_them_apart():
    board = np.full((36, 64, 3), 40, np.uint8)
    card = np.full((36, 64, 3), (160, 20, 40), np.uint8)
    frames = [(float(t), board.copy()) for t in range(0, 1000, 20)]
    frames[10] = (200.0, card)
    frames[11] = (220.0, card)
    frames[40] = (800.0, card)
    got = vr.unusual_times(frames, k=3, min_apart_s=90.0)
    assert 800.0 in got and (200.0 in got or 220.0 in got) and not (200.0 in got and 220.0 in got), "two cards 20 s apart are one place to look"
    assert vr.unusual_times(frames[:3]) == []


def cue(a, b, text):
    return tr.Cue(a, b, text)


def test_audio_intervals_list_edges_sounds_audience_speech_and_audible_uncaptioned_stretches():
    cues = [cue(0, 4, "[SQUEAKING] [RUSTLING]"), cue(5, 60, "JASON KU: hello everyone"), cue(60, 62, "STUDENT: Does it have to be pure?"), cue(62, 120, "JASON KU: yes"),
            cue(120, 123, "STUDENT: [INAUDIBLE]"), cue(123, 200, "JASON KU: and so on"), cue(215, 400, "JASON KU: more"), cue(400, 590, "JASON KU: the end")]
    loud = lambda a, b: -20.0 if 200 <= a < 215 else -70.0
    items = vr.audio_intervals(cues, 600.0, loud)
    cats = [i["category"] for i in items]
    assert "opening" in cats and "closing" in cats and "captioned non-speech sound" in cats
    assert any("student" in c for c in cats) and not any("INAUDIBLE" in i.get("caption", "") and "student" in i["category"] for i in items), "an inaudible turn has nothing to hear"
    gap = [i for i in items if "without a caption" in i["category"]]
    assert [(g["start"], g["end"]) for g in gap] == [(200.0, 215.0)], "only audible, uncaptioned stretches; silence between captions is not listed"
    assert [i["id"] for i in items] == [f"a{n:02d}" for n in range(1, len(items) + 1)] and [i["start"] for i in items] == sorted(i["start"] for i in items)
    assert all(i["end"] > i["start"] for i in items)


def test_rms_and_audio_decoding_from_a_container(tmp_path):
    assert vr.rms_dbfs(np.zeros(0)) == -120.0 and abs(vr.rms_dbfs(np.ones(100) * 0.5) - (-6.02)) < 0.05
    rate = 16000
    t = np.arange(rate * 2) / rate
    tone = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    f = tmp_path / "tone.wav"
    with wave.open(str(f), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((tone * 32767).astype(np.int16).tobytes())
    samples = vr.decode_audio(f)
    assert abs(len(samples) - 2 * rate) < 200 and abs(vr.level_reader(samples)(0.5, 1.5) - vr.rms_dbfs(tone)) < 0.5


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    return make_corpus(tmp_path_factory.mktemp("vr") / "c", seconds=60)


def test_prepare_writes_a_packet_that_the_review_check_enforces_and_never_a_review(corpus):
    packet = vr.build_packet(corpus)
    folder = corpus / vr.PACKET_DIR
    a = packet["assets"][0]
    assert a["asset_id"] == "L1:video" and len(a["times_s"]) >= 10 and a["audio_ids"] and (folder / "L1" / "contact_sheet.jpg").exists() and (folder / "packet.json").exists()
    assert len(list((folder / "L1" / "stills").glob("*.jpg"))) >= 8
    assert not (corpus / "reviews.json").exists(), "the tool never writes the attestation"
    assert "Video licence review" in (folder / "CHECKLIST.md").read_text()
    st = vr.status(corpus)
    assert st["packet_prepared"] and not st["all_cleared"] and st["videos"][0]["still_missing"] == ["no review recorded in reviews.json"]
    review = {"asset_id": "L1:video", "reviewer": "R. Eviewer", "date": "2026-11-03", "times_viewed": a["times_s"][1:] + [900.0 + n for n in range(5)], "audio_heard": a["audio_ids"], "checked": ["imagery", "audio", "persons"],
              "exceptions": [], "decision": "cleared", "notes": ""}
    (corpus / "reviews.json").write_text(json.dumps([review]))
    st = vr.status(corpus)
    assert not st["all_cleared"] and any("sampled times in the review packet were not viewed" in m for m in st["videos"][0]["still_missing"]), "the reviewer cannot skip the packet's times"
    (corpus / "reviews.json").write_text(json.dumps([{**review, "times_viewed": a["times_s"]}]))
    st = vr.status(corpus)
    assert st["all_cleared"] and st["videos"][0]["counts"] and st["videos"][0]["exceptions"] == 0
    (corpus / "reviews.json").write_text(json.dumps([{**review, "times_viewed": a["times_s"], "reviewer": "Claude"}]))
    assert not vr.status(corpus)["all_cleared"]


def test_the_audit_reads_the_videos_own_metadata_as_evidence_but_never_as_a_clearance(corpus):
    meta = lc.video_metadata(corpus / "L1" / "lecture.mp4")
    assert meta is not None and meta["streams"] == ["video"] and meta["attached_picture"] is False
    assert lc.licence_marker(lc.LICENSES["CC-BY-NC-SA-4.0"]) == "Attribution-NonCommercial-ShareAlike 4.0"
    assert lc.video_metadata(corpus / "L1" / "notes.pdf") is None


def test_the_review_form_is_one_self_contained_page_carrying_every_listed_time_and_interval(corpus):
    packet = vr.build_packet(corpus)
    f = vr.build_form(corpus)
    html = f.read_text()
    a = packet["assets"][0]
    assert f.name == "review_form.html" and html.startswith("<!doctype html>") and a["asset_id"] in html and "data:image/jpeg;base64," in html
    assert all(i in html for i in a["audio_ids"])
    for must in ("third_party_copyright", "rationale", "reviews.json", "not ticked"):
        assert must in html
    assert "</script></body>" in html and html.count("<script>") == 1, "the embedded data cannot close the script early"


def test_the_review_server_serves_only_the_whitelist_supports_ranges_and_saves_only_a_complete_review(corpus):
    import threading
    import urllib.error
    import urllib.request
    from http.server import ThreadingHTTPServer

    from bench.lecturebench import review_server as rs

    (corpus / "reviews.json").unlink(missing_ok=True)                  # an earlier test of the module may have left one
    packet = vr.build_packet(corpus)
    vr.build_form(corpus)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), rs.make_handler(corpus))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        assert urllib.request.urlopen(base + "/_license_review/review_form.html").status == 200
        r = urllib.request.urlopen(urllib.request.Request(base + "/L1/lecture.mp4", headers={"Range": "bytes=0-9"}))
        assert r.status == 206 and len(r.read()) == 10
        for bad in ("/manifest.json", "/L1/notes.pdf"):
            with pytest.raises(urllib.error.HTTPError) as e:
                urllib.request.urlopen(base + bad)
            assert e.value.code == 404
        post = lambda body: urllib.request.Request(base + "/save", data=json.dumps(body).encode(), method="POST")
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(post([{"asset_id": "L1:video"}]))
        assert e.value.code == 422 and not (corpus / "reviews.json").exists()
        a = packet["assets"][0]
        good = [{"asset_id": "L1:video", "reviewer": "R. Eviewer", "date": "2026-11-05", "times_viewed": a["times_s"], "audio_heard": a["audio_ids"], "checked": ["imagery", "audio", "persons"],
                 "exceptions": [], "decision": "cleared", "notes": ""}]
        assert urllib.request.urlopen(post(good)).status == 200 and json.loads((corpus / "reviews.json").read_text())[0]["reviewer"] == "R. Eviewer"
        assert urllib.request.urlopen(post(good)).status == 200 and list(corpus.glob("reviews.json.bak-*")), "an existing review is moved aside, never overwritten"
    finally:
        srv.shutdown()
        (corpus / "reviews.json").unlink(missing_ok=True)
        for f in corpus.glob("reviews.json.bak-*"):
            f.unlink()
