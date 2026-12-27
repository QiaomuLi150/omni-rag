"""scripts/demo.py: what it generates, and what it accepts as a reply."""

import wave

import pytest

from scripts import demo


def _reply(**extra):
    return {"outcome_class": "ANSWERED", "citations": [], "telemetry": {}, "usage": {"model_calls": 1}} | extra


def test_assets_are_complete_and_the_video_changes_where_the_check_expects(tmp_path):
    demo.make_assets(tmp_path, None)

    for name, kind in demo.CORPORA.items():
        files = sorted(p.name for p in (tmp_path / name).iterdir())
        assert files if name != "talks" else files == [], name   # speech is the runner's own recordings
    for case in demo.CASES:
        for filename in case[3].values():
            assert (tmp_path / "attachments" / filename).is_file(), filename
    with wave.open(str(tmp_path / "sounds" / "alarm.wav")) as handle:
        assert handle.getnframes() / handle.getframerate() == 6.0

    av = pytest.importorskip("av")
    with av.open(str(tmp_path / "gate" / "gate.mp4")) as container:
        colours = {}
        for frame in container.decode(video=0):
            if int(frame.time) == frame.time and int(frame.time) % 10 == 5:
                red, green, _ = frame.to_image().resize((1, 1)).getpixel((0, 0))
                colours[int(frame.time)] = "red" if red > green else "green"
    assert len(colours) == 12                                    # 120 s
    assert {second for second, colour in colours.items() if colour == "red"} == {85, 95}
    assert demo.RED == (80.0, 100.0)


def test_speech_recordings_must_all_be_there(tmp_path):
    (tmp_path / "heard").mkdir()
    (tmp_path / "heard" / "dock.wav").write_bytes(b"x")

    with pytest.raises(SystemExit) as stopped:
        demo.make_assets(tmp_path / "out", tmp_path / "heard")
    assert "exit.wav" in str(stopped.value) and "visitors.wav" in str(stopped.value)


def test_a_refusal_needs_an_error_or_a_failed_reply_that_called_no_model():
    wanted = {"refused": True}
    failed = _reply(outcome_class="REQUEST_FAILED", usage={"model_calls": 0})

    assert demo.judge(wanted, 400, {"error_code": "BAD_MEDIA"}) == []
    assert demo.judge(wanted, 200, failed) == []
    assert demo.judge(wanted, 200, failed | {"usage": {"model_calls": 1}})
    assert demo.judge(wanted, 200, failed | {"citations": [{"source_name": "a"}]})
    assert demo.judge(wanted, 200, _reply())
    assert demo.judge(wanted, 500, {"error_code": "INTERNAL"})


def test_status_source_page_time_and_media_are_each_checked():
    wanted = {"status": ["ANSWERED"], "source": "gate.mp4", "timed": True, "media": "VIDEO_EXCERPT",
              "overlaps": (80.0, 100.0)}
    cite = {"source_name": "gate.mp4", "start_timestamp": 72.0, "end_timestamp": 106.0}
    good = _reply(citations=[cite], telemetry={"media_representation": "VIDEO_EXCERPT"})

    assert demo.judge(wanted, 200, good) == []
    early = good | {"citations": [cite | {"start_timestamp": 0.0, "end_timestamp": 10.0}]}
    assert demo.judge(wanted, 200, early) == ["no cited range overlaps 80-100 s"]
    untimed = good | {"citations": [{"source_name": "gate.mp4"}]}
    assert demo.judge(wanted, 200, untimed) == ["the citation has no time range"]
    assert "media sent" in demo.judge(wanted, 200, good | {"telemetry": {}})[0]
    assert "status" in demo.judge(wanted, 200, good | {"outcome_class": "MODEL_ABSTAINED"})[0]
    assert demo.judge(wanted, 200, good | {"citations": []}) == ["no citation of gate.mp4"]
    page = {"status": ["ANSWERED"], "source": "notices.pdf", "page": 1}
    assert demo.judge(page, 200, _reply(citations=[{"source_name": "notices.pdf", "page": 2}])) == ["page 1 is not cited"]
    assert demo.judge(page, 503, {"error_code": "DOWN"}) == ["HTTP 503 DOWN"]
