"""E3: synchronized audio-video assembly and the native MiniCPM-o adapter, on an original synthetic lecture (picture and audio in step)."""

import json

import numpy as np
import pytest

from src.lectures import avsync as av
from src.lectures import synth_course as sc


@pytest.fixture(scope="module")
def course(tmp_path_factory):
    return sc.build(tmp_path_factory.mktemp("syn") / "c")


def test_the_synthetic_lecture_has_picture_and_audio_in_step(course):
    clip = av.assemble_clip(course / "SYN1" / "lecture.mp4", 8.0, 24.0, course / "_av", "SYN1")
    assert len(clip.steps) == 16 and clip.t0 == 8.0 and not clip.dropped_steps
    for s in clip.steps:
        import wave

        with wave.open(s.audio_path) as w:
            samples = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        heard = sc.segment_of_audio(samples)
        assert heard == min(int(s.t0 // sc.SEG_S), 3), f"audio at {s.t0} belongs to the diagram shown at {s.t0}"
    manifest = clip.manifest()
    assert manifest["steps"][0]["t0"] == 8.0 and all(x["frame_sha"] and x["audio_sha"] for x in manifest["steps"])


def test_the_request_carries_both_modalities_interleaved_in_time_with_tags(course):
    clip = av.assemble_clip(course / "SYN1" / "lecture.mp4", 10.0, 16.0, course / "_av2", "SYN1")
    payload = av.build_minicpmo_payload(clip, "How many slots does the table have?")
    summary = av.verify_payload(payload, clip)
    assert summary["images"] == summary["audio_parts"] == 6 and summary["tags"][0] == "[t=0:10]" and summary["tags"][-1] == "[t=0:15]"
    parts = payload["messages"][0]["content"]
    assert [p["type"] for p in parts[1:4]] == ["text", "image_url", "audio_url"] and parts[-1]["text"].startswith("Question:")
    assert payload["temperature"] == 0.0 and payload["messages"][0]["content"][2]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    # a request missing a modality or out of order is refused before it can be sent
    no_audio = json.loads(json.dumps(payload))
    no_audio["messages"][0]["content"] = [p for p in no_audio["messages"][0]["content"] if p["type"] != "audio_url"]
    with pytest.raises(av.AVError, match="images and audio"):
        av.verify_payload(no_audio, clip)
    swapped = json.loads(json.dumps(payload))
    c = swapped["messages"][0]["content"]
    c[2], c[3] = c[3], c[2]
    with pytest.raises(av.AVError, match="interleaved"):
        av.verify_payload(swapped, clip)
    wrong_tag = json.loads(json.dumps(payload))
    wrong_tag["messages"][0]["content"][1]["text"] = "[t=0:99]"
    with pytest.raises(av.AVError, match="tags"):
        av.verify_payload(wrong_tag, clip)


def test_the_adapter_sends_audio_and_video_to_the_mock_endpoint_and_labels_the_result_simulated(course):
    clip = av.assemble_clip(course / "SYN1" / "lecture.mp4", 10.0, 20.0, course / "_av3", "SYN1")
    mock = av.MockMiniCPMo(segment_of_audio=sc.segment_of_audio)
    res = av.MiniCPMoAVAdapter(mock, simulated=True).answer(clip, "What is on the board?")
    assert mock.requests[0]["audio_parts"] == 10 and mock.requests[0]["images"] == 10 and set(mock.requests[0]["heard_segments"]) == {1}, "the endpoint received the audio of the segment shown"
    assert res.mode == av.AV_JOINT_NATIVE and res.simulated and not res.validated_on_real_endpoint and res.cited_times == [10]
    assert res.request["steps"] == 10 and res.detail["manifest"]["steps"][0]["t0"] == 10.0, "timestamps are preserved in the request and the result"
    failing = av.MiniCPMoAVAdapter(av.MockMiniCPMo(fail="HTTP 500"), simulated=True)
    with pytest.raises(av.AVError, match="500"):
        failing.answer(clip, "q")


def test_a_long_clip_is_thinned_evenly_to_fit_the_context_and_the_dropped_times_are_recorded(course):
    clip = av.assemble_clip(course / "SYN1" / "lecture.mp4", 0.0, 40.0, course / "_av4", "SYN1", step_s=1.0, question_tokens=60, context=1600)
    assert len(clip.steps) == av.max_steps(1.0, 60, 1600) < 40 and clip.dropped_steps and clip.tokens <= 1600
    times = [s.t0 for s in clip.steps]
    assert times == sorted(times) and times[0] == 0.0 and times[-1] >= 36.0, "thinned across the whole excerpt, not cut at the end"
    assert av.max_steps(1.0) * av.step_tokens(1.0) + av.SCAFFOLD_TOKENS + av.ANSWER_TOKENS <= av.CONTEXT


def test_a_video_without_audio_is_not_joint_input(tmp_path):
    import cv2

    p = tmp_path / "silent.mp4"
    w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 64))
    for _ in range(30):
        w.write(np.zeros((64, 64, 3), np.uint8))
    w.release()
    with pytest.raises(av.AVError, match="no audio stream"):
        av.assemble_clip(p, 0, 2, tmp_path / "w")


def test_the_http_transport_is_loopback_only():
    with pytest.raises(ValueError, match="loopback"):
        av.HttpTransport("http://example.com:8004")
    av.HttpTransport("http://127.0.0.1:8004")


def test_the_qwen_transcript_and_frames_alternative_is_labelled_as_not_joint(course):
    clip = av.assemble_clip(course / "SYN1" / "lecture.mp4", 10.0, 13.0, course / "_av5", "SYN1")
    req = av.build_qwen_tf_request([(s.t0, s.frame_path) for s in clip.steps], [(10.0, 15.0, "Keeping the load factor below one")], "Why are chains short?")
    assert req["mode"] == av.TF_FALLBACK != av.AV_JOINT_NATIVE
    kinds = [p["type"] for p in req["messages"][0]["content"]]
    assert kinds.count("image_url") == 3 and "audio_url" not in kinds and "Transcript of the same excerpt" in req["messages"][0]["content"][-1]["text"]


def test_the_per_message_layout_keeps_each_seconds_audio_with_its_frame_and_both_layouts_verify(course):
    clip = av.assemble_clip(course / "SYN1" / "lecture.mp4", 10.0, 14.0, course / "_av6", "SYN1")
    flat = av.build_minicpmo_payload(clip, "q?", layout="flat")
    per = av.build_minicpmo_payload(clip, "q?", layout="per_message")
    assert len(flat["messages"]) == 1 and len(per["messages"]) == 4
    for payload in (flat, per):
        assert av.verify_payload(payload, clip)["steps"] == 4
    ins = per["messages"][0]["content"][0]["text"]
    assert ins == av.instruction_for(clip) and "[t=0:10]" in ins and "ORIGINAL lecture time" in ins, "the example is a real tag of this clip, and the tags are declared to be lecture time"
    assert per["messages"][-1]["content"][-1]["text"] == "Question: q?"
    assert all([p["type"] for p in m["content"] if p["type"] != "text" or p["text"].startswith("[t=")] == ["text", "image_url", "audio_url"] for m in per["messages"])
    mock = av.MockMiniCPMo(segment_of_audio=sc.segment_of_audio)
    assert av.MiniCPMoAVAdapter(mock, simulated=True).transport.post(per)["choices"] and mock.requests[0]["audio_parts"] == 4
    with pytest.raises(ValueError):
        av.build_minicpmo_payload(clip, "q", layout="nope")


def test_the_contract_is_read_from_the_deployed_servers_source_and_a_video_url_request_is_refused_before_it_is_dropped():
    from pathlib import Path

    server = Path(__file__).resolve().parents[1] / "deploy" / "minicpmo45" / "server.py"
    c = av.server_contract(server)
    assert {"text", "image_url", "audio_url"} <= set(c["part_types"]) and not c["video_url_handled"] and not c["omni_mode_forwarded"] and not c["merge_audio_from_same_content_forwarded"]
    vid = av.build_video_url_payload("/x/clip.mp4", "q")
    with pytest.raises(av.ContractError, match="video_url"):
        av.check_contract(vid, c)
    av.check_contract({"messages": [{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "audio_url", "audio_url": {"url": "x"}}]}]}, c)
