"""M4.2: native keyframes reach the final reader with application-owned times; the speech fixture's arrow/box relationship is checked from PIXELS; ablations; payload budget.  CPU only: the lecture side is the
REAL fixture backend (real retriever, real clip assembly and keyframe cutting) over the repository's speech course; the audio-video endpoint 'hears' by reading the captions and reports a deliberately wrong
picture line; the final reader looks at the attached images' pixels."""

import json
import re
from pathlib import Path

import cv2
import pytest

from research.experiments import omni_m41_accept as acc
from bench.omni_multi_fakes import SPEECH_COURSE, PixelReader, arrow_letter, build_speech_stack
from src.omni.multichannel import MultiConfig

pytestmark = pytest.mark.skipif(not (SPEECH_COURSE / "_e1" / "vectors_text.npz").exists(), reason="needs the local speech fixture course")
Q = acc.QUESTION
SPECS = [{"channel": "document", "corpus_scope": "m41_pipeline_fixture"}, {"channel": "lecture", "lectures": ["SPK1"]}]


def frame_at(t):
    cap = cv2.VideoCapture(str(SPEECH_COURSE / "SPK1" / "lecture.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * 10 + 5))
    ok, f = cap.read()
    assert ok
    return f


def test_the_arrow_box_relationship_of_the_fixture_is_unambiguous_in_the_pixels_at_the_seconds_of_each_sentence():
    tl = json.loads((SPEECH_COURSE / "timeline.json").read_text())
    for seg in tl["segments"]:
        for t in range(int(seg["speech_t0"] + 0.5), int(seg["speech_t1"] - 0.3) + 1):
            r = arrow_letter(frame_at(t))
            assert r["box"] == seg["target"] and r["colour"] == seg["colour"] and r["margin"] > 100, (t, seg["sentence"], r)
    assert arrow_letter(frame_at(6))["box"] == "A" and arrow_letter(frame_at(1))["box"] == "C", "the arrow while caching is spoken (5.2-8.8 s) is on A (green); in the first sentence it is on C"
    assert arrow_letter(cv2.imread(str(Path(__file__).resolve()), 0) if False else __import__("numpy").full((360, 640, 3), 127, "uint8")) is None, "a grey frame shows no arrow"


def run(tmp, specs=SPECS, **kw):
    runner, h = build_speech_stack(tmp, **kw)
    try:
        return runner.run(Q, specs, "rid", 90.0), h
    finally:
        h.close()


def test_the_final_reader_receives_the_original_frames_of_the_seconds_the_topic_was_said_in_time_order_with_their_own_ids_and_times(tmp_path):
    runner, h = build_speech_stack(tmp_path)
    try:
        r = runner.run(Q, SPECS, "rid", 90.0)
        prompt, media = h.reader.prompts[0], h.reader.media[0]
        frames = re.findall(r"^FRAME \[([^\]]+)\] - image (\d+) of (\d+)", prompt, re.M)
        assert frames and [int(i) for _, i, _ in frames] == list(range(1, len(frames) + 1)) and len(media) == len(frames) and all(int(n) == len(frames) for _, _, n in frames)
        times = [float(re.search(r"@([\d.]+)s", fid).group(1)) for fid, _, _ in frames]
        assert times == sorted(times) and any(5.0 <= t <= 8.8 for t in times), times
        for (fid, j, _), t, read in zip(frames, times, h.reader.arrow_reads[0]):    # each attached image IS the video's frame at the id's second (pixels compared)
            assert read["box"] == arrow_letter(frame_at(round(t - 0.5)))["box"], fid
        assert r["reader_budget"]["made"] == ["observer", "final_reader"], "still two reader calls"
        assert r["outcome"] == "answered" and r["coverage"] == {"document": "native", "lecture": "native"}
        assert "512" in r["answer"] and "repeated work" in r["answer"] and "box A (green)" in r["answer"], r["answer"]
        assert not re.search(r"box [BCD]\b", r["answer"]), "the wrong picture line of the observer ('box C') did not reach the answer"
        ent = {e["entry_id"]: e for e in r["manifest"]["entries"]}
        fr = [e for e in ent.values() if e["native_modality"] == "video_frame"]
        assert len(fr) == len(frames) and all(e["origin"] == "original" and e["derived_from"] == [] and e["notes"]["parent"] == "SPK1@" + e["notes"]["parent"].split("@")[1] and e["state_set"] == ["retrieved", "selected", "delivered"] for e in fr)
        assert all(e["states"][-1]["form"] == "native_image" and e["locator"]["t1"] - e["locator"]["t0"] == pytest.approx(1.0, abs=0.01) and e["acl_scope"] and e["license_keys"] for e in fr)
        heard = next(e for e in ent.values() if e["origin"] == "model_derived" and e["notes"].get("kind") == "heard" and e["locator"]["t0"] == pytest.approx(5.227, abs=0.01))
        assert heard["notes"]["time_source"].startswith("captions") and heard["locator"]["link"] == "captions" and heard["locator"]["t1"] == pytest.approx(8.792, abs=0.01)
        seen = [e for e in ent.values() if e["origin"] == "model_derived" and e["notes"].get("kind") == "seen"]
        assert seen and all(e["locator"]["link"] == "clip" and e["notes"]["model_tag"] and "not used" in e["notes"]["time_source"] for e in seen), "the model's picture line has no trusted time"
        assert all("omitted" in e["state_set"] and "delivered" not in e["state_set"] for e in seen) and "white arrow points to box C" not in prompt, "an untimed picture note is replaced by the frames (kept in the manifest)"
        assert r["reader_calls"][0]["raw_text"].count("Seen:") == len(seen) and "white arrow points to box C" in r["reader_calls"][0]["raw_text"], "the raw observer output is preserved"
        pay = r["reader_calls"][-1]["payload"]
        assert pay["fits"] and pay["frames_delivered"] == len(frames) and pay["image_tokens"] + pay["text_tokens_est"] <= pay["limit_for_prompt"]
        g = r["grounding"]
        assert g["visual_claims_unverified"] and g["semantic_verification"] == "not_performed", "a visual claim that cites frames is still not called verified"
        assert r["answer_raw"] and r["reader_calls"][0]["raw_text"], "raw answer and raw observer text kept"
    finally:
        h.close()


def test_removing_the_document_the_audio_or_the_video_suppresses_that_modalitys_fact_and_nothing_else(tmp_path):
    full, _ = run(tmp_path / "f")
    no_doc, _ = run(tmp_path / "d", specs=[SPECS[1]], with_doc=False)
    no_audio, _ = run(tmp_path / "a", ablate="audio")
    no_video, _ = run(tmp_path / "v", ablate="video")
    no_lecture, _ = run(tmp_path / "l", specs=[SPECS[0]], with_lecture=False)
    fact = lambda r: {"doc": "512" in r["answer"], "audio": "repeated work" in r["answer"], "video": bool(re.search(r"box A|green", r["answer"]))}
    assert fact(full) == {"doc": True, "audio": True, "video": True}
    assert fact(no_doc) == {"doc": False, "audio": True, "video": True}
    assert fact(no_audio)["doc"] and not fact(no_audio)["audio"] and not fact(no_audio)["video"], "no speech: the reader cannot say what is on screen WHILE it is said"
    assert fact(no_video)["doc"] and fact(no_video)["audio"] and not fact(no_video)["video"] and "cannot be determined" in no_video["answer"]
    assert fact(no_lecture) == {"doc": True, "audio": False, "video": False}
    for r in (no_audio, no_video):
        assert not re.search(r"box [A-D]\b", r["answer"]), "no box is named when the picture or the speech that anchors it is missing"
    assert [e["notes"].get("ablation") for e in no_video["manifest"]["entries"] if e["origin"] == "model_derived"][0] == "video"


def test_the_payload_is_fitted_to_the_context_by_shrinking_pictures_then_dropping_frames_never_the_text(tmp_path):
    big, _ = run(tmp_path / "b")
    p0 = big["reader_calls"][-1]["payload"]
    tight, _ = run(tmp_path / "t", config=MultiConfig(context_tokens=p0["text_tokens_est"] + p0["image_tokens"] // 2 + 420 + 250))
    p1 = tight["reader_calls"][-1]["payload"]
    assert p1["fits"] and (p1["scale"] < p0["scale"] or p1["frames_delivered"] < p0["frames_delivered"]) and p1["frames_delivered"] >= 1
    assert p1["image_tokens"] + p1["text_tokens_est"] <= p1["limit_for_prompt"] and "512" in tight["answer"], "the document text is never what is cut"
    off, _ = run(tmp_path / "o", max_keyframes=0)
    text_only = off["reader_calls"][-1]["payload"]["text_tokens_est"]
    none, _ = run(tmp_path / "n", config=MultiConfig(context_tokens=text_only + 5 + 420 + 250))
    pn = none["reader_calls"][-1]["payload"]
    assert pn["frames_delivered"] == 0 and none["reader_calls"][-1]["images"] == 0 and pn["fits"] and "512" in none["answer"]
    assert not re.search(r"box [A-D]\b", none["answer"]), "no frame fits: no visual claim about a box is made"


def as_response(r):
    return {"outcome": r["outcome"], "answer": r["answer"], "native": r, "evidence": {"manifest": r["manifest"]}}


def test_the_m42_acceptance_scorer_passes_the_cpu_runs_of_each_arm_and_fails_a_wrong_box(tmp_path):
    from research.experiments import omni_m42_accept as m42

    cases = {c["id"]: c for c in m42.CASES}
    arms = {"F0_all_sources": run(tmp_path / "0")[0], "F1_no_document": run(tmp_path / "1", specs=[SPECS[1]], with_doc=False)[0], "F2_no_audio": run(tmp_path / "2", ablate="audio")[0], "F3_no_video": run(tmp_path / "3", ablate="video")[0]}
    for cid, r in arms.items():
        sc = m42.score(cases[cid], 200, as_response(r))
        assert sc["passed"], (cid, [k for k, v in sc["checks"].items() if not v], r["answer"])
    f0 = m42.score(cases["F0_all_sources"], 200, as_response(arms["F0_all_sources"]))
    assert f0["class"] == "full_cross_modal" and [f["t"] for f in f0["frames_delivered"]] == sorted(f["t"] for f in f0["frames_delivered"])
    wrong = as_response(arms["F0_all_sources"])
    wrong["answer"] = wrong["answer"].replace("box A (green)", "box C (red)")
    assert not m42.score(cases["F0_all_sources"], 200, wrong)["passed"], "naming another box fails, whatever it cites"
    assert m42.score(cases["F3_no_video"], 200, as_response(arms["F3_no_video"]))["class"] == "ablation_holds"


def test_the_exact_request_the_gateway_provider_would_send_carries_the_frames_in_prompt_order_within_the_context(tmp_path):
    """Payload compatibility before any real inference: the REAL provider code builds the chat request; only the network call is replaced by a capture."""
    import base64

    import numpy as np

    from bench.omni_multi_fakes import build_speech_stack as build
    from src.gateway.vllm_provider import VLLMProvider
    from src.lectures.packer import fit_size, image_tokens
    from src.omni.multichannel import QwenFinalReader

    sent = []

    class Resp:
        status_code, text = 200, ""

        @staticmethod
        def json():
            return {"model": "Qwen/Qwen3-VL-8B-Instruct", "choices": [{"message": {"content": "The arrow points at box A (green) [frame:SPK1@0-19@5.5s]."}, "finish_reason": "stop"}], "usage": {}}

    provider = VLLMProvider(embedding_url="http://127.0.0.1:1", generation_url="http://127.0.0.1:1", max_retries=0, resend_on_500=False)
    provider._post_with_retry = lambda endpoint, payload, req_id: (sent.append((endpoint, payload)) or Resp())
    runner, h = build(tmp_path, reader=QwenFinalReader(provider, max_tokens=420))
    try:
        r = runner.run(Q, SPECS, "rid", 90.0)
    finally:
        h.close()
    endpoint, payload = sent[-1]
    content = payload["messages"][0]["content"]
    imgs = [p for p in content if p["type"] == "image_url"]
    texts = [p for p in content if p["type"] == "text"]
    assert endpoint.endswith("/v1/chat/completions") and len(texts) == 1 and content[-1]["type"] == "text" and all(c["type"] == "image_url" for c in content[:-1]), "images first, the prompt last"
    n = len(re.findall(r"^FRAME \[", texts[0]["text"], re.M))
    assert n == len(imgs) >= 1 and payload["max_tokens"] == 420 and payload["temperature"] == 0.0
    sizes = []
    for p in imgs:
        head, b64 = p["image_url"]["url"].split(",", 1)
        assert head == "data:image/jpeg;base64"
        im = cv2.imdecode(np.frombuffer(base64.b64decode(b64), np.uint8), cv2.IMREAD_COLOR)
        sizes.append(im.shape[:2][::-1])
    pay = r["reader_calls"][-1]["payload"]
    img_tokens = sum(image_tokens(*fit_size(w, h_, 1.0)) for w, h_ in sizes)
    est_text = int(len(texts[0]["text"]) / 3.0) + 1
    assert img_tokens + est_text + 420 + 250 <= 8192, "inside the Qwen service's 8192-token context with the answer and a safety margin"
    assert pay["image_tokens"] == img_tokens and len(json.dumps(payload)) < 2_000_000
    assert "cannot be determined" in texts[0]["text"] and "FRAME items are original pictures" in texts[0]["text"]
