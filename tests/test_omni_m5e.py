"""M5-E CPU acceptance: joint-AV transport integrity, evidence-to-claim attribution (source metadata is not an observation), identifiers are not content, application-owned versus reader-estimated times, and the
handling of retrieval spaces that disagree.  Part B-D replay the RECORDED real outputs of the M5-D acceptance (``docs/sdd/omni/m5d/real/m5d_smoke.json``); nothing here calls a model or a service.

The transport tests reproduce the payload of the real M5-B S3 / M5-C C3 / M5-D D1 requests on the same kind of clip (the 6 s cut of the beep clip, tone at cut seconds 1-3) and read back the WAV files that the
request names - the files the deployed server loads.  They establish what was SENT; whether the model hears it is a property of the model and is not decided here."""

from __future__ import annotations

import base64
import io
import json
import shutil
import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench.omni_av_fakes import EchoReader  # noqa: E402
from src.lectures import avsync  # noqa: E402
from src.omni import claims as C  # noqa: E402
from src.omni.av_channel import AV, AVChannel  # noqa: E402
from src.omni.av_observer import AVJointAdapter, AVObserver, audio_energy, nothing_despite_energy  # noqa: E402
from src.omni.fusion import fuse  # noqa: E402
from src.omni.grounding import METADATA_MARK, VISUAL_TEMPORAL_MARK, ground_answer, strip_identifiers, time_claims  # noqa: E402
from src.omni.multichannel import MultiChannelRunner, MultiConfig  # noqa: E402
from test_omni_m5b_queries import SCOPE, SPEC, env, inputs, media, two_scope_env  # noqa: E402,F401

ROOT = Path(__file__).resolve().parents[1]
REC = ROOT / "docs" / "sdd" / "omni" / "m5d" / "real" / "m5d_smoke.json"
CAT = ROOT / "docs" / "sdd" / "omni" / "m5d" / "real" / "catalogue" / "assets.json"
SNAP = Path("/mnt/example/user/.cache/huggingface/hub/models--openbmb--MiniCPM-o-4_5/snapshots/503e754207c94da6bb26850b4469f367c9ea3582")


# ================================================================================================ A. joint-AV transport
class Capture:
    """Stands in for the endpoint and keeps what the real server would load: the WAV files named by the request (the observer removes its work directory right after the call)."""

    def __init__(self, reply="- Heard: nothing [t=00:00]", keep=None):
        self.reply, self.keep, self.payload, self.wavs = reply, keep, None, {}

    def post(self, payload):
        self.payload = payload
        for m in payload["messages"]:
            for p in m["content"]:
                if p.get("type") == "audio_url":
                    src = Path(p["audio_url"]["url"])
                    self.wavs[src.name] = src.read_bytes()
        return {"choices": [{"message": {"content": self.reply}, "finish_reason": "stop"}]}


def read_wav(b):
    with wave.open(io.BytesIO(b), "rb") as w:
        return w.getframerate(), w.getnchannels(), w.getsampwidth(), np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float64) / 32768.0


def beep_clip(env, tmp_path):
    return avsync.assemble_clip_segments(env.q / "beep_cut.mp4", [(0.0, 6.0)], tmp_path / "clip", "query:video:t", question_tokens=20)


def test_the_joint_request_carries_the_original_samples_and_frames_and_the_tone_is_inside_it(env, tmp_path):
    import cv2

    clip = beep_clip(env, tmp_path)
    cap = Capture()
    r = AVJointAdapter(cap).answer(clip, "describe")
    src = avsync.decode_audio(env.q / "beep_cut.mp4")
    sent = np.concatenate([read_wav(b)[3] for _, b in sorted(cap.wavs.items())])
    assert len(cap.wavs) == len(clip.steps) == 6
    assert all(read_wav(b)[:3] == (16000, 1, 2) and len(read_wav(b)[3]) == 16000 for b in cap.wavs.values()), "16 kHz, mono, 16-bit, one second each"
    assert np.abs(sent - src[:len(sent)]).max() <= 1.5 / 32768, "the transmitted samples are the source's samples (only int16 quantisation)"
    en = r.detail["audio_energy"]
    assert en["energetic_steps"] == [1.0, 2.0], "the application's own measurement finds the tone in cut seconds 1-3"
    assert en["per_step"][1]["rms"] > 10 * en["per_step"][4]["rms"] and all(s["sample_rate"] == 16000 and s["channels"] == 1 for s in en["per_step"])
    parts = [p for m in cap.payload["messages"] for p in m["content"]]
    seq = [p["type"] for p in parts if p["type"] != "text" or p["text"].startswith("[t=")]
    assert seq == ["text", "image_url", "audio_url"] * 6, "tag, frame, sound for every second, in time order"
    vid = cv2.VideoCapture(str(env.q / "beep_cut.mp4"))
    for k, p in enumerate([p for p in parts if p["type"] == "image_url"]):
        img = cv2.imdecode(np.frombuffer(base64.b64decode(p["image_url"]["url"].split(",", 1)[1]), np.uint8), cv2.IMREAD_COLOR)
        vid.set(cv2.CAP_PROP_POS_MSEC, (k + 0.5) * 1000)
        orig = vid.read()[1]
        assert img.shape == orig.shape and np.abs(img.astype(int) - orig.astype(int)).mean() < 6, f"the frame sent for second {k} is the original frame (JPEG tolerance)"
    red = [float(((im := cv2.imdecode(np.frombuffer(base64.b64decode(p["image_url"]["url"].split(",", 1)[1]), np.uint8), cv2.IMREAD_COLOR))[..., 2] > 150).mean()) for p in parts if p["type"] == "image_url"]
    assert red[1] > 0.02 and red[2] > 0.02 and red[0] < 0.01 and red[4] < 0.01, "the picture of the tone's seconds shows the square, the others do not"


def test_the_audio_only_route_sends_exactly_the_samples_the_joint_route_sends(env, tmp_path):
    clip = beep_clip(env, tmp_path)
    cap = Capture()
    AVJointAdapter(cap).answer(clip, "describe")
    joint = np.concatenate([read_wav(b)[3] for _, b in sorted(cap.wavs.items())])
    got = {}
    ob = AVObserver(env.st.observer.corpora, env.st.observer._principal, av_transport=None, audio_transport=lambda prompt, b64: got.setdefault("b64", b64) and "Heard: a tone.", workdir_base=env.tmp)
    wav = tmp_path / "beep_audio.wav"
    avsync.write_wav(wav, avsync.decode_audio(env.q / "beep_cut.mp4"))
    r = ob.observe_file(str(wav), "audio", "what", 30.0, "query:audio:t")
    assert r.status == "ok"
    alone = read_wav(base64.b64decode(got["b64"]))
    assert alone[:3] == (16000, 1, 2) and np.abs(alone[3][:len(joint)] - joint).max() <= 1.5 / 32768, "the two routes build the same audio representation of the same seconds; they differ in layout (one stream versus one turn per second), prompt and token limit"
    assert r.clip["audio_energy"]["energetic_steps"] == [0.0] and r.clip["nothing_despite_measured_sound"] == []


def test_a_request_whose_audio_files_are_not_there_is_refused_before_it_is_sent(env, tmp_path):
    clip = beep_clip(env, tmp_path)
    Path(clip.steps[2].audio_path).unlink()
    cap = Capture()
    with pytest.raises(avsync.AVError, match="not present"):
        AVJointAdapter(cap).answer(clip, "describe")
    assert cap.payload is None, "the deployed server would drop an audio part whose path does not exist, without an error: nothing is sent"


def test_a_report_of_nothing_is_marked_when_the_application_measured_sound(env):
    nothing = "\n".join(f"- Heard: nothing [t=00:0{k}]\n- Seen: a red square [t=00:0{k}]" for k in range(6))
    for kind, path, tr in (("video", env.q / "beep_cut.mp4", Capture(nothing)),):
        ob = AVObserver(env.st.observer.corpora, env.st.observer._principal, av_transport=tr, audio_transport=None, workdir_base=env.tmp)
        r = ob.observe_file(str(path), kind, "what is happening", 30.0, "query:video:t")
        assert r.status == "ok" and r.clip["heard_nothing_lines"] == 6
        assert r.clip["nothing_despite_measured_sound"] == [1.0, 2.0], "the model said nothing was heard; the application measured the tone in the audio it sent"
    ob2 = AVObserver(env.st.observer.corpora, env.st.observer._principal, av_transport=Capture("- Heard: a short tone [t=00:01]\n- Heard: nothing [t=00:03]"), audio_transport=None, workdir_base=env.tmp)
    r2 = ob2.observe_file(str(env.q / "beep_cut.mp4"), "video", "what", 30.0, "query:video:t")
    assert r2.clip["nothing_despite_measured_sound"] == [], "a reply that reports any heard content is not contradicted"
    assert nothing_despite_energy("", {"energetic_steps": [1.0]}) == [] and nothing_despite_energy("Heard: nothing", None) == []
    quiet = {"per_step": [], "energetic_steps": []}
    assert nothing_despite_energy("- Heard: nothing", quiet) == [], "nothing measured, nothing contradicted"


class Told(EchoReader):
    pass


def test_the_contradiction_reaches_the_reader_and_the_claim_flags(env):
    from test_omni_m5d import CompareReader, go

    nothing = "\n".join(f"- Heard: nothing [t=00:0{k}]" for k in range(6))
    ob = AVObserver(env.st.observer.corpora, env.st.observer._principal, av_transport=Capture(nothing), audio_transport=None, workdir_base=env.tmp)
    rd = CompareReader()
    r = go(env, "What is happening in this attached video?", rd, doc=False, video="beep_cut.mp4", observer=ob)
    p = rd.prompts[0]
    assert "The application MEASURED sound" in p and "contradicted by that measurement" in p
    tr = next(c for c in r["reader_calls"] if c["stage"] == "query_observer")
    assert tr["clip"]["nothing_despite_measured_sound"] == [1.0, 2.0] and tr["clip"]["audio_energy"]["energetic_steps"] == [1.0, 2.0], "the measurement is in the trace"


@pytest.mark.skipif(not (SNAP / "processing_minicpmo.py").exists(), reason="needs the local MiniCPM-o snapshot files")
def test_the_models_own_processor_builds_one_audio_block_per_second_and_the_tone_is_in_the_features(env, tmp_path):
    """Run the model's OWN processor (CPU, no weights) on the real payload: six audio blocks interleaved with six frames, and the log-mel features of the tone's seconds differ from the others'."""
    import os

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    transformers = pytest.importorskip("transformers")
    try:
        proc = transformers.AutoProcessor.from_pretrained(str(SNAP), trust_remote_code=True)
    except Exception as exc:
        pytest.skip(f"processor cannot be built here: {exc}")
    from test_minicpmo_processor_layout import model_inputs

    clip = beep_clip(env, tmp_path)
    cap = Capture()
    AVJointAdapter(cap).answer(clip, "describe")
    inp = model_inputs(proc, cap.payload, merge=True)
    aud = [tuple(b.tolist()) for b in inp["audio_bounds"][0]]
    img = [tuple(b.tolist()) for b in inp["image_bound"][0]]
    assert len(aud) == len(img) == 6 and inp["audio_features"].shape[0] == 6
    order = sorted([(s, "image") for s, _ in img] + [(s, "audio") for s, _ in aud])
    assert [k for _, k in order] == ["image", "audio"] * 6
    means = [float(inp["audio_features"][k].float().mean()) for k in range(6)]
    assert means[1] > means[0] + 0.3 and means[2] > means[3] + 0.3 and abs(means[4] - means[5]) < 0.05, means


# ================================================================================================ replay of the recorded M5-D outputs
@pytest.fixture(scope="module")
def m5d():
    return {c["id"]: c for c in json.loads(REC.read_text())["cases"]}


@pytest.fixture(scope="module")
def titles():
    return {a["asset_id"]: " ".join(s["text"] for s in a["shadows"]) for a in json.loads(CAT.read_text())["assets"]}


def delivered_of(case, titles):
    """The map the guard receives, rebuilt from the record: the asset's own text (title + curator keywords), the observer's lines (model-derived), the user's observation lines and the frames."""
    d = {}
    for e in case["manifest_entries"]:
        i = e["entry_id"]
        if "delivered" not in e["state_set"]:
            continue
        if e["channel"] == "query":
            if e["native_modality"] == "query_video_frame":
                d[i] = {"text": "a frame of the attached video at " + i.rsplit("@", 1)[1][:-1] + " s", "channel": "query", "origin": "original", "kind": "query_video_frame", "t0": float(i.rsplit("@", 1)[1][:-1]), "t1": float(i.rsplit("@", 1)[1][:-1])}
        elif i.startswith("frame:"):
            d[i] = {"text": "original video frame (no text)", "channel": "av", "origin": "original", "kind": "frame"}
        elif e["channel"] == "document":
            d[i] = {"text": "Monitoring manual. The red square on the display marks the alarm state, and a high pitched beep confirms the alarm.", "channel": "document", "origin": "original", "kind": None}
        elif e["channel"] == "av" and not i.startswith(("obs:", "qobs:")):
            d[i] = {"text": titles[i.split("@")[0]], "channel": "av", "origin": "original", "kind": "description"}

    def lines(raw):
        return [ln for ln in (raw or "").splitlines() if ln.strip()]

    for prefix, raw, eid in (("qobs", (case.get("query_observer") or {}).get("raw_text"), next((x["entry_id"] for x in case["manifest_entries"] if x["entry_id"].startswith("qobs:")), None)),
                             ("obs", (case.get("observer") or {}).get("raw_text"), next((x["entry_id"] for x in case["manifest_entries"] if x["entry_id"].startswith("av:") and "transformed" in x["state_set"]), None))):
        if not raw:
            continue
        base = eid.rsplit(":", 1)[0] if prefix == "qobs" else eid
        for n, ln in enumerate(lines(raw), 1):
            body = ln.split(":", 1)[1].strip() if ":" in ln else ln
            if "nothing" in body.lower()[:12]:
                continue
            d[f"{base}:{n}" if prefix == "qobs" else f"obs:{base}:{n}"] = {"text": body, "channel": "query" if prefix == "qobs" else "av", "origin": "model_derived", "kind": "heard" if "heard" in ln.lower() else "seen"}
    return d


# ================================================================================================ B. evidence-to-claim attribution
def test_B_levels_are_distinguished_from_the_manifest_facts_alone():
    L = C.evidence_level
    assert L({"channel": "av", "origin": "original", "kind": "description"}) == "source_metadata"
    assert L({"channel": "av", "origin": "original", "kind": "transcript"}) == "source_transcript" and L({"channel": "lecture", "origin": "original", "kind": None}) == "source_transcript"
    assert L({"channel": "av", "origin": "model_derived", "kind": "heard"}) == "native_observation"
    assert L({"channel": "query", "origin": "model_derived", "kind": "heard"}) == "query_observation" and L({"channel": "query", "origin": "original", "kind": "query_image"}) == "query_asset"
    assert L({"channel": "document", "origin": "original", "kind": None}) == "document_text" and L({"channel": "av", "origin": "original", "kind": "frame"}) == "source_frame"


def test_B_the_recorded_D3_metadata_sentence_cannot_borrow_an_unrelated_observation(m5d, titles):
    case = m5d["D3"]
    d = delivered_of(case, titles)
    g = ground_answer(case["answer_raw"], case["text"], d)
    bad = next(r for r in g["claims"] if "metadata describes traffic noise" in r["sentence"])
    assert not bad["keep"] and bad["status"] == "attribution_mismatch" and "native_observation" in bad["reason"] and "metadata" in bad["reason"]
    kept = [r["sentence"] for r in g["claims"] if r["keep"]]
    assert len(kept) == 2 and all("[obs:" in s for s in kept), "the two sentences that really rest on the observer's lines stay"
    out = C.assess(g, d)
    row = next(r for r in out["claims"] if "metadata describes" in r["sentence"])
    assert row["status"] == C.INSUFFICIENT and row["withheld_by"] == "attribution_mismatch" and any("wording_rule" in f for f in row["flags"])
    assert "metadata describes" not in g["kept_answer"] and g["raw_answer"] == case["answer_raw"]


def test_B_the_reverse_borrowing_is_caught_and_the_correct_forms_pass(titles):
    d = {"av:a@0-10": {"text": "20070128 turbine; steam, hum, machine", "channel": "av", "origin": "original", "kind": "description"},
         "obs:av:a@0-10:1": {"text": "a consistent low engine hum", "channel": "av", "origin": "model_derived", "kind": "heard"}}
    ok = ground_answer("The title lists a turbine and a machine hum [av:a@0-10]. An automatic model reported a consistent low engine hum [obs:av:a@0-10:1].", "q", d)
    assert [r["keep"] for r in ok["claims"]] == [True, True]
    rev = ground_answer("An automatic model observed a turbine and a machine [av:a@0-10].", "q", d)
    assert rev["claims"][0]["status"] == "attribution_mismatch" and "text_levels" not in rev["claims"][0]["reason"] and "source_metadata" in rev["claims"][0]["reason"]
    mixed = ground_answer("The uploader keywords mention steam and a hum, and a model heard a low engine hum [av:a@0-10][obs:av:a@0-10:1].", "q", d)
    assert mixed["claims"][0]["keep"], "a sentence that cites BOTH kinds is not a mismatch"


def test_B_the_recorded_D6_sentence_is_kept_but_metadata_is_not_promoted_to_an_acoustic_fact(m5d, titles):
    case = m5d["D6"]
    d = delivered_of(case, titles)
    g = ground_answer(case["answer_raw"], case["text"], d)
    out = C.assess(g, d)
    rows = {r["sentence"][:25]: r for r in out["claims"]}
    obs1 = rows["A dog is reported to be b"]
    assert obs1["status"] in (C.MODEL_OBSERVATION, C.INSUFFICIENT) and obs1["basis"][0]["evidence_level"] == "native_observation"
    conf = rows["The source text confirms "]
    assert conf["kept"] and conf["status"] == C.INSUFFICIENT and not conf["can_assert_as_fact"] and conf["basis"][0]["evidence_level"] == "source_metadata"
    assert any(f.startswith("source_metadata_not_observation") for f in conf["flags"])
    assert METADATA_MARK.strip() in g["kept_answer"] and g["kept_answer"].count(METADATA_MARK) == 1, "visible in the answer, once"
    assert g["raw_answer"] == case["answer_raw"], "the reader's raw answer is preserved"
    assert "growl" in " ".join(d[i]["text"] for i in d if d[i]["kind"] == "description") and not any("growl" in d[i]["text"] for i in d if d[i]["origin"] == "model_derived"), "the keyword is in the metadata only"


def test_B_metadata_attributed_as_metadata_is_still_a_text_attribution(titles):
    d = {"av:a@0-10": {"text": "Dog barking recording; bark, growl, chihuahua", "channel": "av", "origin": "original", "kind": "description"}}
    g = ground_answer("The uploader's keywords list barking and growling [av:a@0-10]. The title is a dog barking recording [av:a@0-10].", "q", d)
    out = C.assess(g, d)
    assert [r["status"] for r in out["claims"]] == [C.TEXT_ATTRIBUTED, C.TEXT_ATTRIBUTED] and METADATA_MARK not in g["kept_answer"]
    assert all(r["basis"][0]["evidence_level"] == "source_metadata" for r in out["claims"])


def test_B_an_observation_is_never_promoted_by_a_citation_alone():
    d = {"obs:av:a@0-10:1": {"text": "a dog barking repeatedly", "channel": "av", "origin": "model_derived", "kind": "heard"}}
    out = C.assess(ground_answer("A dog is barking repeatedly [obs:av:a@0-10:1].", "q", d), d)
    assert out["claims"][0]["status"] == C.MODEL_OBSERVATION and out["claims"][0]["verification"] == "none" and not out["claims"][0]["can_assert_as_fact"]


# ================================================================================================ C. identifiers are references, not content
def test_C_the_recorded_D2_sentence_is_no_longer_withheld_for_the_digits_of_an_asset_id(m5d, titles):
    case = m5d["D2"]
    d = delivered_of(case, titles)
    g = ground_answer(case["answer_raw"], case["text"], d)
    assert case["withheld"] and case["withheld"][0]["status"] == "figure_not_in_cited", "the recorded real run withheld it"
    assert not g["withheld"] and g["n_kept"] == 2, [w["status"] for w in g["withheld"]]
    row = next(r for r in g["claims"] if r["sentence"].startswith("The retrieved recording av:d3d"))
    assert row["figures"] == [] and "av:d3deded9741a91f8" in row["identifiers_in_prose"] and row["keep"]
    assert g["kept_answer"].count("av:d3deded9741a91f8") >= 1, "the reference in the answer is not rewritten"


@pytest.mark.parametrize("text,want", [
    ("The recording av:d3deded9741a91f8 barks.", []),
    ("See av:d3deded9741a91f8@00000000-00010000 and obs:av:d3deded9741a91f8@00000000-00010000:3.", []),
    ("The frame query:video_frame:8c8f7cb01854@2.25s shows a square.", []),
    ("The file hash 8c8f7cb0185445eb54648bc343685e927eab15b3 is stable.", []),
    ("Segment av:31cc8d4b2fc83e96@00016000-00019174 is 3 seconds long.", ["3"]),
    ("It happens after 12 seconds, see frame:av:abc123@12.5s.", ["12"]),
])
def test_C_identifier_shaped_tokens_are_not_figures(text, want):
    from src.omni.support import nums

    assert nums(strip_identifiers(text, ["av:d3deded9741a91f8"])) == want


def test_C_a_real_figure_that_the_cited_text_lacks_is_still_withheld():
    d = {"obs:av:a@0-10:1": {"text": "a dog barking repeatedly", "channel": "av", "origin": "model_derived", "kind": "heard"}}
    g = ground_answer("The recording av:a@0-10 has 7 barks [obs:av:a@0-10:1].", "q", d)
    assert g["claims"][0]["status"] == "figure_not_in_cited" and g["claims"][0]["figures"] == ["7"]


def test_C_valid_references_are_preserved_unchanged_in_the_kept_answer():
    d = {"query:video_frame:x@0.75s": {"text": "frame", "channel": "query", "origin": "original", "kind": "query_video_frame", "t0": 0.75, "t1": 0.75}}
    ans = "Frame query:video_frame:x@0.75s shows a red square [query:video_frame:x@0.75s]."
    g = ground_answer(ans, "q", d)
    assert ans in g["kept_answer"]


# ---- temporal claims: application-owned versus reader estimates
def test_C_the_recorded_D1_times_are_labelled_by_where_they_come_from_and_stay_unverified(m5d, titles):
    case = m5d["D1"]
    d = delivered_of(case, titles)
    g = ground_answer(case["answer_raw"], case["text"], d)
    out = C.assess(g, d)
    row = next(r for r in out["claims"] if r["sentence"].startswith("In your video"))
    assert [t["basis"] for t in row["time_claims"]] == ["application_time_of_cited_item"] * 2 and [t["seconds"] for t in row["time_claims"]] == [0.75, 2.25]
    assert row["status"] == C.VISUAL_UNVERIFIED and not row["can_assert_as_fact"] and VISUAL_TEMPORAL_MARK.strip() in g["kept_answer"]
    assert any(f.startswith("time_label_is_the_cited_item's_own_application_time") for f in row["flags"]) and any(f.startswith("visual_temporal_unverified") for f in row["flags"])


def test_C_a_time_that_no_cited_item_has_is_a_reader_estimate_not_a_fact():
    d = {"query:video_frame:x@0.75s": {"text": "a frame of the attached video at 0.75 s", "channel": "query", "origin": "original", "kind": "query_video_frame", "t0": 0.75, "t1": 0.75},
         "qobs:query:video:x:1": {"text": "a red square in the centre until about 5 seconds", "channel": "query", "origin": "model_derived", "kind": "seen"}}
    g = ground_answer("The square is gone by 5 seconds [query:video_frame:x@0.75s][qobs:query:video:x:1].", "q", d)
    out = C.assess(g, d)
    row = out["claims"][0]
    assert row["kept"] and row["time_claims"][0]["basis"] == "reader_estimate" and row["status"] == C.VISUAL_UNVERIFIED and any(f.startswith("reader_time_estimate") for f in row["flags"])
    assert not row["can_assert_as_fact"]
    assert time_claims("at 1:05 and 250 ms", [], {}) == [{"text": "1:05", "seconds": 65.0, "basis": "reader_estimate"}, {"text": "250 ms", "seconds": 0.25, "basis": "reader_estimate"}]
    g2 = ground_answer("The square is gone by 5 seconds [query:video_frame:x@0.75s].", "q", {k: v for k, v in d.items() if k.startswith("query:video_frame")})
    assert g2["claims"][0]["status"] == "figure_not_in_cited", "a time that is in no cited text at all is still withheld (unchanged)"


def test_C_application_source_times_of_a_segment_are_authoritative():
    d = {"av:a@4000-9000": {"text": "title", "channel": "av", "origin": "original", "kind": "description", "t0": 4.0, "t1": 9.0}}
    assert [t["basis"] for t in time_claims("It starts at 4 seconds and ends at 9 seconds, maybe 6.5 seconds in.", ["av:a@4000-9000"], d)] == ["application_time_of_cited_item", "application_time_of_cited_item", "application_time_of_cited_item"], "the midpoint is also the application's"
    assert time_claims("at 7 seconds", ["av:a@4000-9000"], d)[0]["basis"] == "reader_estimate"


# ================================================================================================ D. retrieval spaces that disagree
def ranked(*assets, score=0.5):
    return [{"segment_id": f"av:{a}@0-10000", "rank": n, "score": score - 0.01 * n} for n, a in enumerate(assets, 1)]


def pre_of(*assets):
    return [(f"av:{a}@0-10000", {"rrf": 1.0 / (60 + n)}, SimpleNamespace(), SimpleNamespace(asset_id=f"av:{a}")) for n, a in enumerate(assets, 1)]


def test_D_the_top_of_each_searched_space_is_recorded_with_its_own_margin_and_a_disagreement_is_detected():
    lists = {"dense_multimodal": ranked("turbine", "crickets", "bird", score=0.498), "audio_native": ranked("crickets", "rain", "turbine", score=0.385)}
    comps = AVChannel._components(lists, {k: k for k in lists}, pre_of("crickets", "turbine", "rain", "bird"))
    c = comps["text"]
    assert c["agree"] is False and c["tops"]["dense_multimodal"]["asset"] == "av:turbine" and c["tops"]["audio_native"]["asset"] == "av:crickets"
    assert c["tops"]["dense_multimodal"]["margin"] == pytest.approx(0.01) and c["tops"]["dense_multimodal"]["space"] == "dense_multimodal", "margins are within-space cosines only"
    alts = AVChannel._alternatives(comps, 1)
    assert list(alts.values()) == [["dense_multimodal"]] and list(alts) == ["av:turbine@0-10000"] or c["top_asset"] == "av:turbine"
    agree = AVChannel._components({"dense_multimodal": ranked("a", "b"), "audio_native": ranked("a", "c")}, {"dense_multimodal": "d", "audio_native": "a"}, pre_of("a", "b", "c"))
    assert agree["text"]["agree"] is True and AVChannel._alternatives(agree, 1) == {}
    single = AVChannel._components({"dense_multimodal": ranked("a", "b")}, {"dense_multimodal": "d"}, pre_of("a", "b"))
    assert single["text"]["agree"] is None and AVChannel._alternatives(single, 1) == {}, "one space cannot disagree with itself"


def test_D_alternatives_are_bounded():
    lists = {"dense_multimodal": ranked("x", "y"), "audio_native": ranked("y", "x"), "image:dense_multimodal": ranked("z", "x"), "image:audio_native": ranked("w", "x")}
    comps = AVChannel._components(lists, {k: k for k in lists}, pre_of("x", "y", "z", "w"))
    assert len(AVChannel._alternatives(comps, 1)) == 1 and len(AVChannel._alternatives(comps, 2)) == 2 and AVChannel._alternatives(comps, 0) == {}


def _av_cand(rank, cid, asset, text):
    from src.gateway.canonical_evidence import CanonicalEvidence
    from src.omni.channels import ChannelCandidate

    ev = CanonicalEvidence.from_candidate({"candidate_id": cid, "modality": "TEXT", "text": text})
    return ChannelCandidate("av", "b", rank, {"s": 1.0}, ev, "audio_segment", text, "description", "src", {}, extra={"asset_id": asset})


def test_D_two_windows_of_one_recording_do_not_add_their_ranks_in_fusion():
    from src.omni.channels import OK, ChannelResult

    title = "20070128 a recording title that every window of this asset shares"
    r = ChannelResult("av", "b", OK, [_av_cand(1, "w1", "A", title), _av_cand(2, "w2", "A", title), _av_cand(3, "b1", "B", "another recording with its own different title text")])
    f = fuse([r], {"av": 3}, max_selected=3)
    assert [i.candidate.candidate_id for i in f.items] == ["w1", "b1"] and f.items[0].rrf == pytest.approx(1 / 61), "one finding, not two"
    assert f.merged == [{"dropped": "av:w2", "kept": "av:w1", "reason": "identical text shadow"}], "the merge is still recorded"


# ---- the runner: nothing is lost silently when the spaces disagree
class DisagreeingChannel(AVChannel):
    """The real channel, with the diagnostics of a request on which the text space and the audio space ranked different recordings first (the shape of the real M5-D D3)."""

    def search(self, query, spec, quota, deadline_s, request_id, bundle=None):
        r = super().search(query, spec, quota, deadline_s, request_id, bundle)
        if len(r.candidates) >= 2:
            a, b = r.candidates[0], r.candidates[1]
            b.extra["alternative_of"] = ["dense_multimodal"]
            r.detail["space_disagreement"] = {"text": {"audio_native": {"asset": a.extra["asset_id"], "segment": a.extra["segment_id"], "cosine": 0.4, "next_asset_cosine": 0.3, "margin": 0.1, "space": "audio_native"},
                                                      "dense_multimodal": {"asset": b.extra["asset_id"], "segment": b.extra["segment_id"], "cosine": 0.5, "next_asset_cosine": 0.45, "margin": 0.05, "space": "dense_multimodal"}}}
        return r


def run_text(env, text, channel=None, reader=None, config=None):
    inp, m = inputs(env, text)
    rn = MultiChannelRunner({AV: channel or env.st.channel}, None, reader or EchoReader(), config or MultiConfig(), av_observer=env.st.observer, query_encoder=env.enc)
    try:
        return rn.run(text, SPEC, "rid-m5e", 60.0, inputs=inp)
    finally:
        m.close()


def test_D_a_disagreeing_alternative_is_kept_delivered_as_text_and_reported_as_incomplete_coverage(env):
    ch = DisagreeingChannel(env.st.channel.corpora, env.st.channel._principal, env.st.emb, max_alternatives=1)
    rd = EchoReader()
    r = run_text(env, "sample steady hum", ch, rd)
    dis = r["retrieval_disagreement"]
    assert dis and not dis["complete"] and len(dis["unread_recordings"]) == 1
    spaces = dis["inputs"]["text"]["spaces"]
    assert {v["status"] for v in spaces.values()} == {"read_natively", "delivered_as_text_only"} and all(v["margin_within_space"] is not None for v in spaces.values())
    assert r["reader_budget"]["made"].count("observer") == 1, "the number of native observer calls did not grow"
    alt = dis["unread_recordings"][0]
    media = {m["entry_id"]: m["status"] for m in r["media_reading"]}
    assert media[alt] == "not_read" and list(media.values()).count("read") == 1
    assert any(alt in blk for blk in rd.prompts[0].split("\n\n")), "its own text reached the final reader"
    assert "14. The retrieval spaces searched for this request DISAGREE" in rd.prompts[0] and "delivered as text only" in rd.prompts[0]
    assert r["outcome_code"] == "ANSWERED_ALTERNATIVE_EVIDENCE_NOT_READ" and any("incomplete evidence coverage" in x for x in r["outcome_reasons"])
    assert any(n["kind"] == "retrieval_spaces_disagree" for n in r["answer_notes"]) and "ranked different recordings first" in r["answer"]
    assert r["channels"]["av"]["detail"]["space_disagreement"]["text"] and r["fusion"]["method"]["must_keep"], "the disagreement is in the trace, and the alternative was protected in selection"


def test_D_without_a_disagreement_the_request_is_unchanged(env):
    r = run_text(env, "sample steady hum")
    if r["channels"]["av"]["detail"]["components"]["text"].get("agree") is not False:
        assert r["retrieval_disagreement"] is None and r["outcome_code"] != "ANSWERED_ALTERNATIVE_EVIDENCE_NOT_READ" and not any(n["kind"] == "retrieval_spaces_disagree" for n in r["answer_notes"])
    ch = DisagreeingChannel(env.st.channel.corpora, env.st.channel._principal, env.st.emb, max_alternatives=0)
    assert ch.max_alternatives == 0


def test_D_a_real_search_records_what_each_searched_space_ranked_first_and_never_loses_it(env):
    r = run_text(env, "sample steady hum")
    detail = r["channels"]["av"]["detail"]
    comp = detail["components"]["text"]
    assert comp["tops"] and set(comp["tops"]) <= set(detail["space_lists"]) and all({"asset", "segment", "cosine", "margin", "space"} <= set(t) for t in comp["tops"].values())
    if comp["agree"] is False:
        assert r["retrieval_disagreement"], "a recorded disagreement always reaches the result"
        for row in r["retrieval_disagreement"]["inputs"]["text"]["spaces"].values():
            assert row["status"] in ("read_natively", "delivered_as_text_only", "delivered", "not_delivered")
        assert len(detail["alternatives"]) <= 1, "bounded"
    else:
        assert r["retrieval_disagreement"] is None and detail["alternatives"] == {}


def test_D_the_alternative_never_widens_access(env):
    secret = two_scope_env(env)
    ch = DisagreeingChannel(env.st.channel.corpora, env.st.channel._principal, env.st.emb)
    r = run_text(env, "sample birdsong", ch)
    blob = json.dumps(r, default=str)
    assert secret.asset_id not in blob and "birdsong.wav" not in blob and "corpus:other" not in blob
    assert all(e["acl_scope"] in (SCOPE, None) or e["acl_scope"].startswith("request:") for e in r["manifest"]["entries"])


def test_D_a_revoked_alternative_is_not_delivered(env):
    ch = DisagreeingChannel(env.st.channel.corpora, env.st.channel._principal, env.st.emb)
    r0 = run_text(env, "sample steady hum", ch)
    alt = (r0["retrieval_disagreement"] or {}).get("unread_recordings")
    if not alt:
        pytest.skip("no alternative on this stack")
    asset = env.st.cat.get_segment(alt[0]).asset_id
    env.st.cat.update_access(asset, "owner", "rights withdrawn", rights_status="needs_review")
    r = run_text(env, "sample steady hum", ch)
    assert not [e for e in r["manifest"]["entries"] if e["source_id"] == asset and "delivered" in e["state_set"]]


# ================================================================================================ the prepared diagnosis (not run)
def test_the_prepared_joint_av_diagnosis_is_three_audio_video_requests_and_nothing_else():
    from research.experiments import omni_m5e_ab as AB

    b = AB.budget()
    assert b["ceilings"] == {"minicpmo": 3, "embedding": 0, "qwen": 0, "reranker": 0, "shared_qdrant": 0} and [c["id"] for c in b["cases"]] == ["X1", "X2", "X3"] and b["automatic_retries"] == 0
    rec = AB.rehearse()
    assert rec["ledger"]["minicpmo"] == 3 and rec["within_ceilings"] and rec["stopped"] is None and [c["route"] for c in rec["cases"]] == ["audio", "joint", "audio"]
    x2 = rec["cases"][1]
    assert len(x2["audio_energy"]["per_step"]) == 6 and x2["audio_energy"]["per_step"][1]["rms"] != 0.0, "X2 sends the real recording's seconds (recorded per step) with the beep clip's frames"
    assert AB.main(["run", "--authorized-by", "x"]) == 2, "refuses without --confirm-ceilings"
