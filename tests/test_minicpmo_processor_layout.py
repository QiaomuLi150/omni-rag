"""What the deployed MiniCPM-o would actually be given, computed offline with the model's OWN tokenizer and processor (local snapshot files, CPU, no model weights, no server).

The server's chat path turns each message's content into text with ``<image>./</image>`` and ``<audio>./</audio>`` placeholders joined by newlines, applies the chat template and runs the
processor.  This test repeats exactly that and checks, for both request layouts, that frame and audio blocks stay interleaved in time order in the final token stream, and measures the token
costs the budget uses.  Skipped when the snapshot or transformers is unavailable.
"""

import base64
import io
import os
from pathlib import Path

import pytest

SNAP = Path("/mnt/example/user/.cache/huggingface/hub/models--openbmb--MiniCPM-o-4_5/snapshots/503e754207c94da6bb26850b4469f367c9ea3582")
pytestmark = pytest.mark.skipif(not (SNAP / "processing_minicpmo.py").exists(), reason="needs the local MiniCPM-o snapshot files")


@pytest.fixture(scope="module")
def processor():
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoProcessor.from_pretrained(str(SNAP), trust_remote_code=True)
    except Exception as exc:                                   # a different transformers version than the server's
        pytest.skip(f"processor cannot be built here: {exc}")


def model_inputs(proc, payload, merge=True):
    from PIL import Image

    from src.lectures import avsync

    images, audios, parts, msgs = [], [], [], []
    for i, m in enumerate(payload["messages"]):
        cur = []
        for c in m["content"]:
            if c["type"] == "text":
                cur.append(c["text"])
            elif c["type"] == "image_url":
                images.append(Image.open(io.BytesIO(base64.b64decode(c["image_url"]["url"].split(",", 1)[1]))).convert("RGB"))
                cur.append("<image>./</image>")
            elif c["type"] == "audio_url":
                audios.append(avsync.decode_audio(Path(c["audio_url"]["url"])))
                parts.append(i)
                cur.append("<audio>./</audio>")
        msgs.append({"role": m["role"], "content": "\n".join(cur)})
    prompt = proc.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, use_tts_template=True, enable_thinking=False)
    return proc([prompt], [images], [audios], [parts] if merge else None, max_slice_nums=None, use_image_id=None, stream_input=False, return_tensors="pt", max_length=8192)


@pytest.mark.parametrize("layout", ["flat", "per_message"])
def test_frames_and_audio_stay_interleaved_in_time_order_in_the_final_token_stream(processor, tmp_path, layout):
    from src.lectures import avsync, synth_course as sc

    root = sc.build(tmp_path / "c")
    clip = avsync.assemble_clip(root / "SYN1" / "lecture.mp4", 9.0, 13.0, root / "_av", "SYN1")
    inp = model_inputs(processor, avsync.build_minicpmo_payload(clip, "q?", layout=layout))
    img = [tuple(b.tolist()) for b in inp["image_bound"][0]]
    aud = [tuple(b.tolist()) for b in inp["audio_bounds"][0]]
    assert len(img) == len(aud) == 4
    order = sorted([(s, "image") for s, _ in img] + [(s, "audio") for s, _ in aud])
    assert [k for _, k in order] == ["image", "audio"] * 4, "frame, then that second's audio, for every step, in time order"
    assert all(e - s == avsync.FRAME_TOKENS for s, e in img) and all(e - s == avsync.AUDIO_TOKENS_PER_S for s, e in aud), "the budget's per-frame and per-second costs are the measured ones"
    n_features = len(inp["audio_features"]) if "audio_features" in inp else None
    assert n_features == (1 if layout == "flat" else 4), "flat: the audio of one message is merged and encoded as one stream; per_message: one encoding per second"
    total = inp["input_ids"].shape[1]
    assert total <= 4 * avsync.step_tokens(1.0) + avsync.SCAFFOLD_TOKENS, "the budget covers the real prompt length"
