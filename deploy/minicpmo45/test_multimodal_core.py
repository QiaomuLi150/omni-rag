#!/usr/bin/env python3
"""
Test all 4 modalities (Text, Image, Audio, Video) directly on MiniCPM-o 4.5.
"""

import os
import sys
import time
import pytest
import torch
from PIL import Image
import librosa
from transformers import AutoModel

# This file is a direct MiniCPM-o GPU inference smoke script.  It is named
# ``test_*.py`` for historical convenience, but it is not CPU-safe repository
# coverage and must not be collected by the strict offline suite.
pytestmark = pytest.mark.gpu

try:
    from minicpmo.utils import get_video_frame_audio_segments
except ModuleNotFoundError:
    if "pytest" in sys.modules:
        pytest.skip("MiniCPM-o direct-inference helpers are not installed", allow_module_level=True)
    raise

def main():
    print("=== Testing MiniCPM-o 4.5 Multimodal Core ===")
    snapshot_path = os.environ.get("MINICPMO_MODEL_PATH", "openbmb/MiniCPM-o-4_5")
    
    print("Loading model...")
    t0 = time.time()
    model = AutoModel.from_pretrained(
        snapshot_path,
        trust_remote_code=True,
        attn_implementation="sdpa",
        torch_dtype=torch.bfloat16,
        init_vision=True,
        init_audio=True,
        init_tts=False,
    )
    model.eval().cuda()
    print(f"Model loaded in {time.time() - t0:.2f}s")
    
    # 1. Text Test
    print("\n--- 1. Testing Text Input ---")
    msgs = [{"role": "user", "content": ["Respond with exactly: MINICPM_TEXT_OK"]}]
    t_start = time.time()
    res = model.chat(msgs=msgs, max_new_tokens=32, do_sample=False, use_tts_template=False, generate_audio=False, enable_thinking=False)
    print(f"Text Response ({time.time() - t_start:.2f}s): {res}")
    assert "MINICPM_TEXT_OK" in res
    
    # 2. Image Test
    print("\n--- 2. Testing Image Input ---")
    img_path = os.path.join(snapshot_path, "assets/fossil.png")
    image = Image.open(img_path).convert("RGB")
    msgs = [{"role": "user", "content": [image, "What object is shown in this image? Reply concisely in one sentence."]}]
    t_start = time.time()
    res = model.chat(msgs=msgs, max_new_tokens=64, do_sample=False, use_tts_template=False, generate_audio=False, enable_thinking=False)
    print(f"Image Response ({time.time() - t_start:.2f}s): {res}")
    assert len(res.strip()) > 0
    
    # 3. Audio Test
    print("\n--- 3. Testing Audio Input ---")
    audio_path = os.path.join(snapshot_path, "assets/Trump_WEF_2018_10s.mp3")
    audio_data, _ = librosa.load(audio_path, sr=16000, mono=True)
    prompt = "Please listen to this audio clip and transcribe or summarize what the speaker says in one sentence."
    msgs = [{"role": "user", "content": [prompt, audio_data]}]
    t_start = time.time()
    res = model.chat(msgs=msgs, max_new_tokens=64, do_sample=False, use_tts_template=False, generate_audio=False, enable_thinking=False)
    print(f"Audio Response ({time.time() - t_start:.2f}s): {res}")
    assert len(res.strip()) > 0
    
    # 4. Video Test
    print("\n--- 4. Testing Video Input ---")
    video_path = os.path.join(snapshot_path, "assets/Skiing.mp4")
    frames, audio_segs, _ = get_video_frame_audio_segments(video_path, stack_frames=1, use_ffmpeg=False)
    print(f"Extracted {len(frames)} frames from {video_path}")
    # Sample 8 frames evenly to keep smoke test lightweight
    sampled_frames = frames[::max(1, len(frames) // 8)][:8]
    prompt = "What activity is taking place in this video? Answer in one sentence."
    msgs = [{"role": "user", "content": sampled_frames + [prompt]}]
    t_start = time.time()
    res = model.chat(msgs=msgs, max_new_tokens=64, do_sample=False, use_image_id=False, max_slice_nums=1, use_tts_template=False, generate_audio=False, enable_thinking=False)
    print(f"Video Response ({time.time() - t_start:.2f}s): {res}")
    assert len(res.strip()) > 0
    
    print("\n=== All 4 modalities verified successfully! ===")

if __name__ == "__main__":
    main()
