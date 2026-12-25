#!/usr/bin/env python3
"""
Verification script for loading openbmb/MiniCPM-o-4_5 on GPU 1.
Validates M0 (before load), M1 (after load), and M2 (after first text inference).
"""

import os
import sys
import time
import json
import torch

def main():
    print("=== MiniCPM-o 4.5 Pre-Flight Load Verification ===")
    
    # Verify environment
    cuda_vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    print(f"CUDA_VISIBLE_DEVICES: {cuda_vis}")
    if not torch.cuda.is_available():
        print("ERROR: CUDA not available")
        sys.exit(1)
        
    device_count = torch.cuda.device_count()
    device_name = torch.cuda.get_device_name(0)
    free_m0, total_m0 = torch.cuda.mem_get_info()
    print(f"Device Count: {device_count}")
    print(f"Device 0 Name: {device_name}")
    print(f"M0 Free VRAM: {free_m0 / (1024**3):.2f} GiB / {total_m0 / (1024**3):.2f} GiB")
    
    snapshot_path = os.environ.get("MINICPMO_MODEL_PATH", "openbmb/MiniCPM-o-4_5")
    if not os.path.exists(snapshot_path):
        print(f"ERROR: Snapshot path not found: {snapshot_path}")
        sys.exit(1)
        
    print("\nLoading model with init_vision=True, init_audio=True, init_tts=False...")
    from transformers import AutoModel
    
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
    load_time = time.time() - t0
    print(f"Model loaded successfully in {load_time:.2f} seconds!")
    
    free_m1, total_m1 = torch.cuda.mem_get_info()
    vram_consumed_m1 = (free_m0 - free_m1) / (1024**3)
    print(f"M1 Free VRAM: {free_m1 / (1024**3):.2f} GiB")
    print(f"M1 VRAM Consumed by Model: {vram_consumed_m1:.2f} GiB")
    
    # Run simple text inference (M2)
    print("\nExecuting test text prompt: 'Respond with exactly: MINICPM_TEXT_OK'...")
    msgs = [{"role": "user", "content": ["Respond with exactly: MINICPM_TEXT_OK"]}]
    t_inf = time.time()
    res = model.chat(
        msgs=msgs,
        max_new_tokens=32,
        do_sample=False,
        use_tts_template=False,
        generate_audio=False,
        enable_thinking=False,
    )
    inf_time = time.time() - t_inf
    print(f"Model Response: {repr(res)}")
    print(f"Inference Latency: {inf_time * 1000:.2f} ms")
    
    free_m2, _ = torch.cuda.mem_get_info()
    vram_consumed_m2 = (free_m0 - free_m2) / (1024**3)
    print(f"M2 Free VRAM: {free_m2 / (1024**3):.2f} GiB")
    print(f"M2 Total VRAM Delta: {vram_consumed_m2:.2f} GiB")
    
    print("\n=== Verification Successful ===")

if __name__ == "__main__":
    main()
