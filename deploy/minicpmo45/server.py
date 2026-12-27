#!/usr/bin/env python3
"""
FastAPI server for openbmb/MiniCPM-o-4_5.

Exposes /health and omni-modal inference endpoints (/generate_text, /generate_image,
/generate_audio, /generate_video, /chat, /v1/chat/completions).

Settings (environment):
  MINICPMO_HOST / MINICPMO_PORT   listen address (default 127.0.0.1:8004)
  TARGET_PHYSICAL_GPU             reported in /health; the GPU itself is chosen
                                  with CUDA_VISIBLE_DEVICES by start.sh
  MINICPMO_MODEL_PATH             local model snapshot
  MINICPMO_NUM_BEAMS              beam width for deterministic requests when a
                                  request does not give one (default 3, the
                                  model's own default; 1 is greedy and faster)
  MINICPMO_VIDEO_FRAME_MAX_SIDE   video frames are decoded no larger than this
                                  many pixels on their long side (default 1344)
  MINICPMO_EXTRA_STOP_TOKENS      comma-separated tokens that also end a reply
                                  (default <|tts_eos|>; empty for none)

One request runs on the GPU at a time.  Inference and media decoding run in
worker threads, so /health keeps answering while a request is being served.
"""

import os
import time
import base64
import io
import asyncio
import threading
from typing import List, Optional, Union, Dict, Any

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn
from PIL import Image
import librosa

from decord import VideoReader, cpu
from huggingface_hub import snapshot_download
from transformers import AutoModel

app = FastAPI(
    title="MiniCPM-o-4.5 Omni-Modal Inference Service",
    description="Omni-modal inference service for the multimodal search stack",
    version="1.2.0"
)

# Global model state
MODEL = None
MODEL_ID = "openbmb/MiniCPM-o-4_5"
REVISION = "503e754207c94da6bb26850b4469f367c9ea3582"
# A local model folder, or the model id, which is then loaded from the snapshot of REVISION.
SNAPSHOT_PATH = os.environ.get("MINICPMO_MODEL_PATH", MODEL_ID)
START_TIME = time.time()
PHYSICAL_GPU = int(os.environ.get("TARGET_PHYSICAL_GPU", "1"))
DEFAULT_NUM_BEAMS = max(1, int(os.environ.get("MINICPMO_NUM_BEAMS", "3")))
VIDEO_FRAME_MAX_SIDE = max(64, int(os.environ.get("MINICPMO_VIDEO_FRAME_MAX_SIDE", "1344")))
# The model closes a spoken-style reply (a transcription, for one) with
# <|tts_eos|> and then keeps generating until <|im_end|>.  Its own chat()
# throws away everything after <|tts_eos|>, so those tokens only cost time:
# about two seconds per transcribed clip.  Stopping there returns the same text.
EXTRA_STOP_TOKENS = [
    token.strip() for token in os.environ.get("MINICPMO_EXTRA_STOP_TOKENS", "<|tts_eos|>").split(",") if token.strip()
]
CUDA_LOCK = asyncio.Lock()
# Guards the model itself.  If a request is cancelled while its generation is
# still running in a worker thread, the next generation waits here for it.
MODEL_LOCK = threading.Lock()
STATE = {"busy": False, "waiting": 0, "served": 0}

# PyTorch keeps the memory of finished requests for later ones.  When set above 0, the cache is handed back after a
# reply once it holds more than this many GiB.  0 (the default) keeps PyTorch's behaviour.
MAX_CACHED_GIB = float(os.environ.get("MINICPMO_MAX_CACHED_GIB", "0") or 0)


def get_allocator_info() -> Dict[str, float]:
    """What this process holds in tensors, and what it has taken from the GPU.

    Tensors that keep growing from one idle moment to the next are a leak.  A
    growing difference between the two, with tensors flat, is cache that is
    returned when asked for.
    """
    if not torch.cuda.is_available():
        return {}
    allocated, reserved = torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
    return {
        "allocated_gib": round(allocated / (1024**3), 2),
        "reserved_gib": round(reserved / (1024**3), 2),
        "cached_gib": round((reserved - allocated) / (1024**3), 2),
    }


def release_cache_above(limit_gib: float) -> bool:
    """Hand cached memory back to the GPU when it exceeds ``limit_gib``; True when it did."""
    if limit_gib <= 0 or not torch.cuda.is_available():
        return False
    if torch.cuda.memory_reserved() - torch.cuda.memory_allocated() <= limit_gib * 1024**3:
        return False
    torch.cuda.empty_cache()
    return True


def get_vram_info():
    if torch.cuda.is_available():
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        return {
            "free_bytes": free_bytes,
            "total_bytes": total_bytes,
            "free_gib": round(free_bytes / (1024**3), 2),
            "total_gib": round(total_bytes / (1024**3), 2),
            "used_gib": round((total_bytes - free_bytes) / (1024**3), 2),
        }
    return {}


@app.on_event("startup")
async def startup_event():
    global MODEL
    print(f"=== Starting MiniCPM-o 4.5 Service on PID {os.getpid()} ===")
    print(f"CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES')}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Aborting service launch.")

    print(f"CUDA Device Count: {torch.cuda.device_count()}")
    print(f"CUDA Device 0: {torch.cuda.get_device_name(0)}")
    vram = get_vram_info()
    print(f"Initial Free VRAM: {vram.get('free_gib')} GiB / {vram.get('total_gib')} GiB")

    model_path = SNAPSHOT_PATH
    if model_path == MODEL_ID:
        # One folder of exactly the pinned revision, so that weights, model code and the processor, which
        # is loaded from that folder later, all come from the revision /health reports.
        model_path = snapshot_download(MODEL_ID, revision=REVISION)
    print(f"Loading weights from: {model_path} ...")
    t0 = time.time()
    MODEL = AutoModel.from_pretrained(
        model_path,
        trust_remote_code=True,
        attn_implementation="sdpa",
        torch_dtype=torch.bfloat16,
        init_vision=True,
        init_audio=True,
        init_tts=False,
    )
    MODEL.eval().cuda()
    MODEL.prepare_processor()  # otherwise created during the first request
    known_tokens = MODEL.processor.tokenizer.get_vocab()
    for token in EXTRA_STOP_TOKENS:
        if token in known_tokens and token not in MODEL.terminators:
            MODEL.terminators = list(MODEL.terminators) + [token]
    print(f"Replies end at: {MODEL.terminators}")
    load_duration = round(time.time() - t0, 2)
    post_vram = get_vram_info()
    print(f"MiniCPM-o 4.5 loaded in {load_duration}s. Post-load Free VRAM: {post_vram.get('free_gib')} GiB")
    print(f"Default beam width for deterministic requests: {DEFAULT_NUM_BEAMS}")


@app.get("/health")
async def health_check():
    if MODEL is None:
        raise HTTPException(status_code=503, detail="Model not yet loaded")

    vram = get_vram_info()
    return {
        "status": "healthy",
        "model_id": MODEL_ID,
        "revision": REVISION,
        "device": str(MODEL.device),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "unknown",
        "physical_gpu": PHYSICAL_GPU,
        "pid": os.getpid(),
        "uptime_seconds": round(time.time() - START_TIME, 2),
        "busy": STATE["busy"],
        "waiting_requests": STATE["waiting"],
        "served_requests": STATE["served"],
        "default_num_beams": DEFAULT_NUM_BEAMS,
        "stop_tokens": list(MODEL.terminators),
        "vram": vram,
        "allocator": get_allocator_info(),
        "max_cached_gib": MAX_CACHED_GIB,
    }


# Request Schemas
class TextRequest(BaseModel):
    prompt: str
    max_new_tokens: int = 128
    temperature: float = 0.0
    top_p: float = 0.8
    num_beams: Optional[int] = None


class ImageRequest(BaseModel):
    prompt: str
    image_path: Optional[str] = None
    image_base64: Optional[str] = None
    max_new_tokens: int = 128
    temperature: float = 0.0
    num_beams: Optional[int] = None


class AudioRequest(BaseModel):
    prompt: str
    audio_path: Optional[str] = None
    audio_base64: Optional[str] = None
    max_new_tokens: int = 128
    temperature: float = 0.0
    num_beams: Optional[int] = None


class VideoRequest(BaseModel):
    prompt: str
    video_path: str
    max_frames: int = 8
    max_new_tokens: int = 128
    temperature: float = 0.0
    num_beams: Optional[int] = None


class ChatCompletionMessage(BaseModel):
    role: str
    content: Union[str, List[Dict[str, Any]]]


class ChatCompletionRequest(BaseModel):
    messages: List[ChatCompletionMessage]
    max_tokens: Optional[int] = 128
    temperature: Optional[float] = 0.0
    num_beams: Optional[int] = None


def _load_image(req: ImageRequest) -> Image.Image:
    if req.image_path:
        if not os.path.exists(req.image_path):
            raise HTTPException(status_code=400, detail=f"Image file not found: {req.image_path}")
        return Image.open(req.image_path).convert("RGB")
    elif req.image_base64:
        try:
            b64_data = req.image_base64
            if "," in b64_data:
                b64_data = b64_data.split(",", 1)[1]
            image_bytes = base64.b64decode(b64_data)
            return Image.open(io.BytesIO(image_bytes)).convert("RGB")
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Failed to decode image base64: {e}")
    else:
        raise HTTPException(status_code=400, detail="Either image_path or image_base64 must be provided")


def _load_audio(req: AudioRequest):
    if req.audio_path:
        if not os.path.exists(req.audio_path):
            raise HTTPException(status_code=400, detail=f"Audio file not found: {req.audio_path}")
        audio_data, _ = librosa.load(req.audio_path, sr=16000, mono=True)
        return audio_data
    elif req.audio_base64:
        try:
            b64_data = req.audio_base64
            if "," in b64_data:
                b64_data = b64_data.split(",", 1)[1]
            audio_bytes = base64.b64decode(b64_data)
            audio_data, _ = librosa.load(io.BytesIO(audio_bytes), sr=16000, mono=True)
            return audio_data
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Failed to decode audio base64: {e}")
    else:
        raise HTTPException(status_code=400, detail="Either audio_path or audio_base64 must be provided")


async def _run_chat(
    msgs: List[Dict[str, Any]],
    max_new_tokens: int,
    temperature: Optional[float],
    num_beams: Optional[int],
    **extra: Any,
) -> tuple:
    """Run one generation on the GPU; returns (text, seconds, beam width used).

    The model call blocks, so it runs in a worker thread while the lock keeps
    requests one at a time on the GPU.
    """
    if MODEL is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    sampling = bool(temperature and temperature > 0)
    beams = max(1, int(num_beams or DEFAULT_NUM_BEAMS))

    def call():
        with MODEL_LOCK:
            try:
                return MODEL.chat(
                    msgs=msgs,
                    max_new_tokens=max_new_tokens,
                    do_sample=sampling,
                    temperature=temperature if sampling else 0.7,
                    num_beams=beams,
                    use_tts_template=False,
                    generate_audio=False,
                    enable_thinking=False,
                    **extra,
                )
            finally:
                release_cache_above(MAX_CACHED_GIB)

    STATE["waiting"] += 1
    try:
        await CUDA_LOCK.acquire()
    finally:
        STATE["waiting"] -= 1
    STATE["busy"] = True
    started = time.time()
    try:
        text = await asyncio.to_thread(call)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {e}")
    finally:
        STATE["busy"] = False
        CUDA_LOCK.release()
    STATE["served"] += 1
    return text, time.time() - started, beams


@app.post("/generate_text")
async def generate_text(req: TextRequest):
    msgs = [{"role": "user", "content": [req.prompt]}]
    text, seconds, beams = await _run_chat(msgs, req.max_new_tokens, req.temperature, req.num_beams)
    return {
        "text": text,
        "latency_ms": round(seconds * 1000, 2),
        "num_beams": beams,
        "modality": "text",
        "model": MODEL_ID
    }


@app.post("/generate_image")
async def generate_image(req: ImageRequest):
    if MODEL is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    image = await asyncio.to_thread(_load_image, req)
    msgs = [{"role": "user", "content": [image, req.prompt]}]
    text, seconds, beams = await _run_chat(msgs, req.max_new_tokens, req.temperature, req.num_beams)
    return {
        "text": text,
        "latency_ms": round(seconds * 1000, 2),
        "num_beams": beams,
        "modality": "image",
        "model": MODEL_ID
    }


@app.post("/generate_audio")
async def generate_audio(req: AudioRequest):
    if MODEL is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    audio_data = await asyncio.to_thread(_load_audio, req)
    msgs = [{"role": "user", "content": [req.prompt, audio_data]}]
    text, seconds, beams = await _run_chat(msgs, req.max_new_tokens, req.temperature, req.num_beams)
    return {
        "text": text,
        "latency_ms": round(seconds * 1000, 2),
        "num_beams": beams,
        "audio_seconds": round(len(audio_data) / 16000.0, 3),
        "modality": "audio",
        "model": MODEL_ID
    }


def _sample_video_frames(video_path: str, max_frames: int):
    """Decode ``max_frames`` frames spread evenly over the video.

    Only the frames that are shown to the model are decoded, and no larger
    than the model looks at.  (The helper shipped with the model decodes up to
    64 full-size frames and the audio track before any are chosen, which took
    minutes for a long high-resolution recording.)

    Returns (video length in seconds, frames).
    """
    reader = VideoReader(video_path, ctx=cpu(0))
    total = len(reader)
    if total == 0:
        raise ValueError("No video frames extracted")
    fps = float(reader.get_avg_fps() or 0.0)
    height, width = reader[0].shape[:2]
    scale = min(1.0, VIDEO_FRAME_MAX_SIDE / float(max(height, width)))
    if scale < 1.0:
        reader = VideoReader(
            video_path, ctx=cpu(0),
            width=max(2, int(width * scale) // 2 * 2), height=max(2, int(height * scale) // 2 * 2),
        )
    count = max(1, min(int(max_frames), total))
    indices = [min(total - 1, int((position + 0.5) * total / count)) for position in range(count)]
    frames = [Image.fromarray(frame).convert("RGB") for frame in reader.get_batch(indices).asnumpy()]
    return (total / fps if fps > 0 else 0.0), frames


@app.post("/generate_video")
async def generate_video(req: VideoRequest):
    if MODEL is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    if not os.path.exists(req.video_path):
        raise HTTPException(status_code=400, detail=f"Video file not found: {req.video_path}")

    try:
        video_seconds, sampled_frames = await asyncio.to_thread(_sample_video_frames, req.video_path, req.max_frames)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Video parsing error: {e}")

    msgs = [{"role": "user", "content": sampled_frames + [req.prompt]}]
    text, seconds, beams = await _run_chat(
        msgs, req.max_new_tokens, req.temperature, req.num_beams, use_image_id=False, max_slice_nums=1,
    )
    return {
        "text": text,
        "latency_ms": round(seconds * 1000, 2),
        "num_beams": beams,
        "frames_extracted": len(sampled_frames),
        "frames_sampled": len(sampled_frames),
        "video_seconds": round(video_seconds, 3),
        "modality": "video",
        "model": MODEL_ID
    }


def _format_chat_messages(messages: List[ChatCompletionMessage]) -> List[Dict[str, Any]]:
    formatted_msgs = []
    for msg in messages:
        content_parts = []
        if isinstance(msg.content, str):
            content_parts.append(msg.content)
        elif isinstance(msg.content, list):
            for part in msg.content:
                if isinstance(part, str):
                    content_parts.append(part)
                elif isinstance(part, dict):
                    ptype = part.get("type", "")
                    if ptype == "text":
                        content_parts.append(part.get("text", ""))
                    elif ptype == "image_url":
                        url = part.get("image_url", {}).get("url", "")
                        if url.startswith("data:image"):
                            b64 = url.split(",", 1)[1]
                            img = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
                            content_parts.append(img)
                        elif os.path.exists(url):
                            content_parts.append(Image.open(url).convert("RGB"))
                    elif ptype == "audio_url":
                        url = part.get("audio_url", {}).get("url", "")
                        if os.path.exists(url):
                            aud, _ = librosa.load(url, sr=16000, mono=True)
                            content_parts.append(aud)
        formatted_msgs.append({"role": msg.role, "content": content_parts})
    return formatted_msgs


@app.post("/chat")
@app.post("/v1/chat/completions")
async def chat_completions(req: ChatCompletionRequest):
    if MODEL is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    formatted_msgs = await asyncio.to_thread(_format_chat_messages, req.messages)
    text, seconds, _beams = await _run_chat(formatted_msgs, req.max_tokens or 128, req.temperature, req.num_beams)
    return {
        "id": f"chatcmpl-{int(time.time()*1000)}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": MODEL_ID,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": text
                },
                "finish_reason": "stop"
            }
        ],
        "usage": {
            "latency_ms": round(seconds * 1000, 2)
        }
    }


def main():
    host = os.environ.get("MINICPMO_HOST", "127.0.0.1")
    port = int(os.environ.get("MINICPMO_PORT", "8004"))
    print(f"Starting server on {host}:{port}")
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
