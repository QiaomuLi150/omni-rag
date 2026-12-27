# Deployment profile

This describes the deployment used for the live acceptance runs, observed on 2026-12-24. It is not a minimum
hardware requirement. **The memory figures below were taken at low load and are not what the servers reached later**:
use [memory under load](PILOT_OPERATIONS.md#memory-under-load) to size a deployment.

## Models and placement

Host: 8 × NVIDIA A100 SXM4 80 GB, shared with other users. The release uses two of them.

| Role | Model and revision | Serving | Precision | GPU | Process memory |
|---|---|---|---|---|---:|
| Text reader | `Qwen/Qwen3.8-27B` `37561816…` | vLLM 0.28.0 | BF16 | one, to itself apart from small jobs | 61.9 GB |
| Embedding | `Qwen/Qwen3-VL-Embedding-2B` `9f2f7e71…` | vLLM, pooling | BF16 | second | 10.0 GB |
| Reranker | `Qwen/Qwen3-VL-Reranker-2B` `4bd860ac…` | vLLM, pooling | BF16 | second | 27.3 GB |
| Vision, audio, video, speech, router | `openbmb/MiniCPM-o-4_5` `503e7542…` | `deploy/minicpmo45/server.py` | BF16 | second | 21.6 GB |
| Audio-sound retrieval (optional) | `laion/clap-htsat-unfused` `8fa0f1c6…` | in the gateway process | | CPU in acceptance runs | |
| Vector store | Qdrant v1.19.1 | Docker | | CPU | |
| Gateway | `api.main:app` | uvicorn | | CPU | |

Process memory is what `nvidia-smi` reported for each server (MiB ÷ 1000, shown as GB). For vLLM it is mostly
the reservation set by `--gpu-memory-utilization`, not what the model needs.

**The four models do not fit on one 80 GB GPU as configured here**: the processes add up to about 121 GB. No
single-GPU, quantised or smaller-reservation layout was tried.

## Reader settings

```text
vllm serve <Qwen3.8-27B snapshot> --dtype bfloat16 --gpu-memory-utilization 0.75
  --max-model-len 16384 --max-num-seqs 4 --max-num-batched-tokens 4096
  --enable-prefix-caching --enforce-eager --reasoning-parser qwen3
  --default-chat-template-kwargs '{"enable_thinking": false}'
  --language-model-only                       # the documented reference: text only
```

- The reader server is **shared with another application**. Its latency and free capacity depend on that load.
- For the M44 study the server was restarted with images enabled (`--limit-mm-per-prompt '{"image": 4,
  "video": 0}' --mm-processor-kwargs '{"max_pixels": 1638400}'` instead of `--language-model-only`). That took
  the key-value cache from 12.14 GiB to 7.67 GiB (153,524 to 97,090 tokens). The release's gateway sends this
  reader no images in either configuration. They were still enabled during the v4 live acceptance runs.

## Embedding and reranker settings

`--runner pooling --max-model-len 8192 --dtype bfloat16`, with `--gpu-memory-utilization` 0.15 (embedding) and
0.35 (reranker). The reranker also needs `--max-num-batched-tokens 32768` and the classification overrides in
[QUICKSTART.md](../../QUICKSTART.md).

## What the gateway admits

| Limit | Default | Setting |
|---|---:|---|
| Requests running at once | 8 | `MAX_ACTIVE_REQUESTS` |
| Requests waiting | 16 | `MAX_QUEUED_REQUESTS` |
| Request deadline | 60 s | `REQUEST_DEADLINE_SECONDS` |
| Request body | 64 MB | `MMR_MAX_REQUEST_MB` |
| Image / audio / video size | 20 / 100 / 500 MB | `MMR_MAX_IMAGE_MB`, `MMR_MAX_AUDIO_MB`, `MMR_MAX_VIDEO_MB` |
| Audio / video length | 300 / 300 s | `MMR_MAX_AUDIO_SECONDS`, `MMR_MAX_VIDEO_SECONDS` |
| Model request retries | 2 | `MMR_PROVIDER_MAX_RETRIES` |

The MiniCPM-o server generates one reply at a time, so audio, video and image questions queue behind each
other. There is no per-caller rate limit.

## Capabilities by route

| Route | Reader | What it receives |
|---|---|---|
| Text, documents, tables | Qwen3.8 | Text blocks only: 12,000 characters shared among the selected items, at least 1,200 each; a longer item is cut and marked. A token-aware packager that records what it leaves out is opt-in |
| Attached or stored image | MiniCPM-o | One image per request |
| Audio, video | MiniCPM-o | One file per request: an audio window or attached recording, or sampled frames of the retrieved time spans of one video (an attached video whole). Long attached speech is transcribed and answered from the transcript |

Each request is answered from its own inputs and evidence; no conversation memory carries over. That is a
decision about scope. No comparison with an agentic or multi-turn design was run.

## Measured later, and not measured

A run on 2026-12-27 measured latency, cache savings, memory peaks and one and four requests at once on the final
build, on this shared host
([questions 19 to 22](../EVALUATION_SUMMARY.md#q19-where-does-the-time-go)). It is one run, not a sizing study.

Not measured: eight or more requests at once, behaviour at the admission limits, cold start, and any other hardware.
