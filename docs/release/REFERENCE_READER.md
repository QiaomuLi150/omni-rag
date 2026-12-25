# Reference reader configuration

The configuration the live functional acceptance used and the repository defaults to, since
2026-12-24.

## Models

| Role | Model | Revision | Default address |
|---|---|---|---|
| Text reader | `Qwen/Qwen3.8-27B`, BF16, text only | `37561816e66b5b9153b1b64c10968c18c1e6f4a0` | `127.0.0.1:8003` |
| Vision reader, audio/video, speech recognition, router | `openbmb/MiniCPM-o-4_5`, BF16 (`deploy/minicpmo45`) | `503e754207c94da6bb26850b4469f367c9ea3582` | `127.0.0.1:8004` |
| Embedding | `Qwen/Qwen3-VL-Embedding-2B` | `9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda` | `127.0.0.1:8001` |
| Reranker | `Qwen/Qwen3-VL-Reranker-2B` | `4bd860ac4f15ad1897a214615cccc700f8f71818` | `127.0.0.1:8002` |
| Audio-sound retrieval (in process) | `laion/clap-htsat-unfused` | `8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a` | — |

## Text reader serving

The acceptance used a server that was already running (vLLM 0.28.0), reached through
`GENERATION_SERVICE_URL` and `GENERATION_MODEL_ID`. The `generation` profile in
`config/model_services.yaml` describes a private copy and has **not** been launched as written.

| Setting | Server used in acceptance | Repository profile |
|---|---|---|
| `--dtype` | `bfloat16` | `bfloat16` |
| `--max-model-len` | 16384 | 16384 |
| `--gpu-memory-utilization` | 0.75 (one 80 GiB card) | 0.75, needs 62,000 MiB free to start |
| `--max-num-seqs` / `--max-num-batched-tokens` | 4 / 4096 | 4 / 4096 |
| `--language-model-only`, `--enable-prefix-caching`, `--enforce-eager` | yes | yes |
| `--reasoning-parser` | `qwen3` | `qwen3` |
| Thinking | off by server default | off by server default |
| `--structured-outputs-config` (xgrammar) | **not set** | set |

The client sends temperature 0 and, for the answer, at most 256 tokens. The reader timeout is 60 s.
The HTTP library retries 502, 503 and 504 up to twice (`MMR_PROVIDER_MAX_RETRIES`), and a request
with images that returns 500 is sent once more (`MMR_PROVIDER_RESEND_ON_500`). The acceptance turns
both off.

## Which model answers

| Route or step | Model | Request |
|---|---|---|
| `QWEN_TEXT`, `ASR_QWEN` | Qwen3.8 | `/v1/chat/completions` |
| `QWEN_IMAGE` | MiniCPM-o when the reader is given images, otherwise Qwen3.8 | `/v1/chat/completions` on `GENERATION_VISION_URL` |
| `MINICPM_AUDIO`, `MINICPM_AV`, `MULTIMODAL_TEMPORAL` | MiniCPM-o | `/generate_*` or `/v1/chat/completions` |
| Routing a plain query the rules do not settle | MiniCPM-o | `/generate_text`, 3 s limit |
| Speech recognition | MiniCPM-o, then faster-whisper as fallback | `/generate_audio` |

**Image work goes to MiniCPM-o:** attached pictures, stored document pages and images retrieved on
the `QWEN_IMAGE` route, and lecture or video frames handed to the reader. Qwen3.8 receives text:
passages, tables, supplied context and transcripts. Without `GENERATION_VISION_URL`, images go to
the text reader, which rejects them, and the request abstains. By default the reader is given one
image per request.

**A page that is only an image.** On the text routes, a selected item with an image and no stored
text is **not read**: it is left out of the prompt and the citation list and recorded as withheld.
`MMR_TEXT_ROUTE_IMAGE_HANDOFF=1` instead attaches the first such image to the reader call, which then
goes to MiniCPM-o with all the evidence. That opt-in is **not qualified**: in the
[live comparison](../acceptance/HANDOFF_LIVE_RESULT.md) the reader received the page and did not use
it. Pages with stored text are read as text. In the accepted release `5d3d1ca` an image-only page was
offered to Qwen3.8 as an empty block; see
[the hand-off record](../acceptance/REPRESENTATION_HANDOFF.md).

## Call budgets

| Budget | Default | Setting | What it limits |
|---|---|---|---|
| Reader dispatches per request | 4 | `MMR_EVAL_MAX_MODEL_CALLS` | the controller's answering calls: text reader, vision reader, MiniCPM-o |
| MiniCPM-o calls per request | 4 | `MMR_MINICPM_REQUEST_CALL_BUDGET` | calls through the MiniCPM client and the lecture audio-video transport |
| MiniCPM-o calls per process | none | `MMR_MINICPM_WORKLOAD_CALL_BUDGET` | the same calls |

The MiniCPM-o budgets do **not** limit vision reader calls or the routing call, although both reach
the same server. The multichannel and lecture services have call budgets of their own.

## Counting calls

`usage.generation_model_posts` (`/v1/search`) and `model_calls.generation_model_posts`
(`/v1/omni/ask`) give the attempted generation requests of one request by role (`reader`,
`vision_reader`, `minicpm`, `router`) and their total, counted where each leaves the gateway.
Resends and the retries the HTTP library reports are included. An attempt that ends in a connection
error counts once even if the library retried it. Embedding and reranker requests are not included,
and `/v1/lecture` reports its own `calls_by_service`. This is accounting only; it limits nothing.
`minicpm_provider_calls` counts just the calls under the MiniCPM-o budget.

## Difference from the Qwen3.5-9B experiments

| | Historical | Reference now |
|---|---|---|
| Model | `Qwen/Qwen3.5-9B`, revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a` | `Qwen/Qwen3.8-27B` |
| Images | sent to the reader (up to 16 images, 2 videos) | the reader is text only; MiniCPM-o reads images |
| `--gpu-memory-utilization`, start floor | 0.65, 24,000 MiB | 0.75, 62,000 MiB |
| Sequences at once | vLLM default | 4 |
| Guided JSON | xgrammar with whitespace disabled | not set on the server used in acceptance |

**Every quality, latency and token figure measured before 2026-12-24 belongs to Qwen3.5-9B or an
earlier reader. None of them is a measurement of Qwen3.8, and none has been re-measured.**
