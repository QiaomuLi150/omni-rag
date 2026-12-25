# Model-server compatibility (read-only check, 2026-12-24)

Only GET requests, Qdrant reads and process listings were used. No inference, restart or change.

## Services

| Service | State | Identity observed | Against release `b497cad` |
|---|---|---|---|
| Embedding `:8001` | listening | Qwen3-VL-Embedding-2B `9f2f7e71…`, vLLM 0.28.0, 8,192 context | matches configuration and corpus registry |
| Reranker `:8002` | listening | Qwen3-VL-Reranker-2B `4bd860ac…`, vLLM 0.28.0, 8,192 context | matches configuration |
| Reader `:8003` | **not running** | weights `c202236…` are cached | cannot be checked |
| MiniCPM-o `:8004` | healthy, idle | MiniCPM-o-4_5 `503e7542…`, GPU 6, about 24 to 25 GiB free | model matches; `deploy/minicpmo45/server.py` in the running checkout is byte-identical to the release |
| Qdrant `:6333` | listening | 99 collections | collections used by the cases are green |

Limits of this check:

- MiniCPM-o was started on 2026-12-23 from the original `Omni-RAG` checkout. The server file there
  matches the release and was last modified before that start; the code loaded in memory cannot be
  read back.
- MiniCPM-o's configured target is GPU 1; it runs on GPU 6.
- Ports 8010 and 8011 serve a different model for another project. They are not substitutes.

## Gateways

`:8000` and `:8170` run from the original `Omni-RAG` checkout and have none of the release
corrections. Acceptance does not use them. It starts its own gateway from a clean checkout of
`b497cad`.

## Corpus and encoders

| Item | Finding |
|---|---|
| `nfcorpus_dev` (`p30er_nfcorpus_qwen_v1`, used by case B1) | 2,063 points, 2,048-dimension vectors; registry records the running embedding revision |
| Default scope (`p11_vidore_v3_v0001`) | 2,942 points; not used by any case |
| `p29a_native_audio` | Encoder verified earlier; not used by any case |
| CLAP weights | Cached; no case needs them |
| **BM25 index files** | `data/indices/**` is **not tracked**, so a clean checkout of the release lacks them. The driver copies them from a folder you name. This is a reproducibility gap |

## Resource headroom at the time of the check

| GPU | Free MiB | Utilisation |
|---|---|---|
| 2 | 58,295 | 100% (other work) |
| 6 (embedding, reranker, MiniCPM-o) | 27,163 | 68% |
| others | 8,000 to 45,000 | 99 to 100% |

These are single observations and change quickly. See `DISPATCH_AND_RESOURCE_POLICY.md`.
