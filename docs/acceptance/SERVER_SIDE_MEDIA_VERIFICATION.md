# What can be verified about media on the server side

Question: after the application serialises media into a request, what trustworthy signal shows
what the server received and processed? Based on reading vLLM 0.28.0 (the installed version) and
`deploy/minicpmo45/server.py`. Nothing here was tested against a live server with media.

## Signals available

| Question | vLLM reader | vLLM embedding and reranker | MiniCPM-o |
|---|---|---|---|
| Number of media parts received | Indirect: `/metrics` `vllm:mm_cache_queries_total` change | Same | None |
| Identity of received media | Not returned. A client `uuid` per part is accepted, not echoed | Same | None |
| Decoding | A bad image fails the request | Same | Bad input gives HTTP 400 |
| Preprocessing success | Success response only | Same | Success response only |
| Visual or acoustic units | `usage.prompt_tokens_details.multimodal_tokens`, **only if started with `--enable-prompt-tokens-details`** | Not in pooling responses | `frames_sampled`, `video_seconds` for video; nothing for audio or images |
| Input tokens | `usage.prompt_tokens` | `usage.prompt_tokens` | None |

The metrics counter is global to the server. It can be attributed to a request only if nothing else
is using the service, which cannot be guaranteed on shared hardware. It also counts cache lookups,
so treat it as corroboration, not proof. Its exact increment per item was not verified live.

## Comparison with the application manifest

The proxy records each media part's kind, byte length and SHA-256, so the request that left the
gateway can be compared with the fixture exactly. In rehearsal the audio, video and image hashes
matched the fixtures byte for byte. That proves what was **sent**.

## Token counts

Use only to flag anomalies: for example, a request carrying an image whose `prompt_tokens` is no
larger than its text alone would need. Record it; do not pass or fail on it.

**None of the following proves a model used the evidence:** token counts, payload hashes, HTTP
success, media-token counts, or a correct answer to a question that could be guessed. The fixtures
use invented values so that a correct answer is meaningful evidence, not proof.

## Proposed additions, in order of cost

1. **Reader:** if it is started for acceptance, add `--enable-prompt-tokens-details`. It is an
   existing vLLM option, off by default, and needs no code. It changes the launch command, so it
   needs approval with the launch.
2. **Embedding and reranker:** nothing. No case sends them media.
3. **MiniCPM-o:** a receipt, off by default, behind `MMR_MINICPM_RECEIPT=1`: for each request the
   SHA-256 of the bytes it decoded or the file it opened, and the decoded shape (audio samples,
   image size, frames). About 30 lines. It needs a server change and restart, so it is **not**
   proposed for this acceptance. It would show what the server decoded, still not what the model
   used.

Without item 3, MiniCPM-o audio delivery is verified only up to the request leaving the gateway.
