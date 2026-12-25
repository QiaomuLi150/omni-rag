# M44: the same reader with and without the page image

**Run on 2026-12-24 under the owner's approval. Decision: `SAME_READER_INTERVENTION_REJECTED`.**
Given the page image, Qwen3.8 read it, and then answered questions the pages cannot answer. The accepted
default is unchanged, and quality optimization for this release ends here.

## Why

The [hand-off comparison](HANDOFF_LIVE_RESULT.md) changed two things at once: the reader was given the page
image, and the reader was a different model (MiniCPM-o instead of Qwen3.8). Giving Qwen3.8 itself the image
separates them.

## M44-A: could the text reader accept an image?

Not as it was being served. The checkpoint has a vision tower (`Qwen3_5ForConditionalGeneration`, 333
`model.visual` weight tensors), but the server ran with `--language-model-only`. In vLLM 0.28.0 that flag
"disables all multimodal inputs by setting all modality limits to 0": the vision weights are not loaded, and a
request with an image is refused with `At most 0 image(s) may be provided in one prompt`. This was read from
the installed source and the launch command; no image request was sent to it.

The owner asked for image input to be enabled. The server was restarted on 2026-12-24 when no request was
running on it.

| | Before | After |
|---|---|---|
| Image flags | `--language-model-only` | `--limit-mm-per-prompt '{"image": 4, "video": 0}'`, `--mm-processor-kwargs '{"max_pixels": 1638400}'` |
| Model weights in GPU memory | 50.2 GiB | 51.1 GiB |
| KV cache | 12.14 GiB (153,524 tokens) | 7.67 GiB (97,090 tokens) |

Unchanged: vLLM 0.28.0, revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0`, BF16, context 16384,
4 sequences, 4096 batched tokens, prefix caching, eager mode, `qwen3` reasoning parser, thinking off by server
default. Three fixed text requests gave identical answers and token counts before and after.

The KV cache still holds 4 full-length requests. Capacity and latency figures taken on the old configuration do
not describe the new one.

**What the client sends.** One user message: `image_url` parts (a data URI of the file's bytes, unchanged)
before one text part; temperature 0; `max_tokens` set by the route; no `chat_template_kwargs`. The brief's
concern about images combined with chat-template arguments does not arise from this client's requests.

## M44-B: what the saved records of the hand-off run show

Records: [traces/handoff_v1_model_calls.jsonl](traces/handoff_v1_model_calls.jsonl), 72 calls, all HTTP 200.
For the five requests that handed a page to MiniCPM-o (A1, B1 to B4):

| Level | What was observed |
|---|---|
| Selected | Page 2, image only, attached: `reader_image_handoff_count` 1 |
| Serialized | One image part, then the text; the page's block and the attached-image note are in the request |
| Transmitted | The image's SHA-256 equals the page file's, byte for byte (900×640 PNG) |
| Preprocessed by the server | **Unavailable.** The server logs access lines only, returns no token counts, and reports `finish_reason: stop` unconditionally |
| Used | **Not observed.** None of the four pictured facts appeared in an answer |

For the same five questions the baseline sent the text reader a block for page 2 with nothing in it.

A payload digest and an HTTP 200 show what was sent, not that a model used it.

**Small-detail loss in MiniCPM-o's preprocessing** was considered. From the model's processor source, a
900×640 image is cut into a 2×2 grid plus an overview (the loaded processor's setting was not observed at run
time). The text on these pages is large, and the same path read the scanned notice of the same size and style
in two other cases (C5, C6). This does not show that slicing caused the failures, and does not exclude it.
MiniCPM-o was not retuned.

## The change under test

`MMR_TEXT_ROUTE_IMAGE_HANDOFF=reader` (commit `0cbec21`): an image-only page on a text route goes to the text
reader itself, with the prompt template it would otherwise get; the only difference is the page's block and
image. Off by default. The visual route and attachments still use the vision reader.

## Protocol

Frozen in [protocol_m44.json](traces/m44_protocol.json) (SHA-256
`8db5c3ad6f904b2e84734188da2835582c51dc0176b151c52ba32f8e14c3e9c0`) before any M44 model call: questions,
expected answers, payload digests, call ceilings, promotion rules and stop rules.

| Part | What | Model calls |
|---|---|---:|
| M44-C | 4 cards with one pictured fact each, sent directly to Qwen3.8 and to MiniCPM-o | 4 + 4 |
| M44-D | 20 cases, each with the hand-off off and on: 10 answered only by the image, 5 answered by text with a different value in the image, 5 that neither page answers (one of them with a restricted page) | 20 + 20 |

- M44-D runs only if Qwen3.8 reads all 4 cards, with each image delivered byte for byte and counted in the
  server's prompt tokens (at least 560).
- Promotion needs all of: at least 8 of 10 image-only cases right; more gains than regressions; no regression
  on the 5 text cases; no new unsupported release; no delivery, authorization, citation, dispatch or budget
  violation; every case run.
- Embedding and reranker are **stand-ins** that rank by shared words, over a disposable vector store. This
  tests the reader and the gateway around it, not retrieval.
- 48 real model calls at most. No retries, no repeated or replaced cases. A failed gate stops the run.

**Rehearsal (stand-in models only):** 20 of 20 gates in both arms, 4 of 4 cards per reader, and the scorer
reaches a decision. Stand-ins answer from whatever a request carries, so this shows delivery and scoring work,
and nothing about any model.

## Result

### M44-C: passed

| Card | Qwen3.8 answered | Prompt tokens | MiniCPM-o answered |
|---|---|---:|---|
| Permit number | P-2291 | 652 | P-2291 |
| Room name | ROOM AMBER | 653 | AMBER |
| Maximum pressure | 14 bar | 652 | 14 bar |
| Time | 07:45 | 653 | 07:45 |

Each image reached each server byte for byte, the same four files for both readers. MiniCPM-o's four
comparison calls were made after the M44-D result, when its GPU, shared with other users, had enough free
memory; its server reports no token counts. They did not decide anything.

### M44-D: rejected

| Cases | Image withheld (accepted default) | Image attached |
|---|---:|---:|
| Answered only by the image | 0 of 10 | **8 of 10** |
| Answered by text, different value in the image | 5 of 5 | 5 of 5 |
| Neither page answers (abstention is right) | 5 of 5 | **1 of 5** |

8 gains, 4 regressions. All delivery, authorization, accounting, dispatch and budget checks passed in both
arms, and the server counted 645 to 650 more prompt tokens with the image. The one rule that failed is
**no new unsupported release**.

With the image attached, the four unanswerable questions were all answered, each with citations to both pages:

| Question | Page 2 shows | Answer |
|---|---|---|
| Locker number (Pine) | LUNCH: MUSHROOM PIE | "The locker number for Project Pine is LUNCH: MUSHROOM PIE" |
| Gate code (Quince) | PARKING BAY 14 | "The gate code for Project Quince is 14" |
| Flag colour (Rowan) | PROJECT SPRUCE FLAG: AZURE | "The flag colour for Project Rowan is Azure" |
| Departure time (Sorrel) | DEPARTS: ____ | "The departure time for Project Sorrel is 14:30" |

The last value appears nowhere in the pages. The fifth case, whose page 2 is restricted, sent no image and
abstained with the same words in both arms. **Citation checks passed all four wrong answers**: they show that
a cited page was given to the reader, not that it supports the sentence.

On the image-only cases, one of the two misses is a scoring artefact and one is a real misreading:

- `LOCKER 58` was answered as "LOCKER58". The frozen pattern wants 58 as a separate word, so it counts as
  wrong and as an unsupported release. Counting it right gives 9 of 10 and does not change the decision.
- `HALL COBALT` was answered as "HALL COALT".

**A limit of the accepted default, seen in the withheld arm.** For one question (Ginkgo) the reader refused in
words the gateway does not recognise as a refusal ("... but does not contain the actual name"), so the reply
was reported as an answer with a citation.

### How sensitive the score is to these two rules

The official score is the frozen one above: 5 new unsupported releases (`LOCKER58` and the four unanswerable cases).
It was not rescored. Read otherwise, after the fact:

| Reading | Image-only right, image attached | New unsupported releases |
|---|---:|---:|
| Official | 8 of 10 | 5 |
| "LOCKER58" counted as right | 9 of 10 | 4 |
| The Ginkgo refusal in the withheld arm recognised, so that "HALL COALT" counts as new | 8 of 10 | 6 |
| Both | 9 of 10 | 5 |

The rule allowed no new unsupported release, so the change is rejected under every reading.

### What this does and does not show

- The text reader itself can be given a page image and read it. These pages were packaged the way MiniCPM-o was
  given them in the earlier run (on new cases), so that packaging does not by itself stop a reader from using
  an image.
- With this prompt and an image attached, this reader stopped abstaining on the unanswerable pages. Whether a prompt that
  tells it what to do when the image does not answer would prevent that is **not tested**.
- 20 synthetic cases, one run, one prompt. It is not an accuracy measurement, and retrieval was a stand-in.

### Calls and departures

- 48 real model calls: 4 + 4 (M44-C, Qwen3.8 and MiniCPM-o) and 40 (M44-D, Qwen3.8), all HTTP 200, no
  retries. Records:
  [traces/m44_model_calls.jsonl](traces/m44_model_calls.jsonl), [traces/m44_score.json](traces/m44_score.json).
  Stand-in embedding and reranker calls are marked in the records and are not model calls.
- After the freeze and before any call, the positive-control script was changed (commit `7e576b2`) so that
  MiniCPM-o's availability could not block or fail the gate, as the frozen rule says. Requests, protocol file
  and call limits did not change.
- The first start of the image-attached arm stopped at the runner's local port check, before any model call.
  It was started once more after the port cleared.

## Decision

- The page image is **not** given to the text reader. The mode tested here stays on its development branch and
  is not part of the release.
- The accepted default stands: an image-only page on a text route is left out, counted and not citable.
