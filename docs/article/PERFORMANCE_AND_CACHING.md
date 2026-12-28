# Speed, Caching and GPU Memory in a Self-Hosted Multimodal RAG Prototype

We expected to speed up a multimodal RAG system by caching its reranker. What we learned instead is that the reranker
was never the problem, that another user's job on a GPU mattered more than any code change, and that memory decides
whether a request runs at all.

*Companion to [Why Retrieval Success Is Not Enough](ARTICLE.md). Everything here was measured on one build
(`0ade356`), on one evening (2026-12-27), on shared A100 cards, on one deployment. It is not a capacity study or a
service level, and the build measured did not pass its qualification. Commit IDs belong to the unpublished development
history.*

[Repository home](../../README.md) · [Evidence delivery](ARTICLE.md) ·
[Evaluation beyond accuracy](EVALUATING_BEYOND_ACCURACY.md) · [Full evaluation](../EVALUATION_SUMMARY.md#q19-where-does-the-time-go)

**In this article:** [Latency breakdown](#1-where-a-requests-time-goes) · [GPU contention](#2-the-shared-gpu-mattered-more-than-the-code) ·
[Caching](#3-what-the-caches-buy) · [Concurrency](#4-concurrency) · [Memory](#5-memory)

## The set-up

Five servers: a text reader (`Qwen3.8-27B`, on its own card, shared with another application), and on a second card an
embedder, a reranker and a multimodal model (`MiniCPM-o 4.5`) that reads images, sound and video one request at a
time. A gateway in front. 880 requests over 86 questions in seven groups, a recording proxy counting every model call,
GPU memory sampled once a second.

## 1. Where a request's time goes

Generation. For every modality, answer generation is most of the request.

| Group (caches off, medians) | Total | Retrieval | Reranking | Generation |
|---|---:|---:|---:|---:|
| Text | 3.9 s | 49 ms | 71 ms | 3.8 s |
| Image or document | 11.3 s | 51 ms | 594 ms | 8.5 s |
| Sound, by retrieval | 1.9 s | 53 ms | 7 ms | 1.8 s |
| Speech | 7.3 s | 129 ms | 77 ms | 7.0 s |
| Video | 14.8 s | 129 ms | 429 ms | 13.6 s |
| Mixed | 10.9 s | 56 ms | 93 ms | 10.7 s |

Embedding takes about 24 ms. If latency is the goal, retrieval is not where to look; fewer generated tokens and a
faster or separate multimodal model are.

Generation did move between builds. The final build was a median 2.0 s faster than an earlier one over 69 paired
questions, writing answers of similar length with far fewer output tokens (text: 152 → 66), most likely because long
citation IDs in the prompt had been replaced with short labels. That is an inference from the counts: no run isolated
it, the faster answers were not scored for quality, and mixed questions became slower because they moved to the vision
model.

## 2. The shared GPU mattered more than the code

Only after the run did the samples show that the second card had been at 99% utilisation with none of our requests in
flight, until about 19:50. Some questions had been timed again after that:

![The same questions with the shared GPU busy and free](figures/latency_gpu_load.svg)

*Each row is the same questions timed twice: the gap is the cost of sharing the GPU with another job (2.4 times overall, and none for text, whose reader ran on another card). Log scale.*

Over 34 questions, 7.0 s busy against 2.9 s free. Media-model questions were 1.8 to 5.4 times faster; text, answered
on the other card, did not move. A second sighting does not explain it (repeats under load were just as slow), nor does
a freshly started server.

The lesson is procedural: **sample utilisation, with no request of your own in flight, before believing any latency.**
We had the samples and did not look until after the run.

## 3. What the caches buy

| 69 questions asked twice | No cache | Embedding cache (default) | Plus reranker cache |
|---|---:|---:|---:|
| Embedding calls, first → repeat | 53 → 53 | 53 → 0 | 53 → 0 |
| Reranker calls | 49 → 49 | 49 → 49 | 49 → 0 |
| Same evidence as first time | 58 | 60 | 69 |
| Same answer as first time | 62 | 66 | 69 |
| Median paired change | +84 ms | +3 ms | −80 ms |

The reranker cache does exactly what it should and barely changes latency: the stage it removes is under 2% of a text
request, and variation in generation is larger than the saving.

An earlier measurement, on an older reader, had reported 47% fewer reranker calls and **51.9% lower median latency**
at four requests at once. Replaying its shape gave 55.6% fewer calls and **4.0%**. The call reduction is just the share
of repeats in the workload. The latency figure was one bimodal median whose own P95 had moved 1.4%. We retired it.

**The surprise was behaviour.** Without the cache, 11 of 69 repeated questions got different evidence: the reranker
does not return identical scores for identical requests. With the cache, the first ranking is frozen. That makes
repeats consistent, and also means a bad first ranking persists. A cache here is a change in behaviour, not only in
cost, which is one reason it stays off by default. The others: it serves only text inputs, it must be keyed by
everything that reaches the model, including permissions, and concurrent identical misses raced in an earlier run.

## 4. Concurrency

The same 35 questions, caches off, shared GPU busy:

| At once | Completed per second | P50 | P95 |
|---:|---:|---:|---:|
| 1 | 0.135 | 7.4 s | 14.0 s |
| 4 | 0.168 | 22.5 s | 32.9 s |

24% more throughput for three times the median latency, because one server answers image, sound and video requests in
turn: a sound question that took 1.7 s alone took 28.4 s at four at once, while text, on its own reader, stayed at 3.7
to 4.1 s. The longest request took 54 s against a 60 s deadline.

We have no figure at eight: every block at eight stalled for a server restart. A block with a stall has fewer requests
in flight than it claims and a server in a different memory state, so its latency is not comparable either. Reporting
"lower median at eight than at four" would have been true of the numbers and false about the system.

## 5. Memory

| Server | First sample | Peak |
|---|---:|---:|
| Text reader | 60.7 GiB | 60.7 GiB |
| Embedder | 11.8 GiB | 11.8 GiB |
| Reranker | 30.5 GiB | 34.1 GiB, not released |
| Multimodal | 24.4 GiB | 35.1 GiB |

The three on the shared card do not fit at their peaks. Free memory fell to 0.4 GiB and the multimodal server was
restarted ten times.

We had a safety rule: do not send a request with less than 3 GiB free. It was not enough. One document page needed
about 6.5 GiB and failed with 6.3 to 7.4 GiB free; it failed on both builds, under load and alone. All 11 errors in 956
sends were that page. **A memory floor protects nothing unless it exceeds the largest single allocation your workload can ask
for**, and on a shared card another process can still take the memory between your check and your call.

The shortage was ours, not the neighbour's: the other job used compute, and no process but ours held more than 0.9 GiB.

## What we would do differently

1. Profile end to end before optimising a stage. The cache was built for a stage worth 2%.
2. Record GPU utilisation with every latency, and check it before the run, not after.
3. Give the multimodal model its own card before anything else.
4. Size memory guards from the largest allocation, not from a round number.
5. Report a blocked concurrency level as not measured.
6. When a cache changes which answer comes back, say so; it is a product decision.

*Every figure: [evaluation summary, Q19 to Q22](../EVALUATION_SUMMARY.md#q19-where-does-the-time-go). Operating
advice: [pilot operations](../release/PILOT_OPERATIONS.md). Records of the run are private, because replies contain
dataset content, so these numbers cannot be recomputed from this repository.*
