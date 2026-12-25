# Evaluation summary

What was asked, how it was tested, what came out, and what was decided. Claim IDs refer to the
[claims ledger](../PUBLIC_CLAIMS_LEDGER.md), which gives the permitted wording and scope of each number.

[Project overview](PROJECT_OVERVIEW.md) · [Architecture and trade-offs](ARCHITECTURE_AND_TRADEOFFS.md) ·
[Article](article/ARTICLE.md)

**Read this first.**

- **Two generations of readers.** *Historical* results used `Qwen3.5-9B` (or earlier readers) on development code.
  The *released* system reads with `Qwen3.8-27B` and `MiniCPM-o 4.5`. No historical figure measures the released
  system.
- **No accuracy or performance evaluation of the released system exists.** Its live results are small synthetic
  checks, mostly run once.
- Commit IDs identify revisions of the development history, which is not published
  ([why](release/PUBLISHED_COPY_NOTES.md)). Historical records are not published either: their numbers can be read
  here but not recomputed.

| Model | Revision |
|---|---|
| `Qwen/Qwen3.5-9B` (historical reader) | `c202236235762e1c871ad0ccb60c8ee5ba337b9a` |
| `Qwen/Qwen3.8-27B` (released text reader) | `37561816e66b5b9153b1b64c10968c18c1e6f4a0` |
| `openbmb/MiniCPM-o-4_5` | `503e754207c94da6bb26850b4469f367c9ea3582` |
| `Qwen/Qwen3-VL-Embedding-2B` | `9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda` |
| `Qwen/Qwen3-VL-Reranker-2B` | `4bd860ac4f15ad1897a214615cccc700f8f71818` |

## Q1. Where is required evidence lost between retrieval and the reader?

- **Hypothesis:** not every wrong answer is a retrieval miss; support is also lost after it has been found.
- **Setup:** historical. Evaluator-side support labels, counted stage by stage; no treatment. 200 image-and-table
  questions (candidate pool 30 → 20) and 39 image-and-table or text questions (pool 20 → 12).
- **Metric:** questions whose full supporting set survived each stage.

| Stage | 200 questions | 39 questions |
|---|---:|---:|
| Union of retrieval channels | 120 | 27 |
| After fusion and truncation | 85 | 18 |

- **Results:** losses at fusion were large; in the 39-question set all nine were required images. For 80 of 200
  and 12 of 39 questions the full supporting set never appeared in any channel.
- **Uncertainty:** development code. Counts after reranking exist but were measured with blank image inputs (Q2)
  and are not interpreted.
- **Use:** count the stages separately before choosing a fix.
- **Evidence:** C-FUN-1, C-HIST-4.

## Q2. Did the reranker receive the images it was ranking?

- **Hypothesis:** sending page images to the reranker improves which evidence is selected.
- **Compared:** A, images not sent; B, images sent. Each arm run twice.
- **Setup:** historical. 200 image-and-table questions, frozen pools of 20 candidates, 10 of them images. The pools
  held every supporting item for 85 questions, so 85 was the most any ranking could reach.

![Ties, repeat agreement, complete support and latency with and without page images](article/figures/reranking_representation.svg)

| Each arm run twice | A: not sent | B: sent |
|---|---:|---:|
| Candidates tied with another, of 4,000 | 1,845 / 1,846 | 31 / 31 |
| Same top-5 set in both runs | 164 of 200 (82.0%) | 193 of 200 (96.5%) |
| Top 5 holds all supporting items | 17 / 14 | 66 / 66 |
| The same, with an experimental selector | 44 / 42 | 73 / 73 |
| Reranker P95, ms | 121.7 / 115.9 | 507.5 / 429.7 |

- **For:** ties nearly vanished, agreement rose, and complete support rose.
- **Against:** 4.38× P95 latency; prompt tokens per request 3,466 → 6,010; the preset gate (95% repeat agreement in
  both arms, at most 1.5× latency) failed on both counts.
- **Why A tied:** an image candidate has no text, so without its picture it arrived as an empty document. Arm A was
  not an artificial control: earlier experiments had been doing this unknowingly, because their image folder was
  outside the approved media folders while the reranker status said `APPLIED`.
- **Uncertainty:** replies were not bit-identical in either arm, so ties are not shown to be the only cause of the
  disagreement. No answer was generated or scored. Gains of an earlier selector had been measured against this
  blank baseline.
- **Decision:** pixel reranking of every candidate was not adopted. In the release an item with no text is judged
  by its image, and an item with neither approved media nor text is dropped, not ranked blank.
- **Evidence:** C-M21-1, C-HIST-4; [evidence package](acceptance/SILENT_EVIDENCE_LOSS_EVIDENCE.md).

## Q3. How much could better evidence help?

- **Hypothesis:** given all the right evidence, the reader would answer much better.
- **Setup:** historical, `Qwen3.5-9B`, two separate studies with the gold evidence supplied by the evaluator.

| Study | Without | Pipeline | Gold evidence |
|---|---|---|---|
| 200 image-and-table questions | 8 exact (closed book) | 60 | 104 (104 or 105: one reply lost in logging) |
| 197 text questions (HotpotQA dev) | — | 100 | 118 (2 invalid replies) |

- **For:** +22.0 points on the first set (95% CI +15.0 to +29.5); +9.14 points on the second (CI +4.57 to +14.21).
- **Against:** even with the right evidence, almost half of the first set were not exact. The second study missed
  its preset +10-point threshold and is **inconclusive**.
- **Confounds:** gold-only input also removes distractors, changes how much table text the reader gets and adds
  image titles. Neither figure is deployable headroom.
- **Evidence:** C-ORA-1, C-ORA-2.

## Q4. Would more images per request help?

- **Compared:** one image per request, against up to five.
- **Setup:** historical, `Qwen3.5-9B`, 38 matched pairs from 39 attempts.

| Measure | One image | Up to five |
|---|---:|---:|
| Complete support reaching the reader | 4 of 38 | 10 of 38 (p = 0.031) |
| Exact match | 8 of 38 | 11 of 38 (p = 0.25) |
| Input tokens, 38 pairs | 60,401 | 74,680 (+23.6%) |
| Reader P95, ms | 1,169.9 | 1,460.8 (+24.9%) |

- **Against:** the answer gain is not significant, one treatment call was truncated and unresolved, and the preset
  gate (five net gains, nothing unresolved) was missed.
- **Decision:** one image per request stays the default.
- **Evidence:** C-IMG-1.

## Q5. Can a file outside the approved folders reach a model?

- **Hypothesis:** an allow-list applied only where candidates first come in misses files that arrive later.
- **Compared:** the code before (`7ceb957`) and after (`b497cad`, repeated on `5d3d1ca`) the correction.
- **Setup:** offline fault injection with stand-in model clients that record what they receive; 13 scenarios, each
  run on both.

| Scenarios | Before | After |
|---|---|---|
| 7 leaking paths (3 public requests, 4 cache, replay and alias entries) | file reached a model | 0 of 7 |
| 6 already guarded (controls) | blocked | blocked |
| 11 with an approved file | delivered | delivered |
| 71 boundary and request-safety tests | 52 fail | 71 pass |

- **Causes:** five kinds: an alias, a cache, a page added after the check, a default audio route that skipped it,
  and an unset folder list treated as "allow everything".
- **Uncertainty:** the reproduced paths only; not a security review. The check-to-read window, ingestion, lecture
  and multi-channel paths are outside it.
- **Decision:** one authorization function at every boundary.
- **Evidence:** C-SEC-1 to C-SEC-4; [traces and script](release/evidence/).

## Q6. What does authorization at the boundary cost?

- **Setup:** microbenchmark of the one function, 2,000 samples of 50 calls, warm page cache, shared AMD EPYC 7742,
  Python 3.12.3.
- **Results (median):** 3.6–3.7 µs per text candidate; 146–151 µs per image on local ext4; 151–170 µs on NFS.
- **Uncertainty:** not cold caches, contention, large files or request latency.
- **Evidence:** C-PERF-1. A separate earlier measurement of a different, smaller step (C-PERF-2) is not to be added
  to it.

## Q7. Can a selected page that is only an image be read on a text question?

**The failure.** A live acceptance case asked for a berth number that sat on a scanned second sheet. The sheet was
retrieved, authorized, ranked by its image and selected, then reached the text reader as an **empty block with a
citation token**. The reader declined, and the case "passed" because it expected that.

**Attempt 1: hand the request to the vision reader** (`5d3d1ca` against `637219e`; 11 cases per arm; 72 calls).

- Delivery checks passed 11 of 11 in both arms. Correct answers: 7 → 6 of 11 (0 gains, 1 regression).
- The page arrived byte for byte, and none of the four pictured facts appeared in an answer. Whether the model
  looked at the image cannot be observed. Its way of declining was not recognised as a refusal.
- Confounds: image and reader changed together; no irrelevant-image control; the prompt did not ask it to look.

**Attempt 2: give the text reader the image** (`0cbec21`; 20 paired cases; frozen rules; retrieval by stand-ins, so
it tests reader and gateway, not retrieval).

- Positive control first: both readers read a pictured fact on 4 of 4 synthetic cards.

![Image-only answers gained and correct refusals lost when the image was attached](article/figures/same_reader_tradeoff.svg)

| Cases | Image withheld | Image attached |
|---|---:|---:|
| Answered only by the image | 0 of 10 | 8 of 10 |
| Answered by the text | 5 of 5 | 5 of 5 |
| Unanswerable, rightly declined | 5 of 5 | 1 of 5 |

- All four invented answers passed citation checks. Read more generously or more strictly than the frozen scoring,
  the change still adds 4 to 6 unsupported answers. Serving with image input also cut the server's key-value
  cache from 12.14 to 7.67 GiB.

**Decision: omit, and say so.** The page leaves the prompt and the citation list, is counted, and is marked when
evidence is returned. In the withheld arm 19 of 20 cases withheld one page and no answer cited it.

- **Uncertainty:** synthetic, one run each, one prompt. A prompt that says what to do when the image does not help
  was not tried.
- **Evidence:** C-HAND-1, C-HAND-2, C-M44-1, C-M44-2; [hand-off record](acceptance/HANDOFF_LIVE_RESULT.md),
  [same-reader record](acceptance/M44_SAME_READER_IMAGE.md).

## Q8. Does caching reranker results pay?

- **Setup:** historical; eight DocVQA cases repeated on shared GPUs, concurrency 1 and 4.
- **For:** physical reranker calls 36 → 19 (−47.22%).
- **Against:** P95 at concurrency 4 moved 1.35%; the median halved but was bimodal; concurrent identical misses
  raced in a later interleaved run.
- **Decision:** off by default.
- **Evidence:** C-CACHE-1.

## Q9. Does the released system work end to end?

- **Setup:** fixed protocols of 17 synthetic cases (stored pages, attached media, authorization and limit
  refusals), real models behind a recording proxy with hard call ceilings.

| Run | Code | Delivery gates | Model checks | Model calls |
|---|---|---|---|---:|
| Protocol v3 | `5d3d1ca` | 17 of 17 cases passed | | 25 |
| Protocol v4, run 1 | `54f133e` | 17 of 17 | **16 of 17** | 25 |
| Protocol v4, run 2 | `54f133e` | 17 of 17 | 17 of 17 | 25 |
| Protocol v4, released code | `a9b586b` | 17 of 17 | 17 of 17 | 25 |

- **The failure** (v4, run 1): on a question whose other half lay outside the request's own `filters`, the reader answered the
  half it had instead of declining. The excluded value was never sent. The cause is unknown.
- **Caveat on v3:** the case in Q7 passed because a defective abstention was what it expected.
- **Uncertainty:** functional checks on invented content, each run once; not accuracy, latency or load. The typed
  JSON default was not run.
- **Evidence:** C-ACC-1, C-ACC-2, C-REQ-1; [v4 record](acceptance/ACCEPTANCE_V4_RESULT.md).

## Q10. Does the page tell the user what happened?

- **First live run** (`a39d043`, headless browser, made-up files): the expected answer or refusal in 7 of 7
  workflows, 17 calls, none retried. **The page did not show that one retrieved page had been withheld** from the
  reader, although the API reply said so.
- **Correction:** the page now names a withheld item and lists it apart with its reason, and says when the reader
  declined; attached-file replies no longer carry temporary server paths. 10 of 13 new tests fail on the earlier
  code and all 13 pass.
- **Second live run** (`a9b586b`): 7 of 7, with the withheld page named.
- **Uncertainty:** whether people notice is untested; the count on a declined answer was checked offline only;
  [page defects remain open](release/KNOWN_LIMITATIONS.md#open-prototype-page).
- **Evidence:** C-DEMO-1, C-UI-1, C-REQ-1; [page record](acceptance/DEMONSTRATION_UI_RESULT.md).

## Q11. Can someone else reproduce the CPU results?

- **Setup:** a fresh export and a new Python 3.12 environment from the lock file, no model servers; and GitHub
  Actions on the published repository.
- **Results:** 2,495 tests passed, 69 skipped, 122 deselected, in forward and reverse file order; 34
  acceptance-tooling tests; the boundary check on 13 paths; a rehearsal of the acceptance run with stand-in models,
  17 of 17.
- **Limits:** excluded tests need unpublished data, services or a GPU
  ([listed with reasons](../tests/release_suite_excluded.tsv)); one guard test can fail on a busy machine; CI runs
  no models.
- **Evidence:** C-CI-1, C-TEST-1; [clean-room record](../CLEAN_ROOM_VERIFICATION.md).

## Q12. Does the caller learn that evidence arrived only in part?

- **Problem found after the released code:** a page whose text layer held only `2` or `Page 2` reached a text reader
  as that text, with no record that its image stayed behind; text cut to the context budget was noted only
  internally.
- **Change:** partial and shortened delivery are recorded and counted in the response
  ([architecture](ARCHITECTURE_AND_TRADEOFFS.md#5-representation-budgets-and-omission)).
- **Evidence:** regression tests with stand-in models, which failed before the change
  (`tests/test_reader_representation.py`). Then one live run at `8038a19`: the 17-case protocol passed, its replies
  carried the partial and withheld counts fixed beforehand, the seven page workflows passed, and one page of 13,844
  characters was answered and reported as shortened (12,000 sent).
- **Not measured:** nothing here is about answer quality.

## Q13. Should OCR also read a scan that carries only its page number?

- **Today it does not:** any non-empty text layer skips OCR.
- **Tried:** also reading image pages whose layer is nearly empty (commit `77e176d`, reverted).
- **Test:** one paired live run at `8038a19` on invented pages, with the rules fixed beforehand: 10 questions
  answerable only from a scan, 5 unanswerable and 5 answerable from typed text, each with OCR off and on
  (`acceptance/ocr_eval.py`).

| | OCR off | OCR on | Required with OCR on |
|---|---|---|---|
| Scanned questions correct | 10 of 10 | 10 of 10 | at least 8 |
| Typed questions correct | 5 of 5 | 5 of 5 | no loss |
| Unanswerable, reported as declined | 2 of 5 | 2 of 5 | 5 of 5 |
| Ingestion time | 4 s | 14 s | |

- **Verdict: failed, not adopted.** The vision reader answered every scanned question from the page image, so OCR
  added nothing measured here.
- **Read after scoring, and not changing the verdict:** no reply to an unanswerable question gave a value. The ones
  not reported as declined said the information was not provided, yet were returned as answered, with citations
  marked verified.
- **Not measured:** any effect on retrieval at scale or on a text reader.
- **Earlier, different evidence:** C-OCR-1, on pages with no text layer at all.

## Not established

- Answer accuracy of the released readers on representative questions.
- End-to-end latency, throughput, or behaviour under concurrent load.
- Production security, including per-caller permissions on search.
- That any model used what it was sent.
- That image reranking or a larger image budget improves answers on the released system.
