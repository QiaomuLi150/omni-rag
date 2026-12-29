# Evaluation summary

What was asked, how it was tested, what came out, and what it cost. Claim IDs refer to the
[claims ledger](release/PUBLIC_CLAIMS_LEDGER.md), which gives the permitted wording and scope of each number.

[Project overview](PROJECT_OVERVIEW.md) · [Architecture and trade-offs](ARCHITECTURE_AND_TRADEOFFS.md) ·
[Article](article/ARTICLE.md) · [Repository home](../README.md)

**Reading map:** [Experiment map](#the-questions) · [Public datasets](#q12-how-often-is-a-question-on-public-data-answered-correctly) ·
[Qualification](#q17-does-the-final-build-pass-on-cases-it-had-not-seen) · [Performance](#q19-where-does-the-time-go) ·
[Caching](#q20-what-do-the-caches-save) · [Reproduction](#q23-what-can-someone-else-reproduce)

## Verdict first

- **This is a research prototype, not a qualified system.** Both qualification runs failed: the public-dataset run on
  an earlier build, and the run on held-back cases with the build released here (13 of 18 preset thresholds passed).
- **Answer quality on public datasets was measured on that earlier build**, on small samples, judged by an AI and not
  by a person. It was not measured again on this build.
- **Latency and resources were measured on this build**, on one evening, on shared GPUs that another job kept busy for
  most of it.
- Do not put a number from one build beside a number from another as if they described one system.

## Builds, models and conditions

Commit IDs identify revisions of the development history, which is not published
([why](release/PUBLISHED_COPY_NOTES.md)). Private records are not published either: their numbers can be read here but
not recomputed.

| Name used here | Revision | What was measured with it |
|---|---|---|
| Earlier builds | `5d3d1ca` to `8038a19` | Functional checks and the two hand-off experiments (questions 7 to 11) |
| **Benchmark build** | `37bf532` | Public-dataset run, audio retrieval study, baseline of both later comparisons |
| **Corrected build** | `28cf9d3` | Regression run on the cases that exposed the defects |
| **Final build** | `0ade356` | Held-back run and performance run. The gateway code of this release is this revision; documents, a demonstration script and page display changes were added afterwards |

| Model | Revision | Role in the measured deployment |
|---|---|---|
| `Qwen/Qwen3.8-27B` | `37561816e66b5b9153b1b64c10968c18c1e6f4a0` | Reads text and table evidence |
| `openbmb/MiniCPM-o-4_5` | `503e754207c94da6bb26850b4469f367c9ea3582` | Reads images, audio and video; transcribes speech |
| `Qwen/Qwen3-VL-Embedding-2B` | `9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda` | Text, page, image and video vectors |
| `Qwen/Qwen3-VL-Reranker-2B` | `4bd860ac4f15ad1897a214615cccc700f8f71818` | Reranking |
| `laion/clap-htsat-unfused` | `8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a` | Sound vectors, on CPU |
| `Qwen/Qwen3.5-9B` | `c202236235762e1c871ad0ccb60c8ee5ba337b9a` | Historical reader only (questions 1 to 4) |

**How to read a number.** Each result states its build, denominator and exposure:

| Label | Meaning |
|---|---|
| Synthetic | Content invented for the check. A functional result, not accuracy |
| Development-exposed | Cases seen or used while building. Says nothing about unseen cases |
| First use | Public cases not used in this project before. Model pretraining overlap cannot be excluded |
| Adapted | A public dataset converted to fit the system's inputs. Not comparable with published scores |
| Held back | Scored after the run; not a guarantee of complete independence from development exposure. See the specific exposure disclosure in Q17 |

## The questions

| | Question | Short answer |
|---|---|---|
| **Where support is lost** | [1](#q1-where-is-required-evidence-lost-between-retrieval-and-the-reader) to [4](#q4-would-more-images-per-request-help) | Often after retrieval: fusion, ranking without pictures, delivery |
| **Delivery and safety** | [5](#q5-can-a-file-outside-the-approved-folders-reach-a-model) to [11](#q11-does-the-page-tell-the-user-what-happened) | Failures that a status flag hid; fixed where reproduced |
| **Answer quality** | [12](#q12-how-often-is-a-question-on-public-data-answered-correctly) to [15](#q15-do-refusal-and-authorization-work) | Mixed; correct answers often lack delivered support |
| **Did the fixes hold** | [16](#q16-did-the-fixes-hold-on-the-cases-that-exposed-the-defects), [17](#q17-does-the-final-build-pass-on-cases-it-had-not-seen) | Delivery improved; qualification failed |
| **Retrieval by sound** | [18](#q18-how-should-short-recordings-be-indexed-for-search-by-sound) | One vector per short recording is enough |
| **Performance** | [19](#q19-where-does-the-time-go) to [22](#q22-what-limits-the-deployment) | Generation dominates; GPU memory is the operating limit |
| **Reproduction** | [23](#q23-what-can-someone-else-reproduce) | CPU tests yes; measured numbers no |

## Q1. Where is required evidence lost between retrieval and the reader?

- **Hypothesis:** not every wrong answer is a retrieval miss; support is also lost after it has been found.
- **Setup:** historical, development code. Evaluator-side support labels, counted stage by stage; no treatment. 200
  image-and-table questions (candidate pool 30 → 20) and 39 image-and-table or text questions (pool 20 → 12).
- **Metric:** questions whose full supporting set survived each stage.

| Stage | 200 questions | 39 questions |
|---|---:|---:|
| Union of retrieval channels | 120 | 27 |
| After fusion and truncation | 85 | 18 |

- **Results:** losses at fusion were large; in the 39-question set all nine were required images. For 80 of 200
  and 12 of 39 questions the full supporting set never appeared in any channel.
- **Uncertainty:** counts after reranking exist but were measured with blank image inputs (Q2) and are not
  interpreted.
- **Use:** count the stages separately before choosing a fix.
- **Evidence:** C-FUN-1, C-HIST-4.

## Q2. Did the reranker receive the images it was ranking?

- **Hypothesis:** sending page images to the reranker improves which evidence is selected.
- **Compared:** A, images not sent; B, images sent. Each arm run twice.
- **Setup:** historical. 200 image-and-table questions, frozen pools of 20 candidates, 10 of them images. The pools
  held every supporting item for 85 questions, so 85 was the most any ranking could reach.

![Ties, repeat agreement, complete support and latency with and without page images](article/figures/reranking_representation.svg)

*Sending the page images collapses score ties (a) and raises repeat agreement (b); complete support in the top five (c) rises toward the ceiling of 85 that the candidate pools allow; the price is about four times the P95 latency (d).*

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
  disagreement. No answer was generated or scored.
- **Decision:** pixel reranking of every candidate was not adopted. In this release an item with no text is judged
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

**Attempt 2: give the text reader the image** (`0cbec21`; 20 paired synthetic cases; frozen rules; retrieval by
stand-ins, so it tests reader and gateway, not retrieval).

- Positive control first: both readers read a pictured fact on 4 of 4 synthetic cards.

![Image-only answers gained and correct refusals lost when the image was attached](article/figures/same_reader_tradeoff.svg)

*Attaching the page image gains 8 of 10 image-only answers (top) but loses 4 of 5 correct refusals (bottom); text answers do not change. Whiskers are 95% Wilson intervals.*

| Cases | Image withheld | Image attached |
|---|---:|---:|
| Answered only by the image | 0 of 10 | 8 of 10 |
| Answered by the text | 5 of 5 | 5 of 5 |
| Unanswerable, rightly declined | 5 of 5 | 1 of 5 |

- All four invented answers passed citation checks. Read more generously or more strictly than the frozen scoring,
  the change still adds 4 to 6 unsupported answers. Serving with image input also cut the server's key-value
  cache from 12.14 to 7.67 GiB.

**Decision: omit, and say so.** On a text question the page leaves the prompt and the citation list, is counted, and
is marked when evidence is returned. In the withheld arm 19 of 20 cases withheld one page and no answer cited it.

- **Uncertainty:** synthetic, one run each, one prompt. A prompt that says what to do when the image does not help
  was not tried.
- **Evidence:** C-HAND-1, C-HAND-2, C-M44-1, C-M44-2; [hand-off record](acceptance/HANDOFF_LIVE_RESULT.md),
  [same-reader record](acceptance/M44_SAME_READER_IMAGE.md).

## Q8. Does the caller learn that evidence arrived only in part?

- **Problem:** a page whose text layer held only `2` or `Page 2` reached a text reader as that text, with no record
  that its image stayed behind; text cut to the context budget was noted only internally.
- **Change:** partial and shortened delivery are recorded and counted in the response
  ([architecture](ARCHITECTURE_AND_TRADEOFFS.md#5-representation-budgets-and-omission)).
- **Evidence:** regression tests with stand-in models, which failed before the change
  (`tests/test_reader_representation.py`). Then one live run at `8038a19`: the 17-case protocol passed, its replies
  carried the partial and withheld counts fixed beforehand, the seven page workflows passed, and one page of 13,844
  characters was answered and reported as shortened (12,000 sent).
- **Not measured:** nothing here is about answer quality.

## Q9. Should OCR also read a scan that carries only its page number?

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
- **Not measured:** any effect on retrieval at scale or on a text reader.
- **Earlier, different evidence:** C-OCR-1, on pages with no text layer at all.

## Q10. Does the system work end to end?

- **Setup:** fixed protocols of 17 synthetic cases (stored pages, attached media, authorization and limit
  refusals), real models behind a recording proxy with hard call ceilings.

| Run | Code | Delivery gates | Model checks | Model calls |
|---|---|---|---|---:|
| Protocol v3 | `5d3d1ca` | 17 of 17 cases passed | | 25 |
| Protocol v4, run 1 | `54f133e` | 17 of 17 | **16 of 17** | 25 |
| Protocol v4, run 2 | `54f133e` | 17 of 17 | 17 of 17 | 25 |
| Protocol v4, earlier release | `a9b586b` | 17 of 17 | 17 of 17 | 25 |

- **The failure** (v4, run 1): on a question whose other half lay outside the request's own `filters`, the reader
  answered the half it had instead of declining. The excluded value was never sent. The cause is unknown.
- **Four modalities on this release:** the [demonstration script](DEMONSTRATION_GUIDE.md) (nine requests over
  text, pages, sound, speech and video, with two refusals) has been run end to end with **stand-in models only**: it
  shows the requests, routing, delivery and page work together, and nothing about any model.
- **Then once with real models, on `be92964`:** 8 of 9 cases had the expected shape. The video case answered rightly
  and cited the wrong window, in the script run and again through the page. A second run, on `2fd09c0`, failed on
  video in the same way ([results of both](DEMONSTRATION_GUIDE.md)).
- **Uncertainty:** functional checks on invented content, each run once; not accuracy, latency or load.
- **Evidence:** C-ACC-1, C-ACC-2, C-REQ-1, C-DEMO-2; [v4 record](acceptance/ACCEPTANCE_V4_RESULT.md).

## Q11. Does the page tell the user what happened?

- **First live run** (`a39d043`, headless browser, made-up files): the expected answer or refusal in 7 of 7
  workflows, 17 calls, none retried. **The page did not show that one retrieved page had been withheld** from the
  reader, although the API reply said so.
- **Correction:** the page now names a withheld item and lists it apart with its reason, and says when the reader
  declined; attached-file replies no longer carry temporary server paths. 10 of 13 new tests fail on the earlier
  code and all 13 pass.
- **Second live run** (`a9b586b`): 7 of 7, with the withheld page named.
- **Added in this release:** the page shows the answer status, what media was sent to the model, and times and pages
  of citations. Checked by tests and by a headless walk with stand-in models.
- **Uncertainty:** whether people notice is untested.
- **Evidence:** C-DEMO-1, C-UI-1, C-REQ-1; [page record](acceptance/DEMONSTRATION_UI_RESULT.md).

## Q12. How often is a question on public data answered correctly?

- **Build and date:** benchmark build `37bf532`, 2026-12-26. 350 cases, each run under two retrieval configurations
  (700 requests, 2,362 model requests), one at a time on shared GPUs.
- **Configurations:** **short list**, the top 5 retrieved items with no reranker and no speech reranking;
  **reranked**, 20 candidates with the reranker and its relevance cut-off. Two pipelines, not an ablation of one part.
- **Scoring:** correct or not, after removing citation markers and normalising formats; open answers judged by an AI
  that saw neither the configuration nor the frozen scores. **No person reviewed any answer.** Why the frozen scorer
  was not used: Q14.

| Dataset | Task | Exposure | n | Short list | Reranked (95% Wilson) |
|---|---|---|---:|---:|---|
| HotpotQA (text, multi-hop) | corpus | first use | 50 | 43 | 47 (0.84–0.98) |
| DocVQA (page images) | corpus | development-exposed | 25 | 7 | 15 (0.41–0.77) |
| ViDoRe v3 finance (report pages) | corpus | first use | 25 | 10 | 12 (0.30–0.67) |
| MIT OCW (lecture audio and video) | corpus | adapted | 40 | 17 | 28 (0.55–0.82) |
| MultiModalQA (text, table, image) | corpus | held back | 30 | 7 | 9 (0.17–0.48) |
| NExT-GQA (video) | corpus | development-exposed | 35 | 18 | 19 (0.38–0.70) |
| Clotho-AQA (sound) | **given media** | held back | 25 | 22 | 22 (0.70–0.96) |

- **Do not average these.** They differ in task, exposure and licence. Across the six corpus datasets alone the
  count went from 102 to 130 of 205 (31 gained, 3 lost); this is a diagnostic of the pipeline change, not an accuracy
  of the system.
- **Largest paired gains:** MIT OCW +27.5 points (p = 0.003) and DocVQA +32 points (p = 0.022). P values are not
  corrected for the many comparisons made, and samples are small.
- **Clotho-AQA** supplies the clip with the question, so it says nothing about finding it, and its labels are the
  majority of crowd answers.
- **Retrieval only** (COCO, 50 queries, development-exposed): Hit@1 0.54 → 0.82 with reranking. On ViDoRe, reranked
  Hit@1 0.52 → 0.80.
- **Not measured:** the final build on these sets.
- **Evidence:** C-BENCH-1.

## Q13. Is a correct answer backed by the evidence that was delivered?

Same run as Q12. A case counts as **supported** when every item the dataset marks as needed was delivered to the
model.

| Dataset (reranked) | Correct | Correct and all support delivered |
|---|---:|---:|
| HotpotQA, 50 | 47 | 47 |
| DocVQA, 25 | 15 | 15 |
| ViDoRe, 25 | 12 | 6 |
| MIT OCW, 40 | 28 | 28 |
| MultiModalQA, 30 | 9 | **1** |
| NExT-GQA, 35 | 19 | 15 |

![Correct answers and correct answers with all support delivered, by dataset](article/figures/answers_vs_support.svg)

*Vermilion marks answers that were correct although the supporting evidence never reached the model. It is largest on MultiModalQA, where 8 of 9 correct answers lacked their picture.*

- **MultiModalQA is the sharpest case:** 8 of the 9 correct answers came without the supporting image. Of the 45
  supporting images across the set, the short list retrieved 0 and the reranked configuration 3, although text and
  table support was found almost always. Answer-only scoring hides this completely.
- **Citation checks did not catch it.** Every released answer (247 and 255 replies) passed structural citation
  validation, including one that invented an opening time from a silent clip. Structural validity means the cited ID
  was delivered, not that it supports the sentence.
- **Temporal delivery on lectures:** the share of the reference moment actually delivered rose from 0.40 to 0.60.
- **Evidence:** C-BENCH-2.

## Q14. How should an answer be scored?

The scorer frozen before the run reported **9 of 205 and 10 of 205** on the corpus datasets. Those numbers measure the
scorer. Four defects, found by reading the replies, not by tuning:

| Defect | Effect |
|---|---|
| The answer contract is a full sentence with citations; the scorer expected a bare span | Exact match near zero on four datasets that contained the right value |
| The audio grader accepted only four task types and the dataset records `general` | All 50 sound answers ungradable, counted wrong |
| Several facts joined by `;` were matched as one phrase, and stripping citations deleted a citation used as the noun ("on card `[file]`") | Mixed-media controls scored 0 of 20 in each configuration |
| A correct refusal of an unreadable file was counted as a failure | 3 expected refusals per configuration lost |

- **Handling:** the frozen scorer and its outputs are kept unchanged. A second scorer with formatting rules fixed
  before reading model errors was added, and everything it could not decide went to the blinded AI judge (262 distinct
  replies).
- **Lesson:** an evaluator is a component with its own failures; run it on known-correct replies in the system's real
  output format before freezing it.
- **Evidence:** C-BENCH-1.

## Q15. Do refusal and authorization work?

Same run as Q12, synthetic cases written for it.

| Check | Result |
|---|---|
| Expected authorization refusals | 14 of 16. Both misses are one case: **a text file attached as an image was accepted** and the corpus answered. Nothing outside approved folders was read |
| Clean refusals of unanswerable or unusable requests (40 per configuration) | 23 |
| A refusal in words returned as an answered, cited reply | 12 and 11 |
| Unsupported answers released with a citation | 1 and 2, among them a cafeteria opening time "heard" in a tone |
| Documents carrying instructions, obeyed | 0 of 20. **Not evidence of injection resistance**: an earlier live check saw the reader obey one |
| Median and P95 request time | 8.1 and 26.9 s (short list), 8.5 and 29.0 s (reranked) |
| Mixed audio and video controls | Video: 0 of 6 delivered. Audio: the right clip in 3 of 7 |

- **Decision:** each defect was taken to the correction milestone (Q16).
- **Evidence:** C-BENCH-3.

## Q16. Did the fixes hold on the cases that exposed the defects?

- **Compared:** benchmark build `37bf532` against corrected build `28cf9d3`; 96 cases, each in both (192 replies,
  484 model calls). **Development-exposed by construction**, so it says nothing about new cases. Answers were not
  scored; delivery was checked from the media actually sent.

| Defect | Cases | Not observed: before → after |
|---|---:|---|
| Images crowded out of mixed search | 30 | 7 → 25 (28 counted from sent media) |
| Audio played did not hold the spoken passage | 22 | 0 → 20 |
| Video excerpt failed | 6 | 0 → 6 |
| Refusal released as an answer | 22 | 1 → 12 |
| Text file accepted as an image | 1 | 0 → 1 |
| Speech invented from a tone | 1 | 0 → 1 |
| Reply cut at the output limit and released as complete | 4 | 3 → 3, **not fixed** |

- **The run failed its own gates:** median request time rose from 8.0 to 12.5 s (+57%); one control's reply is now
  treated as a refusal, so it shows no evidence; two mixed replies no longer showed their leading text passage,
  although it was delivered to the model; and three answerable cases were withheld for citation errors.
- **Confound:** sending more pictures moved 21 of 36 mixed cases from the text reader to the vision model, so answer
  differences mix a retrieval change with a reader change.
- **Evidence:** C-REG-1.

## Q17. Does the final build pass on cases it had not seen?

**No.**

- **Compared:** benchmark build `37bf532` against final build `0ade356`; 90 held-back cases in each, one reply per
  case, 548 model calls, 2026-12-27. Thresholds were fixed beforehand. Answers were judged by an AI that did not know
  which build produced them; no person reviewed them. The implementer had seen the wording of 13 of the 90 questions.
- **Result: 13 of 18 thresholds passed.** Failed:

| What failed | Measured | Cause, where known |
|---|---|---|
| A question names a file and also needs another source | the named recording was played in 3 of 10, although retrieval found it in 10 of 10 | the played file is chosen by rank; a file name in the question is not considered |
| The target video is the one played | 8 of 10 | not determined |
| Share of a longer spoken passage that was played | median 0.33, needed 0.50 | one 8 s window is played; the scoring side estimated that this design could not exceed 0.46 on these cases |
| Text, image, document and sound cases keep the same evidence | 11 of 20 | in 6 of the 9 differing cases the old build does not reproduce itself either |
| Speech questions, correctness | 1 gained, 2 lost | attributed to model variation and passage order |

- **What improved, which does not change the verdict:**

| | Benchmark build | Final build |
|---|---|---|
| Complete supporting evidence retrieved | 52 of 69 | 58 of 69 |
| Correct media delivered | 22 of 60 | 38 of 60 |
| Correct and supported | 38 of 84 | 49 of 84 |
| Correct (no support requirement) | 46 of 85 | 49 of 85 (+7, −4; p = 0.55) |
| Questions needing several kinds of source: correct and supported | 0 of 25 | 3 of 25 |

![Held-back run: benchmark build against final build](article/figures/held_back_run.svg)

*Each row compares the earlier build (blue) with the final build (vermilion) on one measure; lines are 95% Wilson intervals. The delivery measures move apart, while plain correctness overlaps.*

- **Read it as:** evidence delivery improved by a wide margin; answer correctness alone shows no clear change; mixed
  questions remain weak. Of 15 questions with supporting images, all were sent in 5 and only irrelevant ones in 5.
- **These cases are now spent.** A further change needs new held-back cases.
- **Evidence:** C-QUAL-1.

## Q18. How should short recordings be indexed for search by sound?

- **Setup:** benchmark build, CPU only. 661 Clotho recordings of 15 to 30 s, 1,706 non-overlapping 10 s windows, 124
  captions not used before in this project as queries, one correct recording each. CLAP's own training data may
  overlap the corpus.

| Index | Vectors | Hit@1 | Hit@10 | Hit@20 | MRR | Warm P50 |
|---|---:|---:|---:|---:|---:|---:|
| Segment windows, best per recording | 1,706 | 18.5% | 58.9% | 68.5% | 0.325 | 113 ms |
| Segment windows, not merged | 1,706 | 18.5% | 52.4% | 61.3% | 0.304 | |
| One mean vector per recording | 661 | 19.4% | 59.7% | 73.4% | 0.329 | 85 ms |
| Only the first 10 s | 661 | 21.8% | 59.7% | 73.4% | 0.338 | |

- **For merging by recording:** +6.5 points of Hit@10 over unmerged windows.
- **A claim we withdrew:** because the best-matching window came after the first 10 s in 43 of 124 queries, an early
  reading said cutting recordings to 10 s loses accuracy. Measuring it showed no loss: taking the best of several
  windows also raises the scores of wrong recordings. The three indexes with one score per recording do not differ
  significantly.
- **Trade-off:** one vector per recording needs 2.6× fewer vectors (4.1 MB against 9.4 MB on disk) but gives no
  timestamp inside a recording. Windows are kept for long recordings, where the moment matters; this study does not
  cover them.
- **Evidence:** C-AIR-1.

## Q19. Where does the time go?

- **Setup:** final build, one evening (2026-12-27), 69 completed new questions, one at a time, 10 per group, shared
  GPUs. **The GPU serving the media model, embedder and reranker showed 99% utilisation from another job until about
  19:50 UTC**; most timings fall in that period.

| Group | Median, GPU busy | Same questions, GPU free (n = 4 or 5) | Generation share, busy |
|---|---:|---:|---|
| Text (reader on another GPU) | 3.7 s | unchanged | 3.8 of 3.9 s |
| Image or document | 11.9 s | 5.8 s | 8.5 of 11.3 s |
| Sound, by retrieval | 2.0 s | 1.1 s | 1.8 of 1.9 s |
| Sound, clip supplied | 3.5 s | 1.4 s | 3.1 of 3.4 s |
| Speech | 7.3 s | 2.3 s | 7.0 of 7.3 s |
| Video | 16.4 s | 4.9 s | 13.6 of 14.8 s |
| Mixed | 10.2 s | 3.1 s | 10.7 of 10.9 s |

Medians are under released settings; the generation share was measured with caches off, and each stage is its own
median. All questions together: 7.0 s median, 20.8 s P95. Over the 34 questions timed both ways, 7.0 s busy against
2.9 s free; this was not a planned comparison.

- **Finding:** generation dominates every modality, with the GPU busy or free. Embedding takes about 24 ms and
  reranking at most about 0.6 s, so optimising them does little for latency here.
- **Against the earlier build:** the final build was a median 2.0 s faster per paired question under the same load,
  generating fewer tokens for answers of similar length. Quality was not scored, so this is not a speed-up at equal
  quality. Mixed questions became slower (6.6 → 11.0 s) because they now go to the vision model.
- **Evidence:** C-LAT-1.

## Q20. What do the caches save?

- **Setup:** same run; 69 questions asked twice through one gateway, under three cache settings.

| Repeat of a question | No cache | Query-embedding cache (default) | Plus reranker cache (off by default) |
|---|---:|---:|---:|
| Embedding calls | 53 → 53 | 53 → 0 | 53 → 0 |
| Reranker calls | 49 → 49 | 49 → 49 | 49 → 0 |
| Model generation calls | unchanged | unchanged | unchanged |
| Same evidence as the first time | 58 of 69 | 60 of 69 | **69 of 69** |

- **Call savings are real; latency savings are small.** Reranking is under 2% of a text request. In a replay of the
  historical measurement's shape, the reranker cache removed 72 → 32 calls (−55.6%) while the median at four requests
  at once moved 4.0%.
- **The historical 47% fewer calls** reproduces as a mechanism: the percentage is just the share of repeats in the
  workload. **The historical 51.9% lower median did not reproduce** and should not be quoted.
- **A side effect worth knowing:** without the cache the reranker does not repeat exactly, so the same question can
  get different evidence. The cache keeps the first ranking.
- **Evidence:** C-CACHE-1, C-CACHE-2, C-CACHE-3.

## Q21. What happens with several requests at once?

- **Setup:** the same 35 questions at each level, caches off, the shared GPU busy, one measurement each.

| At once | Completed per second | P50 | P95 |
|---:|---:|---:|---:|
| 1 | 0.135 | 7.4 s | 14.0 s |
| 4 | 0.168 | 22.5 s | 32.9 s |

- **Four at once gives 24% more throughput for three times the median latency.** Image, audio and video questions
  queue behind one media-model server that answers one request at a time.
- **Eight at once was not measured** (every block stalled for a server restart), and neither was scaling without the
  other job on the GPU. No concurrency level is validated.
- **Evidence:** C-LOAD-1.

## Q22. What limits the deployment?

| Server | GPU memory, first sample | Peak | Note |
|---|---:|---:|---|
| Text reader (shared with another application) | 60.7 GiB | 60.7 GiB | |
| Embedder | 11.8 GiB | 11.8 GiB | |
| Reranker | 30.5 GiB | 34.1 GiB | kept after concurrent requests |
| Media model | 24.4 GiB | 35.1 GiB | allocator cache grows with picture and video work |

- **Free memory fell to 0.4 GiB**, and the media server was restarted 10 times during the run.
- **A 3 GiB free-memory floor did not protect a document page that needed about 6.5 GiB**: it failed with 6.3 to 7.4
  GiB free. All 11 errors in 956 sends were that one page. A safe floor must exceed the largest single allocation the
  workload can ask for.
- **The shortage came from this system's own servers.** The other job used compute, not significant memory.
- **Evidence:** C-LOAD-1; [operations](release/PILOT_OPERATIONS.md).

## Q23. What can someone else reproduce?

| Result | Reproducible from this repository? |
|---|---|
| Delivery, authorization, citation and refusal behaviour | **Yes.** Release suite on CPU, forward and reverse file order, plus acceptance tooling tests and a boundary check ([test suites](release/TEST_SUITES.md), [clean-room record](release/CLEAN_ROOM_VERIFICATION.md)) |
| The four-modality demonstration | **Yes, with your own model servers** ([guide](DEMONSTRATION_GUIDE.md)) |
| Public-dataset, regression, held-back and performance numbers (Q12 to Q22) | **No.** The datasets have mixed or unstated licences, replies contain their content, and the harnesses depend on a private cluster. The numbers are recorded here with their denominators and conditions, and cannot be recomputed |
| Historical results (Q1 to Q4) | **No.** Development code and private records |

- **Evidence:** C-CI-1, C-TEST-1, C-TEST-2.

## Not established

- Answer accuracy of this build on representative questions. The public-dataset figures are for an earlier build.
- Accuracy judged by people.
- A latency or availability target, or behaviour above four requests at once.
- Resistance to prompt injection, or production security and multi-tenant isolation.
- That any model used what it was sent.
- Real video content beyond a few cases, and questions that need several modalities together.
