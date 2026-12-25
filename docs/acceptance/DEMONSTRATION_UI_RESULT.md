# The publication commit driven through its own page (2026-12-24)

**Synthetic functional acceptance, run once, with the owner's approval.** It shows that these seven workflows work
through the page on made-up files. It is not a measure of accuracy, latency, load or reliability.

## What ran

- Commit `a39d043` of this repository. `src/`, `api/`, `ui/` and `config/` have no difference from commit `54f133e`,
  which passed [live acceptance](ACCEPTANCE_V4_RESULT.md). The checkout had no modified tracked file, the API and
  Streamlit processes ran from it, and `api` and `src` were imported from it.
- The Streamlit page in a headless Chromium browser: files uploaded in the ingest tab, questions asked in the question
  tab. The browser driver and the demonstration files are not part of this repository.
- The cases, the files and the ceiling of 17 model calls were fixed before the run. The driver was then changed so
  that every step goes through the page; cases, files and ceiling did not change.

## Settings

As in the [quickstart](../PROTOTYPE_QUICKSTART.md): `MMR_MEDIA_ROOTS` on the checkout's `data/corpora`, and
`MMR_PROTOTYPE_TYPED_READER_CONTRACT=0`. **The code's default, typed-JSON answers (variable unset), was not
exercised.**

Differences from the documented profile:

- The text reader was a shared `Qwen3.8-27B` server (revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0`) with image
  input enabled, not a text-only server on port 8003.
- The `MiniCPM-o 4.5` server (revision `503e754207c94da6bb26850b4469f367c9ea3582`) was started from the development
  folder, not from this checkout.
- Every model call went through the recording proxy, with a ceiling per service. Retries were off and one request ran
  at a time.
- The restricted operator trace was switched on, to read the count of withheld items. The quickstart does not
  configure it.

Embedding was `Qwen3-VL-Embedding-2B` (`9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda`), reranking
`Qwen3-VL-Reranker-2B` (`4bd860ac4f15ad1897a214615cccc700f8f71818`), in a disposable Qdrant.

## Results

| Step | Done in the page | Shown by the page | Outcome, route | Model calls |
|---|---|---|---|---|
| Build | Upload a handbook (text passages) and a PDF of scanned notices (visual pages) | 5 items (4 text, 1 table); 2 items | accepted | 2 embedding |
| 1 | What is the visitor code word for the current season? | "The visitor code word for the current season is HERONGATE [… station_handbook.md#e.s2]." | `ANSWERED_SUPPORTED`, `QWEN_TEXT` | embedding, reranker, text reader |
| 2 | What is the loading dock code on the scanned notice? | "The loading dock code on the scanned notice is 7319 [… station_notices.pdf#p1]." | `ANSWERED_SUPPORTED`, `QWEN_IMAGE` | embedding, reranker, vision reader |
| 3 | How many filter papers are in stock, and on which shelf? | "There are 85 filter papers in stock on shelf C1 [… station_handbook.md#e.t1]" | `ANSWERED_SUPPORTED`, `QWEN_TEXT` | embedding, reranker, text reader |
| 4 | What is the duty officer's telephone number? | "Unable to answer request: The evidence is insufficient to determine the duty officer's telephone number." No citation. | `ABSTAINED_NO_EVIDENCE`, `QWEN_TEXT` | embedding, reranker, text reader |
| 5 | Attach a picture: what code word is written in it? | "The code word written in the image is "MARIGOLD". [user_image]" | `ANSWERED_SUPPORTED`, `QWEN_IMAGE` | vision reader |
| 6 | Attach a sound: how many separate beeps are there? | "There are three separate beeps in this recording. [user_audio]" | `ANSWERED_SUPPORTED`, `MINICPM_AUDIO` | MiniCPM-o audio |
| 7 | Attach a clip: what colour comes first, and after the change? | "The screen first fills with red, then changes to blue. [user_video]" | `ANSWERED_SUPPORTED`, `MINICPM_AV` | MiniCPM-o video |

17 model calls in all (6 embedding, 4 reranker, 3 text reader, 2 vision reader, 2 MiniCPM-o audio and video), all
HTTP 200, none retried. Every citation named an item that had been given to the reader.

## Step 2: the withheld page

The reader takes one image per request. Both pages reached the reranker as images; page 1 went to the vision reader
and page 2 did not.

- The API reply says so: `evidence[1].metadata.reader_delivery` is `{"status": "WITHHELD", "reason":
  "IMAGE_BUDGET_EXHAUSTED"}` and `telemetry.reader_withheld_count` is 1.
- **The page does not.** It lists page 1 and page 2 under retrieved evidence in the same way.
- The operator trace panel shows a count of 1 and does not name the page.

The expectation of correct withholding information is therefore met by the API and not by the page.

## Defects observed

The application code was frozen, so none of these is fixed.

| ID | Severity | Defect | To reproduce | Proposed correction |
|---|---|---|---|---|
| U1 | Medium | The page does not mark a withheld item | Step 2 | Warn when `telemetry.reader_withheld_count` is above zero, and mark items that carry `metadata.reader_delivery` |
| U2 | Low | Replies to attached-file requests contain temporary server file paths (`evidence[].image_path` and the path fields in `evidence[].metadata`). The files are deleted after the request. The path scrubber covers `/mnt`, `/home` and `MMR_MEDIA_ROOTS`, not the system temporary folder | Steps 5 to 7: read the reply | Scrub the temporary folder too, or leave path fields out of public evidence |
| U3 | Low | A reader's own refusal is reported as `RETRIEVAL_INSUFFICIENT` with a candidate count of zero, although evidence was retrieved and a reader was called | Step 4 | Give it its own reason (`SAFE_ABSTENTION` exists) and keep the retrieval counts |
| U4 | Low | "No compatible text corpus is indexed yet" is shown when a compatible corpus exists and its checkbox is not ticked | Steps 5 to 7 | Show the message only when there is no compatible corpus |
| U5 | Low | An answer is rendered as Markdown, so one that begins "7319." becomes a list marker. Seen in a rehearsal with stand-in models, not in this run | A reader reply that begins with a number and a full stop | Render answers as plain text |

## Corrections and later changes (2026-12-25)

The sections above are left as recorded. They describe the run of `a39d043`.

- **U2 wording.** The replies saved by this run held `[server_path]`, not temporary paths: the gateway's temporary
  folder was under a path the scrubber already covers. A literal temporary path appears when that folder is elsewhere,
  as with the default `/tmp`. It was seen in rehearsals with stand-in models and is reproduced by the regression tests.
  "Steps 5 to 7: read the reply" does not show it in this run's files.
- **Changed since.** U1, U2 and the page half of U3 were fixed after this run
  ([current list](../release/KNOWN_LIMITATIONS.md)). The fixes are checked offline only. U4 and U5 are unchanged.
- **Also visible:** the outcome label is cut off in the screenshots.

## Requalification of the corrected page (2026-12-25)

**Passed, run once, with the owner's approval.** The same seven workflows, files and questions on the corrected code:
the expected answer or refusal in 7 of 7, with 17 model calls, all status 200, none retried. Synthetic functional
acceptance only. The fixes that the section above calls checked offline only have now been run
live once.

### What ran

- Public commit `a9b586b9b69b198a4dee7994eb994a7d1f9e0201`. The checkout had no modified tracked file, and the API and
  Streamlit processes ran from it. The 17-case protocol passed on the same commit just before
  ([record](ACCEPTANCE_V4_RESULT.md#requalification-on-the-corrected-commit-2026-12-25)).
- Settings and model servers as above, including `MMR_PROTOTYPE_TYPED_READER_CONTRACT=0`. The plan's two cases for
  the default typed-JSON setting were not run.
- The gateway's temporary folder was under `/tmp`, which the earlier code did not scrub, so the correction for U2 was
  exercised.
- One difference: the free-memory check on the `MiniCPM-o` server was lowered from 8 to 7 GiB on the owner's
  instruction, because 7.57 GiB was free. No memory error occurred.

### What the page showed

| Step | Outcome | Shown by the page |
|---|---|---|
| 1 Text question | HERONGATE, cited | five items under "Sent to the reader", none withheld |
| 2 Scanned notice | 7319, cites page 1 | **names page 2 beside the answer as not given to the reader, with `IMAGE_BUDGET_EXHAUSTED`, and lists it apart from page 1** |
| 3 Table question | 85, shelf C1, cited | its items under "Sent to the reader", none withheld |
| 4 Telephone number | declined, no citation | **says the reader was called and declined** |
| 5 to 7 Attached picture, sound, clip | MARIGOLD; three beeps; red, then blue; each cites the attachment | path fields of the replies read `[server_path]` |

Checks fixed before the run and made afterwards on the saved records, with no further call: the reason code in the
reply of step 2 appears as written beside the answer and in the withheld list; steps 5 to 7 cite `user_image`,
`user_audio` and `user_video`; no temporary folder appears in any saved reply or page text; and each step called the
same services the same number of times, with the same media, as in the first demonstration, so the corrections add no
model request.

### What it does not show

- That answers improved: the same made-up cases gave the expected answers before.
- That a person using the page notices the warning.
- The count the page shows when a declined answer had withheld items: no case has both.
- U4 still appears on steps 5 to 7. U5 and the cut-off outcome label are unchanged. For the sound and the clip the
  page says that the reply does not record what the reader was given, because those routes keep no delivery record.

Sanitized record of the model calls:
[traces/page_requalification_model_calls.jsonl](traces/page_requalification_model_calls.jsonl). Screenshots and
replies, outside git: `Omni-RAG-acceptance-runs/requalification_20261225/demo/`.
