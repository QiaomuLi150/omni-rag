# Known limitations

State as of 2026-12-25. Identifiers `U1`–`U5` are those of the
[page demonstration record](../acceptance/DEMONSTRATION_UI_RESULT.md#defects-observed).

## Changed after the first page demonstration

These are fixed in the code of this release. They are checked offline, with regression tests that fail on the earlier
code and a rehearsal of the page with stand-in models, and were then run live once on 2026-12-25 with the same seven
page workflows ([record](../acceptance/DEMONSTRATION_UI_RESULT.md#requalification-of-the-corrected-page-2026-12-25)).
The count shown for a declined answer with withheld items has not been seen live.

| ID | What was wrong | What it does now |
|---|---|---|
| U1 | The page listed a withheld item like a delivered one | Lists it apart with its reason and names it beside the answer; for a declined answer, shows the count |
| U2 | Replies to attached-file requests could carry temporary server paths | Replaces the attachment folder, and any absolute value of a media path field, with `[server_path]` |
| U3, page only | The page gave no sign that a refusal came from the reader | Says that the reader was called and declined |

## Changed after the released live runs

Checked offline and in one live run of the synthetic protocol.

- Partial delivery (text without its page image, recording or video) and shortened text are recorded and counted.
  Before, neither was reported to the caller.
- The prototype no longer asks for typed JSON answers unless `MMR_PROTOTYPE_TYPED_READER_CONTRACT=1`.

## Open: answers and retrieval

- **An image-only page is not read on a text question.** It is left out of the prompt, cannot be cited and is counted.
  Two ways of handing it to a reader were tried live and rejected
  ([hand-off](../acceptance/HANDOFF_LIVE_RESULT.md), [same reader](../acceptance/M44_SAME_READER_IMAGE.md)).
- **A reader's refusal is labelled `RETRIEVAL_INSUFFICIENT` in the API**, with a candidate count of zero. The same code
  is used when no reader is called (part of U3).
- **A declined answer gives only the number of withheld items**, not which ones.
- **A reply that says the information is not there can be returned as answered**, with citations marked verified. In
  one paired live run on synthetic pages, three of five unanswerable questions came back this way in each arm. Do not
  read `ANSWERED` or `VERIFIED` as a sign that the question was answered.
- **A scan whose text layer holds only its page number is not read by OCR.** A wider rule was tried and not adopted
  ([evaluation Q13](../EVALUATION_SUMMARY.md#q13-should-ocr-also-read-a-scan-that-carries-only-its-page-number)).
- **The gateway does not make a reader decline.** In one of two 17-case runs the reader answered half of a question
  whose other half the request had filtered out. The cause of the different behaviour is unknown
  ([v4 record](../acceptance/ACCEPTANCE_V4_RESULT.md)).
- **A citation check shows that the cited item was given to the reader, not that it supports the sentence.**
- **Refusals are recognised by their wording**, and some are missed: a declining reply that cites a page can be
  reported as an answer.
- **One image per reader request** by default.

## Open: prototype page

- U4: "No compatible text corpus is indexed yet" is shown when a compatible corpus exists and its checkbox, which is
  enabled, is not ticked.
- U5: an answer is rendered as Markdown, so one that begins "7319." becomes a list marker.
- The outcome label is cut off (`ANSWERED_…`), as the screenshots of both live page runs show.
- For audio and video questions the page says that the reply does not record what the reader was given: those
  routes keep no delivery record.
- The opt-in typed-JSON answer setting has never been run live.
- Pages of an uploaded PDF are read only if `MMR_MEDIA_ROOTS` covers `data/corpora/`.

## Open: security and operations

- No per-caller permissions on `/v1/search`: an accepted key can search every indexed corpus, and `filters` are chosen
  by the caller.
- A page image outside `MMR_MEDIA_ROOTS` can drop out before ranking without the response saying so.
- The older agent loop in `src/agent/` is not on any API request path. Its search helpers send candidates to the
  reranker without the media-folder check, so code that calls them directly bypasses it.
- Path scrubbing works by pattern: `/mnt`, `/home`, the media roots, the attachment folder and absolute values of media
  path fields. An absolute path of another kind inside free text passes.
- Files can change between the authorization check and the model server's read.
- No per-caller rate limit. Vision-reader calls are counted but not capped by `MMR_MINICPM_REQUEST_CALL_BUDGET`.
- Unknown request fields are ignored without an error.
- A new install has no usable default corpus.
- A registry edited by hand to mark a corpus `text_and_visual_documents` lets its picture and audio routes search the
  default collections as well. The ingestion tool and the prototype never write that value.
- What a model server does with what it is sent is not observable from the gateway.
- Single-turn: no conversation memory and no agentic loop on the request path.

## Not measured or not run

- No quality, latency or load measurement of the current readers. Every benchmark figure belongs to an earlier reader.
- The live results are small synthetic cases, mostly run once.
- GitHub Actions runs the CPU tests only: no model is served there, and the rehearsal is not part of the workflow.
- The repository's model-serving profiles have not all been launched as written; see
  [REFERENCE_READER.md](REFERENCE_READER.md).
- `/v1/omni/ask` and the lecture service are not covered by live acceptance.
- The portable test suite leaves out tests that need data, services or a GPU
  ([list with reasons](../../tests/release_suite_excluded.tsv)). Five research-harness tests among them need an index
  file that is not published.
- One test of that suite can fail on a busy machine, because of how the test guard treats ports
  ([details](TEST_SUITES.md)).
- No formal independent review, security audit or certification of the code, the results or the documents.
