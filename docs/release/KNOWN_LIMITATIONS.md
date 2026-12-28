# Known limitations

State as of 2026-12-27. This is a research prototype: it did not pass its qualification
([verdict](../EVALUATION_SUMMARY.md#verdict-first)). Identifiers `U1`–`U5` are those of the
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

## Changed since the released live runs

Fixed with regression tests that fail on the earlier code. Later builds that hold these changes ran with real models in
the dataset, regression, held-back and performance runs; those runs did not check each item here one by one.

- On the audio and video routes a reply could cite a recording or video that had not been sent. One file is sent,
  only what is in it (or has text in the prompt) can be cited, and the rest is recorded as withheld.
- A question over indexed video was answered from frames spread over the whole source file. The retrieved time spans
  of one video are now cut out and sent.
- A request with an attachment could leave a named corpus unsearched without saying so. It is now searched, refused
  with a reason, or followed by a warning that nothing from it reached the reader.
- Audio and video citations lost the file name, and audio citations the time span.

## Open: answers and retrieval

- **Speech in indexed audio and video** is searchable only in collections built with transcripts, through passages
  recognised by `MiniCPM-o` at ingestion. A collection built earlier has none and is searched by sound or picture
  until it is rebuilt. Recognition and answers from it were run with the real models in the dataset and later runs;
  the recognition accuracy was not scored.
  - A passage carries the words and their time, not the voice, tone or speaker.
  - A span that cannot be recognised, or lies beyond the per-file request limit, is missing. The collection records
    the file and queries say so, but not which part of it is missing.
  - On an audio corpus the recording sent is the one the most relevant passage came from. "Relevant" is a reranker
    score of at least 0.4, chosen from the passage scores of a few live runs over a handful of short recordings:
    unrelated speech reached 0.36 and the lowest answering passage scored 0.45. A relevant passage scored lower is
    ranked behind every sound and picture candidate. The threshold has not been evaluated on a separate set.
  - On a video corpus the video shown is the one the most relevant passage was spoken in, even if another video
    ranked higher. A question about another video's picture can be steered away by a passage scored just over 0.4.
  - A refusal is recognised by how the answer opens. A refusal worded in another way is reported as an answer.
  - The voice detector can take a non-speech sound for speech, and the recogniser then invents a word (a 120 Hz
    hum became "And"). Its probability does not separate the two cases (a generated hum reaches 0.80, a real short
    utterance only 0.58), so nothing is filtered by it.
  - A video excerpt is frames only. What was said reaches the reader as passage text.
- **A file named in the question is not considered.** The recording or video played is the one the ranking or the
  leading speech passage points to; on held-back cases the named recording was played in 3 of 10.
- **A long spoken passage is only partly played.** One 8 s window is sent; median coverage of the reference span was
  0.33 on held-back cases.
- **Questions that need several kinds of source are weak:** 3 of 25 correct and supported on held-back cases.
- **Pictures that are sent may be the wrong ones:** of 15 held-back image questions, all supporting images were sent
  in 5 and only irrelevant ones in 5.
- **A request that combines corpora** (`multi_modal_plan`) takes one text corpus and one image, audio or video
  corpus, needs `require_all_modalities: false` because separate corpora share no source, and does not search their
  speech passages.
- **Audio and video have no relevance floor.** The best match is read even when nothing in the collection fits.
- **One recording or one video per question**, and video without sound, as sampled frames.
- **A video citation is as wide as what was shown.** When the retrieved segments cover a short video, the citation
  is the whole video and does not locate an event in it.
- **Command-line audio and video corpora** are served by the released gateway, not by the prototype API, which
  reads its own registry. Derived files of a version that `--replace` retires are not deleted. A build has been
  checked with 200 generated files and stand-in models only; its time and disk use with real models are not
  measured.
- **An attached image or video does not bring a collection's pictures or video to the reader.** The collection may be
  searched, and the response warns that nothing from it was used.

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
  ([evaluation Q9](../EVALUATION_SUMMARY.md#q9-should-ocr-also-read-a-scan-that-carries-only-its-page-number)).
- **The gateway does not make a reader decline.** In one of two 17-case runs the reader answered half of a question
  whose other half the request had filtered out. The cause of the different behaviour is unknown
  ([v4 record](../acceptance/ACCEPTANCE_V4_RESULT.md)).
- **A citation check shows that the cited item was given to the reader, not that it supports the sentence.**
- **Refusals are recognised by their wording**, and some are missed: a declining reply that cites a page can be
  reported as an answer. A true negative finding such as "the document does not mention X" can instead be treated as a
  refusal, and then carries no citation.
- **A content guess is still possible.** The check for spoken words on silent audio is narrow; no other kind of
  invented answer is detected.
- **Attaching audio and video together** is refused with a message that wrongly says the inference budget was reached.
- **A reply can be cut at the model's length limit** (`ANSWER_INCOMPLETE`).
- **One image per reader request** by default.
- **A video citation can name the wrong window.** Several retrieved windows of one video are sent as one clip, and
  the model cannot tell which frames belong to which label. In a demonstration, twice, the answer was right and
  cited a window that did not show it; the citation check cannot see this.
- **The reranker does not repeat exactly.** Without its cache (off by default) the same question can get different
  evidence on another run.
- **A refused audio-with-video request still reports one model call** in its telemetry, although no request reaches a
  model server.
- **Route names are historical:** with `GENERATION_VISION_URL` set, a `QWEN_IMAGE` request is answered by the vision
  model.

- **The outcome class is read from codes, not from the answer's meaning.** A partial answer that opens like a refusal
  is classed `MODEL_ABSTAINED`; an unsupported or wrong answer that cites a delivered item is classed `ANSWERED`.
- **The main page (`ui/app.py`) does not list `degradations`.** It shows a dependency failure as a failure.

## Open: prototype page

- U5: an answer is rendered as Markdown, so one that begins "7319." becomes a list marker.
- A long outcome label is cut off (`ANSWERED_…`), as the screenshots of both live page runs show; the gateway outcome
  is now also written below it.
- The opt-in typed-JSON answer setting has never been run live.
- Pages of an uploaded PDF are read only if `MMR_MEDIA_ROOTS` covers `data/corpora/`.

## Open: security and operations

- Without `MMR_PRINCIPALS_FILE`, an accepted key can search every indexed corpus and `filters` are chosen by the
  caller. With it ([operations](PILOT_OPERATIONS.md#corpus-permissions)), permission is per whole corpus: there is no
  finer rule, no per-caller rate or storage limit, and it has been checked offline only. The operator trace endpoint,
  with its own key, shows requests of all callers. It is not a basis for untrusted or enterprise multi-tenant use.
- Text in retrieved evidence that imitates the prompt's block tags is altered and the prompt says not to follow
  instructions inside evidence. This stops text from leaving its block; it does not stop a model from obeying it.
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

## Open: capacity

- **GPU memory is the operating limit.** In the performance run the reranker and media servers reached 34 to 35 GiB
  each, free memory fell to 0.4 GiB on their shared card, and the media server was restarted 10 times.
- **A free-memory floor smaller than the largest allocation does not protect a request:** a document page needed about
  6.5 GiB and failed with 6.3 to 7.4 GiB free.
- **No concurrency level is validated.** Eight at once was not measured.

## Not measured or not run

- Answer quality of this build on public datasets, and answer quality judged by people.
- Capacity, scaling without other load, or an availability level.
- The demonstration has been run once with real models, by script and through the page. That is one run of invented
  content, not a test of the page under use.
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
