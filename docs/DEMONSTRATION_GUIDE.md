# Demonstration guide

One script, nine requests, media generated on your machine: [scripts/demo.py](../scripts/demo.py).
To see it without running it, open the [animation and screenshots](demo/README.md).

[Repository home](../README.md) · [Quickstart](../QUICKSTART.md) · [Architecture](ARCHITECTURE_AND_TRADEOFFS.md) ·
[Evaluation](EVALUATION_SUMMARY.md)

**What has been run.** The script and the page were first rehearsed with stand-in models. On 2026-12-28 the script ran
once against the real models on commit `be92964`, with generated files and three short recordings of the author:
**8 of 9 cases had the expected shape; video did not.**

| Case | Evidence came from | What went to the reader | Result |
|---|---|---|---|
| text | stored text corpus | two passages, text reader | 90 days; cites the right note |
| page | stored page corpus | one page image, vision model | below 4 degrees; cites page 1 |
| sound | stored audio corpus | 6 s of `alarm.wav` | "has an alarm beeping"; cites it, 0.0–6.0 s |
| speech | stored audio corpus | 6 s of `dock.wav` and two transcript passages | "six in the evening"; cites 2.4–5.2 s |
| video | stored video corpus | 16 frames from 0–10 s and 72–106 s | **"GATE CLOSED" is right; the citation is wrong** |
| text + image | attached image and stored text | the label image and passages, vision model | 90 days; cites the note |
| no evidence | stored page corpus | nothing: no model answered | `INSUFFICIENT_EVIDENCE`, nothing cited |
| invalid attachment | attachment only | nothing | `REQUEST_FAILED` before any model call |
| unsupported | attachments only | nothing reached a model | `REQUEST_FAILED`, nothing cited |

- **The video citation failed.** The red sign was in the excerpt, but the reply cited the 0–10 s window, which shows
  only the green sign. The two windows go out as one clip with nothing to tell the model which frame belongs to which
  label. The label was valid, so the citation check passed.
- The recogniser turned the generated hum into the word "And" at indexing, and that passage reached the reader of the
  sound question.
- **The same eight page cases were then asked through the Streamlit page**, over the same corpora (the invalid
  attachment first, the other seven after one restart of the media server to free GPU memory). Seven replies had the
  expected shape. **Video failed the same way again:** the right words, citing 16–26 s this time, a stretch that shows
  only the green sign. The unsupported case cannot be sent from the page.
- Script: 28 embedding, 7 reranker, 9 media-model (4 of them transcriptions) and 1 text-reader requests. Page: 0
  embedding (the queries were cached), 7 reranker, 5 media-model, 1 text-reader. No retries. The answers were read by
  an AI assistant, not by a person. It is a demonstration, not an accuracy measurement.
- **Second run, 2026-12-29, on `2fd09c0`** (the redesigned page, same files and questions). The script gave 7 of 9: video
  failed, and the text case failed with `DEPENDENCY_FAILURE` because the text model's server had crashed. With that
  server restarted, the text case was sent once more and passed. The page was then asked seven of its questions, without
  the invalid attachment: 6 of 7 had the expected shape. **Video failed the same way in both,** citing 0–10 s. The
  [animation and screenshots](demo/README.md) are from this run.

## Which combinations are supported

| Question comes with | Evidence searched | Supported |
|---|---|---|
| text only | a text, page, image, audio or video corpus | yes, one corpus per question |
| one image, recording or video | the attachment alone | yes |
| one image, recording or video | the attachment and one **text** corpus | yes |
| a recording | the attachment and an audio corpus | API only, with `request_options.prefer_retrieved_audio_for_reader` |
| an image or video | the attachment and a page, image, audio or video corpus | no |
| a recording **and** a video | | no: the request fails, at present with a message about the inference budget |
| several corpora, or several recordings to compare | | no: the media model takes one recording or one video per call |

## Run it

Start the services of the four-modality profile in [PILOT_OPERATIONS](release/PILOT_OPERATIONS.md) (embedding,
reranker, reader, MiniCPM-o) and a Qdrant you may write to (`scripts/temp_qdrant.sh start 6343` gives a throwaway one).
The CLAP encoder `laion/clap-htsat-unfused` must be in the Hugging Face cache.

```bash
export MMR_PROTOTYPE_API_KEY="replace-with-a-random-24-plus-char-secret"
export QDRANT_URL="http://127.0.0.1:6343"
export MMR_MEDIA_ROOTS="$PWD/data/corpora"      # without it the pages of an uploaded PDF are dropped
uvicorn api.prototype_main:app --host 127.0.0.1 --port 8005
```

In a second shell:

```bash
python scripts/demo.py assets /tmp/omnirag-demo --speech MY_RECORDINGS
PROTOTYPE_API_KEY="$MMR_PROTOTYPE_API_KEY" python scripts/demo.py run /tmp/omnirag-demo --record /tmp/omnirag-demo/record.json
```

Speech cannot be generated, so record three short sentences yourself and name the files as below. Without `--speech`
the speech case is reported as not run.

| File | Say |
|---|---|
| `dock.wav` | The loading dock closes at six in the evening. |
| `exit.wav` | The emergency exit is behind the cafeteria. |
| `visitors.wav` | Visitors must sign in at the front desk. |

On a shared card add `--gpu <UUID> --min-free-gib N`; the script then stops before a request that finds less than `N`
GiB free on that card. It sends nine questions, builds five corpora and retries nothing.

## What is checked

The script checks the shape of each reply. It does **not** check that an answer is right; read it.

| Case | Question about | Checked |
|---|---|---|
| text | two short maintenance notes | answered, cites `maintenance.md` |
| page | a two-page PDF of pictures, no text layer | answered, cites page 1 |
| sound | an alarm, a hum and a chime | answered, one audio window sent, cites `alarm.wav` with a time range |
| speech | your three recordings | answered, cites `dock.wav` with a time range |
| video | a 120 s clip of a sign, red from 80 to 100 s | answered, an excerpt sent, a cited range overlaps 80–100 s |
| text + image | a label picture and the notes | answered, cites `maintenance.md` |
| no evidence | a menu nobody uploaded | declined, nothing cited |
| invalid attachment | a text file named `.png` | request failed before any model call |
| unsupported | a recording and a video together | request failed, nothing cited |

## In the page

Run `streamlit run ui/prototype.py --server.address 127.0.0.1` with `SEARCH_API_BASE_URL=http://127.0.0.1:8005` and
`PROTOTYPE_API_KEY`, upload the five folders under *Ingest documents*, and ask the same questions. For each answer the
page shows the status, which recording or video went to the model and in what form, citations with page numbers and
time ranges, every retrieved item with whether it was sent, sent only in part or withheld (and why), and degradation
codes. The page takes one attachment at a time, so the last case cannot be sent from it.

Things that surprise:

- The API refuses to start unless `MMR_PROTOTYPE_API_KEY` has at least 24 characters, and importing it creates
  `data/prototype/corpus_registry.json`.
- The page talks only to a loopback IP address, not to `localhost`.
- Page limits are stricter than the gateway's: 18 MiB for an image, 35 MiB for audio or video, 20 MiB per upload of
  documents.
- An image-only **neighbouring** page that page expansion adds to a text question is not read. It is counted in
  `telemetry.reader_withheld_count` and cannot be cited.

## Other requests verified live earlier

These ran against real models in the acceptance protocol of 2026-12-24 (on an earlier commit) and need the main gateway
(`api.main`, port 8000) rather than the prototype:

| Request | Case in the protocol |
|---|---|
| a question over a table passed in `source_context` | supplied-table lookup |
| a question the supplied text cannot answer (`"What was the 2030 budget?"` over a 2024 figure; this wording was not run) | insufficient evidence |
| a server-side path outside `MMR_MEDIA_ROOTS` (`"image": "/etc/hostname"`) | unauthorized media, refused before any model call |

Records: [acceptance v4](acceptance/ACCEPTANCE_V4_RESULT.md) and the
[earlier page runs](acceptance/DEMONSTRATION_UI_RESULT.md).
