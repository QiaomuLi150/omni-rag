# Demonstration guide

One script, nine requests, media generated on your machine: [scripts/demo.py](scripts/demo.py).

**What has been run.** On 2026-12-27 the script, and the same cases driven through the page, ran against the real
prototype API, ingestion, a temporary Qdrant and the CLAP sound encoder on CPU, with **stand-ins for every other
model**. All nine replies had the expected shape. That shows the plumbing and the page; it shows nothing about any
model's answers. This script has not been run against the real models.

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

Start the services of the four-modality profile in [PILOT_OPERATIONS](docs/release/PILOT_OPERATIONS.md) (embedding,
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

Records: [acceptance v4](docs/acceptance/ACCEPTANCE_V4_RESULT.md) and the
[earlier page runs](docs/acceptance/DEMONSTRATION_UI_RESULT.md).
