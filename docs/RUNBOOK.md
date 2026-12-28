# Operator runbook: multimodal search system

One endpoint, `POST /v1/search`, answers a question from text, document pages,
images, audio and video. It retrieves evidence, reranks it, has a model write
an answer that cites the evidence, checks the citations, and returns either
the answer or a stated reason for not answering.

Python environment and package versions are in [ENVIRONMENT.md](release/ENVIRONMENT.md).

## 1. How a request is handled

```text
POST /v1/search
   │  API key, body size, admission queue, deadline
   ▼
Attachments checked ─────────────► refused: UNSUPPORTED_MEDIA (reason in the message)
   │
   ▼
Route
   ├─ something is attached ............ the attachment decides
   │     image → the vision reader sees it;  audio / video → MiniCPM-o hears / watches it;
   │     long speech → transcribed, Qwen answers from the transcript;
   │     "transcribe …" → the recognised words are returned verbatim
   ├─ evidence supplied in the request .. Qwen, text
   ├─ a corpus is named ................. that corpus decides (text, pages, images, video)
   └─ otherwise ......................... keyword rules, then a model router
   ▼
Evidence
   attachment and its transcript  +  corpus search when a corpus is named
   corpus search: dense vectors (+ BM25 for text corpora), fused by rank
   ▼
Rerank (Qwen3-VL-Reranker): text first, page images for the five leaders
   ▼
Up to five evidence items  →  answer prompt chosen by kind of request
   attachment: the question is asked about it directly
   table / figures: working line + answer line, arithmetic computed by the server
   otherwise: answer only from the evidence blocks
   ▼
Citations checked  →  answer with citations, or abstention with its reason
```

A reply is returned as an answer only if it cites evidence that was actually
given to the model. This checks that citations are real, not that every
statement is correct.

## 2. Services

| Service | Model | Default address | Needed for |
|---|---|---|---|
| Vector store | Qdrant (Docker container `qdrant_rag_search`, data on disk) | `127.0.0.1:6333` | all corpus search |
| Embedding | `Qwen/Qwen3-VL-Embedding-2B` (vLLM) | `127.0.0.1:8001` | all corpus search |
| Reranker | `Qwen/Qwen3-VL-Reranker-2B` (vLLM) | `127.0.0.1:8002` | ranking; without it the first-stage order is used |
| Reasoner | `Qwen/Qwen3.8-27B` (vLLM, BF16, 16,384 context, text only) | `127.0.0.1:8003` by default | text answers |
| Vision reader | the MiniCPM-o server below | `127.0.0.1:8004` | answers that need a picture or a page image |
| Audio/video reasoner | `openbmb/MiniCPM-o-4_5` (`deploy/minicpmo45`) | `127.0.0.1:8004` | audio and video answers, speech recognition, the model router |
| Gateway | this folder, `api.main:app` | `127.0.0.1:8000` | the API |

In process: CLAP (`laion/clap-htsat-unfused`) for searching audio by sound,
and faster-whisper as the fallback speech recogniser (CPU on this host; its
GPU build needs `libcublas.so.12`, which is not installed). No OCR engine is
installed; `/health/ready` reports this under `capabilities`.

Observed on this host on 2026-11-04: embedding and reranker on GPU 1,
MiniCPM-o on GPU 5, and the reasoner then in use on GPU 6. The machine is shared: other jobs use
the same GPUs, the vLLM servers and the vector store, so do not restart those
without agreeing it with their other users.

**The reader.** The reference reader is `Qwen/Qwen3.8-27B`, revision `37561816…`, at BF16. It is
text only, so requests that carry images go to MiniCPM-o (`GENERATION_VISION_URL`). If the reader
is down, text answers are unavailable. There are two ways to provide it:

- **A private copy** (the built-in default, port 8003): the `generation` profile in
  `config/model_services.yaml`, about 60 GiB of one A100. It has not been launched as written.

  ```bash
  python3 -c \
    'from src.serving.service_manager import ModelServiceManager as M; m = M(); m.stop("generation"); m.start("generation", preferred_gpu=6, wait_ready=True)'
  ```

  `restart()` does not pin a GPU, so use `stop` then `start`, after backing up
  `logs/model_services/generation.log`. Restarting interrupts `/health/ready` and every other
  client of that port.
- **A server that is already running** (what the live acceptance used): set
  `GENERATION_SERVICE_URL` and `GENERATION_MODEL_ID` to its address and served model name, in the
  environment or in an untracked file named by `MMR_RUNTIME_ENV`. If other projects use it, send
  it requests only; this repository does not start, stop or reconfigure it.

The `generation` profile also passes
`--structured-outputs-config '{"backend":"xgrammar","disable_any_whitespace":true}'` for guided-JSON
clients of the same server; this repository's reader does not use it. Model configuration and call
budgets are listed in `docs/release/REFERENCE_READER.md`. Qwen3.5-9B is no longer used.

```bash
python scripts/service_manager.py status     # health of every service, and who serves the gateway port
python scripts/service_manager.py start      # start this folder's gateway
python scripts/service_manager.py stop       # stop the gateway this folder started (and no other)
python scripts/service_manager.py restart
```

The gateway writes to `logs/gateway_<port>.log`. `stop` uses
`runtime/gateway_<port>.pid` and refuses to touch a process that was not
started from this folder. To run this folder's gateway beside another copy of
the project, give it its own port: `MMR_GATEWAY_PORT=8100`.

MiniCPM-o has its own scripts. Each instance is selected by its port:

```bash
deploy/minicpmo45/status.sh                                   # the instance on 8004
deploy/minicpmo45/stop.sh && deploy/minicpmo45/start.sh       # restart it (about one minute)
TARGET_PHYSICAL_GPU=4 MINICPMO_PORT=8014 deploy/minicpmo45/start.sh   # a second instance
```

A running instance keeps the code it was started with. Changes to
`deploy/minicpmo45/server.py` take effect at its next restart.

## 3. Settings

Settings are environment variables. `config/runtime.env` lists them with
their defaults and is loaded when the gateway starts; a variable set in the
process environment wins. The ones an operator most often needs:

| Setting | Default | Meaning |
|---|---|---|
| `MMR_API_KEYS_FILE` / `MMR_API_KEYS` | none | Keys accepted on `/v1/*` and `/metrics`. With none, only callers on the same machine are answered. |
| `MMR_ALLOW_UNAUTHENTICATED_NETWORK` | 0 | Set to 1 to answer other machines without a key. Only behind something that controls access. |
| `MMR_CORS_ORIGINS` | none | Browser origins allowed to call the API. |
| `MMR_MAX_REQUEST_MB` | 64 | Largest request body, which bounds uploads. |
| `REQUEST_DEADLINE_SECONDS` | 60 | Time allowed per request. A client may ask for up to 120 s with `X-Request-Timeout`. |
| `MAX_ACTIVE_REQUESTS` / `MAX_QUEUED_REQUESTS` | 8 / 16 | Requests served at once / waiting; beyond that HTTP 429. |
| `MMR_MEDIA_ROOTS` | unset (empty) | Folders a request may name a server-side media file in, and corpus page images are read from. Unset or empty disables both; set explicitly in `config/runtime.env` or process environment. |
| `MMR_MAX_IMAGE_MB` / `_AUDIO_MB` / `_VIDEO_MB` | 20 / 100 / 500 | Size limits for attachments. |
| `MMR_MAX_AUDIO_SECONDS` / `_VIDEO_SECONDS` | 300 / 300 | Length limits for attachments (0 = none). |
| `MMR_ALLOW_ROUTE_HINTS`, `MMR_ALLOW_SOURCE_CONTEXT` | 1, 1 | Set to 0 in a locked-down deployment (see section 4). |
| `MMR_ASR_BACKEND` | `auto` | Speech recogniser: MiniCPM-o with faster-whisper as fallback. |
| `MMR_AV_TRANSCRIPTS` | 1 | Prototype audio and video uploads: recognise the speech with MiniCPM-o and index it as passages with their times. 0 indexes sound and picture only. |
| `MMR_AV_ASR_MAX_CALLS_PER_FILE` | 16 | Most recognition requests for one uploaded file (one per span of speech). Speech beyond the limit is left out, and the collection records that the file is incomplete. |
| `MMR_RERANK_IMAGES` | `leaders` | Judge page images for the leaders only, for `all`, or for `none`. |
| `MMR_CALCULATION_PROMPT` | `auto` | When arithmetic is handed to the calculator. |

To add your own content as a corpus:

```bash
python scripts/ingest_corpus.py add --name handbook --kind text   --input /data/handbook       # txt, md, html, pdf, jsonl
python scripts/ingest_corpus.py add --name reports  --kind pages  --input /data/annual_reports # pdf pages, page images
python scripts/ingest_corpus.py add --name photos   --kind images --input /data/photos
python scripts/ingest_corpus.py add --name reports  --kind pages --input /data/annual_reports --replace   # rebuild
python scripts/ingest_corpus.py rollback --name reports       # serve the version before again
python scripts/ingest_corpus.py list
python scripts/ingest_corpus.py remove --name handbook
```

Recordings and videos are indexed the same way, with a statement of rights:

```bash
python scripts/ingest_corpus.py add --name talks --kind audio --input /data/talks \
    --licence-key OWNED --rights-status cleared --rights-basis "recorded by us" --plan-only
```

`--plan-only` reads the files and prints what the build would cost, without a model
request. Run it again without that flag to build. The limits (`--max-files`,
`--max-file-seconds`, `--max-total-seconds`, `--max-segments`,
`--max-transcription-calls`, `--max-derived-bytes`, `--max-file-bytes`,
`--max-transcript-failures`) are finite by default and are set per run. A stopped
build publishes nothing: `--resume` continues it with the same files, encoders and
settings, and `--discard` deletes it. Speech recognition needs `MiniCPM-o`
(`MMR_ENABLE_MINICPMO=true`), or pass `--no-transcripts`. `--qdrant-url` and
`--registry` build a corpus apart from the serving ones. The media folder and
`data/corpora/<name>/` must be inside `MMR_MEDIA_ROOTS`.

Each build goes into a new collection `corpus_<name>__v<UTC time>` and is
registered as `<name>`; a running gateway picks it up within seconds, and
requests select it with `"corpus_scope": "<name>"`. A rebuild (`--replace`)
never touches the version in service: the new one is built beside it,
checked (point count, vectors, sample items find themselves, the keyword
index answers) and only then switched in, with one atomic registry write. If
the build or a check fails, the new collection is deleted and nothing else
changes. The version before stays so `rollback` can switch back (running it
again undoes it); older versions are deleted. Vectors are reused by content,
so a rebuild after editing, renaming or moving files embeds only what changed
(2,942 pages: 42 s instead of 9 min). Only one build per corpus runs at a
time, and the tool only replaces or removes collections it made itself.

Page images in a sub-folder are the pages of one document named after the
folder (`reports/acme_2024/page_012.png` is page 12 of `acme_2024`, cited as
`<name>:acme_2024#p12`); a `.txt` or `.md` file with the same stem supplies
the page text. Keep names short: every citation the reasoner writes contains
the item ID.

**Elements (`--elements`, kinds `text` and `pages`).** Besides the page (or
document) itself, tables, figures and passages are indexed as items of their own,
each with the page it belongs to (`parent_id`), the heading above it
(`section_id`, `section_title`), where it is (`bbox` in PDF points, with the page
size), what it is called in the document (`label`: "figure 3", "table 1"; and
`caption`), how it was found (`extraction`), the parser version, the document
version (hash of the file) and links to the passages that refer to it
(`related_element_ids`). From a PDF it reads:

- text in reading order, left column before right between full-width blocks;
- **figures**: a caption "Fig. 3." / "Figure 3." / "FIG. 3" owns the pictures and
  drawn charts next to it; the figure is cut out as an image, embedded together
  with its caption and the words inside it (axis labels, legend), and the page
  image is still what the reasoner sees;
- **tables**: tables found by their cell lines, and for a "Table 2:" / "TABLE II"
  caption with no such table, the rows rebuilt from where the words are (many
  papers draw tables with rules only). `extraction` says which it was; a
  rebuilt table can mis-split a column;
- scanned PDFs and pages without a text layer are **reported** (`pdf_kind`
  born_digital / scanned / mixed, pages without text) and, when the
  document-parsing environment exists, **read with OCR** (below); without it a
  page is marked `ocr: unavailable` and is searchable by its image only.

An element brings its page forward: pages and elements are searched as two
rankings (`element_weight`, default 0.5, in the registry entry) and what is
reranked, read by the reasoner and cited is the whole page, with the matching
element and its box noted as `matched_element`, `matched_bbox`.
`--describe-figures` (with `--kind pages --elements`) has the reasoner write a
short description of each figure; it is stored as `description` with
`kind: model_generated_search_metadata` and `verified_against_source: false`,
embedded with the figure, cached by image, model and prompt, and never used to
check an answer. `--acl-scope NAME` stores an access scope on every item; a
request's `filters` (`{"acl_scope": [...]}`) and `document_ids` apply to the
search and to the page read for each matched element, so an element never
brings in a page the request may not see. Page and figure images are served only
from inside `MMR_MEDIA_ROOTS`.

**Scanned pages and Docling (`--ocr`, `--parser`).** `scripts/setup_docparse.sh`
creates `.venv-docparse` (Docling, RapidOCR, CPU-only PyTorch; the serving
environment is not touched and the GPUs are hidden from it; the first Docling run
downloads its models). `MMR_DOCPARSE_PYTHON` points to another Python.
- `--ocr auto` (default; `off` to disable) reads every PDF page that has no text
  layer, and every page image given without a text file, with OCR, in one batch
  per document. The text becomes the page's text: embedded with the page image,
  keyword-indexed, stored with `ocr`, `ocr_confidence` and `ocr_low_confidence_lines`.
  A page with doubtful lines is read again at smaller sizes and the surer reading of
  each line is kept (the text detector sometimes mangles a long line at one size and
  reads it cleanly at another). On a scanned copy of a 10-page paper (clean 200 dpi
  renders): 99.5% of the words recovered, 99.1% of the OCR words right; **first-stage
  hit@1 on 24 questions 0.50 without OCR, 0.83 with it** (born-digital original 0.79).
  Real scans will read worse; check `ocr_confidence`.
- `--parser docling` reads PDFs with Docling: tables as cell grids, figures,
  headings, reading order, and OCR of scanned pages itself. On four tables of the
  test paper (139 cells) all cells were right against 89.2% for the PyMuPDF
  reader, which mis-splits columns in tables drawn with rules only. It did **not**
  change retrieval (24 questions: reranked hit@1 0.875 against 0.917, one question),
  and costs about 10 s a page on the CPU against 0.1 s. Use it when the content of
  table cells matters, not for retrieval.

On the ViDoRe finance pages elements did **not** help end to end (development
measurements, not published). They are off unless asked for. `--registry FILE` or
`MMR_CORPUS_REGISTRY` points the tool and the gateway at a registry kept
elsewhere (for experiments); relative index paths still resolve against the
project folder.

Corpora are declared in `config/corpus_registry.json`. Each entry names a
vector-store collection, its kind (`text`, `visual_document_page`, `image`,
`video`, …) and optionally `query_instruction`, `sparse_weight`, `min_relevance`, `query_language`, `collapse_by` and `element_weight`. A request
selects one with `corpus_scope`; without it the `default` entry is searched.

## 4. API

Authentication, when keys are configured: `Authorization: Bearer <key>` or
`X-API-Key: <key>`. The Streamlit UI (`streamlit run ui/app.py`) sends
`SEARCH_API_KEY`.

Request fields:

| Field | Meaning |
|---|---|
| `query` | The question (1 to 2000 characters). |
| `image`, `audio`, `video` | An attachment: a `data:` URI, bare base64, or a server path under `MMR_MEDIA_ROOTS`. Remote URLs are not fetched. |
| `corpus_scope` | Which registered corpus to search. |
| `document_ids` | Restrict the search to these documents. |
| `source_context` | Evidence supplied by the caller: `table`, `paragraphs`, `pre_text`, `post_text`, `text`, `title`. |
| `retrieval_only` | Return the ranked evidence without writing an answer. |
| `request_options` | `retrieval_k`, `max_evidence_segments`, `include_evidence`, `include_trace`, … |
| `filters.p30c_task` | A route chosen by the caller (benchmark use). |

Examples:

```bash
# A question answered from the default corpus
curl -s http://127.0.0.1:8000/v1/search -H 'Content-Type: application/json' -d '{
  "query": "What were the key factors driving the growth in Morgan Stanley'\''s Wealth Management segment?"}'

# A question about an attached recording (server path) or image (upload)
curl -s http://127.0.0.1:8000/v1/search -H 'Content-Type: application/json' -d '{
  "query": "Is a dog barking?", "audio": "/path/under/media/roots/clip.wav"}'
curl -s http://127.0.0.1:8000/v1/search -H 'Content-Type: application/json' -d "{
  \"query\": \"What is the invoice total?\", \"image\": \"data:image/png;base64,$(base64 -w0 page.png)\"}"

# The words spoken in a recording, verbatim
curl -s http://127.0.0.1:8000/v1/search -H 'Content-Type: application/json' -d '{
  "query": "Transcribe the supplied audio.", "audio": "/path/under/media/roots/talk.mp3"}'

# A figure computed from a table supplied with the request
curl -s http://127.0.0.1:8000/v1/search -H 'Content-Type: application/json' -d '{
  "query": "What was the percentage change in revenue from 2019 to 2020?",
  "source_context": {"table": [["", "2020", "2019"], ["revenue", "120.5", "98.2"]]}}'

# Ranked evidence only, from a named corpus
curl -s http://127.0.0.1:8000/v1/search -H 'Content-Type: application/json' -d '{
  "query": "statin side effects", "corpus_scope": "nfcorpus_dev", "retrieval_only": true}'
```

Response fields to read first:

| Field | Meaning |
|---|---|
| `status`, `outcome` | `ANSWERED` / `ANSWERED_SUPPORTED`, or an abstention or failure. |
| `answer` | The answer with citations such as `[vidore_2193]` or `[user_image]`; for an abstention, the reason. |
| `abstained`, `primary_failure_reason` | Whether and why no answer was given (section 5). |
| `citations`, `evidence` | What the answer cites and what the model was given. |
| `route` | Which path served the request. |
| `telemetry` | Stage timings, the route's reason, `answer_prompt`, `calculations` (each expression and its value), token counts. |

Attachments are cited as `[user_image]`, `[user_audio]`, `[user_video]`, and
transcript passages as `[user_audio_t1]`, `[user_audio_t2]`, ….

## 5. When no answer is given

| `primary_failure_reason` | Meaning | What to do |
|---|---|---|
| `INVALID_REQUEST` | Empty query, or a switched-off request feature. | Fix the request. |
| `UNSUPPORTED_MEDIA` | The attachment was refused; the message says why: not found, outside the allowed folders, too large, too long, a remote URL, unreadable, or the wrong kind of file. | Fix the attachment or the limits. |
| `RETRIEVAL_EMPTY` | The search returned nothing. | Check the corpus and filters. |
| `RETRIEVAL_INSUFFICIENT` | The model read the evidence and said it does not answer the question. | Expected for questions the data cannot answer. |
| `UNSUPPORTED_ANSWER` | The model's reply cited nothing valid, so it was withheld. The reply is in the gateway log. | Occasional; frequent cases point at a prompt or model problem. |
| `ASR_FAILED` | No speech could be recognised in a recording that was to be transcribed. | Check the recording. |
| `MODEL_TIMEOUT`, `MODEL_ERROR` | A model service did not answer in time or failed. | `service_manager.py status`; the service's log. |
| `DEADLINE_EXCEEDED` (HTTP 504) | The request ran out of time. | Raise the deadline for long media, or reduce load. |
| `SAFE_ABSTENTION` | The needed capability is offline (for example MiniCPM-o for a question about sounds). | Bring the service back. |

HTTP 401: missing or wrong API key. HTTP 413: body over `MMR_MAX_REQUEST_MB`.
HTTP 429: the admission queue is full; retry after the `Retry-After` header.

## 6. Health and metrics

- `GET /health` (or `/health/live`): the process is up.
- `GET /ready` (or `/health/ready`): each dependency, with `FULL`, `DEGRADED`
  (the reranker, MiniCPM-o or the speech recogniser is down; the rest still
  works) or `NOT_READY` (the vector store, the embedding service or the
  reasoner is down; HTTP 503). Also reports the speech recogniser in use and
  whether OCR is installed.
- `GET /metrics`: Prometheus text (request counts, outcomes, latency, queue).
  Needs the API key when keys are configured.

## 7. Before exposing the API

Without a key the gateway is a local tool: it answers callers on its own
machine, checks the `Host` header and refuses browser requests from other
origins. `/health` alone answers anyone. That is not a production posture.

1. Configure API keys (`MMR_API_KEYS_FILE`, one key per line, file kept out of
   version control) and name the allowed browser origins in `MMR_CORS_ORIGINS`.
   If keys are configured but cannot be read, the gateway does not start.
2. Set `MMR_MEDIA_ROOTS` to the narrowest folders that hold the media to be
   served, or leave it empty to allow uploads only. A corpus page image outside
   these folders is not read; the page is used as text.
3. Set `MMR_ALLOW_ROUTE_HINTS=0` and, unless clients are meant to supply
   their own evidence, `MMR_ALLOW_SOURCE_CONTEXT=0`.
4. The gateway listens on `127.0.0.1`. Put a TLS-terminating proxy in front
   of it instead of binding it to a public interface.

Keys are shared service credentials. They do not separate users or tenants,
and there is no rate or quota limit per caller: admission control
(`MAX_ACTIVE_REQUESTS`, `MAX_QUEUED_REQUESTS`) bounds one process only.

Public option ceilings (a larger value is rejected with HTTP 422):
`retrieval_k` 1-50, `max_evidence_segments` 1-20, `document_ids` 1000 entries,
`filters` and `source_context` 256 KiB, 64 keys and 10 levels each.

## 8. Measuring and testing

```bash
python -m pytest tests -m "not gpu"                 # needs the services to be up
python -m bench.dev_bench --label mine/production --protocol production
python -m bench.compare v0.2/production mine/production
```

`bench/dev_bench.py` runs the DEV benchmark through the controller in this
process (`--gateway URL` sends the requests to a running gateway instead).
Use `--protocol benchmark` for the parent project's request style and
`--protocol production` for requests as an ordinary client sends them. Only
the DEV sets are used here; the final evaluation sets are not touched.
`tests/test_qdrant_integration.py::test_restart_persistence` restarts the
shared vector store and is skipped unless `MMR_ALLOW_QDRANT_RESTART=1`.

## 9. Known limits

- MiniCPM-o serves one request at a time, so audio, video and speech requests
  queue behind each other. A second instance on another GPU is the way to add
  capacity; the gateway currently talks to one.
- The default corpus and the media corpora searched when no `corpus_scope` is
  given are the project's evaluation collections. `scripts/ingest_corpus.py`
  indexes text, document pages and images; audio and video corpora still
  have no ingester.
- Keyword rules route text-only questions without a corpus; unusual wording
  can pick the wrong route. Naming a `corpus_scope` avoids this.
- The BM25 tokenizer is English-oriented.
- Answers to questions about figures are right roughly half the time on the
  hardest financial questions; see the measurements in the changelog.
