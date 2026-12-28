# Architecture and trade-offs

How a request moves through Omni-RAG, where evidence can be dropped or withheld, and why the main design choices
were made. It describes the code of this release as written, not a target design. It is a research prototype: see the
[evaluation verdict](EVALUATION_SUMMARY.md#verdict-first).

The [five engineering contributions](#9-engineering-contributions), each with its problem, alternatives, measurements
and how to reproduce them, are in section 9.

[Project overview](PROJECT_OVERVIEW.md) · [Evaluation summary](EVALUATION_SUMMARY.md) ·
[Article](article/ARTICLE.md) · [Repository home](../README.md)

**Reading map:** [Components](#1-components) · [Ingestion](#2-ingestion-what-each-kind-of-material-becomes) ·
[Request path](#3-the-request-path) · [Authorization](#4-authorization-boundaries) ·
[Evidence budgets](#5-representation-budgets-and-omission) · [Deployment](#7-configured-reference-and-tested-deployment) ·
[Design decisions](#8-design-decisions) · [Engineering contributions](#9-engineering-contributions)

## 1. Components

| Part | What runs | Its job |
|---|---|---|
| Gateway | `api.main:app`: `/v1/search`, `/health`, `/metrics` | Admission, routing, retrieval, authorization, packaging, verification |
| Prototype API | `api.prototype_main`, loopback only | The same search, plus corpus upload (`/prototype/corpora`) |
| Other APIs | `api.omni_app` (`/v1/omni/ask`), optional `/v1/lecture/ask` | A multi-channel workflow and a lecture pipeline with their own paths |
| Pages | `ui/app.py` (search), `ui/prototype.py` (upload and ask), both Streamlit | Thin HTTP clients |
| Vector store | Qdrant | Dense and keyword (BM25) indexes |
| Embedding | `Qwen3-VL-Embedding-2B` | Vectors for text, pages, images and video frames |
| Sound search | `laion/clap-htsat-unfused`, in process | Audio-to-audio and text-to-audio similarity |
| Reranker | `Qwen3-VL-Reranker-2B` | Reorders candidates by their text or images |
| Text reader | `Qwen3.8-27B` on vLLM | Text, tables, supplied context, transcripts |
| Other reader | `MiniCPM-o 4.5` | Images, audio, video, speech recognition, routing; one request at a time |

Retrieval, rank fusion, reranking, model serving and the web framework are standard parts. What the project adds
is described in the [overview](PROJECT_OVERVIEW.md#4-contributions).

## 2. Ingestion: what each kind of material becomes

| Material | Added with | Stored as | Searched by | Reranker sees (default settings) | Reader can receive |
|---|---|---|---|---|---|
| Text, Markdown, HTML, PDF text | `ingest_corpus.py --kind text` | passages | dense and BM25, fused | the text | the text |
| Tables | the same, with `--elements` | row groups that repeat the header rows | as their corpus | the text | the text |
| PDF and scanned pages | `--kind pages` (OCR at ingestion) | per page, the image and its text layer or OCR text; one vector, the sum of the image and text vectors | dense only, by default | text if the page has at least 200 characters, otherwise the image | image route: one page image and the text of the other pages. Text routes: stored text only |
| Image files | `--kind images` | the image and an optional caption, one summed vector | dense | the image (the caption's text if it is long) | the image |
| Audio and video | upload through the prototype API, or `ingest_corpus.py --kind audio` / `video` | overlapping windows (audio 8 s, video 10 s), and passages of the speech recognised by `MiniCPM-o`, each with its times; an upload takes at most 180 s per file and 24 windows, the command line takes the limits the operator sets | audio by sound (CLAP); video by its frames (Qwen3-VL); speech passages by their text, fused with these | video frames and passage text; a sound window is not reranked and keeps its first-stage place | one audio window, or the retrieved time spans of one video as sampled frames without sound, and the retrieved speech passages as text |
| Files attached to a question | sent with the request | nothing | not stored; on request a recording is the query that searches an audio corpus | not ranked when all of them are delivered | the image, audio or sampled frames; long speech as a transcript |

**OCR happens at ingestion, never at query time.** It needs the separate document-parsing environment. With
`--ocr auto` it reads pages that have no text layer. A page with any text layer, even only its page number, is not
read. A wider rule, which also read image pages with nearly empty layers, was tried and not adopted
([evaluation Q9](EVALUATION_SUMMARY.md#q9-should-ocr-also-read-a-scan-that-carries-only-its-page-number)).

- *Historical benchmark:* on a scanned copy of one 10-page paper (clean 200 dpi renders, 24 questions fixed in
  advance), OCR raised first-stage hit@1 from 0.50 to 0.83, and reranked hit@1 from 0.83 to 0.96. This measured
  pages with no text layer at all, and says nothing about answers.
- The live acceptance runs built their corpora with `--ocr off`, on purpose: their stored-page cases test the
  delivery of pages that have no text.
- The reranker judges a candidate with 200 or more characters of text on that text, and one with less on its image
  as well. A reader is not chosen by this threshold: a text route sends whatever text is stored, however short.

## 3. The request path

Requests do not all take one path. Some skip retrieval and some never reach a reader.

```mermaid
flowchart TD
    REQ["Question, with optional attachments<br/>or supplied context"] --> ADM["Gateway: key or loopback,<br/>size and length limits, queue, deadline"]
    ADM --> ROUTE{"Route: by attachments,<br/>corpus kind, wording"}

    ROUTE -->|"corpus question"| RET["Retrieve from Qdrant: the corpus's<br/>dense, keyword and media channels,<br/>rank fusion"]
    ROUTE -->|"attachments are the evidence;<br/>a corpus only if named"| CAND["Candidates"]
    ROUTE -->|"supplied context:<br/>no retrieval"| CAND
    ROUTE -->|"transcription request"| TR["Transcript returned,<br/>no reader"]

    RET --> EXP["Off unless asked:<br/>more candidates, neighbouring pages"]
    EXP --> CAND
    CAND --> A1["① media authorization"]
    A1 --> RR["② rerank<br/>(authorizes again)"]
    RR --> FLOOR{"Page corpora:<br/>anything relevant?"}
    FLOOR -->|"no"| ABS["Abstain,<br/>no reader"]
    FLOOR -->|"yes, or no floor"| SEL["③ select top 5<br/>(authorizes again)"]
    SEL -->|"retrieval_only"| EVR["Evidence returned,<br/>no reader"]
    SEL --> A4["④ authorize at reader entry"]

    A4 -->|"text, image and<br/>transcript routes"| PLAN["Delivery plan: as text,<br/>as an image, or withheld with a reason"]
    A4 -->|"audio and video routes"| PICK["Delivery plan: one recording or video<br/>is sent, the rest withheld with a reason"]
    PICK -->|"nothing readable"| ABS
    PLAN -->|"nothing readable"| ABS
    PLAN -->|"text only"| TXT["Text reader<br/>Qwen3.8-27B"]
    PLAN -->|"with images"| VIS["MiniCPM-o<br/>as vision reader"]
    PICK --> AV["MiniCPM-o<br/>audio or video"]
    TXT --> CHK["Citations limited to delivered items;<br/>recognised refusals become abstentions"]
    VIS --> CHK
    AV --> CHK
    CHK --> OUT["Cited answer, or typed abstention;<br/>generation calls counted by role"]
```

1. **Admission.** Without a configured key the gateway answers only loopback callers. Size and duration ceilings,
   a bounded queue (429 when full) and a request deadline (504) apply before any model work. Each attachment is
   opened before any model call, by its signature and by a decoder restricted to ordinary media containers; one that
   does not open as what it claims to be is refused (outcome `REQUEST_FAILED`, no model call).
2. **Routing.** Attachments decide by type: video to the video route, an image to the image route, long speech to
   transcription and then the text reader, other audio to the audio route. A typed question on an audio corpus, or a
   recording sent with `prefer_retrieved_audio_for_reader`, searches that corpus and reads the retrieved recording;
   the recording sent is then only the query. Otherwise a corpus of one kind fixes the
   route: text to the text route; document pages or images to the image route, so even a plain-text question about a
   page corpus is read by the vision reader. For a mixed or default corpus, rules, a retrieval probe or one
   `MiniCPM-o` routing call settle it. A request that attaches a file and names a corpus it cannot search with that
   file is refused (`ATTACHMENT_CORPUS_UNSUPPORTED`); if the corpus is searched and nothing from it reaches the
   reader, the response carries a warning.
3. **Retrieval.** A Qwen3-VL query vector, with an instruction that depends on the corpus kind, searches the dense
   index; BM25 joins where the corpus weights it (text corpora by default, document-page corpora not). Routes over
   media add visual and sound channels; an image, video or audio corpus is searched by its own channel alone, and
   an audio or video collection with transcripts also by its speech passages, which come after sound or picture
   when ranks tie. Channels are combined by reciprocal rank fusion (k = 60). A `retrieval_only` request on an audio
   collection searches by sound (and speech) and calls no reader.
   When a corpus that mixes text with images returns passages and fewer than three images, one image-only search
   adds up to three, within the reranker's limit.
   Two extensions are off unless the request asks: a larger candidate set, and the pages before and after a hit
   (same document, same filters, text route only).
4. **Authorization and reranking.** Every media reference passes the folder policy before ranking. By default a
   candidate with 200 or more characters of text is judged on its text; an item without text is judged by its image
   or frames. If the reranker fails, the fused order is kept and the response says so.
5. **Relevance floor and selection.** On document-page corpora, if the best reranker score is below 0.5 the
   request abstains without calling a reader. Otherwise the top five are selected in rank order; experimental
   selectors are off. Where speech passages were searched, one the reranker judged irrelevant (below 0.4) goes
   behind every sound and picture candidate; up to two relevant ones are among the five, with a sound window of
   the best one's recording. When no retrieved window holds that passage, one filtered read by file and time fetches
   the window that holds most of it. A passage that was not judged keeps its first-stage place. In a corpus of text
   and images, when no image is among the five and the reranker judged one relevant (0.4 or more), the best one takes
   the last place; the first place does not change.
6. **Delivery plan.** The gateway decides what the chosen reader can take. What it cannot take leaves the prompt and
   the citation list together, with a reason. What it takes only in part is recorded (section 5). The audio and
   video reader takes one file: the recording a relevant speech passage came from, else the highest-ranked
   recording; or the retrieved time spans of the video a relevant speech passage was spoken in, else of the highest-ranked
   video (by default at most 4 spans and 60 s). Items in other files are not citable unless they have text, such as a
   speech passage, which then goes in the prompt. A time span that got none of the excerpt's frames is not claimed
   as shown. If that first file is gone or its spans cannot be cut, no other is put in its place. The response
   records what was sent (`media_delivery`): the form, the files, the times, and which speech went as text.
   Video is cited by the stretches that were shown, one item each, not by a retrieved segment inside them; an item
   that covers the whole file says so (`covers_whole_source`). Such a citation says what the reader saw, not where
   in it an event happened. `reader_inputs` names, for each item, the form it took.
   An attached recording or video is sent whole. A question that asks for spoken words, with no transcript in
   evidence and no speech detected in the recording, abstains without calling the audio model.
   `MMR_TEMPORAL_VIDEO_HANDOFF=0` sends a retrieved video whole. An excerpt is deleted after the reply, unless
   `MMR_TEMPORAL_HANDOFF_DIR` names a folder to keep it in.
7. **Reading.** Requests carrying images go to the address in `GENERATION_VISION_URL` (MiniCPM-o); text goes to
   the text reader; audio and video go to MiniCPM-o's generate endpoints. A request makes at most four reader
   calls.
8. **Verification.** In the prompt each delivered item has a short label (`[E1]`, `[E2]`, …), so the reader does not
   have to copy a long ID. Labels in the reply are mapped back to the canonical IDs before the check, and callers only
   see canonical IDs. A reply must cite items that were delivered. One that cites nothing, or cites an unknown ID,
   is withheld. A reply that opens by saying the evidence does not answer is returned as an abstention. An optional
   numeric check reports without changing the answer. The lexical claim-status labels in `src/omni/` belong to the
   multi-channel endpoint, not to `/v1/search`.

**Paths that skip a stage**

| Request | Skips |
|---|---|
| Supplied context (a table or passage sent with the question) | retrieval |
| Attachments, with no corpus or document named | retrieval |
| A request for a transcript | the reader |
| `retrieval_only` | the reader |
| Nothing relevant (page corpora) or nothing readable | the reader |

## 4. Authorization boundaries

`MMR_MEDIA_ROOTS` lists the folders whose files may reach a model. Unset means none. Root, system and home
directories are refused, and a link that leads outside an approved folder is refused. The same function runs at
four points (①–④ above), so the policy does not depend on how a candidate arrived: from the index, page
expansion, audio search, a fallback, a cache or a replay. Path aliases in metadata are removed, and an item left
with neither approved media nor text is dropped with `UNAVAILABLE_MEDIA_EVIDENCE_WITHHELD`.

This authorizes **files, not people**. It does not cover:

- per-caller permissions unless configured: by default any accepted API key can search every indexed corpus and
  `filters` are chosen by the caller. With `MMR_PRINCIPALS_FILE` each key reads only its corpora, per whole corpus
  ([operations](release/PILOT_OPERATIONS.md#corpus-permissions)), checked offline only;
- the time between the check and the model server's read (`MiniCPM-o` opens paths itself);
- the older agent loop in `src/agent/`, which no API request runs and whose search helpers lack the check.

## 5. Representation, budgets and omission

- **Reranker input** is recorded per candidate: `SERIALIZED` (media sent), `TEXT_ONLY`, or
  `REFERENCE_NOT_SERIALIZED` (there was a media reference and no media went).
- **Reader text** is packed into 12,000 characters shared among the selected items, at least 1,200 each; longer
  items are cut and marked, and each cut is recorded with the item's character count and the count sent. A
  token-aware packager that records what it omits is opt-in.
- **Reader images:** one per request by default.

```mermaid
flowchart TD
    C["Candidate"] -->|"authorized"| R["Ranked"]
    C -.->|"refused, no text"| W1["Dropped before ranking<br/>(operator log and trace)"]
    R -->|"top 5"| S["Selected"]
    R -.->|"below the cut"| N["Not selected"]
    S -->|"reader can take it"| D["Delivered, whole or in part:<br/>in the request, citable"]
    S -.->|"reader cannot"| W2["Withheld with a reason,<br/>no citation token"]
    D -.->|"not observable"| U["Used by the model?"]
```

| Reason on a withheld item | Meaning |
|---|---|
| `IMAGE_BUDGET_EXHAUSTED` | More pictures than the reader takes |
| `HANDOFF_DISABLED`, `VISION_READER_NOT_CONFIGURED`, `VISION_READER_UNAVAILABLE` | An image-only item on a route that sends text |
| `READER_CONTRACT_UNSUPPORTED` | The typed answer format is on, and the vision reader does not offer it |
| `MEDIA_OUTSIDE_ALLOWED_ROOTS`, `MEDIA_FILE_MISSING` | The file may not be read, or is gone |
| `UNSUPPORTED_REPRESENTATION`, `NO_READABLE_CONTENT` | Nothing in the item that this reader can take |
| `AUDIO_NOT_SENT`, `VIDEO_NOT_SENT`, `IMAGE_NOT_SENT` | The audio and video reader takes one file, and this item's media is not in it |
| `EXCERPT_LIMIT` | Its time span did not fit in the one video excerpt |
| `TOP_MATCH_UNAVAILABLE`, `VIDEO_EXCERPT_FAILED` | The best match's file was gone, or its spans could not be cut; nothing was put in its place |

An item cut to nothing when a context-length refusal forces a smaller budget is withheld too
(`CONTEXT_BUDGET_OMITTED`).

**Delivered in part** is a different state: the item stays citable, and the record says what was not sent.

| Record | Meaning |
|---|---|
| `IMAGE_NOT_SENT`, with a cause | The item has a page image and only its text went: the route sends text, the image limit was used, or the file was refused or missing |
| `AUDIO_NOT_SENT`, `VIDEO_NOT_SENT` | The item has a recording or clip and only its text went: the route sends text, or another file was sent |
| shortened text | The characters the item had and the characters sent, counted without markers or wrappers, from the prompt actually sent |

None of this says that the text sent supports an answer: a page number that reaches the reader is "delivered".

**What the caller sees** are public telemetry counts (`reader_withheld_count`, `reader_partial_count`,
`reader_truncated_count`, `reader_image_handoff_count`) and, when evidence is returned, a mark on each affected
item. A declined answer returns only the counts. **Operators** additionally see fallback codes, refused files and the
packing record. A file refused before ranking, with no text to deliver, is not reported to the caller at all.

## 6. Where delivery cannot be observed

- A video reaches `MiniCPM-o` as frames sampled from the file it is given, without sound. An event shorter than the
  gap between sampled frames can be missed even when its time span was sent.
- Inside a model server, decoding, preprocessing and use are invisible to the gateway. Matching bytes prove what
  was sent, not what was looked at. A token count shows payload size, and `MiniCPM-o` returns none.
- The record says an item was put into a request. Nothing says the model used it.

## 7. Configured reference and tested deployment

| | Reference configuration in this repository | What the live runs used |
|---|---|---|
| Text reader | `Qwen3.8-27B`, BF16, text only, port 8003 (the `generation` profile, not launched as written) | A running vLLM 0.28.0 server of the same model and revision, shared with another application, with image input enabled; the gateway sent it no images |
| Guided-output config | set in the profile | not set |
| Vision, audio, video | `MiniCPM-o 4.5` from `deploy/minicpmo45`, port 8004 | The same revision, from a copy of the server that differs only in how it finds the weights |
| Reranking images | `MMR_RERANK_IMAGES=none` (`config/runtime.env`) | the same |
| Typed JSON answers | opt-in (`MMR_PROTOTYPE_TYPED_READER_CONTRACT=1`, prototype only) | off |
| Call limits (acceptance runs) | defaults: 8 active requests, 60 s deadline, 4 reader calls | 1 active request, 180 s deadline, 1 reader call, no retries |
| Hardware | not specified | one host with 8 A100 80 GB GPUs, two of them used |

The column describes the functional acceptance runs. The later dataset, regression, held-back and performance runs
used the same model revisions, with the media model reading images, on the same host while other users' work ran on
it; their budgets are stated with each result in the [evaluation summary](EVALUATION_SUMMARY.md).

Details: [deployment profile](release/DEPLOYMENT_PROFILE.md) and [reference reader](release/REFERENCE_READER.md).

## 8. Design decisions

"Compared" says whether the alternatives were measured against each other. Claim IDs refer to the
[claims ledger](release/PUBLIC_CLAIMS_LEDGER.md). Historical results came from earlier code and readers and do not
measure the released system.

| # | Decision | Chosen | Compared |
|---|---|---|---|
| D1 | Retrieval channels | Per corpus kind: hybrid for text, dense for pages | Partly (development data) |
| D2 | One pass or agentic | One pass | **No** |
| D3 | Pictures or their text | Decided per stage | Embedding and reranking yes; reading no |
| D4 | One reader or two | Two | **No**; it followed from constraints |
| D5 | Images per request | One | Yes, with an earlier reader |
| D6 | Hand over or leave out | Leave out, and say so | Yes, synthetic |
| D7 | Where to authorize | At every boundary | Yes, fault injection |
| D8 | Caching | Embeddings and probe reuse on; rerank cache off | Yes, performance run |
| D9 | Typed or free answers | Free text with citations | Historical only |
| D10 | Delivery records or semantic checks | Delivery records | **No** semantic checker tried |
| D11 | Qualify or keep optimizing | Fixed rules, then stop | Not applicable |

### D1. Hybrid or single-channel retrieval

- **Requirement:** find passages by meaning and by exact terms; find pages by what they show and say.
- **Alternatives:** dense only; keyword only; both with rank fusion.
- **Chosen:** text corpora fuse dense and BM25; document-page corpora use dense search alone unless the registry
  says otherwise.
- **Buys:** exact terms in text; on pages, it stops weak keyword matches over recognised text from pushing good
  pages out of the pool.
- **Costs and failure modes:** fusion and truncation can drop needed items: in an earlier experiment, complete
  support fell from 120 to 85 of 200 questions at fusion (C-FUN-1).
- **Evidence:** the page default rests on a development comparison noted beside the code
  (`src/search/corpus_registry.py`); it is not among the released claims.
- **Open:** no controlled comparison shows either setting is best for a new corpus.

### D2. One pass or agentic retrieval

- **Requirement:** bounded, countable model work, and a lost item that can be traced to one stage.
- **Alternatives:** several retrieval steps under a planner (an agent loop exists in `src/agent/`, unused by the
  APIs).
- **Chosen:** one question, one pass, no conversation memory. The project also set out not to add agents without
  need.
- **Costs:** a question that needs a second look ("see the next sheet") gets only what one pass and optional page
  expansion bring in.
- **Evidence:** none. No agentic design was built to compare.
- **Open:** whether multiple steps would answer more questions here.

### D3. Native pictures or text representations

- **Requirement:** let pictures count where text does not carry the content, at a bearable cost.
- **Alternatives:** send pictures everywhere; send text or captions only; decide by stage and by what the item
  has.
- **Chosen:** *embedding* sums the image and text vectors of a page; *reranking* judges text-bearing pages on text
  and textless items on their pixels; *reading* sends a picture only on the image route.
- **Buys:** textless items are never ranked blank; text-bearing pages do not pay for pixel reranking.
- **Costs:** an image-only page is not read on a text question; vision requests queue on one server.
- **Evidence:** when items without text reached the reranker blank, ties and instability followed (C-M21-1,
  historical; sending images also cost 4.38× P95 reranker latency). The vector sum and the text-only reranking
  default rest on development comparisons noted beside the code (`scripts/ingest_corpus.py`,
  `config/runtime.env`), not among the released claims.
- **Open:** captions or OCR text in place of pixels for reading were not compared.

### D4. Dedicated text and multimodal readers, or one reader

- **Requirement:** answer from text, pictures and sound on self-hosted, shared GPUs.
- **Alternatives:** one multimodal model on every route; a separate text reader.
- **Chosen:** two readers.
- **How it came about:** this was not a quality comparison. The reader changed during development, the
  `Qwen3.8-27B` server adopted for it served text only, and image requests stayed with `MiniCPM-o`, which already
  handled audio and video.
- **Costs:** image, audio and video questions share one server; the split creates the image-only-page gap.
- **Evidence:** both models read one pictured fact on 4 of 4 synthetic cards (C-M44-1). Both attempts to close the
  gap were rejected (D6).
- **Open:** no like-for-like quality comparison for image questions.

### D5. One image per request, or several

- **Requirement:** give the reader the pictures that carry evidence within token and latency limits.
- **Alternatives:** one; up to five.
- **Chosen:** one by default.
- **Costs:** a second pictured page is withheld with `IMAGE_BUDGET_EXHAUSTED`.
- **Evidence (historical, `Qwen3.5-9B`, 38 matched pairs):** with five, complete support 4 → 10 of 38 and exact
  match 8 → 11 of 38 (p = 0.25), at 23.6% more input tokens and 24.9% higher reader P95; the run missed its
  preset gate (C-IMG-1). Not adopted.
- **Open:** not re-measured with the released readers.

### D6. Hand an unreadable page to a reader, or leave it out

- **Requirement:** do not cite what the reader could not see.
- **Alternatives:** hand the request to the vision reader; attach the image to the text reader; run OCR at query
  time (rejected as a new stage, not tested; OCR at ingestion is separate, section 2); leave the page out and report it.
- **Chosen:** leave it out, remove its citation token, count it, mark it.
- **Buys:** behaviour the gateway can enforce and tests can check.
- **Costs:** such questions go unanswered.
- **Evidence:** the hand-off gained 0 and regressed 1 of 11 cases (C-HAND-1). Attaching the image answered 8 of
  10 image-only questions but answered 4 of 5 unanswerable ones (C-M44-2). In a live run 19 of 20 cases withheld a
  page and none cited it (C-HAND-2).
- **Open:** a prompt that says what to do when the image does not help was not tried.

### D7. Authorize at entry, or at every boundary

- **Requirement:** no file outside approved folders reaches a model, however the candidate arrived.
- **Alternatives:** check when candidates come in; check wherever a file is about to be ranked or read.
- **Chosen:** every boundary.
- **Buys:** covers caches, replays, aliases, page expansion and the default audio search.
- **Costs:** about 4 µs per text candidate and 146–170 µs per image candidate, warm (C-PERF-1); the
  check-to-read window remains.
- **Evidence:** 7 of 7 reproduced leaks closed, 6 of 6 controls unchanged, 11 of 11 approved deliveries kept
  (C-SEC-1 to C-SEC-4).

### D8. Caching and repeated requests

- **Requirement:** do not pay twice for identical work, and never serve one caller's ranking to another who may not
  see the same evidence.
- **Chosen:** query vectors are cached in process (2,048 entries); the ranking from a routing probe is reused when it
  covered exactly the same pool; the reranker result cache is off by default, serves only text-only reranker inputs,
  and is keyed by the question, the candidates' content, the model identity and the permission context.
- **Evidence:** on 69 repeated questions the embedding cache removed all 53 embedding calls; the reranker cache
  removed all 49 reranker calls and returned identical evidence 69 of 69 times, against 58 to 60 without it. Median
  time at four requests at once moved 4.0% (C-CACHE-2, C-CACHE-3). Probe reuse cannot change a ranking, since pool
  and settings are identical.
- **Why it stays off:** reranking is a small part of a request, concurrent identical misses raced in an earlier run
  (C-CACHE-1), and the cache changes behaviour: it freezes the first ranking of a reranker that does not repeat
  exactly.
- **Open:** hit rates on real traffic.

### D9. Typed JSON answers, or free text with citations

- **Chosen:** free text with bracketed citations. The prototype asks for typed JSON only when told to; it was on by
  default there until after the released code, and was never run live.
- **Evidence:** in an earlier evaluation the typed format changed measured exact match from 0 to 52 of 92 because
  answers could be parsed; it is not evidence of better reasoning (C-CON-1).
- **Costs:** the `MiniCPM-o` server does not enforce the format.

### D10. Delivery records, or semantic grounding

- **Requirement:** let an operator see what reached the reader and keep citations honest.
- **Alternatives:** check that sources entail the answer; record delivery and check citation identity.
- **Chosen:** delivery records and identity checks. No semantic verification is claimed.
- **Costs:** a cited answer can still be wrong. All four answers invented with an image attached passed the
  citation check (C-M44-2).

### D11. Qualify against fixed rules, or keep optimizing

- **Chosen:** fixed protocols with stop rules; a change that fails its own rule is not adopted, and a failed
  qualification is recorded as failed.
- **Buys:** claims that can be stated with their scope.
- **Costs:** known gaps stay open, and this release is not qualified. Rejected or left off: images for every rerank
  candidate, five images per request, the rerank cache, both page hand-offs, OCR of near-empty pages.
- **Evidence:** C-ACC-1, C-ACC-2, C-REQ-1, C-QUAL-1.

## 9. Engineering contributions

None of the underlying methods is new: retrieval, fusion, reranking, sound and vision encoders and model serving are
standard parts. Each contribution is about what happens between them, and is set out the same way. Numbers carry the
[build and conditions](EVALUATION_SUMMARY.md#builds-models-and-conditions) they were measured under. "Regression
run" means cases that had already exposed the defect; "held-back run" means cases kept from the implementation work.

### C1. Modality-aware retrieval and physical delivery of evidence

- **Problem.** A corpus mixes passages, tables, page images, sound and video. Evidence that was found is not evidence
  that was read: the reader can receive a text stub, a different file, or nothing, while the logs say retrieval
  succeeded.
- **What failed before.** Passages outscored pictures in one shared vector search: on a public text-table-image set,
  0 of 45 supporting images were retrieved with a short list and 3 of 45 with reranking. A page that was only an image
  reached a text reader as an empty block with a citation token. A reranker ranked blank documents in place of
  pictures while reporting `APPLIED`.
- **Alternatives.** A fixed quota per modality on every request (forces irrelevant media into the prompt); handing the
  request to the vision reader (tried: 0 gains, 1 regression of 11); attaching the image to the text reader (tried:
  8 of 10 image-only questions answered, but 4 of 5 unanswerable ones too).
- **Mechanism.** One bounded image-only search when pictures are under-represented; a judged-relevant picture takes
  the last evidence place only; a delivery plan per reader in which whatever is not sent loses its citation and is
  named with a reason, and whatever is sent in part is recorded (section 5). `src/gateway/native_delivery.py`,
  `src/gateway/reader_delivery.py`.
- **Method.** Fault injection with stand-in clients that record what they receive; paired live runs with rules fixed
  first; the regression run (96 cases, two builds); the held-back run (90 cases, two builds).
- **Measured.** Regression run: images crowded out of mixed search no longer observed in 25 of 30 cases (7 before).
  Held-back run: complete support retrieved 52 → 58 of 69, correct media delivered 22 → 38 of 60, correct and
  supported 38 → 49 of 84.
- **Costs and limits.** An extra vector query; pictures displace the lowest passages; sending more pictures moved most
  mixed questions to the slower vision model (+57% median on the regression run). Questions needing several kinds of
  source remain weak (3 of 25 correct and supported); of 15 image questions, all supporting images were sent in 5.
  The 0.4 relevance threshold was characterised on speech passages, not pictures.
- **Reproduce.** `tests/test_reader_representation.py`, `tests/test_m511_corrections.py`,
  `tests/test_native_evidence_delivery.py`, `tests/test_m477_evidence_handoff.py` (no model needed);
  [boundary traces](release/evidence/). The dataset numbers need data that is not published.

### C2. Temporal alignment of audio and video

- **Problem.** Recordings are indexed as windows and speech as passages with times. If the window that is played does
  not hold the words beside it, a fluent answer is about something else.
- **What failed before.** Of 25 replies whose leading transcript passage the system itself judged relevant, the
  played window covered it in 3, was another recording in 14 and another time in 8: windows were chosen by how they
  sound. Video excerpts of 2 frames-per-second files failed by seeking past the last frame, so text-and-video
  questions were answered from text alone.
- **Alternatives.** Play whatever window ranked; send whole files (cost and reader limits); cut exact excerpts from
  the source (a new media pipeline, not built).
- **Mechanism.** Passages take evidence places by judged relevance; when no retrieved window holds the leading
  passage, one filtered read by file and time fetches the window that holds most of it; a video is sent as sampled
  frames of the retrieved spans (at most 4 spans, 60 s) and cited by the stretches actually shown; frame times are
  clamped to the file. `src/gateway/native_delivery.py`, `src/gateway/temporal_video_handoff.py`.
- **Method.** The media actually sent was compared with the source: audio by cross-correlation, video by matching
  frames and times.
- **Measured.** Regression run: at least half of the leading relevant passage played in 20 of 20 cases with evidence
  (0 of 22 before; median share 0.75), video excerpt failures 6 → 0. Held-back run: the played recording overlapped the
  leading passage in 15 of 15.
- **Costs and limits.** One window or one video per request, so a long passage is only partly played: median coverage
  of the reference span was 0.33 on held-back cases, below the 0.50 required. A file named in the question is ignored
  (the named recording was played in 3 of 10). Video carries no sound, and events between sampled frames can be
  missed. Real video has been checked on very few cases. Several windows of one video go out as a single clip, so the
  model cannot tell them apart: in the demonstration a right answer cited the window that did not show it.
- **Reproduce.** `tests/test_m477_evidence_handoff.py`, `tests/test_m511_corrections.py`,
  `tests/test_m16_e_temporal_handoff.py`, `tests/test_av_speech_and_retrieval.py`; the demonstration's video has a
  marked interval the excerpt must overlap ([guide](DEMONSTRATION_GUIDE.md)).

### C3. Request-local citation labels with strict verification

- **Problem.** An answer should be released only if it cites what was delivered. A strict check on long canonical IDs
  (for example `av:<hash>#speech12000-20000`) turns a model's copying error into a withheld correct answer.
- **What failed before.** In the regression run, three answerable questions were withheld for missing or invalid
  citations although the right passage had been sent.
- **Alternatives.** Accept near matches (weakens the check); retry the call (cost, and no guarantee); shorten the
  canonical IDs themselves (breaks stored citations); require typed JSON output (the media model's server does not
  enforce it).
- **Mechanism.** Each request labels delivered items `E1`, `E2`, …; if the question or evidence already brackets
  those, another prefix is used, so quoted text cannot be read as citing. Labels are mapped back to canonical IDs
  before anything reads the reply. An unknown label or ID still withholds the answer, and callers never see labels.
  `src/gateway/citation_handles.py`.
- **Method.** Controller tests with stand-in readers; a 30-request live comparison with and without the change.
- **Measured.** The three previously withheld answers were released 6 of 6 times with the intended source (withheld
  6 of 6 before); requests containing a miswritten ID fell from 7 to 0; no label appeared in a public reply.
- **Costs and limits.** The check proves identity, not support: every released answer on the public datasets passed
  it, including invented ones. In one comparison case the answer cited only the table although the picture supplied
  the fact. The comparison failed its own "identical evidence" rule because the reranker does not repeat exactly.
  Shorter outputs in the performance run are consistent with the labels, but no run isolated that.
- **Reproduce.** `tests/test_citation_handles.py`, `tests/test_citation_parsing.py`,
  `tests/test_p7_11_citation_and_safety.py`.

### C4. Task-aware model orchestration

- **Problem.** On self-hosted GPUs no single model serves every modality well at reasonable cost, every call is
  expensive, and sending a request to a model that cannot answer it produces either a wasted call or an invention.
- **What failed before.** A question about a silent clip retrieved a steady tone and the audio model "heard" an
  opening time. A text file attached as an image was forwarded to the vision model and the corpus answered.
- **Alternatives.** One multimodal reader for everything (not compared); a model call to route every question; route
  by keywords; transcribe all sound and answer from text.
- **Mechanism.** Route by what is attached, then by the corpus kind, then rules, a retrieval probe or one router call.
  Text and tables go to `Qwen3.8-27B`; images, sound and video to `MiniCPM-o`; long attached speech is transcribed and
  read as text. Deterministic guards run before any model call: attachments are opened and checked; a question that
  needs words from audio with no detected speech abstains. Calls per request are bounded.
- **Method.** Controller and API tests; regression probes; the held-back run's gates.
- **Measured.** Malformed input refused before any model call in 9 of 9 cases; speech questions on clips without
  speech abstained unasked in 7 of 7 (regression) and 2 of 2 (held-back); no request used more than 9 model calls.
- **Costs and limits.** The two-reader split came from what was available, not from a quality comparison. Images,
  sound and video queue on one server. The speech guard depends on wording and voice detection, and covers no other
  kind of invention. Text with one of images, sound or video is the only mixed input; audio with video is refused,
  with a message that wrongly speaks of a budget.
- **Reproduce.** `tests/test_m511_corrections.py`, `tests/test_named_corpus_attachments.py`,
  `tests/test_request_wide_minicpm_budget.py`, `tests/test_attachment_evidence.py`, `tests/test_api_security.py`.

### C5. Resource-aware profiling and cache design

- **Problem.** Which optimisation is worth its complexity on shared GPUs, and whether a cache changes what users see.
- **What failed before.** A remembered figure, 51.9% lower median latency from reranker caching, came from an older
  reader and setup. Runs stopped at free-memory floors while model servers grew.
- **Alternatives.** An answer cache (not built: invalidation and correctness); caching reranker results by default;
  releasing allocator memory after every call (unmeasured latency cost); trusting a fixed memory floor.
- **Mechanism.** In-process query-embedding cache; opt-in reranker cache keyed to everything that reaches the model;
  allocator memory reported by the media server's health check, with an optional limit left off; a GPU free-memory
  check before each demonstration request.
- **Method.** 880 requests on the final build: each question repeated under three cache settings, the historical
  measurement's shape replayed, load blocks at 1 and 4, memory sampled every second; cache behaviour across
  permissions checked offline.
- **Measured.** Embedding calls on repeats 53 → 0; reranker calls 49 → 0 with identical evidence; historical replay
  72 → 32 reranker calls (−55.6%) with −4.0% median at four at once; generation is most of every request; memory
  peaks of 34 to 35 GiB for the reranker and media servers; a 3 GiB floor failed a 6.5 GiB page.
- **Costs and limits.** The optimisation that works (fewer calls) barely changes latency here, so the finding is where
  not to spend effort. Caches are per process. One evening on shared hardware, mostly under another job's load.
  Eight requests at once was not measured.
- **Reproduce.** `tests/test_m15_g6.py`, `tests/test_m15_g7.py`, `tests/test_controller_retrieval_fixes.py` for cache
  behaviour; the measurements need a deployment and are recorded in the [evaluation summary](EVALUATION_SUMMARY.md#q19-where-does-the-time-go).
