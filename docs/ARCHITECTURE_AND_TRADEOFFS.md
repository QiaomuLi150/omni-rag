# Architecture and trade-offs

How a request moves through Omni-RAG, where evidence can be dropped or withheld, and why the main design choices
were made. It describes the code of this release as written, not a target design.

[Project overview](PROJECT_OVERVIEW.md) · [Evaluation summary](EVALUATION_SUMMARY.md) ·
[Article](article/ARTICLE.md)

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
| Audio and video | upload through the prototype API | overlapping windows (audio 8 s, video 10 s), with a transcript when speech is recognised; at most 180 s per file and 24 windows per build | sound (CLAP), video frames and transcript (Qwen3-VL) | frames or transcript; audio with neither keeps its first-stage place | the chosen clip or frames, or the transcript |
| Files attached to a question | sent with the request | nothing | not searched | not ranked when all of them are delivered | the image, audio or sampled frames; long speech as a transcript |

**OCR happens at ingestion, never at query time.** It needs the separate document-parsing environment. With
`--ocr auto` it reads pages with no text layer, and image pages whose layer is nearly empty (at most 32 characters
besides spaces, images over at least half the page), such as a scan that carries only its page number. The OCR text
is used only if it reads more than the layer held; the payload marks it and keeps the replaced text. The earlier
policy, still available as `--ocr missing-only`, skipped any page with a non-empty layer. The change affects what is
indexed: an existing index is unchanged until it is rebuilt with `--replace`.

- *Historical benchmark:* on a scanned copy of one 10-page paper (clean 200 dpi renders, 24 questions fixed in
  advance), OCR raised first-stage hit@1 from 0.50 to 0.83, and reranked hit@1 from 0.83 to 0.96. This measured
  pages with no text layer at all, not the nearly empty ones, and says nothing about answers.
- The live acceptance runs built their corpora with `--ocr off`, on purpose: their stored-page cases test the
  delivery of pages that have no text.
- The reranker judges a candidate with 200 or more characters of text on that text, and one with less on its image
  as well. A reader is not chosen by this threshold: a text route sends whatever text is stored, however short.

## 3. The request path

Requests do not all take one path. Some skip retrieval, some never reach a reader, and the audio and video paths
keep no record of what the reader was given (dashed).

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
    A4 -.->|"audio and video routes"| PICK["The route picks the clip or frames:<br/>no delivery record"]
    PLAN -->|"nothing readable"| ABS
    PLAN -->|"text only"| TXT["Text reader<br/>Qwen3.8-27B"]
    PLAN -->|"with images"| VIS["MiniCPM-o<br/>as vision reader"]
    PICK -.-> AV["MiniCPM-o<br/>audio or video"]
    TXT --> CHK["Citations limited to delivered items;<br/>recognised refusals become abstentions"]
    VIS --> CHK
    AV --> CHK
    CHK --> OUT["Cited answer, or typed abstention;<br/>generation calls counted by role"]
```

1. **Admission.** Without a configured key the gateway answers only loopback callers. Size and duration ceilings,
   a bounded queue (429 when full) and a request deadline (504) apply before any model work.
2. **Routing.** Attachments decide by type: video to the video route, an image to the image route, long speech to
   transcription and then the text reader, other audio to the audio route. Otherwise a corpus of one kind fixes the
   route: text to the text route; document pages or images to the image route, so even a plain-text question about a
   page corpus is read by the vision reader. For a mixed or default corpus, rules, a retrieval probe or one
   `MiniCPM-o` routing call settle it.
3. **Retrieval.** A Qwen3-VL query vector, with an instruction that depends on the corpus kind, searches the dense
   index; BM25 joins where the corpus weights it (text corpora by default, document-page corpora not). Media
   corpora add visual, sound and transcript channels. Channels are combined by reciprocal rank fusion (k = 60).
   Two extensions are off unless the request asks: a larger candidate set, and the pages before and after a hit
   (same document, same filters, text route only).
4. **Authorization and reranking.** Every media reference passes the folder policy before ranking. By default a
   candidate with 200 or more characters of text is judged on its text; an item without text is judged by its image
   or frames. If the reranker fails, the fused order is kept and the response says so.
5. **Relevance floor and selection.** On document-page corpora, if the best reranker score is below 0.5 the
   request abstains without calling a reader. Otherwise the top five are selected in rank order; experimental
   selectors are off.
6. **Delivery plan.** On the text, image and transcript routes the gateway decides what the chosen reader can take.
   What it cannot take leaves the prompt and the citation list together, with a reason. What it takes only in part
   is recorded (section 5).
7. **Reading.** Requests carrying images go to the address in `GENERATION_VISION_URL` (MiniCPM-o); text goes to
   the text reader; audio and video go to MiniCPM-o's generate endpoints. A request makes at most four reader
   calls.
8. **Verification.** A reply must cite items that were delivered. One that cites nothing, or cites an unknown ID,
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

- per-caller permissions: any accepted API key can search every indexed corpus, and `filters` are chosen by the
  caller;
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

An item cut to nothing when a context-length refusal forces a smaller budget is withheld too
(`CONTEXT_BUDGET_OMITTED`).

**Delivered in part** is a different state: the item stays citable, and the record says what was not sent.

| Record | Meaning |
|---|---|
| `IMAGE_NOT_SENT`, with a cause | The item has a page image and only its text went: the route sends text, the image limit was used, or the file was refused or missing |
| `AUDIO_NOT_SENT`, `VIDEO_NOT_SENT` | The item has a recording or clip and these routes send only its text |
| shortened text | The characters the item had and the characters sent, counted without markers or wrappers, from the prompt actually sent |

None of this says that the text sent supports an answer: a page number that reaches the reader is "delivered".

**What the caller sees** are public telemetry counts (`reader_withheld_count`, `reader_partial_count`,
`reader_truncated_count`, `reader_image_handoff_count`) and, when evidence is returned, a mark on each affected
item. A declined answer returns only the counts. **Operators** additionally see fallback codes, refused files and the
packing record. A file refused before ranking, with no text to deliver, is not reported to the caller at all.

## 6. Where delivery cannot be observed

- The audio and video routes choose their own representation and keep **no delivery record**.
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

Details: [deployment profile](release/DEPLOYMENT_PROFILE.md) and [reference reader](release/REFERENCE_READER.md).

## 8. Design decisions

"Compared" says whether the alternatives were measured against each other. Claim IDs refer to the
[claims ledger](../PUBLIC_CLAIMS_LEDGER.md). Historical results came from earlier code and readers and do not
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
| D8 | Caching | Embeddings and probe reuse on; rerank cache off | Partly |
| D9 | Typed or free answers | Free text with citations | Historical only |
| D10 | Delivery records or semantic checks | Delivery records | **No** semantic checker tried |
| D11 | Qualify or keep optimizing | Qualify, then stop | Not applicable |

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

- **Requirement:** do not pay twice for identical work.
- **Chosen:** query vectors are cached in process; the ranking from a routing probe is reused when it covered
  exactly the same pool; the cache of reranker results is off.
- **Evidence:** the rerank cache cut reranker calls from 36 to 19 on eight repeated cases, P95 latency barely
  moved, and concurrent identical misses raced (C-CACHE-1). Probe reuse cannot change a ranking, since pool and
  settings are identical.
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

### D11. Qualify the release, or keep optimizing

- **Chosen:** fixed protocols with stop rules; a change that fails its own rule is not adopted.
- **Buys:** claims that can be stated with their scope.
- **Costs:** known gaps stay open. Rejected or left off: images for every rerank candidate, five images per
  request, the rerank cache, both page hand-offs.
- **Evidence:** C-ACC-1, C-ACC-2, C-REQ-1.
- **Open:** no accuracy, latency or load evaluation of the released readers.
