# Omni-RAG — System Design Brief

*5–10 minute engineering overview for senior MLE, Applied Scientist, and ML Systems Engineering reviewers. This brief synthesizes the codebase and closed evaluations as of December 2026 without duplicating the full [architecture](ARCHITECTURE_AND_TRADEOFFS.md) or [evaluation summary](EVALUATION_SUMMARY.md).*

> **Status:** Research prototype, **not production-ready**. The final build (`0ade356`) met **13 of 18** predeclared held-back qualification thresholds and so did not qualify. Dataset and qualification answers were scored by a blinded **AI judge, not humans**.

---

## 1. Motivation and Problem Definition

Enterprise and technical question answering spans text, tables, scanned PDFs, standalone images, audio recordings, and video. In building Omni-RAG on self-hosted models, the central bottleneck was rarely vector search alone. Instead, **evidence silently disappeared or degraded between retrieval and the reader while every service reported HTTP 200**:

- A reranker scored **blank documents** in place of image candidates whose folder paths had been stripped (1,845/4,000 tied scores; status `APPLIED`).
- A folder allow-list dropped legitimate images at one entry point while **7 other code paths** leaked unapproved server paths to model clients.
- Selected scanned pages reached a text-only reader as **empty, citable blocks**.
- For spoken questions, the played audio window contained the matched transcript sentence in only **3 of 25** replies.
- On MultiModalQA, **8 of 9** correct answers lacked the supporting picture in the reader request.

Omni-RAG therefore decomposes failure into four distinct stages—**retrieval**, **selection**, **physical delivery**, and **reader failure**—and enforces one invariant on `/v1/search`: *every selected item either reaches its reader in an authorized, usable representation or is withheld with an explicit reason and no citation token.*

---

## 2. Requirements

**Functional:** Single-turn QA across text, tables, scanned pages, images, audio, speech, and video; direct attachment QA and corpus-grounded RAG; source citations (document, page, or time range) or explicit abstention; per-request delivery and degradation accounting.

**Non-functional:** Self-hosted models only (no external inference APIs); bounded queues, deadlines, request sizes, and per-request model-call budgets on shared A100 GPUs; explicit media-folder authorization (`MMR_MEDIA_ROOTS`); loopback-only defaults without API keys; reproducible CPU-only regression verification without GPUs or restricted datasets.

**Explicit non-goals:** Multi-turn memory, autonomous multi-step agents on the request path, fine-grained multi-tenant RBAC, semantic entailment verification, and arbitrary cross-modal synthesis across more than two modalities.

---

## 3. End-to-End Architecture

```mermaid
flowchart TD
    subgraph Ingest["Offline / Upload Ingestion"]
      M["Text, Tables, PDFs,<br/>Images, Audio, Video"] --> SEG["Segment: passages, pages,<br/>8 s sound & 10 s video windows,<br/>MiniCPM-o speech transcripts"]
      SEG --> EMB["Embed: Qwen3-VL-2B<br/>(text/pixels/frames), CLAP (sound)"]
      EMB --> Q[("Qdrant:<br/>dense + BM25 + media")]
    end

    REQ["Question (+ optional attachment<br/>or source_context)"] --> ADM["Gateway (api.main):<br/>auth, limits, queue, deadline,<br/>attachment format verification"]
    ADM --> RT["Route by attachment,<br/>corpus kind, or probe"]
    RT --> RET["Hybrid retrieval & RRF<br/>(+ bounded image/speech recall)"]
    Q --> RET
    RET --> AUTH["Authorize media at every boundary<br/>(MMR_MEDIA_ROOTS)"]
    AUTH --> RR["Rerank (Qwen3-VL-Reranker-2B)<br/>text if >=200 chars, else image"]
    RR --> SEL["Select top 5<br/>(bounded image/speech places)"]
    SEL --> PLAN["Delivery plan:<br/>deliver / partial / withhold + reason"]
    PLAN --> TXT["Qwen3.8-27B<br/>(vLLM, text-only)"]
    PLAN --> MM["MiniCPM-o 4.5<br/>(images, audio, video; 1 req/time)"]
    TXT --> VER["Restore E1..En labels to IDs;<br/>strict delivered-only citation check"]
    MM --> VER
    VER --> OUT["Cited answer or typed abstention<br/>+ delivery & usage telemetry"]
```

FastAPI (`api.main:app`) holds **zero model weights** and executes every `/v1/search` call through `ProductionMultimodalController` (`src/gateway/production_controller.py`). The controller is split by stage: `production_controller.py` orchestrates a request, and the stages live in `controller_routing.py`, `controller_retrieval.py`, `controller_media.py` (media authorization), `controller_ranking.py`, `controller_answering.py` and `controller_responses.py`, with shared settings in `controller_support.py`. Ingestion produces passages, summed page image+text vectors, 8 s CLAP sound windows, 10 s video frame windows, and `MiniCPM-o` speech transcripts with timestamps. Retrieval fuses channels with RRF (`k=60`); document-page corpora use dense search plus a 0.5 reranker floor. Models run externally: `Qwen3.8-27B` handles text and tables; `MiniCPM-o 4.5` handles images, audio, video, and ASR, serving one request at a time.

Paths that skip stages: `source_context` and standalone attachments skip retrieval; `retrieval_only` and transcript requests skip the reader; page-floor failures and speech-absent audio guards abstain without calling a reader.

---

## 4. Differentiated Engineering Contributions

Dense search, BM25, RRF, vLLM, Qdrant, FastAPI, and Streamlit are off-the-shelf infrastructure. The project-specific engineering sits in five mechanisms along the evidence path:

1. **Physical delivery planning & bounded modality places** (`src/gateway/reader_delivery.py`, `native_delivery.py`) — helps reduce text passages crowding out images or speech, strips citation tokens from withheld items, and counts partial or truncated deliveries.
2. **Temporal audio/video alignment** (`native_delivery.py`, `temporal_video_handoff.py`) — triggers a filtered read by file and time when no sound window overlaps the leading speech passage, and cuts retrieved video spans (<=4 spans, <=60 s) as sampled frames cited by delivered range.
3. **Request-local citation handles** (`src/gateway/citation_handles.py`) — prompts use short labels (`E1`, `E2`, ... with collision-safe prefix fallback), mapped strictly back to canonical IDs before verification without fuzzy matching.
4. **Task-aware orchestration & pre-reader guards** — opens attachments with restricted decoders before dispatch, abstains on speech-seeking questions with no transcript or detected speech, and caps model calls per request.
5. **Resource-aware profiling & cache safety** — separates embedding/reranking cost from dominant generation latency, keys the opt-in reranker cache on query/content/model/permissions, and documents memory peaks rather than guessing floors.

---

## 5. Key Design Decisions and Trade-Offs

| Decision | Chosen | Basis | Main Trade-Off | Alternatives **Not** Evaluated |
|---|---|---|---|---|
| **One-pass vs. agentic** | Single pass | Engineering judgment | Predictable, countable calls; no second lookup | Multi-step planner (`src/agent/` is inactive) |
| **Two readers vs. one** | `Qwen3.8-27B` text + `MiniCPM-o` media | Serving constraint (text-only vLLM server) | Strong text reader, but media queuing + image-only page gap | Single multimodal reader for all routes |
| **Unreadable page handling** | Omit, strip citation, report reason | **Empirical** ([image-only page test](EVALUATION_SUMMARY.md#q7-can-a-selected-page-that-is-only-an-image-be-read-on-a-text-question) and hand-off A/B) | Honest abstention; image-only pages go unanswered | Prompt tuned for explicit image abstention |
| **Reranker representation** | Text if >=200 chars; pixels if textless | **Empirical** ([reranker study](EVALUATION_SUMMARY.md#q2-did-the-reranker-receive-the-images-it-was-ranking): 1,845→31 ties, 4.38× P95 for all-pixel) | Avoids blank ranking at lower cost; misses figures beside long text | Caption/OCR-only reading |
| **Images per reader call** | 1 by default | **Empirical** ([image-count study](EVALUATION_SUMMARY.md#q4-would-more-images-per-request-help), `Qwen3.5-9B`: 8→11/38 EM, +24% tokens, +25% P95) | Controls cost; second relevant page withheld | Re-test on `Qwen3.8-27B` |
| **Authorization placement** | Check at all 4 boundaries | **Empirical** fault injection (7/7 reproduced bypasses closed under tested conditions, ~150 µs/image) | Closes tested alias/cache bypasses; TOCTOU window remains | Sandboxed proxy read layer |
| **Citation matching** | Short labels + exact verifier | **Empirical** (6/6 recovered; 7→0/30 miscopied IDs) | Zero verifier loosening; identity ≠ semantic support | Retry-on-bad-citation loop |
| **Reranker result cache** | Off by default (`embed` cache ON) | **Empirical** ([cache replay](EVALUATION_SUMMARY.md#q20-what-do-the-caches-save): 49→0 calls, −4.0% P50 replay) | Avoids freezing non-deterministic ranking; pays repeat calls | Distributed shared cache |
| **Short-clip audio index** | Windows kept for timestamps | **Empirical** Clotho IR (`#w00` 59.7% vs merged 58.9% Hit@10) | 2.6× more vectors than 1-vector mean; supports timestamps | Adaptive length-based policy |

---

## 6. Evaluation Summary

Results span **different builds and evidence classes**—never pool them into one accuracy figure. All open-ended correctness judgments used a blinded **AI judge (not human review)**.

- **Public-dataset benchmark (`37bf532`, earlier build):** HotpotQA 47/50, DocVQA 15/25, ViDoRe finance 12/25, adapted MIT OCW 28/40, NExT-GQA 19/35, MultiModalQA 9/30 (**only 1/9 had full supporting-image delivery**), Clotho-AQA 22/25 (clip supplied). A frozen pre-run scorer collapsed to 9/205 and 10/205 due to format/task-type bugs and was preserved alongside the corrected format-aware scorer.
- **Clotho acoustic IR (`37bf532`, CPU CLAP, 661 clips / 124 locally unused queries):** Source-deduplicated window Hit@10 = 58.9%, mean-vector = 59.7%, first-10 s = 59.7% (**retracted** an earlier claim that 10 s truncation hurts accuracy).
- **Held-back qualification (`37bf532` → `0ade356`, 90 paired cases, 13 query-exposed; this held-back set is now used up):** **did not qualify (13/18 thresholds).** Delivery improved sharply—complete support 52→58/69, correct media 22→38/60, correct-and-supported 38→49/84—while plain correctness showed no clear shift (46→49/85, `+7/−4`, `p=0.55`). Failed gates: named-file selection (3/10), target video (8/10), long-passage coverage (0.33 median vs 0.46 single-window ceiling), repeat stability (11/20), and speech (`+1/−2`).
- **Two rejected interventions:** Vision-reader hand-off (7→6/11, 0 gains); same-reader image attachment (0→8/10 image-only, but 0→4/5 unanswerable hallucinated).
- **Performance, caching & memory (`0ade356`, 880 planned requests / 956 total sends including repeats, shared A100s):** Generation dominates every modality. Median latency on 34 paired questions moved from 7.0 s (GPU 6 at 99% external load) to 2.9 s (free; unplanned comparison). At `c=1→4` (busy), throughput rose +24% (0.135→0.168/s) at 3× P50 (7.4→22.5 s); `c=8` stalled on restarts. Replay caching removed 72→32 reranker calls (−55.6%) for **−4.0% P50**—retiring the historical **−51.9%** figure. Peaks reached 34.1 GiB (reranker) and 35.1 GiB (media); free memory hit 0.4 GiB, with 10 restarts and 11 OOM errors across the 956 sends (a 3 GiB floor failed a ~6.5 GiB page).
- **Reliability (historical builds `7ceb957` → `b497cad`, confirmed on `5d3d1ca`):** 7/7 reproduced media-leak bypasses blocked under tested conditions (11/11 approved kept); 71 boundary tests.
- **Live demonstration (`be92964`, runtime identical to `0ade356`):** 8/9 script and 7/8 Streamlit cases had the expected reply shape—**both video runs answered `"GATE CLOSED"` correctly yet cited a green-sign window** (0–10 s / 16–26 s instead of 72–106 s).

---

## 7. Production-Oriented Mechanisms & Reproducibility

Production-relevant mechanisms in place: API-key auth with loopback-only default, optional per-corpus principals (offline-verified), bounded admission queues/deadlines, body/media-duration limits, restricted attachment decoders, temporary-path sanitization, Prometheus `/metrics`, versioned ingestion, `pyproject.toml` + scoped Ruff/mypy CI (`static-checks`), forward/reverse portable suite (2,854 passing on CPU, zero GPUs/weights), and CPU-only Docker Compose (`qdrant:v1.19.1` + non-root `gateway`).

**Reproducibility limits:** External engineers can reproduce CPU tests, static checks, boundary fault injection, and Compose Mode 1/2 wiring. Public-dataset, held-back, and GPU performance runs cannot be recomputed from the repo (mixed dataset licences, private traces, shared A100s).

---

## 8. Limitations and Prioritized Next Steps

**Key limitations:** Mixed-source answering is weak (3/25 correct-and-supported); file names in queries are ignored (3/10); multi-window video clips have no per-window boundary marker (wrong video citation in live demo); structural citation check ≠ semantic entailment; non-speech hums can hallucinate ASR words; no prompt-injection resistance, availability SLA, or `c=8` capacity claim; the `PyMuPDF` dependency is AGPL-3.0 or commercial, so distributing or hosting the system means meeting those terms (the project's own code is Apache-2.0).

**Prioritized next steps:**
1. **Dedicated GPU for `MiniCPM-o 4.5`** + allocation-sized VRAM floor (>8–10 GiB) — expected to reduce OOM restart risk and head-of-line queuing; requires validation under load.
2. **Per-window visual/temporal markers (or one clip per label)** for multi-window video delivery so readers can cite the exact frames they used.
3. **Named-source resolution & second audio window** for questions referencing a file or long spoken span.
4. **Human-adjudicated fresh held-out set** (the current held-back set is used up) before any accuracy or qualification claim.
5. **Replace `PyMuPDF`** (for example with pypdfium2 and pypdf) if a fully permissive dependency stack is needed.
