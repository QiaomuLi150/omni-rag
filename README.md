# Omni-RAG

**Budgeted multimodal retrieval-augmented generation with evidence-delivery accounting, authorization boundaries, and stage-level failure observability.**

---

## 1. The Engineering Problem

Multimodal RAG systems rarely fail only at the language model. Across development diagnostics on this project, answers failed silently at intermediate pipeline boundaries:

- **Silent representation loss:** Image candidates reached the reranker as empty-text placeholders while telemetry still reported `rerank_status=APPLIED` (85–93% tied image scores in pre-release diagnostics).
- **Stage-level evidence drop:** Complete multi-piece support disappeared between retrieval, fusion, reranking, selection, and reader serialization without clear per-item reason codes.
- **Media authorization leaks:** Cached/replayed paths, metadata aliases, and expanded neighbouring pages could carry unapproved server-side files into model calls when guarded only at the first entry point.
- **Unbounded model dispatch:** Multimodal fallbacks, retries, and router probes could issue hidden provider requests outside a single caller-visible budget.

Omni-RAG focuses on **evidence delivery, observable failure boundaries, fail-closed media authorization, and budgeted local inference** rather than claiming leaderboard performance. The project introduces explicit evidence-delivery accounting and withholding explanations for supported reader routes, with documented limitations where delivery cannot be reliably established ([§15](#15-known-limitations-licensing-hold-and-future-work)).

---

## 2. Architecture and Request Lifecycle

```mermaid
flowchart LR
    U["Client / Streamlit UI"] --> G["FastAPI Gateway\n(auth, request & media limits)"]
    G --> R["Route Decision\n(text / image / audio / video)"]
    R --> RET["Retrieval & RRF Fusion\n(Qdrant + Qwen3-VL-Embedding-2B\n+ optional CLAP audio)"]
    RET --> AUTH1["Media Auth Gate\n(MMR_MEDIA_ROOTS)"]
    AUTH1 --> RRK["Reranker\n(Qwen3-VL-Reranker-2B)"]
    RRK --> SEL["Selection & Context Packaging\n(integrity & reason codes)"]
    SEL --> AUTH2["Pre-Reader Auth Gate"]
    AUTH2 -->|"text / tables / transcripts"| TXT["Text Reader\n(Qwen3.8-27B, BF16)"]
    AUTH2 -->|"images / scanned pages /\naudio / video / routing"| OMNI["Omni & Vision Reader\n(MiniCPM-o 4.5, BF16)"]
    TXT --> GRD["Grounding & Claim-Status\nGuard + Call Accounting"]
    OMNI --> GRD
    GRD --> U
```

**Request lifecycle:**
1. **Admission & auth:** API-key or loopback-only check (`api.main`); `api.prototype_main` requires `MMR_PROTOTYPE_API_KEY` (≥24 chars); request/media size and duration ceilings enforced before model calls.
2. **Retrieval & fusion:** Hybrid vector retrieval in Qdrant (`Qwen/Qwen3-VL-Embedding-2B`, optional `laion/clap-htsat-unfused` for native audio), fused with RRF.
3. **Authorization & reranking:** On the request paths the APIs serve, every candidate media reference (`image_path`, `media_path`, `frame_paths`, nested aliases, neighbouring pages) is checked against `MMR_MEDIA_ROOTS` before entering `Qwen/Qwen3-VL-Reranker-2B`.
4. **Selection & packaging:** On the text, image and transcript routes, items carry explicit delivery/integrity metadata (`SERIALIZED`, `TEXT_ONLY`, `REFERENCE_NOT_SERIALIZED`, `UNAVAILABLE_MEDIA_EVIDENCE_WITHHELD`, `EVIDENCE_OMITTED`, etc.). The audio and video routes keep no delivery record.
5. **Generation & accounting:** Text-only routes dispatch to `Qwen/Qwen3.8-27B`; image, audio, video, and ambiguous-route probes dispatch to `openbmb/MiniCPM-o-4_5`. Every attempted generation POST leaves the gateway counted by role (`reader`, `vision_reader`, `minicpm`, `router`).
6. **Grounding & claim status:** Post-generation guards (`src/omni/grounding.py`, `src/omni/claims.py`) check citation validity, figure mismatches, modality mismatches, and temporal binding without falsely labeling lexical overlap as semantic verification.

---

## 3. Supported Modalities and Actual Limitations

| Modality | Path / Model | Current Limitation |
|---|---|---|
| **Text & tables** | Qdrant + `Qwen3-VL-Embedding-2B` → `Qwen3.8-27B` | Single text reader; no guaranteed numerical verification beyond lexical figure checks. |
| **Attached images & stored scanned pages** | `Qwen3-VL-Reranker-2B` → `MiniCPM-o 4.5` (`GENERATION_VISION_URL`) | Default **1 image per reader request**. Without `GENERATION_VISION_URL`, images are rejected by the text-only reader and requests abstain. **Limit (`C5`):** on a text question, a selected page that is only an image is not read; it is left out, reported as withheld and cannot be cited (see §15). |
| **Audio** | Attached audio or native-audio retrieval (`CLAP`) → `MiniCPM-o 4.5` (ASR fallback: `faster-whisper-small`) | MiniCPM-o opens local paths directly and returns no server-side preprocessing receipt. |
| **Video** | Frame sampling + `MiniCPM-o 4.5` | Server reports sampled frame count and duration, not internal attention/consumption. |
| **Lectures / multi-channel** | `src/lectures/`, `src/omni/` | Not exercised by the Stage-1 fault-injection trace or by live acceptance. |

---

## 4. Core Engineering Contributions

Dense and keyword retrieval, rank fusion, a reranker model, vLLM and FastAPI are standard RAG components and are not
claimed as contributions. What this project added around them:

- **Stage-level media authorization & fail-closed defaults:** `MMR_MEDIA_ROOTS` defaults to unset (disabled); `/`, system directories, and home directories are rejected; symlinks escaping approved roots are blocked. All 7 reproduced leaking paths in Stage 1 were closed (offline fault injection).
- **Evidence-integrity reason codes:** Explicit tracking at authorization, reranker serialization, reader entry on the text, image and transcript routes, context-budget truncation, and text-only fallbacks.
- **Total physical model-call accounting:** `usage.generation_model_posts` (`/v1/search`) and `model_calls.generation_model_posts` (`/v1/omni/ask`) tally every outbound generation HTTP POST across `reader`, `vision_reader`, `minicpm`, and `router`.
- **Claim-status & grounding contract:** Distinguishes `text_attributed`, `model_observation`, `visual_unverified`, `conflicting_observations`, `contradicted`, and `insufficient_evidence` — never claiming pixels or model readings are semantically "verified."
- **Recording-proxy acceptance harness:** `acceptance/recording_proxy.py` hashes outbound media bytes, enforces hard per-service request ceilings, and supports both offline stand-in rehearsals and live functional verification.

---

## 5. System Design Decisions and Trade-offs

| Decision | Benefit | Trade-off |
|---|---|---|
| **Text-only `Qwen3.8-27B` + `MiniCPM-o 4.5` vision/AV** | Dedicated BF16 text reader with prefix caching while retaining native image/audio/video support | Image questions share the single-concurrency MiniCPM-o server; on text questions an image-only neighbouring page is withheld and reported, not read. |
| **Fail-closed `MMR_MEDIA_ROOTS` unset by default** | Prevents accidental local file disclosure out of the box | Users must explicitly configure authorized media directories before corpus page images work. |
| **Loopback-only unauthenticated default** | Safe local developer startup without open network exposure | Multi-host deployments require `MMR_API_KEYS_FILE` (or reverse-proxy auth) and `MMR_PROTOTYPE_API_KEY` (≥24 chars). |
| **Simple baseline reranking over complex heuristic selectors** | Avoids noisy link metadata (historical `image+table` title/cell links had 14.3% precision) | Requires meaningful image payloads/captions at the reranker instead of empty placeholders. |
| **Experimental selectors kept default-off** | Reproducible, auditable baseline behavior | `M16-P`, `M16-T`, `M39`, adaptive allocation, and G6/G7 caches remain disabled pending controlled re-measurement. |

---

## 6. Installation and Configuration **[CPU-verified]**

Requires **Python 3.12** (verified on `3.12.3`). Full details: [QUICKSTART.md](QUICKSTART.md).

```bash
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.13.0
python -m pip install -r requirements-cpu.lock
python -m pip check

cp config/runtime.env.example config/runtime.env
```

Set `MMR_MEDIA_ROOTS` to colon-separated absolute directories before serving corpus page images or server-side paths. Process environment variables override `config/runtime.env`.

Optional profiles:
- `requirements-dev.txt`: top-level runtime + `pytest` / `httpx2`
- `requirements-docparse.txt`: separate `.venv-docparse` with Docling + RapidOCR + ONNX Runtime
- `requirements-serving.txt`: separate GPU vLLM serving venv

---

## 7. Model-Serving Requirements **[Requires GPU / live acceptance]**

Pinned model identities (weights are **not** distributed; users download them separately from Hugging Face under upstream Apache-2.0 / MIT licences):

| Role | Model | Revision | Default Port |
|---|---|---|---:|
| Text reader | `Qwen/Qwen3.8-27B` (BF16, text-only, 16,384 ctx, ≥62 GiB free VRAM) | `37561816e66b5b9153b1b64c10968c18c1e6f4a0` | `8003` |
| Vision / audio / video / router | `openbmb/MiniCPM-o-4_5` (BF16, ~28 GiB min VRAM) | `503e754207c94da6bb26850b4469f367c9ea3582` | `8004` |
| Embedding | `Qwen/Qwen3-VL-Embedding-2B` (BF16, 8,192 ctx) | `9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda` | `8001` |
| Reranker | `Qwen/Qwen3-VL-Reranker-2B` (BF16, 8,192 ctx) | `4bd860ac4f15ad1897a214615cccc700f8f71818` | `8002` |
| Audio-sound retrieval | `laion/clap-htsat-unfused` (in-process, default CPU) | `8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a` | — |

See [docs/release/REFERENCE_READER.md](docs/release/REFERENCE_READER.md) and [QUICKSTART.md](QUICKSTART.md) for launch commands and external-server overrides (`GENERATION_SERVICE_URL`, `GENERATION_MODEL_ID`, `GENERATION_VISION_URL`).

**What the latest live runs actually used** differs from this table. For the v4 acceptance runs, the page demonstration and their requalification on `a9b586b`, the text reader was an already running vLLM 0.28.0 server of the same model and revision, on another port, shared with another application and with image input also enabled; the gateway sent it no images. Vision, audio and video went to `MiniCPM-o 4.5` at the pinned revision, started from a copy of `deploy/minicpmo45/server.py` that differs only in how it finds the weights. The demonstration ran the prototype with `MMR_PROTOTYPE_TYPED_READER_CONTRACT=0`. The requalification also lowered the runner's free-memory check for the `MiniCPM-o` server from 8 to 7 GiB. The repository's `generation` profile has not been launched as written.

---

## 8. Corpus Ingestion and Index Construction **[Requires GPU / live acceptance]**

Start Qdrant on loopback (`127.0.0.1:6333`):

```bash
docker run -d --name qdrant_rag_search -p 127.0.0.1:6333:6333 -p 127.0.0.1:6334:6334 \
  -v "$(pwd)/qdrant_storage:/qdrant/storage" qdrant/qdrant:v1.19.1
```

Index authorized local corpora (include media folders in `MMR_MEDIA_ROOTS`):

```bash
python scripts/ingest_corpus.py add --name handbook --kind text   --input /srv/omnirag/corpora/handbook
python scripts/ingest_corpus.py add --name reports  --kind pages  --input /srv/omnirag/corpora/reports
python scripts/ingest_corpus.py add --name photos   --kind images --input /srv/omnirag/corpora/photos
```

---

## 9. FastAPI and Streamlit Quickstart

```bash
# Main search gateway (loopback-only without MMR_API_KEYS_FILE)
uvicorn api.main:app --host 127.0.0.1 --port 8000

# Isolated prototype API (requires MMR_PROTOTYPE_API_KEY >= 24 chars)
export MMR_PROTOTYPE_API_KEY="replace-with-a-random-24-plus-char-secret"
export MMR_MEDIA_ROOTS="$PWD/data/corpora"          # without it, pages of an uploaded PDF are dropped
export MMR_PROTOTYPE_TYPED_READER_CONTRACT=0        # the prompts that live runs used; the typed-JSON default is not tested live
uvicorn api.prototype_main:app --host 127.0.0.1 --port 8005

# Streamlit UI (see docs/PROTOTYPE_QUICKSTART.md)
SEARCH_API_BASE_URL=http://127.0.0.1:8005 PROTOTYPE_API_KEY="$MMR_PROTOTYPE_API_KEY" \
  streamlit run ui/prototype.py --server.address 127.0.0.1 --server.port 8501
```

---

## 10. Example API Requests

```bash
# Health check (works without Qdrant or model servers)
curl -s http://127.0.0.1:8000/health | python -m json.tool

# Retrieval-only search, over a corpus you have indexed (here "handbook")
curl -s -X POST http://127.0.0.1:8000/v1/search \
  -H "Content-Type: application/json" \
  -d '{"query": "What was decided?", "corpus_scope": "handbook", "retrieval_only": true, "request_options": {"include_evidence": true}}'

# Supplied-table QA (no corpus required)
curl -s -X POST http://127.0.0.1:8000/v1/search \
  -H "Content-Type: application/json" \
  -d '{"query": "Which region has more orders, and by how many?", "source_context": {"table": "| Region | Orders |\n|---|---|\n| North | 12 |\n| South | 9 |"}}'
```

Name the corpus with `corpus_scope`. Without it a request searches the `default` entry of
`config/corpus_registry.json`, which names development collections that are not part of this repository, and returns
503. Fields the request schema does not define are ignored without an error, so check spelling: attachments are
`image`, `audio` and `video`.

Full walkthrough of 8 scenarios: [DEMONSTRATION_GUIDE.md](DEMONSTRATION_GUIDE.md).

---

## 11. Automated Testing **[CPU-verified]**

```bash
python -m pytest -q tests/test_release_suite_manifest.py
PYTHON_BIN=python scripts/run_release_suite.sh                    # forward file order
PYTHON_BIN=python SUITE_ORDER=reverse scripts/run_release_suite.sh # reverse file order
python -m pytest -q acceptance/tests                               # recording-proxy tests
```

Counts for this release, the environment and the exact commands are in
[CLEAN_ROOM_VERIFICATION.md](CLEAN_ROOM_VERIFICATION.md). The suite needs no GPU. The `.github/workflows/cpu-regression.yml` workflow is included but has **not** run on GitHub Actions.

---

## 12. Reproducible Evaluation Instructions **[CPU-verified]**

```bash
# Verify the current tree's evidence-boundary fault injection & 71 targeted tests (no historical Git commits needed)
PYTHON_BIN=python bash docs/release/evidence/before_after.sh --current-only /tmp/omnirag-boundary-repro
# Compare output against preserved traces: docs/release/evidence/fault_injection_{before,after}.json
# (Full 7ceb957-vs-b497cad replay without --current-only requires the private development Git history.)

# Authorization-check CPU microbenchmark (synthetic images in DIR)
python docs/release/evidence/overhead_microbench.py /tmp/omnirag-bench-imgs

# Acceptance-tooling offline rehearsal (requires Docker + qdrant/qdrant:v1.19.1)
python acceptance/run_acceptance.py rehearsal --source . --out /tmp/omnirag-rehearsal
```

---

## 13. Experimental Results (With Configurations & Limitations)

> **Do not mix these categories.** Full citations and permitted wording: [PUBLIC_CLAIMS_LEDGER.md](PUBLIC_CLAIMS_LEDGER.md).
>
> Commit IDs below belong to the development history, which is not published: see
> [how the published copy differs](docs/release/PUBLISHED_COPY_NOTES.md).
>
> **What you can run yourself:** the fault injection, the tests and the microbenchmark need only a CPU (§12). The live
> results can be repeated in kind with your own model services, on the published synthetic cases. The historical
> diagnostics rest on private records and cannot be recomputed from this repository.

### Offline Boundary Hardening & Microbenchmark (`b497cad` / `5d3d1ca`, CPU, stand-in clients)
- **7/7** reproduced unapproved media-delivery paths blocked; **6/6** controls unchanged; **11/11** approved deliveries preserved.
- **71/71** targeted boundary & request-safety tests pass (52 failed before corrections).
- `_authorize_candidate_media` warm-cache overhead: **3.6–3.7 µs** median (text), **146–151 µs** (1 image, local ext4), **151–170 µs** (1 image, NFS).

### Live Functional Acceptance v3 (`5d3d1ca`, `Qwen3.8-27B` + `MiniCPM-o 4.5`, 2026-12-24)
- **17/17** synthetic end-to-end cases passed protocol v3 behind the recording proxy, with **25 physical model POSTs** (10 embedding, 4 reranker, 7 reader, 2 vision, 2 MiniCPM-o audio/video), all HTTP 200, zero retries.
- **Important caveat:** Case `C5_approved_neighbour_image` counted as passing **because the defective abstention (image-only neighbour not forwarded to the text reader) was the expected protocol result.** This is synthetic functional acceptance run once — not a quality, load, or latency benchmark.

### Live Functional Acceptance v4 (`54f133e`, `Qwen3.8-27B` + `MiniCPM-o 4.5`, 2026-12-24)
- The same 17 cases, run twice on one commit with **25 physical model POSTs** per run, all HTTP 200, zero retries. **17/17** delivery gates both times; model checks **16/17**, then **17/17**.
- **The first run's failure:** on a question whose other half lay outside the request's `filters` (`C3`), the reader gave the half it had instead of declining. The excluded value was not sent or shown. The gateway keeps excluded pages from the reader but does not enforce a refusal, which is model behaviour and can differ between runs. Details: [docs/acceptance/ACCEPTANCE_V4_RESULT.md](docs/acceptance/ACCEPTANCE_V4_RESULT.md).

### Streamlit Page Demonstration (`a39d043`, 2026-12-24, run once)
- Seven synthetic workflows driven through the page (uploads, text, scanned page, table, unanswerable question, attached image, audio and video): the expected answer or refusal in **7/7**, **17** model calls, none retried.
- **What the page did not show:** one of the two scanned pages was withheld from the reader (one image per request). The API reply said so; the page listed both pages alike. The page has since been changed to list a withheld item apart, with its reason; the changed page was run live in the requalification below. Record and observed defects: [DEMONSTRATION_UI_RESULT.md](docs/acceptance/DEMONSTRATION_UI_RESULT.md).

### Requalification of the Corrected Release (`a9b586b`, 2026-12-25, run once)
- The same 17-case protocol and seven page workflows on the commit with the page corrections: **17/17** delivery gates and **17/17** model checks (**25** calls), then **7/7** workflows (**17** calls), none retried.
- The page named the withheld scanned page with its reason and said that the reader had declined. The cases are the ones run before the corrections, so this shows the corrections working, not better answers. Records: [protocol](docs/acceptance/ACCEPTANCE_V4_RESULT.md#requalification-on-the-corrected-commit-2026-12-25), [page](docs/acceptance/DEMONSTRATION_UI_RESULT.md#requalification-of-the-corrected-page-2026-12-25).

### Representation Hand-off Comparison (`5d3d1ca` vs `637219e`, live, 2026-12-24)
- Targeted check of one defect (`C5`), 11 synthetic cases per arm, 72 model calls; not a quality benchmark.
- Delivery gates passed 11/11 in both arms. Against the correct answers: **0 gains, 1 regression, 10 ties**. The page image reached `MiniCPM-o` and was not used. Verdict `HANDOFF_REGRESSION`; the hand-off is opt-in, off. Record: [HANDOFF_LIVE_RESULT.md](docs/acceptance/HANDOFF_LIVE_RESULT.md).

### Giving the Image to the Text Reader Itself (live, 2026-12-24, not adopted)
- Direct check: `Qwen3.8-27B` and `MiniCPM-o` each read 4 of 4 synthetic cards.
- 20 paired synthetic cases, stand-in retrieval, 40 reader calls: image-only questions answered **0/10 → 8/10**, text answers **5/5 → 5/5**, correct abstention on unanswerable pages **5/5 → 1/5**. One of the invented answers ("14:30") appears in no page, and citation checks passed all four.
- The change is **not** in this release. Record: [M44_SAME_READER_IMAGE.md](docs/acceptance/M44_SAME_READER_IMAGE.md).

### Historical Diagnostics (**`Qwen3.5-9B` / earlier readers — NOT `Qwen3.8-27B`**)
- **M36-R funnel (`n=39`):** complete support `27 → 18` from the union of retrieval channels to fusion. Later stages were measured with blank image inputs (85.0% of image rows tied) and are not reported. On 38 matched pairs, single-image vs cap-5 packaging delivered complete support in `4/38` vs `10/38` (`p=0.03125`) and EM `8/38` vs `11/38` (`p=0.25`), with `+23.6%` input tokens on those pairs (`+24.1%` over all 39 attempts) and `+24.9%` reader P95. One further truncated call is unresolved, and the run's preregistered verdict was blocked.
- **M16-Final oracle (`n=200` image+table):** pipeline `60/200 (30.0%)` vs gold-only `104/200 (52.0%; 104 or 105, one reply was lost in logging)` vs closed-book `8/200 (4.0%)` (`p=1.05e-08`, pipeline vs gold-only). Diagnostic ceiling only: gold-only also removes distractors, changes how much table text the reader gets and adds image titles.
- **M21 v8 native-image reranking (`n=200` frozen pools):** replacing empty placeholders with native images dropped tied rows `1,845/1,846 → 31`, raised repeat top-5 agreement `82% → 96.5%`, top-5 completeness `17/14 → 66/66`, and M16-T `44/42 → 73/73` at `4.38×` P95 latency (no reader EM measured).

---

## 14. Documentation

- [docs/article/ARTICLE.md](docs/article/ARTICLE.md) — *When Retrieved Images Never Reach the Model*: the engineering account
- [docs/release/DEPLOYMENT_PROFILE.md](docs/release/DEPLOYMENT_PROFILE.md) — GPUs, model placement, limits and what was not measured
- [QUICKSTART.md](QUICKSTART.md) — installation, configuration, model serving, ingestion, testing
- [docs/PROTOTYPE_QUICKSTART.md](docs/PROTOTYPE_QUICKSTART.md) — prototype API & Streamlit UI setup
- [DEMONSTRATION_GUIDE.md](DEMONSTRATION_GUIDE.md) — 8 reproducible walkthrough scenarios & demo caveats
- [PUBLIC_CLAIMS_LEDGER.md](PUBLIC_CLAIMS_LEDGER.md) — verified numbers, scopes, caveats, disallowed claims
- [LICENCE_AND_DATA_RIGHTS_INVENTORY.md](LICENCE_AND_DATA_RIGHTS_INVENTORY.md) — software, model, and dataset licence inventory (engineering only, not legal advice)
- [docs/release/THIRD_PARTY_NOTICES.md](docs/release/THIRD_PARTY_NOTICES.md) — the one file copied from another project, and its licence
- [docs/release/PUBLISHED_COPY_NOTES.md](docs/release/PUBLISHED_COPY_NOTES.md) — how the published copy differs from the development records (history, replaced names, hashes)
- [PUBLIC_TEST_COVERAGE_REPORT.md](PUBLIC_TEST_COVERAGE_REPORT.md) — restored synthetic tests and remaining exclusions
- [CLEAN_ROOM_VERIFICATION.md](CLEAN_ROOM_VERIFICATION.md) — fresh export & clean-install verification log
- [docs/release/REFERENCE_READER.md](docs/release/REFERENCE_READER.md) — model routing, call budgets, and `Qwen3.8-27B` differences
- [docs/acceptance/ACCEPTANCE_V4_RESULT.md](docs/acceptance/ACCEPTANCE_V4_RESULT.md) — live acceptance v4: both runs and the requalification ([v3](docs/acceptance/ACCEPTANCE_V3_RESULT.md) before it)
- [docs/acceptance/DEMONSTRATION_UI_RESULT.md](docs/acceptance/DEMONSTRATION_UI_RESULT.md) — the Streamlit page demonstration
- [docs/release/KNOWN_LIMITATIONS.md](docs/release/KNOWN_LIMITATIONS.md) — what is open, what was fixed after the first page demonstration, and what was never measured
- [docs/acceptance/M44_SAME_READER_IMAGE.md](docs/acceptance/M44_SAME_READER_IMAGE.md) — the same reader with and without the page image
- [docs/acceptance/SILENT_EVIDENCE_LOSS_EVIDENCE.md](docs/acceptance/SILENT_EVIDENCE_LOSS_EVIDENCE.md) — stage-level loss & boundary evidence package
- [docs/acceptance/REPRESENTATION_HANDOFF.md](docs/acceptance/REPRESENTATION_HANDOFF.md) and [HANDOFF_LIVE_RESULT.md](docs/acceptance/HANDOFF_LIVE_RESULT.md) — the `C5` defect, the correction and the live comparison

---

## 15. Known Limitations, Licensing Hold, and Future Work

- **No project licence selected yet:** `PyMuPDF` (`1.28.2`) is dual-licensed **AGPL-3.0 / Artifex Commercial**. Choosing a release licence or replacing PyMuPDF is an open owner decision ([LICENCE_AND_DATA_RIGHTS_INVENTORY.md](LICENCE_AND_DATA_RIGHTS_INVENTORY.md)).
- **Image-only pages on text questions are not read (`C5`):** such a page can be retrieved, ranked by its image and selected, but the text reader cannot see it. It is now removed from the prompt and citations and counted in the response; a response that returns evidence also marks the item with the reason, while a declined answer gives only the count. The prototype page shows the same: the item listed apart with its reason, or the count alone. In the accepted release `5d3d1ca` it was an empty, citable block. Handing it to the vision reader was tried live and did not work ([result](docs/acceptance/HANDOFF_LIVE_RESULT.md)); `MMR_TEXT_ROUTE_IMAGE_HANDOFF=1` enables that unqualified path. Giving the image to the text reader read the pages but lost abstention on pages that do not answer, and was rejected ([result](docs/acceptance/M44_SAME_READER_IMAGE.md)).
- **Audio and video routes keep no delivery record:** for those questions the reply does not say what the reader was
  given or left out, and the prototype page says so.
- **A page image outside `MMR_MEDIA_ROOTS` drops out without a word in the response:** an item with nothing else to read is removed before ranking. The response does not say so; the server log and the operator trace (`UNAVAILABLE_MEDIA_EVIDENCE_WITHHELD`) do. PDF pages uploaded through the prototype are stored under `data/corpora/`, which the prototype does not add to the approved folders itself, so set `MMR_MEDIA_ROOTS` to it.
- **No per-caller permissions on `/v1/search`:** any accepted API key can search every indexed corpus. A request's `filters` (for example `acl_scope`) narrow the search, including pages added by expansion, but the caller chooses them, so they are not access control. Where this repository calls a page "restricted" in an acceptance case, it means excluded by that request's filter. Per-user course permissions exist only in the lecture code.
- **A reader's own refusal is labelled `RETRIEVAL_INSUFFICIENT`** in the API reply, with a candidate count of zero, so those fields cannot tell it from a failed search. The prototype page now says that the reader declined; the API is unchanged.
- **The prototype page has known defects:** it can say no text corpus is indexed when one is, it renders an answer as Markdown, and it can cut off the outcome label. Path scrubbing in replies works by pattern, not by knowing every server path. Full list with status: [KNOWN_LIMITATIONS.md](docs/release/KNOWN_LIMITATIONS.md).
- **Unknown request fields are ignored:** a misspelled attachment field (for example `image_url` for `image`) is dropped without an error and the request is answered from a corpus.
- **No usable default corpus on a new install:** requests without `corpus_scope`, an attachment or supplied context return 503 until the `default` registry entry points at your own collection.
- **Single-turn:** each request is answered on its own, with no agentic loop or conversation memory. That is a scope decision; no comparison with such a design was run.
- **No per-caller rate limiting / TOCTOU window:** Valid requests can still queue load; files can change between authorization check and model-server read (`MiniCPM-o` opens paths directly).
- **Vision-reader call budget gap:** Vision-reader calls share the MiniCPM-o server and are tallied in `generation_model_posts`, but are not capped by `MMR_MINICPM_REQUEST_CALL_BUDGET`.
- **Server-side opacity:** Internal image/audio preprocessing and semantic consumption inside model servers are not observable from the gateway.
- **Future work:** Read image-only pages on text questions without losing abstention (for example a prompt that says what to do when the image does not answer, qualified with the same unanswerable-page controls), re-measure `Qwen3.8-27B` quality/latency on a clean source-distinct evaluation set, and evaluate cost-efficient caption/title pre-reranking before full pixel reranking.
