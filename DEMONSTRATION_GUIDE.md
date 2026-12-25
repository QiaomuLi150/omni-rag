# Demonstration Guide

Reproducible walkthrough of **8 core scenarios** using project-owned synthetic fixtures.

> **Verification status:** No live model calls were executed while authoring this guide. Each scenario clearly distinguishes behavior **verified in live acceptance v3 (`5d3d1ca`, 2026-12-24; the same cases ran again under v4)** from steps that **require live local services / Streamlit UI verification**. Seven workflows were later driven through the Streamlit page on the publication commit ([record](docs/acceptance/DEMONSTRATION_UI_RESULT.md)), and again with the page corrections on `a9b586b`, after the 17-case protocol passed on it ([record](docs/acceptance/DEMONSTRATION_UI_RESULT.md#requalification-of-the-corrected-page-2026-12-25)).

---

## Prerequisites for Live Demonstrations

1. **Vector store:** `qdrant/qdrant:v1.19.1` running on `127.0.0.1:6333`.
2. **Model services** (see [QUICKSTART.md](QUICKSTART.md) and [docs/release/REFERENCE_READER.md](docs/release/REFERENCE_READER.md)):
   - Embedding (`Qwen/Qwen3-VL-Embedding-2B`) on `:8001`
   - Reranker (`Qwen/Qwen3-VL-Reranker-2B`) on `:8002`
   - Text reader (`Qwen/Qwen3.8-27B`, text-only) on `:8003` (or `GENERATION_SERVICE_URL` + `GENERATION_MODEL_ID`)
   - Vision / audio / video (`openbmb/MiniCPM-o-4_5`) on `:8004` (`GENERATION_VISION_URL=http://127.0.0.1:8004`)
3. **Gateway & auth:**
   - Main gateway: `uvicorn api.main:app --host 127.0.0.1 --port 8000` (loopback-only unless `MMR_API_KEYS_FILE` is set)
   - Set `MMR_MEDIA_ROOTS` to a dedicated folder holding only your synthetic demo files (e.g. `/srv/omnirag/demo-media`).
4. **Synthetic fixtures in this repository:**
   - `acceptance/fixtures.py` generates synthetic text, scanned page PNGs, audio WAV, and video MP4 fixtures programmatically (no third-party media).
   - `sample_data/meeting_transcript.txt` provides a short synthetic text document.

---

## The 8 Demonstration Scenarios

### 1. Text Retrieval QA
- **Input:** Synthetic corpus indexed from `sample_data/meeting_transcript.txt` (or `acceptance/fixtures.py` text corpus, case `B1_text_retrieval`). Query asking a factual detail stated in the document.
- **Required config:** Qdrant `:6333`, Embedding `:8001`, Reranker `:8002`, Text reader `:8003`.
- **Expected route:** `QWEN_TEXT`.
- **Expected output & citations:** Short grounded answer citing the matching retrieved source ID; `usage.generation_model_posts` shows 1 `reader` call (0 `vision_reader`, 0 `minicpm`).
- **Command / UI op:**
  ```bash
  curl -s -X POST http://127.0.0.1:8000/v1/search \
    -H "Content-Type: application/json" \
    -d '{"query": "Summarize the key decision in the meeting transcript.", "corpus_scope": "<your-scope>", "request_options": {"include_evidence": true}}'
  ```
  *Streamlit:* Corpus-only mode → select text corpus → ask question.
- **Status / limitations:** Equivalent flow **verified live** in acceptance v3 (`B1_text_retrieval`).

### 2. Attached-Image QA
- **Input:** Base64 data URI (`image/png`) of a synthetic diagram/chart PNG (e.g., generated via `acceptance/fixtures.py`), plus a question about its label or value.
- **Required config:** `GENERATION_VISION_URL` pointing to `MiniCPM-o 4.5` (`:8004`). Direct uploads do **not** require `MMR_MEDIA_ROOTS`.
- **Expected route:** `QWEN_IMAGE` → `vision_reader` (`MiniCPM-o 4.5` `/v1/chat/completions`).
- **Expected output & citations:** Answer naming the visual value; `usage.generation_model_posts` tallies 1 `vision_reader` call.
- **Command / UI op:**
  ```bash
  IMG_B64=$(base64 -w0 /srv/omnirag/demo-media/sample_chart.png)
  curl -s -X POST http://127.0.0.1:8000/v1/search \
    -H "Content-Type: application/json" \
    -d "{\"query\": \"What label is shown in the image?\", \"image\": \"data:image/png;base64,${IMG_B64}\"}"
  ```
  *Streamlit:* Attachment mode → upload PNG (≤18 MiB UI limit) → ask question.
- **Status / limitations:** **Verified live** in acceptance v3 (`B2_attached_image`). Default 1 image per reader request; vision-reader calls are counted but not capped by `MMR_MINICPM_REQUEST_CALL_BUDGET`.

### 3. Supplied-Table QA
- **Input:** Inline pipe-delimited table in `source_context` (no corpus indexing required).
- **Required config:** Text reader (`:8003`).
- **Expected route:** `QWEN_TEXT` (no retrieval required).
- **Expected output & citations:** Arithmetic comparison computed from the supplied table (`North` exceeds `South` by `3`).
- **Command / UI op:**
  ```bash
  curl -s -X POST http://127.0.0.1:8000/v1/search \
    -H "Content-Type: application/json" \
    -d '{"query": "Which region has more orders, and by how many?", "source_context": {"table": "| Region | Orders |\n|---|---|\n| North | 12 |\n| South | 9 |"}}'
  ```
- **Status / limitations:** A supplied-table **lookup** was verified live (`B3_supplied_table`: "How many orders did the South region have?"); the comparison query above was not. Numerical accuracy is not guaranteed on multi-step arithmetic.

### 4. Attached-Audio QA
- **Input:** Synthetic WAV clip generated by `acceptance/fixtures.py` (or a project-owned WAV ≤35 MiB in UI / `MMR_MAX_AUDIO_MB=100` in API).
- **Required config:** `MiniCPM-o 4.5` (`:8004`); audio duration ≤ `MMR_MAX_AUDIO_SECONDS` (300 s).
- **Expected route:** `MINICPM_AUDIO` (`/generate_audio`).
- **Expected output & citations:** Description/answer from MiniCPM-o; `generation_model_posts.minicpm == 1`.
- **Command / UI op:** Send via `/v1/omni/ask` (or Streamlit attachment mode with WAV/MP3/FLAC/OGG/M4A upload).
- **Status / limitations:** **Verified live** in acceptance v3 through `/v1/search` (`A1_native_audio`) and once through the UI page; `/v1/omni/ask` was not. MiniCPM-o opens paths directly and returns no server-side preprocessing receipt.

### 5. Attached-Video QA
- **Input:** Short synthetic MP4 clip generated by `acceptance/fixtures.py` (≤35 MiB in UI / `MMR_MAX_VIDEO_MB=500` in API, ≤300 s).
- **Required config:** `MiniCPM-o 4.5` (`:8004`).
- **Expected route:** `MINICPM_AV` / `MULTIMODAL_TEMPORAL` (`/generate_video`).
- **Expected output & citations:** Answer describing the clip; trace records `frames_sampled` and `video_seconds`.
- **Command / UI op:** Send via `/v1/omni/ask` (or Streamlit attachment mode with MP4/MOV/WEBM/MKV upload).
- **Status / limitations:** **Verified live** in acceptance v3 through `/v1/search` (`A2_video_frames`; 16 frames sampled over 8.0 s) and once through the UI page; `/v1/omni/ask` was not. Server-side reasoning over sampled frames is not externally verifiable.

### 6. Stored Document-Page Retrieval
- **Input:** Synthetic multi-page scanned PDF/PNG corpus indexed via `scripts/ingest_corpus.py add --kind pages`, with its page-image folder included in `MMR_MEDIA_ROOTS`.
- **Required config:** Qdrant `:6333`, Embedding `:8001`, Reranker `:8002`, `MiniCPM-o 4.5` (`:8004`), `MMR_MEDIA_ROOTS` covering rendered page PNGs.
- **Expected route:** Reranked as native page image → `QWEN_IMAGE` → `vision_reader` (`MiniCPM-o 4.5`).
- **Expected output & citations:** Answer citing the retrieved page ID; outbound reranker/vision payloads match the exact stored PNG SHA-256.
- **Command / UI op:** `POST /v1/search` with `"corpus_scope": "<pages-scope>"` and `request_options.include_evidence=true`.
- **Status / limitations:** **Verified live** in acceptance v3 (`C1_stored_scanned_page`, `C2_expanded_page` for text-bearing neighbours). **Limit (`C5`):** an **image-only neighbouring page** added by page expansion on a text question is not read. It is counted in `telemetry.reader_withheld_count` and cannot be cited. Expect an abstention, which returns no evidence list; a response that does return evidence marks the page in `metadata.reader_delivery`. This default was tested offline, and the same setting withheld such pages live in the withheld arm of a later comparison ([record](docs/acceptance/M44_SAME_READER_IMAGE.md)).

### 7. Evidence-Insufficient Abstention
- **Input:** Query asking for a fact absent from the supplied context/corpus (e.g., asking for a 2030 forecast when context only lists 2024 figures).
- **Required config:** Text reader (`:8003`), `MMR_HONOR_MODEL_ABSTENTION=1` (default).
- **Expected route:** `QWEN_TEXT`.
- **Expected output & citations:** Explicit abstention / insufficient-evidence response; grounding guard preserves abstentions (`status=insufficient_evidence`, `can_assert_as_fact=False`).
- **Command / UI op:**
  ```bash
  curl -s -X POST http://127.0.0.1:8000/v1/search \
    -H "Content-Type: application/json" \
    -d '{"query": "What was the 2030 budget?", "source_context": {"text": "2024 budget: 100 units."}}'
  ```
- **Status / limitations:** The same kind of case was **verified live** (`B4_insufficient`, a missing telephone number); this exact query was not. Declining is reader behaviour: on a partly restricted question it once answered in part ([v4 result](docs/acceptance/ACCEPTANCE_V4_RESULT.md)).

### 8. Unauthorized-Media Rejection
- **Input:** Request referencing a local file path outside `MMR_MEDIA_ROOTS` (or a symlink inside an approved folder pointing outside, or with `MMR_MEDIA_ROOTS` unset).
- **Required config:** Default `MMR_MEDIA_ROOTS` unset, or set to a folder **not** containing the target file.
- **Expected route:** Rejected at the media-authorization gate **before any model HTTP request**.
- **Expected output & citations:** HTTP 200 with an abstention saying the file is outside the folders this server may read; `usage.generation_model_posts.total == 0` (no unapproved bytes leave the gateway).
- **Command / UI op:**
  ```bash
  curl -i -X POST http://127.0.0.1:8000/v1/search \
    -H "Content-Type: application/json" \
    -d '{"query": "Describe this file.", "image": "/etc/hostname"}'
  ```
- **Status / limitations:** **Verified offline** (7/7 leaking paths blocked) and **verified live** in acceptance v3 (`A3–A5`, `C3`, `C4`).

---

## Streamlit Prototype Inspection: Demo Blockers & Notes

Inspected [ui/prototype.py](ui/prototype.py), [api/prototype_main.py](api/prototype_main.py), and [docs/PROTOTYPE_QUICKSTART.md](docs/PROTOTYPE_QUICKSTART.md) (read-only):

1. **API key hard fail at import:** `api/prototype_main.py:48-50` raises `RuntimeError` if `MMR_PROTOTYPE_API_KEY` is unset or shorter than 24 characters. Both the server (`MMR_PROTOTYPE_API_KEY`) and the UI (`PROTOTYPE_API_KEY`) must be configured with the matching secret.
2. **Default port:** `ui/prototype.py:23` defaults `SEARCH_API_BASE_URL` to `http://127.0.0.1:8005` (and requires a **loopback IP**, rejecting hostnames like `localhost`), whereas earlier docs showed `8000` or `8010`. Always pass `http://127.0.0.1:<port>` matching `uvicorn api.prototype_main:app`.
3. **Import-time write side effect:** Importing `api.prototype_main` creates `data/prototype/corpus_registry.json` on disk; keep `data/prototype/` untracked/git-ignored.
4. **Mixed-media attachment context restriction:** `ui/prototype.py:_compatible_attachment_contexts` restricts complementary corpus context during media upload to `modality == "text"` scopes only.
5. **Driven through the page twice, on `a39d043` and on `a9b586b`:** uploads, corpus creation, a text question, a scanned page, a table, an abstention and attached image, audio and video ran both times ([record](docs/acceptance/DEMONSTRATION_UI_RESULT.md)). Not exercised live: an attachment together with a corpus, the typed-JSON default, and `ui/app.py`.
6. **File-size caps in UI:** Images ≤18 MiB, audio ≤35 MiB, video ≤35 MiB, ingestion uploads ≤20 MiB (stricter than gateway defaults).
7. **PDF page corpora need `MMR_MEDIA_ROOTS`:** uploaded PDF pages are stored under `data/corpora/`, which the prototype does not add to the approved folders. Without it a scanned page is dropped before ranking and the answer says no relevant documents were found; only the server log and the operator trace give the reason.
8. **Typed JSON by default:** unless `MMR_PROTOTYPE_TYPED_READER_CONTRACT=0`, the prototype asks readers for a typed JSON answer. Live runs, including the page demonstration, set it to 0, so the default has not been run live. The MiniCPM-o server does not enforce typed JSON.
9. **Withheld pages:** the page names a withheld item beside the answer and lists it under "Withheld from the reader" with its reason; a declined answer shows only the count. The same is in the API response (`evidence[].metadata.reader_delivery`, `telemetry.reader_withheld_count`). This display was changed after the first live page run and was seen live once on 2026-12-25, apart from the count on a declined answer.
10. **A reader's refusal:** the page says "The reader declined"; the API reason code stays `RETRIEVAL_INSUFFICIENT`.
