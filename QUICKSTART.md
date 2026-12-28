# Omni-RAG Developer Quickstart

This guide explains how to install, configure, test, and run Omni-RAG on a clean machine without relying on the original author's environment, caches, or restricted benchmark datasets.

> **Verification status:** Sections marked **[CPU-verified]** are tested directly in a clean CPU-only environment. Sections marked **[Requires GPU / live acceptance]** describe real model-service and database integrations that are *not* exercised by the portable CPU test suite.

---

## 1. Prerequisites & Supported Python

- **Python:** `3.12` (verified on **`3.12.3`**).
- **OS:** Linux x86_64 recommended (tested on Ubuntu 24.04-compatible Linux).
- **System libraries (optional/media features):**
  - `ffmpeg` (audio/video decoding if using external CLI media tools; `imageio-ffmpeg` and `av` bundle wheels for most formats)
  - `tesseract-ocr` (only if using `pytesseract` OCR)
  - `libgl1` / `libglib2.0-0` (only on minimal container images for OpenCV if needed)
- **GPU (optional, live serving only):** NVIDIA GPU(s) with CUDA + BF16 support for vLLM and MiniCPM-o 4.5.

---

## 2. Installation Profiles **[CPU-verified]**

### 2.1 CPU-only development & portable tests (recommended starting point)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

# Install PyTorch CPU wheel first to avoid pulling multi-GB CUDA dependencies
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.13.0

# Install pinned reproducible CPU environment (exact versions from clean-env check)
python -m pip install -r requirements-cpu.lock
# Or install top-level runtime + test dependencies:
# python -m pip install -r requirements-dev.txt

python -m pip check
```

### 2.2 Optional profiles

| Profile | File | Purpose |
|---|---|---|
| Core runtime (CPU-compatible) | `requirements.txt` | FastAPI gateway, Streamlit UI, retrieval clients, media helpers |
| Dev & portable tests | `requirements-dev.txt` | Adds `pytest==9.1.1` and `httpx2==2.12.0` |
| Locked CPU environment | `requirements-cpu.lock` | Full transitive freeze verified in a clean venv |
| Optional OCR (`src/ocr.py`) | `pip install rapidocr-onnxruntime` | Not required for core gateway or portable tests |
| CPU PDF layout/OCR worker | `requirements-docparse.txt` (`scripts/setup_docparse.sh`) | Separate `.venv-docparse` with Docling + RapidOCR |
| GPU model serving (vLLM) | `requirements-serving.txt` | Separate GPU serving venv (**[Requires GPU / live acceptance]**) |

---

## 3. Configuration **[CPU-verified]**

Copy the portable example config and adjust only what your machine needs:

```bash
cp config/runtime.env.example config/runtime.env
```

Process environment variables always override values in `config/runtime.env`.

### Critical security & authorization settings

- **`MMR_MEDIA_ROOTS` (REQUIRED for server-side media paths and corpus page images):**
  Colon-separated list of absolute directories that requests may reference and from which corpus page images are read (e.g. `MMR_MEDIA_ROOTS=/srv/omnirag/media:/srv/omnirag/corpora`).
  - Unset or empty disables both server-side media paths and corpus page images (direct uploads are unaffected).
  - `/`, system directories, and the user's home directory are refused.
- **API keys & loopback default:**
  Without an API key configured, the gateway serves **loopback callers (`127.0.0.1`) only**.
  - Gateway (`api.main`): set `MMR_API_KEYS_FILE` (one key per line in an untracked file) or `MMR_API_KEYS`.
  - Prototype API (`api.prototype_main`): **requires `MMR_PROTOTYPE_API_KEY` (≥24 characters)**; raises `RuntimeError` at import/startup otherwise.
  - Streamlit UI (`ui/prototype.py`): reads **`PROTOTYPE_API_KEY`**, **`SEARCH_API_BASE_URL`** (default `http://127.0.0.1:8005`, the prototype API), and **`SEARCH_API_KEY`**.
  - Keep `MMR_ALLOW_UNAUTHENTICATED_NETWORK=0` unless an authenticating reverse proxy guards the port.
- **Resource limits (defaults preserved):** `MAX_ACTIVE_REQUESTS=8`, `MAX_QUEUED_REQUESTS=16`, `REQUEST_DEADLINE_SECONDS=60.0`, `MMR_MAX_REQUEST_MB=64`, `MMR_MAX_IMAGE_MB=20`, `MMR_MAX_AUDIO_MB=100`, `MMR_MAX_VIDEO_MB=500`, `MMR_MAX_AUDIO_SECONDS=300`, `MMR_MAX_VIDEO_SECONDS=300`.

---

## 4. Starting Qdrant **[Requires GPU / live acceptance]**

```bash
docker run -d --name qdrant_rag_search \
  -p 127.0.0.1:6333:6333 -p 127.0.0.1:6334:6334 \
  -v "$(pwd)/qdrant_storage:/qdrant/storage" \
  qdrant/qdrant:v1.19.1
```

*Without Qdrant:* corpus search is unavailable; `/health` still responds, `/health/ready` reports Qdrant unavailable, and caller-supplied evidence / upload-only endpoints that do not touch Qdrant remain usable.

---

## 5. Model Weights & Services **[Requires GPU / live acceptance]**

All model settings are defined in `config/model_services.yaml` (no owner paths required; leave `local_snapshot_path: ""` to resolve by `model_id` + `model_revision`, or point to your own cached snapshot).

| Service | Model ID & Pinned Revision | Default Port | Launch Profile | What Still Works Without It |
|---|---|---:|---|---|
| **Qdrant** | — | `6333` | Vector store | Health checks, non-corpus request-context/upload routes |
| **Embedding** | `Qwen/Qwen3-VL-Embedding-2B` (`9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda`) | `8001` | vLLM `--runner pooling`, BF16, `max_model_len=8192`, `gpu_mem_util=0.35`, `min_free_vram_mb=12000`, `--trust-remote-code` | Corpus indexing/search disabled; direct attachments & caller-supplied context still work |
| **Reranker** | `Qwen/Qwen3-VL-Reranker-2B` (`4bd860ac4f15ad1897a214615cccc700f8f71818`) | `8002` | vLLM `--runner pooling`, BF16, `max_model_len=8192`, `gpu_mem_util=0.35`, `--max-num-batched-tokens 32768`, `hf_overrides` (`Qwen3VLForSequenceClassification`, `no`/`yes`, `is_original_qwen3_reranker: true`) | Falls back to first-stage RRF ranking order |
| **Reader** (text only) | `Qwen/Qwen3.8-27B` (`37561816e66b5b9153b1b64c10968c18c1e6f4a0`) | `8003` | vLLM `--runner generate`, BF16, `max_model_len=16384`, `gpu_mem_util=0.75`, `min_free_vram_mb=62000`, `--language-model-only`, `--max-num-seqs 4`, `--reasoning-parser qwen3`, thinking off | Critical dependency for text answers; `retrieval_only=true` still works |
| **Audio/Video** | `openbmb/MiniCPM-o-4_5` (`503e754207c94da6bb26850b4469f367c9ea3582`) | `8004` | `deploy/minicpmo45/start.sh` (separate venv via `MINICPMO_VENV`, `MINICPMO_MODEL_PATH`, `TARGET_PHYSICAL_GPU`, BF16, ~28 GiB min VRAM) | Also the **vision reader**: without it, questions about pictures and page images abstain, as do acoustic/AV questions; ASR falls back to faster-whisper |
| **CLAP (in-process)** | `laion/clap-htsat-unfused` (`8fa0f1c6…`) | — | Loaded in process when native-audio search is invoked (`MMR_CLAP_DEVICE=cpu`) | Sound-similarity audio search unavailable; text/visual search unaffected |

> **Note on `src/serving/service_manager.py`:** Always launch via `config/model_services.yaml` (which sets portable `serving_vllm_bin: "vllm"`). See handoff notes regarding the legacy fallback string inside `service_manager.py`.

The reader is text only, so `GENERATION_VISION_URL` (MiniCPM-o) must be set for image questions;
the example settings do that. To use a reader server that is already running, set
`GENERATION_SERVICE_URL` and `GENERATION_MODEL_ID` instead of starting the `generation` profile.
Budgets and routing: [docs/release/REFERENCE_READER.md](docs/release/REFERENCE_READER.md).

### Downloading model weights (example)

```bash
hf download Qwen/Qwen3-VL-Embedding-2B --revision 9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda
hf download Qwen/Qwen3-VL-Reranker-2B  --revision 4bd860ac4f15ad1897a214615cccc700f8f71818
hf download Qwen/Qwen3.8-27B           --revision 37561816e66b5b9153b1b64c10968c18c1e6f4a0
hf download openbmb/MiniCPM-o-4_5      --revision 503e754207c94da6bb26850b4469f367c9ea3582
```

### Starting vLLM services (in your GPU serving venv)

```bash
# Ensure `vllm` from requirements-serving.txt is on PATH, then start profiles you need:
python -c 'from src.serving.service_manager import ModelServiceManager as M; m = M(); m.start("embedding", preferred_gpu=0, wait_ready=True)'
python -c 'from src.serving.service_manager import ModelServiceManager as M; m = M(); m.start("reranker",  preferred_gpu=0, wait_ready=True)'
python -c 'from src.serving.service_manager import ModelServiceManager as M; m = M(); m.start("generation", preferred_gpu=1, wait_ready=True)'

# Optional MiniCPM-o 4.5 (set MINICPMO_VENV and MINICPMO_MODEL_PATH):
MINICPMO_VENV=/path/to/.venv_minicpmo45 MINICPMO_MODEL_PATH=/path/to/snapshot TARGET_PHYSICAL_GPU=2 deploy/minicpmo45/start.sh
```

---

## 6. Corpus Ingestion & Indexing **[Requires GPU / live acceptance]**

Index your own authorized content (no historical benchmark download procedure is shipped):

```bash
# Text documents (txt, md, html, pdf, jsonl)
python scripts/ingest_corpus.py add --name handbook --kind text   --input /srv/omnirag/corpora/handbook

# PDF pages / page images
python scripts/ingest_corpus.py add --name reports  --kind pages  --input /srv/omnirag/corpora/reports

# Image collections
python scripts/ingest_corpus.py add --name photos   --kind images --input /srv/omnirag/corpora/photos

# Inspect or remove
python scripts/ingest_corpus.py list
python scripts/ingest_corpus.py remove --name handbook
```

Remember to include the indexed media folders in `MMR_MEDIA_ROOTS` so corpus page images are authorized for delivery.

---

## 7. Running FastAPI & Streamlit

### FastAPI gateway (`api.main:app`)

```bash
uvicorn api.main:app --host 127.0.0.1 --port 8000
# Or via the service manager:
python scripts/service_manager.py status
python scripts/service_manager.py start
```

### Prototype API & Streamlit UI

See [docs/PROTOTYPE_QUICKSTART.md](docs/PROTOTYPE_QUICKSTART.md) for `api.prototype_main` and `ui/prototype.py`.

---

## 8. Representative Requests **[Requires GPU / live acceptance]**

```bash
# Liveness (works without services)
curl -s http://127.0.0.1:8000/health | python -m json.tool

# Readiness (shows dependency status)
curl -s http://127.0.0.1:8000/health/ready | python -m json.tool

# Retrieval-only search (no reader generation), over a corpus you have indexed (here "handbook")
curl -s -X POST http://127.0.0.1:8000/v1/search \
  -H "Content-Type: application/json" \
  -d '{"query": "What was decided?", "corpus_scope": "handbook", "retrieval_only": true, "request_options": {"include_evidence": true}}'

# Grounded text/table QA with caller-supplied context (no corpus needed)
curl -s -X POST http://127.0.0.1:8000/v1/search \
  -H "Content-Type: application/json" \
  -d '{"query": "Which region has more orders, and by how many?", "source_context": {"table": "| Region | Orders |\n|---|---|\n| North | 12 |\n| South | 9 |"}}'
```

Name the corpus with `corpus_scope`. Without it a request searches the `default` entry of
`config/corpus_registry.json`, which names development collections that are not part of this repository, and returns
503. Fields the request schema does not define are ignored without an error, so check spelling: attachments are
`image`, `audio` and `video`.

---

For a pilot with other users (launch order, health and smoke checks, ingestion, limits, corpus permissions), see
[docs/release/PILOT_OPERATIONS.md](docs/release/PILOT_OPERATIONS.md).

---

## 9. Running Automated Tests & Static Checks **[CPU-verified]**

```bash
# Verify every test module is classified in release_suite.txt or release_suite_excluded.tsv
python -m pytest -q tests/test_release_suite_manifest.py

# Portable release suite (forward order, empty HOME/HF cache, network guard active)
PYTHON_BIN=python scripts/run_release_suite.sh

# Reverse file order (order-dependence check)
PYTHON_BIN=python SUITE_ORDER=reverse scripts/run_release_suite.sh

# Acceptance tooling (recording proxy), outside tests/
python -m pytest -q acceptance/tests

# Optional local lint and incremental type checks (configured in pyproject.toml).
# Run in a separate lightweight virtualenv so ruff/mypy stay decoupled from
# locked runtime dependencies and mypy does not scan heavy third-party stubs.
python -m pip install ruff==0.17.8 mypy==2.5.0
ruff check api src ui acceptance scripts tests
mypy
```

Excluded modules and single tests are documented with category and reason in `tests/release_suite_excluded.tsv`.

For containerized Qdrant plus the CPU-only gateway (clearly separated from stand-in smoke tests and external GPU model servers), see [docs/DOCKER_COMPOSE.md](docs/DOCKER_COMPOSE.md).

---

## 10. Reproducing Engineering Evaluation Artifacts **[CPU-verified]**

Verify the current tree's evidence-boundary fault injection and 71 targeted tests (CPU-only, fake model clients, **no historical Git commits required**):

```bash
PYTHON_BIN=python bash docs/release/evidence/before_after.sh --current-only /tmp/omnirag-boundary-repro
```

Compare against the preserved traces in `docs/release/evidence/fault_injection_{before,after}.json`. Replaying the historical `7ceb957`-vs-`b497cad` comparison without `--current-only` requires the private development Git history.

Reproduce the authorization-check microbenchmark (synthetic images in `$DIR`):

```bash
python docs/release/evidence/overhead_microbench.py /tmp/omnirag-bench-imgs
```
