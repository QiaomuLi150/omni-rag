# Prototype API & Streamlit UI Quickstart

> The portable quickstart for `api.prototype_main` and `ui/prototype.py`.

## Required Environment Variables

| Component | Variable | Default | Purpose |
|---|---|---|---|
| Prototype API (`api.prototype_main`) | `MMR_PROTOTYPE_API_KEY` | **Required (≥24 chars)** | API key enforced at startup/import (`RuntimeError` if unset or shorter than 24 characters) |
| Streamlit UI (`ui/prototype.py`) | `PROTOTYPE_API_KEY` | unset | Key sent to the prototype API |
| Streamlit UI (`ui/prototype.py`) | `SEARCH_API_BASE_URL` | `http://127.0.0.1:8005` | Base URL of the prototype API (`api.prototype_main`; loopback IP only) |
| Streamlit UI (`ui/prototype.py`) | `SEARCH_API_KEY` | unset | Key sent to `/v1/*` on the main search gateway |
| Both APIs | `MMR_MEDIA_ROOTS` | unset (disabled) | Required colon-separated directories for server-side media paths and corpus page images. The prototype adds its upload folders itself, but **not** `data/corpora/`, where the pages of an uploaded PDF are stored |
| Prototype API | `MMR_AV_TRANSCRIPTS` | `1` | Audio and video uploads are also transcribed, which needs MiniCPM-o and adds one request per span of speech (at most `MMR_AV_ASR_MAX_CALLS_PER_FILE`, 16, per file). If it cannot be reached the upload still succeeds, searchable by sound and picture, and says which files have no transcript. A collection built before this has none until it is uploaded again |
| Prototype API | `MMR_PROTOTYPE_TYPED_READER_CONTRACT` | `0` | `1` asks readers for a typed JSON answer. Never run live, and the MiniCPM-o server does not enforce the format |

Without an API key configured, the **main** gateway (`api.main`) accepts loopback callers (`127.0.0.1`) only; the **prototype** API (`api.prototype_main`) refuses to import/start unless `MMR_PROTOTYPE_API_KEY` is at least 24 characters. Never commit real keys to git.

## Starting the Prototype Server (CPU-import verified; live queries need backend services)

> **Import side effect:** Importing `api.prototype_main` creates `data/prototype/corpus_registry.json` if it does not exist. Avoid committing generated files under `data/prototype/`.

```bash
export MMR_PROTOTYPE_API_KEY="replace-with-a-random-24-plus-char-secret"
export MMR_MEDIA_ROOTS="$PWD/data/corpora"          # without it, pages of an uploaded PDF are dropped
uvicorn api.prototype_main:app --host 127.0.0.1 --port 8005
```

## Starting the Streamlit UI

```bash
export SEARCH_API_BASE_URL="http://127.0.0.1:8005"
export SEARCH_API_KEY="replace-with-gateway-key"
export PROTOTYPE_API_KEY="replace-with-a-random-24-plus-char-secret"

streamlit run ui/prototype.py --server.address 127.0.0.1 --server.port 8501
```

For the main search UI (`ui/app.py`):

```bash
streamlit run ui/app.py --server.address 127.0.0.1 --server.port 8502
```

For a scripted walk through all four media types, see the [demonstration guide](../DEMONSTRATION_GUIDE.md).
