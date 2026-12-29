# Docker Compose Deployment Guide

`compose.yaml` packages **supporting infrastructure (`qdrant/qdrant:v1.19.1`) and the CPU-only API gateway (`api.main:app`)** using the repository's pinned `requirements-cpu.lock`. It intentionally does **not** containerize GPU model services (`Qwen3-VL-Embedding-2B`, `Qwen3-VL-Reranker-2B`, `Qwen3.8-27B`, or `MiniCPM-o 4.5`), which require dedicated GPU hosts, model downloads, and separate serving environments (`requirements-serving.txt`, `deploy/minicpmo45/`).

All published ports bind to `127.0.0.1` only. Authentication defaults are preserved (`MMR_ALLOW_UNAUTHENTICATED_NETWORK=0`), so requests sent from the host across the Docker bridge require `MMR_API_KEYS`.

## Try it on a laptop (demo profile)

```bash
docker compose --profile demo up --build
```

Then open <http://127.0.0.1:8501>, pick **Ask an ingested corpus**, choose `demo_handbook` and ask, for example,
"Where are forklifts charged?" or "Where do visitors sign in?". A question the handbook cannot answer is declined.
You can also upload your own `.txt` or `.md` files in **Ingest documents**.
The page offers three of these questions as buttons under the question box.

<p align="center">
  <img alt="The demo page answering 'How often is pump P-7 serviced?' from the sample handbook with stand-in models: a cited answer, status cards, the request pipeline and the citation list." src="demo/ui/answer.png" width="100%">
</p>
<p align="center"><sub>The laptop demo with stand-in models (word-hashing search and extractive answers, no weights). The badge
in the answer is citation 1, listed under Citations. Screenshot taken on 2026-12-29.</sub></p>

The `demo` service runs three things in one container, because the page and the prototype API talk over loopback only:

- **Stand-in models** ([`deploy/standins/server.py`](../deploy/standins/server.py)): word-hashing embeddings, a
  shared-word reranker, and a reader that quotes the one delivered sentence that best matches the question, with that
  block's citation label, or declines. No weights, no GPU.
- **The prototype API** (`api.prototype_main`) on loopback port 8005, with a random key generated at start.
- **The Streamlit page** (`ui/prototype.py`), published on `127.0.0.1:8501`.

A sample handbook ([`deploy/standins/sample/`](../deploy/standins/sample/)) is indexed into Qdrant at start. What you
see is the real request path (retrieval, reranking, the delivery plan, citation verification and refusals) with
stand-ins in place of models: it shows how the system behaves, not how good the models are. Text corpora work end to
end; images, audio and video need the real models. CI builds this profile and runs
[`deploy/standins/smoke_demo.py`](../deploy/standins/smoke_demo.py) against it on every push.

## Three deployment modes

| Mode | What runs in Compose | Model services | What works |
|---|---|---|---|
| **1. CPU-only infra + gateway** | `qdrant`, `gateway` | None running | `/health` returns `200`; `/health/ready` reports `qdrant` ready and model services unavailable (`503 NOT_READY`); API key enforcement and upload validation work |
| **2. Stand-in model smoke test** | `qdrant`, `gateway` | Host stand-in HTTP servers (for example `acceptance/fake_providers.py`) reached via `host.docker.internal` | End-to-end gateway -> Qdrant -> HTTP provider wiring on CPU without GPUs (proves plumbing only, not model quality) |
| **3. Real-model GPU deployment** | `qdrant`, `gateway` | External vLLM & `MiniCPM-o 4.5` services launched per `config/model_services.yaml` and `deploy/minicpmo45/start.sh` | Full multimodal RAG (**not validated in Compose**; live runs in `docs/acceptance/` used host-process services) |

## Quick start (Mode 1 — CPU-only)

```bash
cp .env.compose.example .env.compose
# Edit .env.compose and replace MMR_API_KEYS with a random secret.

docker compose --env-file .env.compose config -q
docker compose --env-file .env.compose up -d --build
```

Check liveness and readiness:

```bash
# Liveness works without an API key:
curl -s http://127.0.0.1:8000/health | python3 -m json.tool

# Readiness reports Qdrant ready and external model services unavailable (HTTP 503):
curl -i -s http://127.0.0.1:8000/health/ready
```

Requests to `/v1/*` and `/metrics` require the configured API key:

```bash
curl -s http://127.0.0.1:8000/metrics -H "X-API-Key: <your-key>" | head
```

Stop and clean up (add `-v` only if you want to delete the `qdrant_storage` volume):

```bash
docker compose --env-file .env.compose down
```

## Mode 2 — Stand-in model smoke test

Start stand-in HTTP model services on the host (listening on `0.0.0.0` or Docker bridge IP — note that loopback-only `127.0.0.1` inside the host is not reachable from a bridge container without `--network host` or binding the bridge address). Point `EMBEDDING_SERVICE_URL`, `RERANKER_SERVICE_URL`, `GENERATION_SERVICE_URL`, `GENERATION_VISION_URL`, and `MMR_MINICPMO_BASE_URL` in `.env.compose` to those URLs, then run:

```bash
docker compose --env-file .env.compose up -d gateway
curl -s http://127.0.0.1:8000/health/ready | python3 -m json.tool
```

When you are done, stop the stand-in servers and Compose stack. For the full synthetic 17-case rehearsal (which launches `scripts/temp_qdrant.sh` and `acceptance/fake_providers.py` directly on loopback), see [CLEAN_ROOM_VERIFICATION.md](release/CLEAN_ROOM_VERIFICATION.md).

## Mode 3 — External GPU model services (not validated in Compose)

Launch the model services outside this Compose file using `config/model_services.yaml` and `deploy/minicpmo45/start.sh` (see [QUICKSTART.md](../QUICKSTART.md) and [PILOT_OPERATIONS.md](release/PILOT_OPERATIONS.md)), set the reachable URLs in `.env.compose`, and—if serving corpus page images or server-side media paths—bind-mount the exact read-only directories and set `MMR_MEDIA_ROOTS` to those container paths via a local `compose.override.yaml`.

## Known limitations

- **No GPU services in Compose:** full-stack GPU startup is intentionally excluded because it cannot be validated without GPUs and model weights.
- **Read-only/missing media roots by default:** `MMR_MEDIA_ROOTS` is empty by default, so server-side paths and stored page images are disabled until explicitly mounted and configured.
- **Single-replica gateway:** caches and admission limits are per process.
- **Bridge IP authentication:** without `MMR_API_KEYS`, `LocalOnlyWithoutKeysMiddleware` rightly rejects requests forwarded across the Docker bridge with HTTP `403 LOCAL_ACCESS_ONLY`.
