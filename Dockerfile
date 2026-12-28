# CPU-only Omni-RAG API gateway image (api.main:app).
# Does NOT bundle model weights, CUDA toolkits, or GPU model-serving engines (vLLM / MiniCPM-o).
# Model services run externally; see docs/DOCKER_COMPOSE.md and config/model_services.yaml.

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Minimal OS dependency for container healthcheck.
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install the pinned CPU-only dependency lock without changing any versions.
COPY requirements-cpu.lock ./
RUN python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.13.0 \
    && python -m pip install -r requirements-cpu.lock \
    && python -m pip check

# Copy runtime application code and configuration only.
COPY api ./api
COPY src ./src
COPY config ./config
COPY scripts ./scripts
COPY ui ./ui

# Run as an unprivileged user.
RUN useradd --create-home --uid 10001 omnirag \
    && mkdir -p /srv/omnirag/media /srv/omnirag/corpora \
    && chown -R omnirag:omnirag /app /srv/omnirag
USER omnirag

# Safe defaults: authentication stays enforced (loopback-only if MMR_API_KEYS is unset),
# and server-side media paths remain disabled until MMR_MEDIA_ROOTS is explicitly configured.
ENV MMR_ALLOW_UNAUTHENTICATED_NETWORK=0 \
    MMR_CLAP_DEVICE=cpu

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -sf http://127.0.0.1:8000/health >/dev/null || exit 1

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
