#!/usr/bin/env bash
# The CPU demonstration in one container: stand-in models, the prototype API and
# the Streamlit page.  The API and the page only talk to each other over
# loopback, so all three run here; Qdrant runs in its own container.
set -euo pipefail
cd "$(dirname "$0")/../.."

export MMR_PROTOTYPE_API_KEY="${MMR_PROTOTYPE_API_KEY:-$(python -c 'import secrets; print(secrets.token_urlsafe(32))')}"
export PROTOTYPE_API_KEY="${MMR_PROTOTYPE_API_KEY}"
export SEARCH_API_BASE_URL="http://127.0.0.1:8005"
export EMBEDDING_SERVICE_URL="http://127.0.0.1:8001" RERANKER_SERVICE_URL="http://127.0.0.1:8002"
export GENERATION_SERVICE_URL="http://127.0.0.1:8003" GENERATION_MODEL_ID="standin"
export GENERATION_VISION_URL="http://127.0.0.1:8004" MMR_MINICPMO_BASE_URL="http://127.0.0.1:8004"
# Tells the page to say that it runs on stand-in models.
export OMNI_RAG_DEMO_MODE=standin
export MMR_AV_TRANSCRIPTS="${MMR_AV_TRANSCRIPTS:-0}"
export MMR_MEDIA_ROOTS="${MMR_MEDIA_ROOTS:-/app/data/corpora}"
mkdir -p "${MMR_MEDIA_ROOTS%%:*}"

python deploy/standins/server.py --host 127.0.0.1 --ports 8001,8002,8003,8004 &
python -m uvicorn api.prototype_main:app --host 127.0.0.1 --port 8005 &
python deploy/standins/seed_demo.py

echo "Open http://127.0.0.1:8501 and ask about the demo_handbook corpus (stand-in models, not real ones)."
exec python -m streamlit run ui/prototype.py --server.address 0.0.0.0 --server.port 8501 \
    --server.headless true --browser.gatherUsageStats false
