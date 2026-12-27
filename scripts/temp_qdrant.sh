#!/usr/bin/env bash
# A throwaway Qdrant on loopback, for smoke runs and trial ingestion, so that no
# existing vector store is written.
#
#   scripts/temp_qdrant.sh start  [PORT] [STORAGE_DIR]
#   scripts/temp_qdrant.sh status [PORT]
#   scripts/temp_qdrant.sh stop   [PORT]
#
# Without STORAGE_DIR the data lives in the container and is removed by stop.
# Only a container this script made (it carries a label) is ever removed.
set -euo pipefail

ACTION="${1:-}"
PORT="${2:-6343}"
STORAGE="${3:-}"
IMAGE="qdrant/qdrant:v1.19.1"
NAME="omnirag_tmp_qdrant_${PORT}"
LABEL="omnirag.temporary=1"

case "${PORT}" in
    *[!0-9]*|"") echo "ERROR: PORT must be a number" >&2; exit 2 ;;
esac
if [ "${PORT}" = "6333" ] || [ "${PORT}" = "6334" ]; then
    echo "ERROR: ${PORT} is a standard Qdrant port; choose another" >&2
    exit 2
fi

ours() { [ -n "$(docker ps -aq --filter "name=^/${NAME}$" --filter "label=${LABEL}")" ]; }

case "${ACTION}" in
    start)
        volume=()
        if [ -n "${STORAGE}" ]; then
            mkdir -p "${STORAGE}"
            # Snapshots go inside the folder: the image's own snapshot path cannot be written as this user.
            volume=(-v "$(cd "${STORAGE}" && pwd):/qdrant/storage" --user "$(id -u):$(id -g)"
                    -e QDRANT__STORAGE__SNAPSHOTS_PATH=/qdrant/storage/snapshots)
        fi
        # --pull never: a missing image is an error, not a download.
        docker run -d --pull never --name "${NAME}" --label "${LABEL}" \
            --memory 3g -e QDRANT__SERVICE__MAX_WORKERS=4 -e QDRANT__STORAGE__PERFORMANCE__MAX_SEARCH_THREADS=4 \
            -e QDRANT__TELEMETRY_DISABLED=true -p "127.0.0.1:${PORT}:6333" "${volume[@]}" "${IMAGE}" >/dev/null
        for _ in $(seq 1 60); do
            if curl -sf "http://127.0.0.1:${PORT}/healthz" >/dev/null 2>&1; then
                echo "QDRANT_URL=http://127.0.0.1:${PORT}"
                exit 0
            fi
            sleep 1
        done
        echo "ERROR: no answer on port ${PORT} after 60 s" >&2
        docker logs --tail 20 "${NAME}" >&2 || true
        docker rm -f "${NAME}" >/dev/null || true
        exit 1
        ;;
    status)
        if ours; then echo "${NAME}: $(docker inspect -f '{{.State.Status}}' "${NAME}") on 127.0.0.1:${PORT}"; else echo "${NAME}: not running"; fi
        ;;
    stop)
        if ours; then docker rm -f "${NAME}" >/dev/null && echo "${NAME}: removed"
        else echo "${NAME}: no container made by this script; nothing stopped"; fi
        ;;
    *)
        echo "Usage: $0 {start|status|stop} [PORT] [STORAGE_DIR]" >&2
        exit 2
        ;;
esac
