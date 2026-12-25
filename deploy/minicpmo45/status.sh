#!/usr/bin/env bash
# Show the state of the MiniCPM-o 4.5 service instance selected by MINICPMO_PORT (default 8004).

set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

echo "=========================================================="
echo " MiniCPM-o 4.5 service status (${INSTANCE})"
echo "=========================================================="

if [ ! -f "${PID_FILE}" ]; then
    echo "Service Status: STOPPED (no PID file at ${PID_FILE})"
else
    PID="$(cat "${PID_FILE}")"
    if ps -p "${PID}" > /dev/null 2>&1; then
        echo "Service Status : RUNNING (PID: ${PID})"
        ps -p "${PID}" -o pid,user,%cpu,%mem,etime,cmd
    else
        echo "Service Status : DEAD (stale PID ${PID})"
    fi
fi

echo ""
echo "--- Health Probe (${HEALTH_URL}) ---"
if curl -s -f -m 5 "${HEALTH_URL}" > /dev/null 2>&1; then
    curl -s -m 5 "${HEALTH_URL}" | "${PYTHON_BIN}" -m json.tool
else
    echo "Health endpoint: NOT REACHABLE"
fi

echo ""
echo "--- GPU ${TARGET_PHYSICAL_GPU} Status ---"
nvidia-smi --query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu --format=csv | awk -F', ' -v gpu="${TARGET_PHYSICAL_GPU}" '$1=="index" || $1==gpu'
