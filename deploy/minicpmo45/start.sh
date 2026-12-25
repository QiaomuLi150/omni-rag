#!/usr/bin/env bash
# Start the MiniCPM-o 4.5 service (see common.sh for the settings and their defaults).

set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
mkdir -p "${RUNTIME_DIR}" "${LOG_DIR}"
export CUDA_VISIBLE_DEVICES="${TARGET_PHYSICAL_GPU}"

echo "=========================================================="
echo " Starting MiniCPM-o 4.5 service (${INSTANCE})"
echo "=========================================================="
echo "Physical GPU : ${TARGET_PHYSICAL_GPU}"
echo "Address      : ${MINICPMO_HOST}:${MINICPMO_PORT}"
echo "Model        : ${MODEL_ID}"

# 1. Already running?
if [ -f "${PID_FILE}" ]; then
    EXISTING_PID="$(cat "${PID_FILE}")"
    if ps -p "${EXISTING_PID}" > /dev/null 2>&1; then
        echo "ERROR: this instance is already running on PID ${EXISTING_PID}"
        exit 1
    fi
    echo "Stale PID file detected. Removing..."
    rm -f "${PID_FILE}"
fi

# 2. Port free?
if command -v ss > /dev/null 2>&1; then
    if ss -tln | grep -q ":${MINICPMO_PORT} "; then
        echo "ERROR: Port ${MINICPMO_PORT} is already occupied!"
        exit 1
    fi
elif command -v netstat > /dev/null 2>&1; then
    if netstat -tln | grep -q ":${MINICPMO_PORT} "; then
        echo "ERROR: Port ${MINICPMO_PORT} is already occupied!"
        exit 1
    fi
fi

# 3. Enough free GPU memory?
FREE_VRAM_MIB=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', ' -v gpu="${TARGET_PHYSICAL_GPU}" '$1==gpu {print $2}')
if [ -z "${FREE_VRAM_MIB}" ]; then
    echo "ERROR: Could not read free memory for GPU ${TARGET_PHYSICAL_GPU} via nvidia-smi"
    exit 1
fi
echo "GPU ${TARGET_PHYSICAL_GPU} free memory: ${FREE_VRAM_MIB} MiB (minimum ${MIN_FREE_MIB} MiB)"
if [ "${FREE_VRAM_MIB}" -lt "${MIN_FREE_MIB}" ]; then
    echo "ABORT: GPU_MEMORY_INSUFFICIENT"
    exit 1
fi

# 4. Python environment present?
if [ ! -x "${PYTHON_BIN}" ]; then
    echo "ERROR: Python binary not found at ${PYTHON_BIN}"
    exit 1
fi

# 5. Launch
# Detach from the invoking shell's process group as well as ignoring SIGHUP.
# Command runners can clean up the entire foreground process group on exit.
if ! command -v setsid > /dev/null 2>&1; then
    echo "ERROR: setsid is required to detach the service safely"
    exit 1
fi
echo "Launching server process..."
nohup setsid "${PYTHON_BIN}" "${SCRIPT_DIR}/server.py" < /dev/null > "${LOG_FILE}" 2>&1 &
SERVER_PID=$!
echo "${SERVER_PID}" > "${PID_FILE}"
echo "PID: ${SERVER_PID}    log: ${LOG_FILE}"

# 6. Wait for readiness (up to 180 s)
echo "Waiting for ${HEALTH_URL} ..."
READY=0
for i in $(seq 1 90); do
    if ! ps -p "${SERVER_PID}" > /dev/null 2>&1; then
        echo "ERROR: Server process died during startup! Recent log:"
        tail -n 25 "${LOG_FILE}"
        rm -f "${PID_FILE}"
        exit 1
    fi
    HTTP_CODE=$(curl -s -o /dev/null -w "%{http_code}" "${HEALTH_URL}" 2>/dev/null || true)
    if [ "${HTTP_CODE}" = "200" ]; then
        READY=1
        break
    fi
    sleep 2
done

if [ "${READY}" -eq 1 ]; then
    echo "SUCCESS: MiniCPM-o 4.5 is healthy at http://${MINICPMO_HOST}:${MINICPMO_PORT}"
    curl -s "${HEALTH_URL}" | "${PYTHON_BIN}" -m json.tool
    exit 0
fi
echo "ERROR: Timed out waiting for readiness."
tail -n 30 "${LOG_FILE}"
exit 1
