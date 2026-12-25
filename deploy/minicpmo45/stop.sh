#!/usr/bin/env bash
# Stop the MiniCPM-o 4.5 service instance selected by MINICPMO_PORT (default 8004).
# Terminates ONLY the process recorded in that instance's PID file.

set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

if [ ! -f "${PID_FILE}" ]; then
    echo "Notice: No PID file found at ${PID_FILE}. This instance is not running."
    exit 0
fi

TARGET_PID="$(cat "${PID_FILE}")"
if [ -z "${TARGET_PID}" ]; then
    echo "Notice: PID file is empty. Removing."
    rm -f "${PID_FILE}"
    exit 0
fi

echo "Stopping MiniCPM-o 4.5 (${INSTANCE}) on PID ${TARGET_PID}..."
if ! ps -p "${TARGET_PID}" > /dev/null 2>&1; then
    echo "Process ${TARGET_PID} is not running. Cleaning up stale PID file."
    rm -f "${PID_FILE}"
    exit 0
fi

# Never signal a process that is not this service.
CMD_LINE=$(ps -p "${TARGET_PID}" -o cmd= || true)
if [[ "${CMD_LINE}" != *"server.py"* ]]; then
    echo "SAFETY ABORT: PID ${TARGET_PID} command does not match 'server.py'! Command: ${CMD_LINE}"
    exit 1
fi

kill -15 "${TARGET_PID}" 2>/dev/null || true
TERMINATED=0
for i in $(seq 1 15); do
    if ! ps -p "${TARGET_PID}" > /dev/null 2>&1; then
        TERMINATED=1
        break
    fi
    sleep 1
done

if [ "${TERMINATED}" -eq 1 ]; then
    echo "PID ${TARGET_PID} stopped cleanly."
else
    echo "Warning: PID ${TARGET_PID} did not stop within 15s. Sending SIGKILL..."
    kill -9 "${TARGET_PID}" 2>/dev/null || true
    sleep 2
    echo "PID ${TARGET_PID} killed."
fi
rm -f "${PID_FILE}"

echo "GPU ${TARGET_PHYSICAL_GPU} memory after stop:"
nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader | awk -F', ' -v gpu="${TARGET_PHYSICAL_GPU}" '$1==gpu {print "GPU " gpu " - Used: " $2 ", Free: " $3}'
exit 0
