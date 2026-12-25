#!/usr/bin/env bash
# Shared settings for the MiniCPM-o 4.5 service scripts.  Sourced, not run.
#
# Defaults describe the production instance: physical GPU 1, 127.0.0.1:8004.
# Override with environment variables to run another instance beside it, e.g.
#   TARGET_PHYSICAL_GPU=4 MINICPMO_PORT=8014 ./start.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
RUNTIME_DIR="${PROJECT_ROOT}/runtime"
LOG_DIR="${PROJECT_ROOT}/logs"

export TARGET_PHYSICAL_GPU="${TARGET_PHYSICAL_GPU:-1}"
export MINICPMO_HOST="${MINICPMO_HOST:-127.0.0.1}"
export MINICPMO_PORT="${MINICPMO_PORT:-8004}"
export MODEL_ID="openbmb/MiniCPM-o-4_5"
PYTHON_VENV="${MINICPMO_VENV:-${PROJECT_ROOT}/.venv_minicpmo45}"
PYTHON_BIN="${PYTHON_VENV}/bin/python"
# Refuse to start with less free GPU memory than this (MiB).
MIN_FREE_MIB="${MINICPMO_MIN_FREE_MIB:-28672}"

# The production instance keeps its historical file names; any other port gets its own.
if [ "${MINICPMO_PORT}" = "8004" ]; then
    INSTANCE="minicpmo45"
else
    INSTANCE="minicpmo45_${MINICPMO_PORT}"
fi
PID_FILE="${RUNTIME_DIR}/${INSTANCE}.pid"
LOG_FILE="${LOG_DIR}/${INSTANCE}.log"
HEALTH_URL="http://${MINICPMO_HOST}:${MINICPMO_PORT}/health"
