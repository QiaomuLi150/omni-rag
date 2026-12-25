#!/usr/bin/env bash
# Portable release suite: CPU only, no model weights, no datasets, no services.
#
#   scripts/run_release_suite.sh [extra pytest arguments]
#
# PYTHON_BIN selects the interpreter. SUITE_ORDER=reverse runs the files in
# reverse order, to expose order dependence. The run gets an empty home
# directory and model cache, and a guard that refuses connections to
# non-loopback addresses and to anything already listening on this machine.
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
python=${PYTHON_BIN:-python3}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir "$work/home" "$work/tmp" "$work/hf"

mapfile -t files < <(grep -Ev '^[[:space:]]*(#|$)' "$root/tests/release_suite.txt")
[ "${#files[@]}" -gt 0 ] || { echo "release suite list is empty" >&2; exit 1; }
if [ "${SUITE_ORDER:-}" = reverse ]; then
  mapfile -t files < <(printf '%s\n' "${files[@]}" | tac)
fi

mapfile -t deselect < <(awk -F '\t' '!/^#/ && $1 ~ /::/ {print "--deselect=" $1}' "$root/tests/release_suite_excluded.tsv")

cd "$root"
dead=http://127.0.0.1:1
env -i PATH="$PATH" LANG="${LANG:-C.UTF-8}" HOME="$work/home" TMPDIR="$work/tmp" \
  HF_HOME="$work/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
  PYTHONPATH="$root/tests/release_guard" PYTHONDONTWRITEBYTECODE=1 \
  CUDA_VISIBLE_DEVICES= MMR_ENABLE_MINICPMO=false OMP_NUM_THREADS=4 \
  QDRANT_URL=$dead EMBEDDING_SERVICE_URL=$dead RERANKER_SERVICE_URL=$dead \
  GENERATION_SERVICE_URL=$dead GENERATION_VISION_URL= MMR_MINICPMO_BASE_URL=$dead MMR_LECTURE_AV_ENDPOINT=$dead \
  "$python" -m pytest -p no:cacheprovider -q -m "not serving and not gpu" "${files[@]}" "${deselect[@]}" "$@"
