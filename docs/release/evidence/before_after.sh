#!/usr/bin/env bash
# Reproduce the media-boundary and request-safety checks.
#
#   docs/release/evidence/before_after.sh --current-only NEW_OUTPUT_DIR
#       Self-contained mode for a fresh public export (no historical Git
#       commits required). Runs fault_injection.py and the 71 targeted
#       boundary/request-safety tests against the current working tree.
#
#   docs/release/evidence/before_after.sh NEW_OUTPUT_DIR
#       Full before/after mode. Requires the private development Git history
#       containing commits 7ceb957 (before) and b497cad (after).
#
# Exit status is nonzero if a test fails, if unauthorized media reaches a model,
# if a scenario cannot be run or if approved media does not arrive.
#
# PYTHON_BIN selects the interpreter.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../.." && pwd)
python=${PYTHON_BIN:-python3}
dead=http://127.0.0.1:1

if [ "${1:-}" = "--current-only" ]; then
  [ $# -eq 2 ] && [ ! -e "$2" ] || { echo "usage: $0 --current-only NEW_OUTPUT_DIR" >&2; exit 2; }
  mkdir -p "$2"
  out=$(cd "$2" && pwd)
  mkdir -p "$out/env/home" "$out/env/tmp" "$out/env/hf" "$out/guard"
  cp "$repo/tests/release_guard/sitecustomize.py" "$out/guard/sitecustomize.py"
  cd "$repo"
  run_cur() {
    env -i PATH="$PATH" HOME="$out/env/home" TMPDIR="$out/env/tmp" HF_HOME="$out/env/hf" \
      HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH="$out/guard" PYTHONDONTWRITEBYTECODE=1 \
      CUDA_VISIBLE_DEVICES= MMR_ENABLE_MINICPMO=false QDRANT_URL=$dead EMBEDDING_SERVICE_URL=$dead \
      RERANKER_SERVICE_URL=$dead GENERATION_SERVICE_URL=$dead MMR_MINICPMO_BASE_URL=$dead \
      "$python" "$@"
  }
  status=0
  echo "== current tree: fault injection"
  run_cur "$here/fault_injection.py" "$out/fault_injection_current.json" || status=1
  echo "== current tree: boundary & request-safety tests"
  run_cur -m pytest -p no:cacheprovider -q tests/test_release_evidence_boundary.py \
    tests/test_release_request_safety.py > "$out/tests_current.log" 2>&1 || status=1
  tail -1 "$out/tests_current.log"
  [ "$status" -eq 0 ] || echo "FAILED: see the lines above and $out/tests_current.log" >&2
  exit "$status"
fi

before=7ceb957
after=b497cad
[ $# -eq 1 ] && [ ! -e "$1" ] || { echo "usage: $0 [--current-only] NEW_OUTPUT_DIR" >&2; exit 2; }
if ! git -C "$repo" cat-file -e "${before}^{commit}" 2>/dev/null || ! git -C "$repo" cat-file -e "${after}^{commit}" 2>/dev/null; then
  echo "error: historical commits $before and $after are not present in this repository." >&2
  echo "This is expected in a fresh-history public export. Use --current-only to verify the current tree," >&2
  echo "and compare against the preserved reference traces in docs/release/evidence/fault_injection_{before,after}.json." >&2
  exit 2
fi
mkdir -p "$1"
out=$(cd "$1" && pwd)

for side in before after; do
  mkdir -p "$out/$side" "$out/env-$side/home" "$out/env-$side/tmp" "$out/env-$side/hf"
  git -C "$repo" archive "${!side}" | tar -x -C "$out/$side"
done
for file in tests/test_release_evidence_boundary.py tests/test_release_request_safety.py src/gateway/request_limits.py; do
  git -C "$repo" show "$after:$file" > "$out/before/$file"
done
git -C "$repo" show "$after:tests/release_guard/sitecustomize.py" > "$out/guard.py"
mkdir "$out/guard" && mv "$out/guard.py" "$out/guard/sitecustomize.py"

# The "before" tree is expected to fail; only the "after" tree decides the exit status.
status=0
for side in before after; do
  cd "$out/$side"
  run() {
    env -i PATH="$PATH" HOME="$out/env-$side/home" TMPDIR="$out/env-$side/tmp" HF_HOME="$out/env-$side/hf" \
      HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH="$out/guard" PYTHONDONTWRITEBYTECODE=1 \
      CUDA_VISIBLE_DEVICES= MMR_ENABLE_MINICPMO=false QDRANT_URL=$dead EMBEDDING_SERVICE_URL=$dead \
      RERANKER_SERVICE_URL=$dead GENERATION_SERVICE_URL=$dead MMR_MINICPMO_BASE_URL=$dead \
      "$python" "$@"
  }
  echo "== $side: fault injection"
  run "$here/fault_injection.py" "$out/fault_injection_$side.json" || { [ "$side" = before ] || status=1; }
  echo "== $side: new tests"
  run -m pytest -p no:cacheprovider -q tests/test_release_evidence_boundary.py \
    tests/test_release_request_safety.py > "$out/tests_$side.log" 2>&1 || { [ "$side" = before ] || status=1; }
  tail -1 "$out/tests_$side.log"
done
exit "$status"
