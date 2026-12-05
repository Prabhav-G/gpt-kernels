#!/usr/bin/env bash
# Final reproduction (M6) on a fresh machine, following the README's GPU steps: environment
# check, data rebuild with the SHA-256 check, the full test suite, then one logged run repeated
# exactly: M4 run cuda_s1 (200 steps, custom CUDA kernels, seed 1; R-026 logged final validation
# loss 6.17188 on another host). The CUDA arm is deterministic (R-021), so the expectation
# written down before running is a bit-identical log; any difference is reported as found.
# Run inside tmux on the pod: scripts/gpu/repro.sh results/<session>
set -uo pipefail
OUT=${1:?results dir}
cd "$(dirname "$0")/../.."
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-13.2}
export PATH="$HOME/.local/bin:$PWD/.venv/bin:$CUDA_HOME/bin:$PATH"
mkdir -p "$OUT"
log() { echo "== $1 $(date -u +%T)" | tee -a "$OUT/repro.log"; }

log "start $(git rev-parse --short HEAD)"
scripts/gpu/env_check.sh "$OUT" > "$OUT/env_check_console.txt" 2>&1
log "env_check exit $?"
scripts/gpu/data_on_pod.sh "$OUT" > "$OUT/data_on_pod.txt" 2>&1 \
  || { log "STOP: data not verified"; exit 1; }
log "data verified"
uv run pytest -q -rs > "$OUT/pytest.txt" 2>&1
log "pytest exit $?"
M4_RUNS="cuda_s1" scripts/gpu/m4.sh "$OUT" cuda > "$OUT/m4_console.txt" 2>&1
log "m4 cuda_s1 exit $? (the analysis step expects all ten runs and may fail here)"
log "REPRO DONE"
