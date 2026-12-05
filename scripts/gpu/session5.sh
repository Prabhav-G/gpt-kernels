#!/usr/bin/env bash
# Session 5 driver (docs/GPU_LOG.md): the two M5 main runs on one pod, PyTorch baseline first,
# then the custom CUDA kernels (DESIGN.md section 6, scripts/gpu/m5.sh).
# Order: environment check; data rebuild and SHA-256 check (stops everything on a mismatch);
# the full test suite (the CUDA run is skipped if any CUDA test fails); the resume rehearsal for
# both arms (the CUDA attention was rewritten after R-021); then the two runs.
# Safe to rerun on a new pod after an interruption: m5.sh resumes from runs/m5_<arm>/ckpt.pt if
# the runs/ directory was copied over, and a finished arm (evals.json present) is skipped.
# Run inside tmux on the pod: scripts/gpu/session5.sh results/<session>
set -uo pipefail
OUT=${1:?results dir}
cd "$(dirname "$0")/../.."
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-13.2}
export PATH="$HOME/.local/bin:$PWD/.venv/bin:$CUDA_HOME/bin:$PATH"
mkdir -p "$OUT"
log() { echo "== $1 $(date -u +%T)" | tee -a "$OUT/session5.log"; }

log "start $(git rev-parse --short HEAD)"
scripts/gpu/env_check.sh "$OUT" > "$OUT/env_check_console.txt" 2>&1
log "env_check exit $?"
scripts/gpu/data_on_pod.sh "$OUT" > "$OUT/data_on_pod.txt" 2>&1 \
  || { log "STOP: data not verified, no M5 run"; exit 1; }
log "data verified"
uv run pytest -q -rs > "$OUT/pytest.txt" 2>&1
log "pytest exit $?"
ARMS="baseline"
if grep -qE "^(FAILED|ERROR) .*cuda" "$OUT/pytest.txt"; then
  log "arm cuda not run: a CUDA test failed"
else
  ARMS="$ARMS cuda"
fi
for arm in $ARMS; do
  uv run python scripts/resume_check.py --arm "$arm" --out "runs/resume_check_$arm" \
    > "$OUT/resume_check_$arm.txt" 2>&1
  log "resume_check $arm exit $?"
done
log "M5 arms: $ARMS"
for arm in $ARMS; do
  if [ -f "$OUT/m5_$arm/evals.json" ]; then log "m5 $arm already done"; continue; fi
  scripts/gpu/m5.sh "$arm" "$OUT" > "$OUT/m5_${arm}_console.txt" 2>&1
  log "m5 $arm exit $?"
done
log "SESSION5 DONE"
