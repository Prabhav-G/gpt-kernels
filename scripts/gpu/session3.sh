#!/usr/bin/env bash
# Session 3 driver (docs/GPU_LOG.md): environment check, data rebuild in the background, the M3
# checks again (the CUDA attention was rewritten after session 2), then the pre-registered M4
# runs. An arm runs in M4 only if its backend passed every M3 correctness test in this session
# (docs/M4_EQUIVALENCE.md): no failed pytest test of that backend and, for CUDA, every
# sanitizer clean. Run inside tmux on the pod: scripts/gpu/session3.sh results/<session>
# Session 4 uses the same script with M4_RUNS set to the runs lost in session 3 (passed on to
# m4.sh).
set -uo pipefail
OUT=${1:?results dir}
cd "$(dirname "$0")/../.."
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-13.2}
export PATH="$HOME/.local/bin:$PWD/.venv/bin:$CUDA_HOME/bin:$PATH"
mkdir -p "$OUT"
log() { echo "== $1 $(date -u +%T)" | tee -a "$OUT/session3.log"; }

log "start $(git rev-parse --short HEAD)"
scripts/gpu/env_check.sh "$OUT" > "$OUT/env_check_console.txt" 2>&1
log "env_check exit $?"
# The data rebuild runs first: in session 3 it overlapped the M3 benchmarks and slowed them (R-025).
scripts/gpu/data_on_pod.sh "$OUT" > "$OUT/data_on_pod.txt" 2>&1
DATA_RC=$?
log "data exit $DATA_RC"
scripts/gpu/m3.sh HW-1 "$OUT" > "$OUT/m3_console.txt" 2>&1
log "m3 exit $?"
[ "$DATA_RC" -eq 0 ] || { log "STOP: data not verified, M4 not run"; exit 1; }

ARMS="torch"
for be in cuda triton; do
  ok=1
  grep -qE "^(FAILED|ERROR) .*$be" "$OUT/pytest.txt" && ok=0
  if [ "$be" = cuda ]; then
    for tool in memcheck racecheck synccheck initcheck; do
      grep -q "FAILED: sanitizer $tool" "$OUT/failures.txt" 2>/dev/null && ok=0
    done
  fi
  if [ "$ok" = 1 ]; then ARMS="$ARMS $be"; else log "arm $be not run: failed an M3 check"; fi
done
log "M4 arms: $ARMS"
scripts/gpu/m4.sh "$OUT" "$ARMS"
log "m4 exit $?"
log "SESSION3 DONE"
