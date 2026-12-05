#!/usr/bin/env bash
# M4 GPU session: the pre-registered equivalence runs (docs/M4_EQUIVALENCE.md), then the
# analysis. Ten 200-step runs of GPT-2 small, in the pre-registered order. Each finished run's
# log is copied to the results directory at once.
# Usage: scripts/gpu/m4.sh results/<session> [arms]
#   arms: space-separated subset of "torch cuda triton" (default all three; a backend that
#   failed its M3 correctness tests is left out, and that is recorded)
#   M4_RUNS (environment): if set, only these run names, e.g. "cuda_s3 triton_s3" (used to
#   rerun runs lost to a machine failure; a deviation recorded in docs/M4_EQUIVALENCE.md)
set -euo pipefail
OUT=${1:?results dir}; ARMS=${2:-"torch cuda triton"}
cd "$(dirname "$0")/../.."
export PATH="$PWD/.venv/bin:${CUDA_HOME:-/usr/local/cuda}/bin:$PATH"
mkdir -p "$OUT/m4"
RUNS=runs/m4
log() { echo "== $1 $(date -u +%T)" | tee -a "$OUT/m4/session_m4.log"; }

log "verify data"
uv run python scripts/prepare_data.py --out data/fineweb_edu --verify | tail -1 \
  | tee -a "$OUT/m4/session_m4.log"

COMMON=(--data data/fineweb_edu --max-steps 200 --warmup-steps 20 --val-every 50
        --val-windows 4096 --ckpt-every 0 --micro-batch 16 --batch-tokens 524288)
arm_flags() {
  case $1 in
    torch) echo "--ops torch --compile --fused-adamw" ;;
    cuda) echo "--ops cuda --adamw-backend cuda" ;;
    triton) echo "--ops triton --adamw-backend triton" ;;
  esac
}
run() {  # name arm seed
  local name=$1 arm=$2 seed=$3
  [[ " $ARMS " == *" $arm "* ]] || { log "skip $name (arm not run)"; return; }
  [[ -z "${M4_RUNS:-}" || " $M4_RUNS " == *" $name "* ]] || return 0
  log "run $name"
  # a crash is rerun once with the same settings (pre-registered); a second crash is recorded
  for attempt in 1 2; do
    rm -rf "$RUNS/$name"
    # shellcheck disable=SC2046
    if uv run python -m gptk.train "${COMMON[@]}" --seed "$seed" --out "$RUNS/$name" \
         $(arm_flags "$arm") > "$OUT/m4/$name.txt" 2>&1; then
      mkdir -p "$OUT/m4/$name"
      cp "$RUNS/$name/log.jsonl" "$RUNS/$name/config.json" "$OUT/m4/$name/"
      log "done $name: $(tail -1 "$RUNS/$name/log.jsonl" | cut -c1-160)"
      return
    fi
    log "FAILED $name (attempt $attempt), see $name.txt"
    cp "$OUT/m4/$name.txt" "$OUT/m4/$name.attempt$attempt.txt"
  done
}

for seed in 1 2 3; do
  for arm in torch cuda triton; do run "${arm}_s${seed}" "$arm" "$seed"; done
done
run torch_s1_repeat torch 1

log "analysis"
uv run python -m gptk.equivalence "$OUT/m4" | tee "$OUT/m4/m4_equivalence.txt"
log done
