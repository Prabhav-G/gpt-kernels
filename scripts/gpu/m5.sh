#!/usr/bin/env bash
# M5 main run: one 2.5B-token training run of GPT-2 small (DESIGN.md section 6), then the
# downstream evaluation of the final model (section 8). Safe to rerun after an interruption:
# training resumes from runs/m5_<arm>/ckpt.pt (written every 250 steps).
# Before the first M5 run on a machine: scripts/gpu/data_on_pod.sh and scripts/resume_check.py
# for the arm (see docs/GPU_RUNBOOK.md).
# Usage: scripts/gpu/m5.sh <baseline|cuda|triton> results/<session>
set -euo pipefail
ARM=${1:?baseline, cuda or triton}; OUT=${2:?results dir}
cd "$(dirname "$0")/../.."
export PATH="$PWD/.venv/bin:${CUDA_HOME:-/usr/local/cuda}/bin:$PATH"
case $ARM in
  baseline) FLAGS=(--ops torch --compile --fused-adamw) ;;
  cuda) FLAGS=(--ops cuda --adamw-backend cuda) ;;
  triton) FLAGS=(--ops triton --adamw-backend triton) ;;
  *) echo "unknown arm $ARM"; exit 2 ;;
esac
RUN=runs/m5_$ARM
mkdir -p "$OUT/m5_$ARM"
echo "== start $(date -u +%FT%TZ) commit $(git rev-parse HEAD)" | tee -a "$OUT/m5_$ARM/session.log"
nvidia-smi --query-gpu=name,driver_version,clocks.sm,clocks.mem,temperature.gpu --format=csv \
  | tee -a "$OUT/m5_$ARM/session.log"
# Settings are the defaults in gptk/train.py (TrainConfig), written out here so the command
# in the results log is complete: 4800 steps x 524,288 tokens = 2,516,582,400 tokens.
uv run python -m gptk.train --data data/fineweb_edu --out "$RUN" --seed 1337 \
  --max-steps 4800 --warmup-steps 200 --lr 6e-4 --min-lr-frac 0.1 --weight-decay 0.1 \
  --batch-tokens 524288 --micro-batch 16 --seq-len 1024 --grad-clip 1.0 \
  --val-every 250 --val-windows 2048 --ckpt-every 250 "${FLAGS[@]}" \
  2>&1 | tee -a "$OUT/m5_$ARM/train.txt"
cp "$RUN/log.jsonl" "$RUN/config.json" "$OUT/m5_$ARM/"
echo "== evaluate $(date -u +%FT%TZ)" | tee -a "$OUT/m5_$ARM/session.log"
uv run python -m gptk.evaluate --checkpoint "$RUN/ckpt.pt" --device cuda \
  --out "$OUT/m5_$ARM/evals.json" 2>&1 | tee "$OUT/m5_$ARM/evals.txt"
echo "== done $(date -u +%FT%TZ)" | tee -a "$OUT/m5_$ARM/session.log"
