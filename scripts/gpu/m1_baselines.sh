#!/usr/bin/env bash
# M1 GPU session: CPU+GPU test suite, then PyTorch baseline throughput (eager and
# torch.compile) over micro-batch sizes, with and without torch's fused AdamW.
# Usage: scripts/gpu/m1_baselines.sh <hardware ID> results/<session>
set -euo pipefail
HW=${1:?hardware ID from docs/HARDWARE.md}; OUT=${2:?results dir}
cd "$(dirname "$0")/../.."
# CUDA tools (nvcc, ncu, compute-sanitizer) and the environment's ninja, even in a non-login shell
export PATH="$PWD/.venv/bin:${CUDA_HOME:-/usr/local/cuda}/bin:$PATH"
mkdir -p "$OUT"
# a test failure is a result to record, not a reason to waste the rest of the session
uv run pytest -q 2>&1 | tee "$OUT/pytest.txt" || echo "pytest FAILED, see pytest.txt" | tee -a "$OUT/failures.txt"
for mode in eager compile; do
  for mb in 8 16 32; do
    for fused in "" "--fused-adamw"; do
      name="tp_${mode}_mb${mb}${fused:+_fused}"
      echo "== $name"
      uv run python bench/train_throughput.py --hw "$HW" --mode "$mode" --micro-batch "$mb" \
        $fused --warmup 10 --runs 30 --out "$OUT" --name "$name" 2>&1 | tee "$OUT/$name.txt" \
        || echo "FAILED (likely out of memory): $name" | tee -a "$OUT/failures.txt"
    done
  done
done
nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu --format=csv | tee "$OUT/clocks_end.txt"
