#!/usr/bin/env bash
# M3 GPU session: full test suite (all backends, attention and the GEMM study, output saved),
# compute-sanitizer on the new CUDA kernels, planted bugs, then attention, GEMM and whole-model
# throughput with the custom attention.
# Usage: scripts/gpu/m3.sh <hardware ID> results/<session>
set -euo pipefail
HW=${1:?hardware ID from docs/HARDWARE.md}; OUT=${2:?results dir}
cd "$(dirname "$0")/../.."
export PATH="$PWD/.venv/bin:${CUDA_HOME:-/usr/local/cuda}/bin:$PATH"
mkdir -p "$OUT"
fail() { echo "FAILED: $1" | tee -a "$OUT/failures.txt"; }
step() { echo "== $1 $(date -u +%T)" | tee -a "$OUT/session_m3.log"; }

step pytest
uv run pytest -q -rs 2>&1 | tee "$OUT/pytest.txt" || fail "pytest, see pytest.txt"

# Sanitizers on the new CUDA kernels (attention, GEMM); see docs/GPU_RUNBOOK.md for the filter.
SAN_TESTS=(tests/test_kernels.py tests/test_gemm.py -k "(attention or gemm) and cuda and not 1024 and not 16384 and not 4096")
for tool in memcheck racecheck synccheck initcheck; do
  step "sanitizer $tool"
  filter=(--kernel-name kns=gptk)
  [ "$tool" = initcheck ] && filter=()
  # --report-api-errors no: cuBLASLt's own API errors in the fp64 reference are not ours (R-016)
  uv run compute-sanitizer --tool "$tool" "${filter[@]}" --report-api-errors no --error-exitcode 9 \
    python -m pytest -q -p no:cacheprovider "${SAN_TESTS[@]}" 2>&1 \
    | tee "$OUT/sanitizer_m3_$tool.txt" | tail -3 || fail "sanitizer $tool"
done

step "planted bugs"
uv run python scripts/plant_kernel_bugs.py 2>&1 | tee "$OUT/planted_kernel_bugs_m3.txt" \
  || fail "planted bugs"

step "attention benchmark"
uv run python bench/attention.py --hw "$HW" --out "$OUT" --name attention 2>&1 \
  | tee "$OUT/attention.txt" || fail "attention benchmark"
step "GEMM benchmark"
uv run python bench/gemm.py --hw "$HW" --out "$OUT" --name gemm 2>&1 | tee "$OUT/gemm.txt" \
  || fail "GEMM benchmark"

# Whole model, micro-batch 16, fused AdamW: custom attention against SDPA inside each backend
for mode in eager compile; do
  for ops in cuda cuda,attention=torch triton triton,attention=torch torch,attention=cuda \
             torch,attention=triton; do
    name="tp_${mode}_mb16_fused_$(echo "$ops" | tr ',=' '__')"
    step "$name"
    uv run python bench/train_throughput.py --hw "$HW" --mode "$mode" --ops "$ops" \
      --micro-batch 16 --fused-adamw --warmup 10 --runs 30 --out "$OUT" --name "$name" 2>&1 \
      | tee "$OUT/$name.txt" || fail "$name"
  done
done
nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu --format=csv | tee "$OUT/clocks_end.txt"
step done
