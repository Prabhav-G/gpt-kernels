#!/usr/bin/env bash
# First thing on every GPU machine: record the environment and check the profiling tools.
# Usage: scripts/gpu/env_check.sh results/<session>
set -uo pipefail
OUT=${1:?usage: env_check.sh <results dir>}
mkdir -p "$OUT"
cd "$(dirname "$0")/../.."
# CUDA tools (nvcc, ncu, compute-sanitizer) and the environment's ninja, even in a non-login shell
export PATH="$PWD/.venv/bin:${CUDA_HOME:-/usr/local/cuda}/bin:$PATH"
{
  echo "== date";            date -u +%Y-%m-%dT%H:%M:%SZ
  echo "== commit";          git rev-parse HEAD; git status --porcelain --untracked-files=no
  echo "== nvidia-smi";      nvidia-smi
  echo "== gpu query";       nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm,clocks.max.mem,power.limit,persistence_mode --format=csv
  echo "== clock lock test"; nvidia-smi -lgc 1410,1410 2>&1 | head -2; nvidia-smi -rgc 2>&1 | head -1
  echo "== nvcc";            nvcc --version 2>&1 | tail -2
  echo "== python/torch";    uv run python -c "import torch, sys; print(sys.version.split()[0], torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
  echo "== triton";          uv run python -c "import triton; print(triton.__version__)" 2>&1 | tail -1
  echo "== ncu";             ncu --version 2>&1 | tail -1
  echo "== compute-sanitizer"; compute-sanitizer --version 2>&1 | tail -1
  echo "== nsys";            nsys --version 2>&1 | tail -1
} 2>&1 | tee "$OUT/env.txt"

echo "== Nsight Compute counter access" | tee "$OUT/ncu_check.txt"
ncu --metrics sm__throughput.avg.pct_of_peak_sustained_elapsed --launch-count 1 \
  uv run python -c "import torch; a=torch.randn(1024,1024,device='cuda'); (a@a).sum().item()" \
  >>"$OUT/ncu_check.txt" 2>&1
if grep -q "ERR_NVGPUCTRPERM" "$OUT/ncu_check.txt"; then
  echo "RESULT: counters BLOCKED (ERR_NVGPUCTRPERM): profile on another provider" | tee -a "$OUT/ncu_check.txt"
elif grep -q "sm__throughput" "$OUT/ncu_check.txt"; then
  echo "RESULT: counters AVAILABLE" | tee -a "$OUT/ncu_check.txt"
else
  echo "RESULT: unclear, read $OUT/ncu_check.txt" | tee -a "$OUT/ncu_check.txt"
fi
