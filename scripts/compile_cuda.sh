#!/usr/bin/env bash
# Compile every CUDA source to an object file for the target architectures, without running
# anything. Used by CI (no GPU) and as a quick check on GPU machines.
set -euo pipefail
cd "$(dirname "$0")/.."
ARCHS=${GPTK_CUDA_ARCHS:-"80 86 89 90"}
GENCODE=()
for a in $ARCHS; do GENCODE+=("-gencode=arch=compute_${a},code=sm_${a}"); done
OUT=build/compile_check
mkdir -p "$OUT"
nvcc --version | tail -1
shopt -s nullglob
files=(csrc/*.cu)
[ ${#files[@]} -gt 0 ] || { echo "no .cu files"; exit 1; }
for f in "${files[@]}"; do
  echo "nvcc $f"
  nvcc -std=c++17 -O3 -lineinfo -Xptxas=-warn-spills -Werror all-warnings \
    "${GENCODE[@]}" -Icsrc -c "$f" -o "$OUT/$(basename "${f%.cu}").o"
done
echo "compiled ${#files[@]} file(s) for sm_{${ARCHS// /,}}"
