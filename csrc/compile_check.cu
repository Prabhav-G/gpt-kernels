// Compiled in CI (no GPU) to check that the toolkit and the shared headers build.
#include "common.cuh"

__global__ void gptk_compile_check(const float* x, float* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float v = i < n ? x[i] : 0.0f;
  v = gptk::warp_sum(v);
  if ((threadIdx.x % gptk::kWarpSize) == 0 && i < n) out[i / gptk::kWarpSize] = v;
}
