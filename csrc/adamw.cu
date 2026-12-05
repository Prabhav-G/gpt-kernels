// One AdamW step over every parameter tensor in a single launch ("multi-tensor apply").
// The same arithmetic, in the same order and with the same fp32-rounded coefficients, as
// torch.optim.AdamW (non-fused, fp32); each line below names the torch operation it mirrors.
#include "common.cuh"

namespace gptk {
namespace {

constexpr int kThreads = 256;

__global__ void adamw_kernel(const AdamWTensor* __restrict__ table, int n_tensors,
                             AdamWCoeffs c) {
  // Find this block's tensor: the last entry whose chunk_begin <= blockIdx.x.
  const int64_t chunk = blockIdx.x;
  int lo = 0, hi = n_tensors - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) / 2;
    if (table[mid].chunk_begin <= chunk)
      lo = mid;
    else
      hi = mid - 1;
  }
  const AdamWTensor t = table[lo];
  const int64_t begin = (chunk - t.chunk_begin) * kAdamWChunk;
  const int64_t end = begin + kAdamWChunk < t.n ? begin + kAdamWChunk : t.n;
  for (int64_t i = begin + threadIdx.x; i < end; i += kThreads) {
    const float g = t.g[i];
    const float p = t.p[i] * c.decay;                      // p.mul_(1 - lr * wd)
    const float m = t.m[i] + c.w1 * (g - t.m[i]);          // m.lerp_(g, 1 - beta1)
    const float v = t.v[i] * c.beta2 + c.w2 * g * g;       // v.mul_(b2).addcmul_(g, g, 1 - b2)
    const float denom = sqrtf(v) / c.bc2_sqrt + c.eps;     // (v.sqrt() / bc2_sqrt).add_(eps)
    t.p[i] = p + (-c.step_size) * (m / denom);             // p.addcdiv_(m, denom, -step_size)
    t.m[i] = m;
    t.v[i] = v;
  }
}

}  // namespace

void adamw(const AdamWTensor* table, int n_tensors, int64_t total_chunks, AdamWCoeffs c,
           cudaStream_t s) {
  if (n_tensors == 0 || total_chunks == 0) return;
  adamw_kernel<<<static_cast<unsigned>(total_chunks), kThreads, 0, s>>>(table, n_tensors, c);
}

}  // namespace gptk
