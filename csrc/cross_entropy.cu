// Softmax fused with cross-entropy, mean over rows. The softmax is never written out.
//
// Forward: one block per row; each thread keeps an online (max, sum of exp) pair over its
// strided slice of the row, then the block merges the pairs. lse = max + log(sum);
// row loss = lse - logit[target]. The mean over rows is a second, single-block kernel that adds
// the row losses in a fixed order (deterministic).
// Backward: dlogit = (exp(logit - lse) - [j == target]) * dloss / rows, one block per row.
#include "common.cuh"

namespace gptk {
namespace {

constexpr int kThreads = 512;

struct MaxSum {
  float m, s;
};

__device__ __forceinline__ MaxSum merge(MaxSum a, MaxSum b) {
  const float m = fmaxf(a.m, b.m);
  if (m == -INFINITY) return {m, 0.0f};
  return {m, a.s * expf(a.m - m) + b.s * expf(b.m - m)};
}

// Add one value to a running pair, with a single exp.
__device__ __forceinline__ MaxSum push(MaxSum a, float x) {
  if (x > a.m) return {x, a.s * expf(a.m - x) + 1.0f};  // expf(-inf) = 0 on the first value
  return {a.m, a.s + expf(x - a.m)};
}

template <class T>
__global__ void ce_fwd_kernel(const T* __restrict__ logits, const int64_t* __restrict__ targets,
                              float* __restrict__ lse, float* __restrict__ row_loss, int V) {
  __shared__ MaxSum sm[kThreads / kWarpSize];
  const int64_t row = blockIdx.x;
  const T* x = logits + row * V;
  MaxSum acc{-INFINITY, 0.0f};
  for (int j = threadIdx.x; j < V; j += blockDim.x) acc = push(acc, load_f(x, j));
  // warp merge, then block merge
  for (int off = kWarpSize / 2; off > 0; off /= 2) {
    MaxSum o{__shfl_xor_sync(0xffffffffu, acc.m, off), __shfl_xor_sync(0xffffffffu, acc.s, off)};
    acc = merge(acc, o);
  }
  const int lane = threadIdx.x % kWarpSize, warp = threadIdx.x / kWarpSize;
  if (lane == 0) sm[warp] = acc;
  __syncthreads();
  if (warp == 0) {
    acc = lane < (int)(blockDim.x / kWarpSize) ? sm[lane] : MaxSum{-INFINITY, 0.0f};
    for (int off = kWarpSize / 2; off > 0; off /= 2) {
      MaxSum o{__shfl_xor_sync(0xffffffffu, acc.m, off),
               __shfl_xor_sync(0xffffffffu, acc.s, off)};
      acc = merge(acc, o);
    }
    if (lane == 0) {
      const float l = acc.m + logf(acc.s);
      lse[row] = l;
      row_loss[row] = l - load_f(x, targets[row]);
    }
  }
}

__global__ void mean_kernel(const float* __restrict__ v, int64_t n, float* __restrict__ out) {
  __shared__ float scratch[32];
  float s = 0.0f;
  for (int64_t i = threadIdx.x; i < n; i += blockDim.x) s += v[i];
  s = block_sum(s, scratch);
  if (threadIdx.x == 0) *out = s / static_cast<float>(n);
}

template <class T>
__global__ void ce_bwd_kernel(const T* __restrict__ logits, const int64_t* __restrict__ targets,
                              const float* __restrict__ lse, const float* __restrict__ dloss,
                              T* __restrict__ dlogits, int64_t rows, int V) {
  const int64_t row = blockIdx.x;
  const T* x = logits + row * V;
  T* dx = dlogits + row * V;
  const float l = lse[row];
  const float scale = *dloss / static_cast<float>(rows);
  const int64_t t = targets[row];
  for (int j = threadIdx.x; j < V; j += blockDim.x) {
    const float p = expf(load_f(x, j) - l);
    store_f(dx, j, (p - (j == t ? 1.0f : 0.0f)) * scale);
  }
}

}  // namespace

void cross_entropy_fwd(const void* logits, const int64_t* targets, float* lse, float* row_loss,
                       float* loss, int64_t rows, int V, DType t, cudaStream_t s) {
  dispatch(t, [&](auto* tag) {
    using T = std::remove_pointer_t<decltype(tag)>;
    ce_fwd_kernel<T><<<static_cast<unsigned>(rows), kThreads, 0, s>>>(
        static_cast<const T*>(logits), targets, lse, row_loss, V);
  });
  mean_kernel<<<1, 1024, 0, s>>>(row_loss, rows, loss);
}

void cross_entropy_bwd(const void* logits, const int64_t* targets, const float* lse,
                       const float* dloss, void* dlogits, int64_t rows, int V, DType t,
                       cudaStream_t s) {
  dispatch(t, [&](auto* tag) {
    using T = std::remove_pointer_t<decltype(tag)>;
    ce_bwd_kernel<T><<<static_cast<unsigned>(rows), kThreads, 0, s>>>(
        static_cast<const T*>(logits), targets, lse, dloss, static_cast<T*>(dlogits), rows, V);
  });
}

}  // namespace gptk
