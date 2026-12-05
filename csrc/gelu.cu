// GELU, tanh approximation: y = 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3))).
// Elementwise and memory-bound: one grid-stride loop, fp32 arithmetic, storage in T.
#include "common.cuh"

namespace gptk {
namespace {

constexpr float kBeta = 0.7978845608028654f;  // sqrt(2 / pi)
constexpr float kKappa = 0.044715f;

template <class T>
__global__ void gelu_fwd_kernel(const T* __restrict__ x, T* __restrict__ y, int64_t n) {
  for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < n;
       i += (int64_t)gridDim.x * blockDim.x) {
    const float v = load_f(x, i);
    const float inner = kBeta * (v + kKappa * v * v * v);
    store_f(y, i, 0.5f * v * (1.0f + tanhf(inner)));
  }
}

template <class T>
__global__ void gelu_bwd_kernel(const T* __restrict__ x, const T* __restrict__ dy,
                                T* __restrict__ dx, int64_t n) {
  for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < n;
       i += (int64_t)gridDim.x * blockDim.x) {
    const float v = load_f(x, i);
    const float v2 = v * v;
    const float t = tanhf(kBeta * (v + kKappa * v2 * v));
    // d/dx [0.5 x (1 + t)] = 0.5 (1 + t) + 0.5 x (1 - t^2) * beta (1 + 3 kappa x^2)
    const float d = 0.5f * (1.0f + t) + 0.5f * v * (1.0f - t * t) * kBeta * (1.0f + 3.0f * kKappa * v2);
    store_f(dx, i, load_f(dy, i) * d);
  }
}

constexpr int kThreads = 256;

}  // namespace

void gelu_fwd(const void* x, void* y, int64_t n, DType t, cudaStream_t s) {
  dispatch(t, [&](auto* tag) {
    using T = std::remove_pointer_t<decltype(tag)>;
    gelu_fwd_kernel<T><<<grid_1d(n, kThreads), kThreads, 0, s>>>(
        static_cast<const T*>(x), static_cast<T*>(y), n);
  });
}

void gelu_bwd(const void* x, const void* dy, void* dx, int64_t n, DType t, cudaStream_t s) {
  dispatch(t, [&](auto* tag) {
    using T = std::remove_pointer_t<decltype(tag)>;
    gelu_bwd_kernel<T><<<grid_1d(n, kThreads), kThreads, 0, s>>>(
        static_cast<const T*>(x), static_cast<const T*>(dy), static_cast<T*>(dx), n);
  });
}

}  // namespace gptk
