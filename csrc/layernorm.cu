// LayerNorm over the last dimension (width C), y = (x - mean) * rstd * w + b.
//
// Forward: one warp per row. Two passes over the row for the statistics (mean, then the mean
// of squared deviations), which stays accurate when |mean| >> std, unlike E[x^2] - E[x]^2.
// The row is re-read from L1/L2 rather than held in registers, so any C works.
// Backward: one warp per row for dx; dw and db are deterministic column sums (colsum.cuh).
#include "colsum.cuh"

namespace gptk {
namespace {

constexpr int kWarpsPerBlock = 4;

template <class T>
__global__ void layernorm_fwd_kernel(const T* __restrict__ x, const T* __restrict__ w,
                                     const T* __restrict__ b, T* __restrict__ y,
                                     float* __restrict__ mean_out, float* __restrict__ rstd_out,
                                     int64_t rows, int C, float eps) {
  const int lane = threadIdx.x % kWarpSize;
  const int64_t row = blockIdx.x * (int64_t)kWarpsPerBlock + threadIdx.x / kWarpSize;
  if (row >= rows) return;
  const T* xr = x + row * C;
  float s = 0.0f;
  for (int c = lane; c < C; c += kWarpSize) s += load_f(xr, c);
  const float mean = warp_sum(s) / C;
  float ss = 0.0f;
  for (int c = lane; c < C; c += kWarpSize) {
    const float d = load_f(xr, c) - mean;
    ss += d * d;
  }
  const float var = warp_sum(ss) / C;  // biased, as in torch.nn.LayerNorm
  const float rstd = rsqrtf(var + eps);
  T* yr = y + row * C;
  for (int c = lane; c < C; c += kWarpSize)
    store_f(yr, c, (load_f(xr, c) - mean) * rstd * load_f(w, c) + load_f(b, c));
  if (lane == 0) {
    mean_out[row] = mean;
    rstd_out[row] = rstd;
  }
}

// dx = rstd * (dxhat - mean(dxhat) - xhat * mean(dxhat * xhat)), with dxhat = dy * w.
template <class T>
__global__ void layernorm_bwd_dx_kernel(const T* __restrict__ dy, const T* __restrict__ x,
                                        const T* __restrict__ w, const float* __restrict__ mean,
                                        const float* __restrict__ rstd, T* __restrict__ dx,
                                        int64_t rows, int C) {
  const int lane = threadIdx.x % kWarpSize;
  const int64_t row = blockIdx.x * (int64_t)kWarpsPerBlock + threadIdx.x / kWarpSize;
  if (row >= rows) return;
  const T *dyr = dy + row * C, *xr = x + row * C;
  const float mu = mean[row], rs = rstd[row];
  float a = 0.0f, bsum = 0.0f;
  for (int c = lane; c < C; c += kWarpSize) {
    // __fmul_rn: no FMA contraction, so dxhat is bit-identical in both loops and
    // dxhat - mean(dxhat) cancels exactly where it should (e.g. C = 1)
    const float dxhat = __fmul_rn(load_f(dyr, c), load_f(w, c));
    a += dxhat;
    bsum += dxhat * (load_f(xr, c) - mu) * rs;
  }
  a = warp_sum(a) / C;
  bsum = warp_sum(bsum) / C;
  T* dxr = dx + row * C;
  for (int c = lane; c < C; c += kWarpSize) {
    const float dxhat = __fmul_rn(load_f(dyr, c), load_f(w, c));
    const float xhat = (load_f(xr, c) - mu) * rs;
    store_f(dxr, c, rs * (dxhat - a - xhat * bsum));
  }
}

template <class T>
struct LnParamGrad {
  const T *dy, *x;
  const float *mean, *rstd;
  int C;
  __device__ void operator()(int64_t r, int c, float* v) const {
    const float g = load_f(dy, r * C + c);
    v[0] = g * (load_f(x, r * C + c) - mean[r]) * rstd[r];  // dw
    v[1] = g;                                               // db
  }
};

}  // namespace

void layernorm_fwd(const void* x, const void* w, const void* b, void* y, float* mean,
                   float* rstd, int64_t rows, int C, float eps, DType t, cudaStream_t s) {
  const unsigned blocks = static_cast<unsigned>((rows + kWarpsPerBlock - 1) / kWarpsPerBlock);
  dispatch(t, [&](auto* tag) {
    using T = std::remove_pointer_t<decltype(tag)>;
    layernorm_fwd_kernel<T><<<blocks, kWarpsPerBlock * kWarpSize, 0, s>>>(
        static_cast<const T*>(x), static_cast<const T*>(w), static_cast<const T*>(b),
        static_cast<T*>(y), mean, rstd, rows, C, eps);
  });
}

void layernorm_bwd(const void* dy, const void* x, const void* w, const float* mean,
                   const float* rstd, void* dx, float* dw, float* db, float* partial,
                   int64_t rows, int C, DType t, cudaStream_t s) {
  const unsigned blocks = static_cast<unsigned>((rows + kWarpsPerBlock - 1) / kWarpsPerBlock);
  dispatch(t, [&](auto* tag) {
    using T = std::remove_pointer_t<decltype(tag)>;
    layernorm_bwd_dx_kernel<T><<<blocks, kWarpsPerBlock * kWarpSize, 0, s>>>(
        static_cast<const T*>(dy), static_cast<const T*>(x), static_cast<const T*>(w), mean,
        rstd, static_cast<T*>(dx), rows, C);
    colsum_launch<2>(LnParamGrad<T>{static_cast<const T*>(dy), static_cast<const T*>(x), mean,
                                    rstd, C},
                     rows, C, partial, OutPtrs<2>{{dw, db}}, s);
  });
}

}  // namespace gptk
