// out = residual + (y + bias), and the bias gradient (a column sum of the output gradient).
// The other two gradients are the output gradient itself (cast to each input's dtype), so they
// need no kernel.
#include "colsum.cuh"

namespace gptk {
namespace {

template <class TY, class TB, class TR, class TO>
__global__ void bias_residual_fwd_kernel(const TY* __restrict__ y, const TB* __restrict__ b,
                                         const TR* __restrict__ r, TO* __restrict__ out,
                                         int64_t n, int C) {
  for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < n;
       i += (int64_t)gridDim.x * blockDim.x) {
    const float v = load_f(y, i) + load_f(b, i % C);
    store_f(out, i, load_f(r, i) + v);
  }
}

template <class T>
struct ColValue {
  const T* g;
  int C;
  __device__ void operator()(int64_t r, int c, float* v) const { v[0] = load_f(g, r * C + c); }
};

}  // namespace

void bias_residual_fwd(const void* y, DType ty, const void* bias, DType tb, const void* res,
                       DType tr, void* out, DType tout, int64_t rows, int C, cudaStream_t s) {
  const int64_t n = rows * C;
  constexpr int threads = 256;
  dispatch(ty, [&](auto* a) {
    dispatch(tb, [&](auto* b) {
      dispatch(tr, [&](auto* c) {
        dispatch(tout, [&](auto* d) {
          using TY = std::remove_pointer_t<decltype(a)>;
          using TB = std::remove_pointer_t<decltype(b)>;
          using TR = std::remove_pointer_t<decltype(c)>;
          using TO = std::remove_pointer_t<decltype(d)>;
          bias_residual_fwd_kernel<TY, TB, TR, TO><<<grid_1d(n, threads), threads, 0, s>>>(
              static_cast<const TY*>(y), static_cast<const TB*>(bias),
              static_cast<const TR*>(res), static_cast<TO*>(out), n, C);
        });
      });
    });
  });
}

int colsum_partial_rows(int64_t rows) { return colsum_chunks(rows); }

void colsum(const void* g, DType tg, int64_t rows, int C, float* partial, float* out,
            cudaStream_t s) {
  dispatch(tg, [&](auto* tag) {
    using T = std::remove_pointer_t<decltype(tag)>;
    colsum_launch<1>(ColValue<T>{static_cast<const T*>(g), C}, rows, C, partial,
                     OutPtrs<1>{{out}}, s);
  });
}

}  // namespace gptk
