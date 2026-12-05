// Causal attention on tensor cores (bf16 in, fp32 accumulate), FlashAttention-2 style, for
// bf16 inputs with head size 32 or 64 on sm_80 or newer. Uses the WMMA API (16x16x16 bf16
// fragments). Other cases return false and the SIMT path in attention.cu is used.
//
// Forward: a block of 4 warps owns 64 query rows (16 per warp) and walks the key tiles of 64
// up to the diagonal. Per tile: S = Q K^T on tensor cores into shared memory; each row's new
// max, P = exp(S*scale - max) (rounded to bf16 for the next product, as in FlashAttention) and
// row sum in fp32; the running output O (fp32, in shared memory) is rescaled and O += P V on
// tensor cores. At the end O /= l and lse = max + log(l).
//
// Backward, deterministic (no atomics), two kernels:
//   dK/dV: a block owns 64 keys and walks the query tiles from the diagonal down;
//          P^T = exp(S^T*scale - lse), dP^T = V dO^T, dS^T = P^T (dP^T - delta),
//          dV += P^T dO, dK += dS^T Q (accumulators stay in registers across tiles).
//   dQ:    a block owns 64 queries and walks the key tiles up to the diagonal;
//          dQ += dS K.
#include <mma.h>

#include <cmath>

#include "common.cuh"

namespace gptk {
namespace {

using namespace nvcuda;
using bf16 = __nv_bfloat16;

constexpr int kBr = 64, kBc = 64;  // query and key tile sizes
constexpr int kNW = 4;             // warps per block
constexpr int kWR = 16;            // rows per warp
constexpr int kThreads = kNW * kWarpSize;

using FragA = wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major>;
using FragBRow = wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::row_major>;
using FragBCol = wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::col_major>;
using FragC = wmma::fragment<wmma::accumulator, 16, 16, 16, float>;

__device__ __forceinline__ int64_t in_off(const AttnShape& s, int bh, int t) {
  return (int64_t)(bh / s.H) * s.sb + (int64_t)(bh % s.H) * s.sh + (int64_t)t * s.st;
}
__device__ __forceinline__ int64_t out_off(const AttnShape& s, int bh, int t) {
  return ((int64_t)bh * s.T + t) * s.D;
}

// Copy rows t0 .. t0+n-1 of one (b, h) into shared memory as [n][D], zero past T.
template <int D, bool kStrided>
__device__ __forceinline__ void load_rows(const bf16* __restrict__ src, const AttnShape& s,
                                          int bh, int t0, int n, bf16* dst) {
  for (int idx = threadIdx.x; idx < n * D; idx += blockDim.x) {
    const int r = idx / D, d = idx % D, t = t0 + r;
    bf16 val = __float2bfloat16(0.0f);
    if (t < s.T) val = src[(kStrided ? in_off(s, bh, t) : out_off(s, bh, t)) + d];
    dst[idx] = val;
  }
}

// C (16 x 16*NT, row-major in shared memory, ld) = A (16 x 16*KT) * B, where A is row-major
// at a (lda) and B is given by `load_b(frag, n, kk)`.
template <int NT, int KT, class LoadB>
__device__ __forceinline__ void mm_store(const bf16* a, int lda, LoadB load_b, float* c,
                                         int ldc) {
#pragma unroll
  for (int n = 0; n < NT; ++n) {
    FragC acc;
    wmma::fill_fragment(acc, 0.0f);
#pragma unroll
    for (int kk = 0; kk < KT; ++kk) {
      FragA fa;
      wmma::load_matrix_sync(fa, a + kk * 16, lda);
      load_b(acc, fa, n, kk);
    }
    wmma::store_matrix_sync(c + n * 16, acc, ldc, wmma::mem_row_major);
  }
}

// ------------------------------------------------------------------ forward

template <int D>
struct FwdSmem {
  bf16 q[kBr][D];
  bf16 k[kBc][D];
  bf16 v[kBc][D];
  float s[kNW][kWR][kBc];
  bf16 p[kNW][kWR][kBc];
  float o[kNW][kWR][D];
  float m[kNW][kWR];
  float l[kNW][kWR];
};

template <int D>
__global__ void __launch_bounds__(kThreads)
    fwd_tc(const bf16* __restrict__ q, const bf16* __restrict__ k, const bf16* __restrict__ v,
           bf16* __restrict__ o, float* __restrict__ lse, AttnShape s, float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
  __trap();
#else
  extern __shared__ __align__(128) unsigned char smem_raw[];
  auto& sm = *reinterpret_cast<FwdSmem<D>*>(smem_raw);
  const int bh = blockIdx.y, q0 = blockIdx.x * kBr;
  const int w = threadIdx.x / kWarpSize, lane = threadIdx.x % kWarpSize;

  load_rows<D, true>(q, s, bh, q0, kBr, &sm.q[0][0]);
  for (int idx = lane; idx < kWR * D; idx += kWarpSize) sm.o[w][idx / D][idx % D] = 0.0f;
  if (lane < kWR) {
    sm.m[w][lane] = -INFINITY;
    sm.l[w][lane] = 0.0f;
  }
  const int last_key = min(q0 + kBr, s.T) - 1;  // causal: no key beyond the tile's last row
  const int n_tiles = last_key / kBc + 1;
  const int r = lane >> 1, c0 = (lane & 1) * (kBc / 2);
  const int qi = q0 + w * kWR + r;

  for (int jt = 0; jt < n_tiles; ++jt) {
    const int k0 = jt * kBc;
    __syncthreads();  // everyone is done with the previous K/V tile
    load_rows<D, true>(k, s, bh, k0, kBc, &sm.k[0][0]);
    load_rows<D, true>(v, s, bh, k0, kBc, &sm.v[0][0]);
    __syncthreads();

    // S = Q_w K^T (16 x 64)
    mm_store<kBc / 16, D / 16>(
        &sm.q[w * kWR][0], D,
        [&](FragC& acc, const FragA& fa, int n, int kk) {
          FragBCol fb;
          wmma::load_matrix_sync(fb, &sm.k[n * 16][kk * 16], D);
          wmma::mma_sync(acc, fa, fb, acc);
        },
        &sm.s[w][0][0], kBc);
    __syncwarp();

    // online softmax: two lanes per row, 32 columns each
    float x[kBc / 2];
    float mx = -INFINITY;
#pragma unroll
    for (int c = 0; c < kBc / 2; ++c) {
      const int kj = k0 + c0 + c;
      x[c] = (kj <= qi && kj < s.T) ? sm.s[w][r][c0 + c] * scale : -INFINITY;
      mx = fmaxf(mx, x[c]);
    }
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    const float m_old = sm.m[w][r];
    // Rows past T have every key masked; use 0 as their max so exp gives 0, not NaN.
    const float m_new = fmaxf(m_old, mx) == -INFINITY ? 0.0f : fmaxf(m_old, mx);
    float sum = 0.0f;
#pragma unroll
    for (int c = 0; c < kBc / 2; ++c) {
      const float p = expf(x[c] - m_new);  // 0 where masked
      sum += p;
      sm.p[w][r][c0 + c] = __float2bfloat16(p);
    }
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    const float alpha = expf(m_old - m_new);  // 0 on the first tile
    const float l_old = sm.l[w][r];
    __syncwarp();  // both lanes of the pair have read m_old and l_old
    if ((lane & 1) == 0) {
      sm.m[w][r] = m_new;
      sm.l[w][r] = l_old * alpha + sum;
    }
#pragma unroll
    for (int c = 0; c < D / 2; ++c) sm.o[w][r][(lane & 1) * (D / 2) + c] *= alpha;
    __syncwarp();

    // O_w += P V (16 x D), accumulating onto the rescaled O
#pragma unroll
    for (int n = 0; n < D / 16; ++n) {
      FragC acc;
      wmma::load_matrix_sync(acc, &sm.o[w][0][n * 16], D, wmma::mem_row_major);
#pragma unroll
      for (int kk = 0; kk < kBc / 16; ++kk) {
        FragA fa;
        FragBRow fb;
        wmma::load_matrix_sync(fa, &sm.p[w][0][kk * 16], kBc);
        wmma::load_matrix_sync(fb, &sm.v[kk * 16][n * 16], D);
        wmma::mma_sync(acc, fa, fb, acc);
      }
      wmma::store_matrix_sync(&sm.o[w][0][n * 16], acc, D, wmma::mem_row_major);
    }
    __syncwarp();
  }

  for (int idx = lane; idx < kWR * D; idx += kWarpSize) {
    const int rr = idx / D, d = idx % D, t = q0 + w * kWR + rr;
    if (t < s.T) o[out_off(s, bh, t) + d] = __float2bfloat16(sm.o[w][rr][d] / sm.l[w][rr]);
  }
  if (lane < kWR) {
    const int t = q0 + w * kWR + lane;
    if (t < s.T) lse[(int64_t)bh * s.T + t] = sm.m[w][lane] + logf(sm.l[w][lane]);
  }
#endif
}

// ------------------------------------------------------------------ backward

template <int D>
struct DkdvSmem {
  bf16 k[kBc][D];
  bf16 v[kBc][D];
  bf16 q[kBr][D];
  bf16 dout[kBr][D];
  float lse[kBr];
  float delta[kBr];
  float s[kNW][kWR][kBr];   // S^T, then P^T in fp32; finally the dV / dK staging area
  float dp[kNW][kWR][kBr];  // dP^T
  bf16 pb[kNW][kWR][kBr];   // P^T in bf16
  bf16 dsb[kNW][kWR][kBr];  // dS^T in bf16
};

template <int D>
struct DqSmem {
  bf16 q[kBr][D];
  bf16 dout[kBr][D];
  bf16 k[kBc][D];
  bf16 v[kBc][D];
  float lse[kBr];
  float delta[kBr];
  float s[kNW][kWR][kBc];
  float dp[kNW][kWR][kBc];
  bf16 dsb[kNW][kWR][kBc];
};

template <int D>
__device__ __forceinline__ void load_stats(const float* __restrict__ lse,
                                           const float* __restrict__ delta, const AttnShape& s,
                                           int bh, int t0, float* lse_s, float* delta_s) {
  for (int i = threadIdx.x; i < kBr; i += blockDim.x) {
    const int t = t0 + i;
    lse_s[i] = t < s.T ? lse[(int64_t)bh * s.T + t] : 0.0f;
    delta_s[i] = t < s.T ? delta[(int64_t)bh * s.T + t] : 0.0f;
  }
}

// Write a warp's 16 x D accumulator fragments (times `mul`) to rows t0.. of a contiguous output.
template <int D>
__device__ __forceinline__ void store_rows(FragC (&acc)[D / 16], float* stage, float mul,
                                           bf16* __restrict__ out, const AttnShape& s, int bh,
                                           int t0) {
  const int lane = threadIdx.x % kWarpSize;
#pragma unroll
  for (int n = 0; n < D / 16; ++n)
    wmma::store_matrix_sync(stage + n * 16, acc[n], D, wmma::mem_row_major);
  __syncwarp();
  for (int idx = lane; idx < kWR * D; idx += kWarpSize) {
    const int rr = idx / D, d = idx % D, t = t0 + rr;
    if (t < s.T) out[out_off(s, bh, t) + d] = __float2bfloat16(stage[idx] * mul);
  }
  __syncwarp();
}

template <int D>
__global__ void __launch_bounds__(kThreads)
    dkdv_tc(const bf16* __restrict__ q, const bf16* __restrict__ k, const bf16* __restrict__ v,
            const bf16* __restrict__ dout, const float* __restrict__ lse,
            const float* __restrict__ delta, bf16* __restrict__ dk, bf16* __restrict__ dv,
            AttnShape s, float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
  __trap();
#else
  extern __shared__ __align__(128) unsigned char smem_raw[];
  auto& sm = *reinterpret_cast<DkdvSmem<D>*>(smem_raw);
  const int bh = blockIdx.y, k0 = blockIdx.x * kBc;
  const int w = threadIdx.x / kWarpSize, lane = threadIdx.x % kWarpSize;
  load_rows<D, true>(k, s, bh, k0, kBc, &sm.k[0][0]);
  load_rows<D, true>(v, s, bh, k0, kBc, &sm.v[0][0]);

  FragC dv_acc[D / 16], dk_acc[D / 16];
#pragma unroll
  for (int n = 0; n < D / 16; ++n) {
    wmma::fill_fragment(dv_acc[n], 0.0f);
    wmma::fill_fragment(dk_acc[n], 0.0f);
  }
  const int r = lane >> 1, c0 = (lane & 1) * (kBr / 2);
  const int kj = k0 + w * kWR + r;
  const int n_qt = (s.T + kBr - 1) / kBr;

  for (int it = k0 / kBr; it < n_qt; ++it) {  // query tiles from the diagonal down
    const int q0 = it * kBr;
    __syncthreads();
    load_rows<D, true>(q, s, bh, q0, kBr, &sm.q[0][0]);
    load_rows<D, false>(dout, s, bh, q0, kBr, &sm.dout[0][0]);
    load_stats<D>(lse, delta, s, bh, q0, sm.lse, sm.delta);
    __syncthreads();

    // S^T = K_w Q^T, dP^T = V_w dO^T  (16 x 64 each)
    mm_store<kBr / 16, D / 16>(
        &sm.k[w * kWR][0], D,
        [&](FragC& acc, const FragA& fa, int n, int kk) {
          FragBCol fb;
          wmma::load_matrix_sync(fb, &sm.q[n * 16][kk * 16], D);
          wmma::mma_sync(acc, fa, fb, acc);
        },
        &sm.s[w][0][0], kBr);
    mm_store<kBr / 16, D / 16>(
        &sm.v[w * kWR][0], D,
        [&](FragC& acc, const FragA& fa, int n, int kk) {
          FragBCol fb;
          wmma::load_matrix_sync(fb, &sm.dout[n * 16][kk * 16], D);
          wmma::mma_sync(acc, fa, fb, acc);
        },
        &sm.dp[w][0][0], kBr);
    __syncwarp();

#pragma unroll 8
    for (int c = 0; c < kBr / 2; ++c) {
      const int ql = c0 + c, qi = q0 + ql;
      const bool live = qi >= kj && qi < s.T && kj < s.T;
      const float p = live ? expf(sm.s[w][r][ql] * scale - sm.lse[ql]) : 0.0f;
      const float ds = p * (sm.dp[w][r][ql] - sm.delta[ql]);
      sm.pb[w][r][ql] = __float2bfloat16(p);
      sm.dsb[w][r][ql] = __float2bfloat16(ds);
    }
    __syncwarp();

    // dV_w += P^T dO, dK_w += dS^T Q
#pragma unroll
    for (int n = 0; n < D / 16; ++n) {
#pragma unroll
      for (int kk = 0; kk < kBr / 16; ++kk) {
        FragA fa;
        FragBRow fb;
        wmma::load_matrix_sync(fa, &sm.pb[w][0][kk * 16], kBr);
        wmma::load_matrix_sync(fb, &sm.dout[kk * 16][n * 16], D);
        wmma::mma_sync(dv_acc[n], fa, fb, dv_acc[n]);
        wmma::load_matrix_sync(fa, &sm.dsb[w][0][kk * 16], kBr);
        wmma::load_matrix_sync(fb, &sm.q[kk * 16][n * 16], D);
        wmma::mma_sync(dk_acc[n], fa, fb, dk_acc[n]);
      }
    }
  }
  __syncwarp();
  store_rows<D>(dv_acc, &sm.s[w][0][0], 1.0f, dv, s, bh, k0 + w * kWR);
  store_rows<D>(dk_acc, &sm.s[w][0][0], scale, dk, s, bh, k0 + w * kWR);
#endif
}

template <int D>
__global__ void __launch_bounds__(kThreads)
    dq_tc(const bf16* __restrict__ q, const bf16* __restrict__ k, const bf16* __restrict__ v,
          const bf16* __restrict__ dout, const float* __restrict__ lse,
          const float* __restrict__ delta, bf16* __restrict__ dq, AttnShape s, float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
  __trap();
#else
  extern __shared__ __align__(128) unsigned char smem_raw[];
  auto& sm = *reinterpret_cast<DqSmem<D>*>(smem_raw);
  const int bh = blockIdx.y, q0 = blockIdx.x * kBr;
  const int w = threadIdx.x / kWarpSize, lane = threadIdx.x % kWarpSize;
  load_rows<D, true>(q, s, bh, q0, kBr, &sm.q[0][0]);
  load_rows<D, false>(dout, s, bh, q0, kBr, &sm.dout[0][0]);
  load_stats<D>(lse, delta, s, bh, q0, sm.lse, sm.delta);

  FragC dq_acc[D / 16];
#pragma unroll
  for (int n = 0; n < D / 16; ++n) wmma::fill_fragment(dq_acc[n], 0.0f);
  const int r = lane >> 1, c0 = (lane & 1) * (kBc / 2);
  const int ql = w * kWR + r, qi = q0 + ql;
  const int n_tiles = (min(q0 + kBr, s.T) - 1) / kBc + 1;

  for (int jt = 0; jt < n_tiles; ++jt) {
    const int k0 = jt * kBc;
    __syncthreads();
    load_rows<D, true>(k, s, bh, k0, kBc, &sm.k[0][0]);
    load_rows<D, true>(v, s, bh, k0, kBc, &sm.v[0][0]);
    __syncthreads();

    // S = Q_w K^T, dP = dO_w V^T
    mm_store<kBc / 16, D / 16>(
        &sm.q[w * kWR][0], D,
        [&](FragC& acc, const FragA& fa, int n, int kk) {
          FragBCol fb;
          wmma::load_matrix_sync(fb, &sm.k[n * 16][kk * 16], D);
          wmma::mma_sync(acc, fa, fb, acc);
        },
        &sm.s[w][0][0], kBc);
    mm_store<kBc / 16, D / 16>(
        &sm.dout[w * kWR][0], D,
        [&](FragC& acc, const FragA& fa, int n, int kk) {
          FragBCol fb;
          wmma::load_matrix_sync(fb, &sm.v[n * 16][kk * 16], D);
          wmma::mma_sync(acc, fa, fb, acc);
        },
        &sm.dp[w][0][0], kBc);
    __syncwarp();

#pragma unroll 8
    for (int c = 0; c < kBc / 2; ++c) {
      const int kj = k0 + c0 + c;
      const bool live = kj <= qi && kj < s.T && qi < s.T;
      const float p = live ? expf(sm.s[w][r][c0 + c] * scale - sm.lse[ql]) : 0.0f;
      sm.dsb[w][r][c0 + c] = __float2bfloat16(p * (sm.dp[w][r][c0 + c] - sm.delta[ql]));
    }
    __syncwarp();

    // dQ_w += dS K
#pragma unroll
    for (int n = 0; n < D / 16; ++n) {
#pragma unroll
      for (int kk = 0; kk < kBc / 16; ++kk) {
        FragA fa;
        FragBRow fb;
        wmma::load_matrix_sync(fa, &sm.dsb[w][0][kk * 16], kBc);
        wmma::load_matrix_sync(fb, &sm.k[kk * 16][n * 16], D);
        wmma::mma_sync(dq_acc[n], fa, fb, dq_acc[n]);
      }
    }
  }
  __syncwarp();
  store_rows<D>(dq_acc, &sm.s[w][0][0], scale, dq, s, bh, q0 + w * kWR);
#endif
}

// ------------------------------------------------------------------ launch

bool tc_applies(const AttnShape& s, DType t) {
  if (t != DType::BF16 || (s.D != 32 && s.D != 64)) return false;
  if ((int64_t)s.B * s.H > 65535) return false;  // grid.y holds (b, h)
  int dev = 0, major = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return false;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess)
    return false;
  return major >= 8;
}

// Opt in to more than 48 KB of dynamic shared memory; false if the device has less.
template <class Kernel>
bool prepare(Kernel kernel, size_t smem) {
  int dev = 0, optin = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return false;
  if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess)
    return false;
  if (smem > static_cast<size_t>(optin)) return false;
  return cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                              static_cast<int>(smem)) == cudaSuccess;
}

template <class F>
void dispatch_tc_d(int D, F&& f) {
  if (D == 32)
    f(std::integral_constant<int, 32>{});
  else
    f(std::integral_constant<int, 64>{});
}

}  // namespace

bool attention_fwd_tc(const void* q, const void* k, const void* v, void* o, float* lse,
                      AttnShape s, DType t, cudaStream_t stream) {
  if (!tc_applies(s, t)) return false;
  const float scale = 1.0f / sqrtf(static_cast<float>(s.D));
  bool ok = false;
  dispatch_tc_d(s.D, [&](auto dc) {
    constexpr int D = decltype(dc)::value;
    const size_t smem = sizeof(FwdSmem<D>);
    if (!prepare(fwd_tc<D>, smem)) return;
    dim3 grid((s.T + kBr - 1) / kBr, s.B * s.H);
    fwd_tc<D><<<grid, kThreads, smem, stream>>>(
        static_cast<const bf16*>(q), static_cast<const bf16*>(k), static_cast<const bf16*>(v),
        static_cast<bf16*>(o), lse, s, scale);
    ok = true;
  });
  return ok;
}

bool attention_bwd_tc(const void* q, const void* k, const void* v, const void* dout,
                      const float* lse, const float* delta, void* dq, void* dk, void* dv,
                      AttnShape s, DType t, cudaStream_t stream) {
  if (!tc_applies(s, t)) return false;
  const float scale = 1.0f / sqrtf(static_cast<float>(s.D));
  bool ok = false;
  dispatch_tc_d(s.D, [&](auto dc) {
    constexpr int D = decltype(dc)::value;
    const size_t smem_kv = sizeof(DkdvSmem<D>), smem_q = sizeof(DqSmem<D>);
    if (!prepare(dkdv_tc<D>, smem_kv) || !prepare(dq_tc<D>, smem_q)) return;
    const auto* qb = static_cast<const bf16*>(q);
    const auto* kb = static_cast<const bf16*>(k);
    const auto* vb = static_cast<const bf16*>(v);
    const auto* dob = static_cast<const bf16*>(dout);
    dim3 grid_kv((s.T + kBc - 1) / kBc, s.B * s.H), grid_q((s.T + kBr - 1) / kBr, s.B * s.H);
    dkdv_tc<D><<<grid_kv, kThreads, smem_kv, stream>>>(qb, kb, vb, dob, lse, delta,
                                                       static_cast<bf16*>(dk),
                                                       static_cast<bf16*>(dv), s, scale);
    dq_tc<D><<<grid_q, kThreads, smem_q, stream>>>(qb, kb, vb, dob, lse, delta,
                                                   static_cast<bf16*>(dq), s, scale);
    ok = true;
  });
  return ok;
}

}  // namespace gptk
