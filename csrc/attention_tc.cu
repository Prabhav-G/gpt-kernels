// Causal attention on tensor cores (bf16 in, fp32 accumulate), FlashAttention-2 style, for
// bf16 inputs with head size 32 or 64 on sm_80 or newer, with 16-byte aligned rows. Other cases
// return false and the SIMT path in attention.cu is used.
//
// Every product is an mma.sync.m16n8k16 (the fragment layout of csrc/gemm.cu). A block has 4
// warps and owns a tile of 64 rows, 16 per warp. Scores, probabilities and accumulators stay in
// registers: the accumulator fragment of a product (S = Q K^T) has the same thread layout as the
// A operand of the next one (O += P V), so P is converted to bf16 in place and never written to
// shared memory. Only the 64-row tiles of the other side (K and V, or Q and dO) go through
// shared memory, loaded with 16-byte reads into registers one tile ahead and stored row-major
// [row][d] and, when a product needs it, transposed [d][row]; rows are padded by 8 bf16 so
// fragment reads are free of bank conflicts.
//
// Forward: each warp keeps Q in registers, walks the key tiles up to the diagonal with an
// online softmax in base 2 (P = 2^(S*scale*log2(e) - m)), rounds P to bf16 for P V (as in
// FlashAttention), sums it in fp32, and finally writes O / l and lse = m*ln(2) + ln(l).
//
// Backward, deterministic (no atomics), two kernels:
//   dK/dV: a block owns 64 keys, each warp keeps its K and V rows in registers and walks the
//          query tiles from the diagonal down: P^T = exp(S^T*scale - lse), dP^T = V dO^T,
//          dS^T = P^T (dP^T - delta), dV += P^T dO, dK += dS^T Q.
//   dQ:    a block owns 64 queries and walks the key tiles up to the diagonal; dQ += dS K.
// Both handle 32 columns of the 64-wide tile at a time to keep register use down.
#include <cmath>
#include <cstdint>
#include <initializer_list>

#include "common.cuh"

namespace gptk {
namespace {

using bf16 = __nv_bfloat16;

constexpr int kB = 64;                     // rows per tile (queries or keys)
constexpr int kNW = 4;                     // warps per block, 16 rows each
constexpr int kThreads = kNW * kWarpSize;
constexpr int kPad = 8;                    // bf16 of padding per shared-memory row
constexpr int kTLd = kB + kPad;            // row length of a transposed tile [D][kTLd]
constexpr float kLog2e = 1.4426950408889634f;
constexpr float kLn2 = 0.6931471805599453f;

// 16-byte chunks per thread to load one [kB][D] tile.
template <int D>
constexpr int kChunks = kB * D / 8 / kThreads;
static_assert(kB * 32 / 8 % kThreads == 0, "tile load must split evenly over the block");

__device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4],
                                    const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ uint32_t ld32(const bf16* p) {
  return *reinterpret_cast<const uint32_t*>(p);
}

// Two floats as one bf16x2 register (lo in the low half, as an mma operand expects).
__device__ __forceinline__ uint32_t pack(float lo, float hi) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&v);
}

// B fragment of n8 tile n, k16 step kk, from a tile stored [n][k] (row = output column).
// Ld is the tile's row length in bf16.
template <int Ld>
__device__ __forceinline__ void frag_b(uint32_t (&b)[2], const bf16* t, int n, int kk, int g,
                                       int qd) {
  const bf16* p = t + (n * 8 + g) * Ld + kk * 16 + 2 * qd;
  b[0] = ld32(p);
  b[1] = ld32(p + 8);
}

__device__ __forceinline__ int64_t in_off(const AttnShape& s, int bh, int t) {
  return (int64_t)(bh / s.H) * s.sb + (int64_t)(bh % s.H) * s.sh + (int64_t)t * s.st;
}
__device__ __forceinline__ int64_t out_off(const AttnShape& s, int bh, int t) {
  return ((int64_t)bh * s.T + t) * s.D;
}

// A fragments (16 rows from r0, all D columns) of one (b, h) straight from global memory,
// zero past T. a[kk] = {(g, 2qd), (g+8, 2qd), (g, 2qd+8), (g+8, 2qd+8)} of column block kk.
template <int D, bool kStrided>
__device__ __forceinline__ void load_a(uint32_t (&a)[D / 16][4], const bf16* __restrict__ src,
                                       const AttnShape& s, int bh, int r0) {
  const int lane = threadIdx.x % kWarpSize, g = lane / 4, qd = lane % 4;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int t = r0 + g + 8 * h;
    const bf16* row = src + (kStrided ? in_off(s, bh, t) : out_off(s, bh, t));
#pragma unroll
    for (int kk = 0; kk < D / 16; ++kk) {
      a[kk][h] = t < s.T ? ld32(row + kk * 16 + 2 * qd) : 0u;
      a[kk][h + 2] = t < s.T ? ld32(row + kk * 16 + 2 * qd + 8) : 0u;
    }
  }
}

// Chunk i of this thread is row (idx % kB), columns 8*(idx / kB) .. +7, idx = tid + i*kThreads:
// consecutive lanes take consecutive rows, so both the row-major and the transposed stores
// below are free of bank conflicts.
template <int D, bool kStrided>
__device__ __forceinline__ void fetch_tile(uint4 (&r)[kChunks<D>], const bf16* __restrict__ src,
                                           const AttnShape& s, int bh, int t0) {
#pragma unroll
  for (int i = 0; i < kChunks<D>; ++i) {
    const int idx = threadIdx.x + i * kThreads, t = t0 + idx % kB, c = idx / kB * 8;
    r[i] = t < s.T ? *reinterpret_cast<const uint4*>(
                         src + (kStrided ? in_off(s, bh, t) : out_off(s, bh, t)) + c)
                   : make_uint4(0, 0, 0, 0);
  }
}

template <int D>
__device__ __forceinline__ void stash_rows(const uint4 (&r)[kChunks<D>], bf16 (*dst)[D + kPad]) {
#pragma unroll
  for (int i = 0; i < kChunks<D>; ++i) {
    const int idx = threadIdx.x + i * kThreads;
    *reinterpret_cast<uint4*>(&dst[idx % kB][idx / kB * 8]) = r[i];
  }
}

template <int D>
__device__ __forceinline__ void stash_cols(const uint4 (&r)[kChunks<D>], bf16 (*dst)[kTLd]) {
#pragma unroll
  for (int i = 0; i < kChunks<D>; ++i) {
    const int idx = threadIdx.x + i * kThreads, t = idx % kB, c = idx / kB * 8;
    const bf16* e = reinterpret_cast<const bf16*>(&r[i]);
#pragma unroll
    for (int j = 0; j < 8; ++j) dst[c + j][t] = e[j];
  }
}

// Rows r0+g and r0+g+8 of a warp's 16 x D accumulator (times mul) to a contiguous output.
template <int D>
__device__ __forceinline__ void store_acc(const float (&acc)[D / 8][4], float mul0, float mul1,
                                          bf16* __restrict__ out, const AttnShape& s, int bh,
                                          int r0) {
  const int lane = threadIdx.x % kWarpSize, g = lane / 4, qd = lane % 4;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int t = r0 + g + 8 * h;
    if (t >= s.T) continue;
    const float mul = h ? mul1 : mul0;
    bf16* row = out + out_off(s, bh, t);
#pragma unroll
    for (int n = 0; n < D / 8; ++n)
      *reinterpret_cast<uint32_t*>(row + n * 8 + 2 * qd) =
          pack(acc[n][2 * h] * mul, acc[n][2 * h + 1] * mul);
  }
}

// ------------------------------------------------------------------ forward

template <int D>
__global__ void __launch_bounds__(kThreads, 1)
    fwd_tc(const bf16* __restrict__ q, const bf16* __restrict__ k, const bf16* __restrict__ v,
           bf16* __restrict__ o, float* __restrict__ lse, AttnShape s, float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
  __trap();
#else
  __shared__ __align__(16) bf16 ks[kB][D + kPad];  // K tile [key][d]
  __shared__ __align__(16) bf16 vt[D][kTLd];       // V tile transposed [d][key]
  const int bh = blockIdx.y, q0 = (gridDim.x - 1 - blockIdx.x) * kB;  // longest rows first
  const int w = threadIdx.x / kWarpSize, lane = threadIdx.x % kWarpSize;
  const int g = lane / 4, qd = lane % 4, r0 = q0 + w * 16;
  const float sl2 = scale * kLog2e;

  uint32_t qa[D / 16][4];
  load_a<D, true>(qa, q, s, bh, r0);
  float acc[D / 8][4] = {};
  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};  // rows g, g+8; m in log2 units

  const int n_tiles = (min(q0 + kB, s.T) - 1) / kB + 1;  // causal: up to the diagonal
  uint4 kr[kChunks<D>], vr[kChunks<D>];
  fetch_tile<D, true>(kr, k, s, bh, 0);
  fetch_tile<D, true>(vr, v, s, bh, 0);
  for (int jt = 0; jt < n_tiles; ++jt) {
    const int k0 = jt * kB;
    __syncthreads();  // every warp is done with the previous tile
    stash_rows<D>(kr, ks);
    stash_cols<D>(vr, vt);
    __syncthreads();
    if (jt + 1 < n_tiles) {  // in flight during the products below
      fetch_tile<D, true>(kr, k, s, bh, k0 + kB);
      fetch_tile<D, true>(vr, v, s, bh, k0 + kB);
    }

    float sc[kB / 8][4] = {};  // S = Q K^T, 16 x 64
#pragma unroll
    for (int n = 0; n < kB / 8; ++n)
#pragma unroll
      for (int kk = 0; kk < D / 16; ++kk) {
        uint32_t b[2];
        frag_b<D + kPad>(b, &ks[0][0], n, kk, g, qd);
        mma(sc[n], qa[kk], b);
      }

    const bool need_mask = k0 + kB - 1 > r0 || k0 + kB > s.T;
    float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
    for (int n = 0; n < kB / 8; ++n)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int key = k0 + n * 8 + 2 * qd + (e & 1), row = r0 + g + 8 * (e / 2);
        float x = sc[n][e] * sl2;
        if (need_mask && !(key <= row && key < s.T)) x = -INFINITY;
        sc[n][e] = x;
        mx[e / 2] = fmaxf(mx[e / 2], x);
      }
    float alpha[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      mx[h] = fmaxf(mx[h], __shfl_xor_sync(0xffffffffu, mx[h], 1));
      mx[h] = fmaxf(mx[h], __shfl_xor_sync(0xffffffffu, mx[h], 2));
      float m_new = fmaxf(m[h], mx[h]);
      if (m_new == -INFINITY) m_new = 0.0f;  // no live key yet: exp gives 0, not NaN
      alpha[h] = exp2f(m[h] - m_new);       // 0 on the first tile
      m[h] = m_new;
    }

    uint32_t pa[kB / 16][4];  // P as A fragments (bf16)
    float rs[2] = {0.0f, 0.0f};
#pragma unroll
    for (int n = 0; n < kB / 8; ++n) {
      const float p0 = exp2f(sc[n][0] - m[0]), p1 = exp2f(sc[n][1] - m[0]);
      const float p2 = exp2f(sc[n][2] - m[1]), p3 = exp2f(sc[n][3] - m[1]);
      rs[0] += p0 + p1;
      rs[1] += p2 + p3;
      pa[n / 2][2 * (n % 2)] = pack(p0, p1);
      pa[n / 2][2 * (n % 2) + 1] = pack(p2, p3);
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      rs[h] += __shfl_xor_sync(0xffffffffu, rs[h], 1);
      rs[h] += __shfl_xor_sync(0xffffffffu, rs[h], 2);
      l[h] = l[h] * alpha[h] + rs[h];
    }
#pragma unroll
    for (int i = 0; i < D / 8 * 4; ++i) acc[i / 4][i % 4] *= alpha[(i % 4) / 2];

#pragma unroll
    for (int n = 0; n < D / 8; ++n)  // O += P V
#pragma unroll
      for (int kk = 0; kk < kB / 16; ++kk) {
        uint32_t b[2];
        frag_b<kTLd>(b, &vt[0][0], n, kk, g, qd);
        mma(acc[n], pa[kk], b);
      }
  }

  store_acc<D>(acc, 1.0f / l[0], 1.0f / l[1], o, s, bh, r0);
  if (qd == 0) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int t = r0 + g + 8 * h;
      if (t < s.T) lse[(int64_t)bh * s.T + t] = m[h] * kLn2 + logf(l[h]);
    }
  }
#endif
}

// ------------------------------------------------------------------ backward

template <int D>
__global__ void __launch_bounds__(kThreads, 1)
    dkdv_tc(const bf16* __restrict__ q, const bf16* __restrict__ k, const bf16* __restrict__ v,
            const bf16* __restrict__ dout, const float* __restrict__ lse,
            const float* __restrict__ delta, bf16* __restrict__ dk, bf16* __restrict__ dv,
            AttnShape s, float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
  __trap();
#else
  __shared__ __align__(16) bf16 qs[kB][D + kPad];   // Q tile [query][d]
  __shared__ __align__(16) bf16 dos[kB][D + kPad];  // dO tile [query][d]
  __shared__ __align__(16) bf16 qt[D][kTLd];        // Q^T [d][query]
  __shared__ __align__(16) bf16 dot[D][kTLd];       // dO^T [d][query]
  __shared__ float lse_s[kB], delta_s[kB];          // lse in log2 units
  const int bh = blockIdx.y, k0 = blockIdx.x * kB;  // first blocks have the most query tiles
  const int tid = threadIdx.x, w = tid / kWarpSize, lane = tid % kWarpSize;
  const int g = lane / 4, qd = lane % 4, r0 = k0 + w * 16;  // this warp's first key
  const float sl2 = scale * kLog2e;

  uint32_t ka[D / 16][4], va[D / 16][4];
  load_a<D, true>(ka, k, s, bh, r0);
  load_a<D, true>(va, v, s, bh, r0);
  float dka[D / 8][4] = {}, dva[D / 8][4] = {};

  const int n_qt = (s.T + kB - 1) / kB;
  uint4 qr[kChunks<D>], dr[kChunks<D>];
  float lse_r = 0.0f, delta_r = 0.0f;
  auto fetch = [&](int q0) {
    fetch_tile<D, true>(qr, q, s, bh, q0);
    fetch_tile<D, false>(dr, dout, s, bh, q0);
    if (tid < kB && q0 + tid < s.T) {
      lse_r = lse[(int64_t)bh * s.T + q0 + tid] * kLog2e;
      delta_r = delta[(int64_t)bh * s.T + q0 + tid];
    } else {
      lse_r = delta_r = 0.0f;
    }
  };
  fetch(k0);
  for (int it = k0 / kB; it < n_qt; ++it) {  // query tiles from the diagonal down
    const int q0 = it * kB;
    __syncthreads();
    stash_rows<D>(qr, qs);
    stash_cols<D>(qr, qt);
    stash_rows<D>(dr, dos);
    stash_cols<D>(dr, dot);
    if (tid < kB) {
      lse_s[tid] = lse_r;
      delta_s[tid] = delta_r;
    }
    __syncthreads();
    if (it + 1 < n_qt) fetch(q0 + kB);

    const bool need_mask = q0 < r0 + 15 || q0 + kB > s.T || r0 + 16 > s.T;
#pragma unroll
    for (int half = 0; half < 2; ++half) {  // queries half*32 .. +31 of the tile
      float st[4][4] = {}, dpt[4][4] = {};  // S^T = K_w Q^T, dP^T = V_w dO^T (16 x 32)
#pragma unroll
      for (int n = 0; n < 4; ++n)
#pragma unroll
        for (int kk = 0; kk < D / 16; ++kk) {
          uint32_t b[2];
          frag_b<D + kPad>(b, &qs[0][0], half * 4 + n, kk, g, qd);
          mma(st[n], ka[kk], b);
          frag_b<D + kPad>(b, &dos[0][0], half * 4 + n, kk, g, qd);
          mma(dpt[n], va[kk], b);
        }
      uint32_t pa[2][4], dsa[2][4];  // P^T and dS^T as A fragments
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        float p[4], ds[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int qc = (half * 4 + n) * 8 + 2 * qd + (e & 1);
          const int qi = q0 + qc, kj = r0 + g + 8 * (e / 2);
          p[e] = exp2f(st[n][e] * sl2 - lse_s[qc]);
          if (need_mask && !(qi >= kj && qi < s.T && kj < s.T)) p[e] = 0.0f;
          ds[e] = p[e] * (dpt[n][e] - delta_s[qc]);
        }
        pa[n / 2][2 * (n % 2)] = pack(p[0], p[1]);
        pa[n / 2][2 * (n % 2) + 1] = pack(p[2], p[3]);
        dsa[n / 2][2 * (n % 2)] = pack(ds[0], ds[1]);
        dsa[n / 2][2 * (n % 2) + 1] = pack(ds[2], ds[3]);
      }
#pragma unroll
      for (int n = 0; n < D / 8; ++n)  // dV += P^T dO, dK += dS^T Q
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
          uint32_t b[2];
          frag_b<kTLd>(b, &dot[0][0], n, half * 2 + kk, g, qd);
          mma(dva[n], pa[kk], b);
          frag_b<kTLd>(b, &qt[0][0], n, half * 2 + kk, g, qd);
          mma(dka[n], dsa[kk], b);
        }
    }
  }
  store_acc<D>(dva, 1.0f, 1.0f, dv, s, bh, r0);
  store_acc<D>(dka, scale, scale, dk, s, bh, r0);
#endif
}

template <int D>
__global__ void __launch_bounds__(kThreads, 1)
    dq_tc(const bf16* __restrict__ q, const bf16* __restrict__ k, const bf16* __restrict__ v,
          const bf16* __restrict__ dout, const float* __restrict__ lse,
          const float* __restrict__ delta, bf16* __restrict__ dq, AttnShape s, float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
  __trap();
#else
  __shared__ __align__(16) bf16 ks[kB][D + kPad];  // K tile [key][d]
  __shared__ __align__(16) bf16 vs[kB][D + kPad];  // V tile [key][d]
  __shared__ __align__(16) bf16 kt[D][kTLd];       // K^T [d][key]
  const int bh = blockIdx.y, q0 = (gridDim.x - 1 - blockIdx.x) * kB;  // longest rows first
  const int w = threadIdx.x / kWarpSize, lane = threadIdx.x % kWarpSize;
  const int g = lane / 4, qd = lane % 4, r0 = q0 + w * 16;
  const float sl2 = scale * kLog2e;

  uint32_t qa[D / 16][4], da[D / 16][4];
  load_a<D, true>(qa, q, s, bh, r0);
  load_a<D, false>(da, dout, s, bh, r0);
  float lrow[2], drow[2];  // rows g, g+8; lse in log2 units
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int t = r0 + g + 8 * h;
    lrow[h] = t < s.T ? lse[(int64_t)bh * s.T + t] * kLog2e : 0.0f;
    drow[h] = t < s.T ? delta[(int64_t)bh * s.T + t] : 0.0f;
  }
  float dqa[D / 8][4] = {};

  const int n_tiles = (min(q0 + kB, s.T) - 1) / kB + 1;
  uint4 kr[kChunks<D>], vr[kChunks<D>];
  fetch_tile<D, true>(kr, k, s, bh, 0);
  fetch_tile<D, true>(vr, v, s, bh, 0);
  for (int jt = 0; jt < n_tiles; ++jt) {
    const int k0 = jt * kB;
    __syncthreads();
    stash_rows<D>(kr, ks);
    stash_cols<D>(kr, kt);
    stash_rows<D>(vr, vs);
    __syncthreads();
    if (jt + 1 < n_tiles) {
      fetch_tile<D, true>(kr, k, s, bh, k0 + kB);
      fetch_tile<D, true>(vr, v, s, bh, k0 + kB);
    }

    const bool need_mask = k0 + kB - 1 > r0 || k0 + kB > s.T || r0 + 16 > s.T;
#pragma unroll
    for (int half = 0; half < 2; ++half) {  // keys half*32 .. +31 of the tile
      float sc[4][4] = {}, dp[4][4] = {};   // S = Q_w K^T, dP = dO_w V^T (16 x 32)
#pragma unroll
      for (int n = 0; n < 4; ++n)
#pragma unroll
        for (int kk = 0; kk < D / 16; ++kk) {
          uint32_t b[2];
          frag_b<D + kPad>(b, &ks[0][0], half * 4 + n, kk, g, qd);
          mma(sc[n], qa[kk], b);
          frag_b<D + kPad>(b, &vs[0][0], half * 4 + n, kk, g, qd);
          mma(dp[n], da[kk], b);
        }
      uint32_t dsa[2][4];  // dS as A fragments
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        float ds[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int h = e / 2, kj = k0 + (half * 4 + n) * 8 + 2 * qd + (e & 1);
          const int qi = r0 + g + 8 * h;
          float p = exp2f(sc[n][e] * sl2 - lrow[h]);
          if (need_mask && !(kj <= qi && kj < s.T && qi < s.T)) p = 0.0f;
          ds[e] = p * (dp[n][e] - drow[h]);
        }
        dsa[n / 2][2 * (n % 2)] = pack(ds[0], ds[1]);
        dsa[n / 2][2 * (n % 2) + 1] = pack(ds[2], ds[3]);
      }
#pragma unroll
      for (int n = 0; n < D / 8; ++n)  // dQ += dS K
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
          uint32_t b[2];
          frag_b<kTLd>(b, &kt[0][0], n, half * 2 + kk, g, qd);
          mma(dqa[n], dsa[kk], b);
        }
    }
  }
  store_acc<D>(dqa, scale, scale, dq, s, bh, r0);
#endif
}

// ------------------------------------------------------------------ launch

bool aligned16(const void* p) { return reinterpret_cast<uintptr_t>(p) % 16 == 0; }

// bf16, D 32 or 64, sm_80+, (b, h) fits grid.y, and every row starts on a 16-byte boundary
// (16-byte loads; outputs and dout are contiguous, so only q/k/v strides need checking).
bool tc_applies(const AttnShape& s, DType t, std::initializer_list<const void*> ptrs) {
  if (t != DType::BF16 || (s.D != 32 && s.D != 64)) return false;
  if ((int64_t)s.B * s.H > 65535) return false;
  if (s.sb % 8 != 0 || s.sh % 8 != 0 || s.st % 8 != 0) return false;
  for (const void* p : ptrs)
    if (!aligned16(p)) return false;
  int dev = 0, major = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return false;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess)
    return false;
  return major >= 8;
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
  if (!tc_applies(s, t, {q, k, v, o})) return false;
  const float scale = 1.0f / sqrtf(static_cast<float>(s.D));
  dispatch_tc_d(s.D, [&](auto dc) {
    constexpr int D = decltype(dc)::value;
    dim3 grid((s.T + kB - 1) / kB, s.B * s.H);
    fwd_tc<D><<<grid, kThreads, 0, stream>>>(
        static_cast<const bf16*>(q), static_cast<const bf16*>(k), static_cast<const bf16*>(v),
        static_cast<bf16*>(o), lse, s, scale);
  });
  return true;
}

bool attention_bwd_tc(const void* q, const void* k, const void* v, const void* dout,
                      const float* lse, const float* delta, void* dq, void* dk, void* dv,
                      AttnShape s, DType t, cudaStream_t stream) {
  if (!tc_applies(s, t, {q, k, v, dout, dq, dk, dv})) return false;
  const float scale = 1.0f / sqrtf(static_cast<float>(s.D));
  dispatch_tc_d(s.D, [&](auto dc) {
    constexpr int D = decltype(dc)::value;
    const auto* qb = static_cast<const bf16*>(q);
    const auto* kb = static_cast<const bf16*>(k);
    const auto* vb = static_cast<const bf16*>(v);
    const auto* dob = static_cast<const bf16*>(dout);
    dim3 grid((s.T + kB - 1) / kB, s.B * s.H);
    dkdv_tc<D><<<grid, kThreads, 0, stream>>>(qb, kb, vb, dob, lse, delta,
                                              static_cast<bf16*>(dk), static_cast<bf16*>(dv),
                                              s, scale);
    dq_tc<D><<<grid, kThreads, 0, stream>>>(qb, kb, vb, dob, lse, delta,
                                            static_cast<bf16*>(dq), s, scale);
  });
  return true;
}

}  // namespace gptk
