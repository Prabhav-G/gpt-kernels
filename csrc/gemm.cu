// GEMM study (docs/DESIGN.md section 2): C (M, N) = A (M, K) @ B (N, K)^T, the nn.Linear layout,
// bf16 row-major in and out with fp32 accumulation. Three steps, each a known technique:
//
//   1. Smem:       32x32 output tile per block, one output per thread, A and B tiles staged in
//                  shared memory (each global element is read K/32 times instead of K times).
//   2. Reg:        128x128 tile per block, 8x8 outputs per thread held in registers, so each
//                  value loaded from shared memory is used 8 times.
//   3. TensorCore: 128x128x32 tiles, 8 warps of 64x32, mma.sync.m16n8k16 (bf16 in, fp32
//                  accumulate) on fragments read from padded shared memory; the next K tile
//                  is fetched into registers while the current one is multiplied.
//
// These are for comparison with cuBLAS; the model keeps using torch.matmul unless one of them
// is faster at its shapes. Every kernel handles any M, N, K (edge tiles are zero-padded).
#include "common.cuh"

namespace gptk {
namespace {

using bf16 = __nv_bfloat16;

__device__ __forceinline__ float ld(const bf16* p, int64_t i) { return __bfloat162float(p[i]); }

// ------------------------------------------------------------------ 1. shared-memory tiling

constexpr int kS = 32;

__global__ void __launch_bounds__(kS* kS)
    gemm_smem(const bf16* __restrict__ a, const bf16* __restrict__ b, bf16* __restrict__ c,
              int M, int N, int K) {
  __shared__ float as[kS][kS + 1], bs[kS][kS + 1];
  const int tx = threadIdx.x % kS, ty = threadIdx.x / kS;
  const int row = blockIdx.y * kS + ty, col = blockIdx.x * kS + tx;
  const int brow = blockIdx.x * kS + ty;  // row of B (= column of C) this thread loads
  float acc = 0.0f;
  for (int k0 = 0; k0 < K; k0 += kS) {
    const int k = k0 + tx;
    as[ty][tx] = (row < M && k < K) ? ld(a, (int64_t)row * K + k) : 0.0f;
    bs[ty][tx] = (brow < N && k < K) ? ld(b, (int64_t)brow * K + k) : 0.0f;
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < kS; ++kk) acc += as[ty][kk] * bs[tx][kk];
    __syncthreads();
  }
  if (row < M && col < N) c[(int64_t)row * N + col] = __float2bfloat16(acc);
}

// ------------------------------------------------------------------ 2. register blocking

constexpr int kR = 128, kRK = 16, kRT = 8, kRThreads = 256;

__global__ void __launch_bounds__(kRThreads)
    gemm_reg(const bf16* __restrict__ a, const bf16* __restrict__ b, bf16* __restrict__ c,
             int M, int N, int K) {
  // transposed tiles: as[k][m], bs[k][n], so a thread reads 8 consecutive values per k
  __shared__ __align__(16) float as[kRK][kR], bs[kRK][kR];
  const int t = threadIdx.x, tx = t % 16, ty = t / 16;
  const int m0 = blockIdx.y * kR, n0 = blockIdx.x * kR;
  const int lr = t / 2, lk = (t % 2) * 8;  // loader: one row, 8 consecutive k
  float acc[kRT][kRT] = {};
  for (int k0 = 0; k0 < K; k0 += kRK) {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int k = k0 + lk + e;
      const int ra = m0 + lr, rb = n0 + lr;
      as[lk + e][lr] = (ra < M && k < K) ? ld(a, (int64_t)ra * K + k) : 0.0f;
      bs[lk + e][lr] = (rb < N && k < K) ? ld(b, (int64_t)rb * K + k) : 0.0f;
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < kRK; ++kk) {
      float av[kRT], bv[kRT];
      const float4* ap = reinterpret_cast<const float4*>(&as[kk][ty * kRT]);
      const float4* bp = reinterpret_cast<const float4*>(&bs[kk][tx * kRT]);
      *reinterpret_cast<float4*>(&av[0]) = ap[0];
      *reinterpret_cast<float4*>(&av[4]) = ap[1];
      *reinterpret_cast<float4*>(&bv[0]) = bp[0];
      *reinterpret_cast<float4*>(&bv[4]) = bp[1];
#pragma unroll
      for (int i = 0; i < kRT; ++i)
#pragma unroll
        for (int j = 0; j < kRT; ++j) acc[i][j] += av[i] * bv[j];
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < kRT; ++i) {
    const int row = m0 + ty * kRT + i;
    if (row >= M) continue;
#pragma unroll
    for (int j = 0; j < kRT; ++j) {
      const int col = n0 + tx * kRT + j;
      if (col < N) c[(int64_t)row * N + col] = __float2bfloat16(acc[i][j]);
    }
  }
}

// ------------------------------------------------------------------ 3. tensor cores (mma.sync)

constexpr int kTM = 128, kTN = 128, kTK = 32, kTPad = 8, kTThreads = 256;
constexpr int kTLd = kTK + kTPad;  // padded row length (bf16): 80 bytes, conflict-free reads
constexpr int kTVec = 8;           // bf16 per 16-byte load
constexpr int kTChunks = kTK / kTVec;  // 16-byte chunks per tile row
constexpr int kTLoads = kTM * kTK / kTVec / kTThreads;  // 16-byte loads per thread per tile

__device__ __forceinline__ void mma_bf16(float (&d)[4], const uint32_t (&a)[4],
                                         const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// Fetch 8 consecutive bf16 of row `r` at column k (zero outside rows x K).
template <bool kVec>
__device__ __forceinline__ uint4 fetch8(const bf16* __restrict__ p, int rows, int K, int r,
                                        int k) {
  if constexpr (kVec) {  // K % 8 == 0 and 16-byte aligned base: a chunk is wholly in or out
    if (r < rows && k < K) return *reinterpret_cast<const uint4*>(p + (int64_t)r * K + k);
    return make_uint4(0, 0, 0, 0);
  }
  uint4 out;
  bf16* o = reinterpret_cast<bf16*>(&out);
#pragma unroll
  for (int e = 0; e < kTVec; ++e)
    o[e] = (r < rows && k + e < K) ? p[(int64_t)r * K + k + e] : __float2bfloat16(0.0f);
  return out;
}

template <bool kVec>
__global__ void __launch_bounds__(kTThreads)
    gemm_tc(const bf16* __restrict__ a, const bf16* __restrict__ b, bf16* __restrict__ c,
            int M, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
  __trap();
#else
  __shared__ __align__(16) bf16 as[kTM][kTLd], bs[kTN][kTLd];
  const int t = threadIdx.x, warp = t / kWarpSize, lane = t % kWarpSize;
  const int wm = (warp / 4) * 64, wn = (warp % 4) * 32;  // 2 x 4 warps of 64 x 32
  const int g = lane / 4, q = lane % 4;                  // mma fragment coordinates
  const int m0 = blockIdx.y * kTM, n0 = blockIdx.x * kTN;

  uint4 ra[kTLoads], rb[kTLoads];
  auto fetch = [&](int k0) {
#pragma unroll
    for (int i = 0; i < kTLoads; ++i) {
      const int idx = t + i * kTThreads, r = idx / kTChunks, kc = (idx % kTChunks) * kTVec;
      ra[i] = fetch8<kVec>(a, M, K, m0 + r, k0 + kc);
      rb[i] = fetch8<kVec>(b, N, K, n0 + r, k0 + kc);
    }
  };
  auto stash = [&]() {
#pragma unroll
    for (int i = 0; i < kTLoads; ++i) {
      const int idx = t + i * kTThreads, r = idx / kTChunks, kc = (idx % kTChunks) * kTVec;
      *reinterpret_cast<uint4*>(&as[r][kc]) = ra[i];
      *reinterpret_cast<uint4*>(&bs[r][kc]) = rb[i];
    }
  };

  float acc[4][4][4] = {};  // [m16 tile][n8 tile][fragment]
  fetch(0);
  stash();
  __syncthreads();
  for (int k0 = 0; k0 < K; k0 += kTK) {
    const bool more = k0 + kTK < K;
    if (more) fetch(k0 + kTK);  // in flight during the multiplies below
#pragma unroll
    for (int kk = 0; kk < kTK; kk += 16) {
      uint32_t fa[4][4], fb[4][2];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int r = wm + i * 16 + g, col = kk + q * 2;
        fa[i][0] = *reinterpret_cast<const uint32_t*>(&as[r][col]);
        fa[i][1] = *reinterpret_cast<const uint32_t*>(&as[r + 8][col]);
        fa[i][2] = *reinterpret_cast<const uint32_t*>(&as[r][col + 8]);
        fa[i][3] = *reinterpret_cast<const uint32_t*>(&as[r + 8][col + 8]);
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int n = wn + j * 8 + g, col = kk + q * 2;
        fb[j][0] = *reinterpret_cast<const uint32_t*>(&bs[n][col]);
        fb[j][1] = *reinterpret_cast<const uint32_t*>(&bs[n][col + 8]);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) mma_bf16(acc[i][j], fa[i], fb[j]);
    }
    __syncthreads();  // all warps are done reading this tile
    if (more) {
      stash();
      __syncthreads();
    }
  }

#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int h = 0; h < 2; ++h) {  // h = 0: row g, h = 1: row g + 8
        const int row = m0 + wm + i * 16 + g + h * 8;
        const int col = n0 + wn + j * 8 + q * 2;
        if (row >= M) continue;
        bf16* out = c + (int64_t)row * N + col;
        if (col < N) out[0] = __float2bfloat16(acc[i][j][2 * h]);
        if (col + 1 < N) out[1] = __float2bfloat16(acc[i][j][2 * h + 1]);
      }
#endif
}

}  // namespace

void gemm_bf16(const void* a, const void* b, void* c, int M, int N, int K, GemmAlgo algo,
               cudaStream_t s) {
  if (M == 0 || N == 0) return;
  const auto* ab = static_cast<const bf16*>(a);
  const auto* bb = static_cast<const bf16*>(b);
  auto* cb = static_cast<bf16*>(c);
  switch (algo) {
    case GemmAlgo::Smem: {
      dim3 grid((N + kS - 1) / kS, (M + kS - 1) / kS);
      gemm_smem<<<grid, kS * kS, 0, s>>>(ab, bb, cb, M, N, K);
      break;
    }
    case GemmAlgo::Reg: {
      dim3 grid((N + kR - 1) / kR, (M + kR - 1) / kR);
      gemm_reg<<<grid, kRThreads, 0, s>>>(ab, bb, cb, M, N, K);
      break;
    }
    case GemmAlgo::TensorCore: {
      dim3 grid((N + kTN - 1) / kTN, (M + kTM - 1) / kTM);
      const bool vec = K % kTVec == 0 && reinterpret_cast<uintptr_t>(a) % 16 == 0 &&
                       reinterpret_cast<uintptr_t>(b) % 16 == 0;
      if (vec)
        gemm_tc<true><<<grid, kTThreads, 0, s>>>(ab, bb, cb, M, N, K);
      else
        gemm_tc<false><<<grid, kTThreads, 0, s>>>(ab, bb, cb, M, N, K);
      break;
    }
  }
}

}  // namespace gptk
