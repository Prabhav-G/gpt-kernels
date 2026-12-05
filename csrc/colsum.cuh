// Deterministic column sums of a (rows, C) matrix of values computed on the fly.
//
// Stage 1: the rows are split into `n_chunks` chunks; a 32x8 block sums 32 adjacent columns
// over one chunk (coalesced loads across threadIdx.x) and writes one fp32 partial per column.
// Stage 2: one thread per column adds the partials in chunk order.
// No atomics, so the result is the same on every run. K sums are produced at once (K = 1 for
// a bias gradient, 2 for LayerNorm's dw and db), with partials laid out as [K][n_chunks][C].
#pragma once

#include "common.cuh"

namespace gptk {

constexpr int kColsumCols = 32, kColsumRows = 8;

inline int colsum_chunks(int64_t rows) {
  int64_t c = (rows + 63) / 64;  // at least 64 rows per chunk
  return static_cast<int>(c < 128 ? (c > 0 ? c : 1) : 128);
}

// value(r, c, out) writes K floats for element (r, c).
template <int K, class Value>
__global__ void colsum_partial_kernel(Value value, int64_t rows, int C, int n_chunks,
                                      float* __restrict__ partial) {
  __shared__ float sm[K][kColsumRows][kColsumCols];
  const int c = blockIdx.x * kColsumCols + threadIdx.x;
  const int chunk = blockIdx.y;
  const int64_t per = (rows + n_chunks - 1) / n_chunks;
  const int64_t r0 = chunk * per, r1 = r0 + per < rows ? r0 + per : rows;
  float acc[K];
#pragma unroll
  for (int k = 0; k < K; ++k) acc[k] = 0.0f;
  if (c < C) {
    for (int64_t r = r0 + threadIdx.y; r < r1; r += kColsumRows) {
      float v[K];
      value(r, c, v);
#pragma unroll
      for (int k = 0; k < K; ++k) acc[k] += v[k];
    }
  }
#pragma unroll
  for (int k = 0; k < K; ++k) sm[k][threadIdx.y][threadIdx.x] = acc[k];
  __syncthreads();
  if (threadIdx.y == 0 && c < C) {
#pragma unroll
    for (int k = 0; k < K; ++k) {
      float s = 0.0f;
      for (int j = 0; j < kColsumRows; ++j) s += sm[k][j][threadIdx.x];
      partial[((int64_t)k * n_chunks + chunk) * C + c] = s;
    }
  }
}

// Output pointers are passed by value in a small struct so no device allocation is needed.
template <int K>
struct OutPtrs {
  float* p[K];
};

template <int K>
__global__ void colsum_final_kernel_v(const float* __restrict__ partial, int n_chunks, int C,
                                      OutPtrs<K> outs) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= K * C) return;
  const int k = i / C, c = i % C;
  float s = 0.0f;
  for (int j = 0; j < n_chunks; ++j) s += partial[((int64_t)k * n_chunks + j) * C + c];
  outs.p[k][c] = s;
}

template <int K, class Value>
void colsum_launch(Value value, int64_t rows, int C, float* partial, OutPtrs<K> outs,
                   cudaStream_t s) {
  const int n_chunks = colsum_chunks(rows);
  dim3 block(kColsumCols, kColsumRows);
  dim3 grid((C + kColsumCols - 1) / kColsumCols, n_chunks);
  colsum_partial_kernel<K><<<grid, block, 0, s>>>(value, rows, C, n_chunks, partial);
  const int threads = 256;
  colsum_final_kernel_v<K><<<(K * C + threads - 1) / threads, threads, 0, s>>>(
      partial, n_chunks, C, outs);
}

}  // namespace gptk
