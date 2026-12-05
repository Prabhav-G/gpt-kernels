// Causal attention, FlashAttention-style: an online softmax over the keys, so the T x T score
// matrix is never stored; the forward pass saves only the log-sum-exp per query row, and the
// backward pass recomputes the scores.
//
// This file holds the SIMT path: one warp per query row (forward, dq) or per key row (dk, dv),
// each lane owning D/32 of the head dimensions, fp32 arithmetic throughout. It serves fp32
// inputs and is the correctness baseline. bf16 inputs go to the tensor-core path
// (attention_tc.cu) when it applies.
//
// Backward (as in FlashAttention-2): delta_i = sum_d dO_id O_id; with p_ij = exp(s_ij - lse_i)
// and ds_ij = p_ij (dO_i . v_j - delta_i):
//   dv_j = sum_i p_ij dO_i,  dk_j = scale * sum_i ds_ij q_i,  dq_i = scale * sum_j ds_ij k_j.
// dq is computed by its own kernel (one warp per query row) instead of with atomics, so the
// gradients are identical on every run.
#include <cmath>

#include "common.cuh"

namespace gptk {

// Defined in attention_tc.cu; return false when the tensor-core path does not apply.
bool attention_fwd_tc(const void* q, const void* k, const void* v, void* o, float* lse,
                      AttnShape s, DType t, cudaStream_t stream);
bool attention_bwd_tc(const void* q, const void* k, const void* v, const void* dout,
                      const float* lse, const float* delta, void* dq, void* dk, void* dv,
                      AttnShape s, DType t, cudaStream_t stream);

namespace {

constexpr int kWarps = 4;

__device__ __forceinline__ int64_t in_off(const AttnShape& s, int bh, int t) {
  return (int64_t)(bh / s.H) * s.sb + (int64_t)(bh % s.H) * s.sh + (int64_t)t * s.st;
}
__device__ __forceinline__ int64_t out_off(const AttnShape& s, int bh, int t) {
  return ((int64_t)bh * s.T + t) * s.D;
}

template <class T, int D>
__global__ void fwd_simt(const T* __restrict__ q, const T* __restrict__ k,
                         const T* __restrict__ v, T* __restrict__ o, float* __restrict__ lse,
                         AttnShape s, float scale) {
  constexpr int E = D / kWarpSize;
  const int lane = threadIdx.x % kWarpSize;
  const int64_t row = blockIdx.x * (int64_t)kWarps + threadIdx.x / kWarpSize;
  if (row >= (int64_t)s.B * s.H * s.T) return;
  const int bh = static_cast<int>(row / s.T), i = static_cast<int>(row % s.T);
  float qv[E], acc[E];
  const T* qi = q + in_off(s, bh, i);
#pragma unroll
  for (int e = 0; e < E; ++e) {
    qv[e] = load_f(qi, lane + e * kWarpSize);
    acc[e] = 0.0f;
  }
  float m = -INFINITY, l = 0.0f;
  for (int j = 0; j <= i; ++j) {  // causal: keys 0..i
    const T* kj = k + in_off(s, bh, j);
    const T* vj = v + in_off(s, bh, j);
    float part = 0.0f;
#pragma unroll
    for (int e = 0; e < E; ++e) part += qv[e] * load_f(kj, lane + e * kWarpSize);
    const float sc = warp_sum(part) * scale;
    if (sc > m) {  // new running max: rescale what has been accumulated
      const float c = expf(m - sc);  // 0 on the first key
      l = l * c + 1.0f;
#pragma unroll
      for (int e = 0; e < E; ++e) acc[e] = acc[e] * c + load_f(vj, lane + e * kWarpSize);
      m = sc;
    } else {
      const float p = expf(sc - m);
      l += p;
#pragma unroll
      for (int e = 0; e < E; ++e) acc[e] += p * load_f(vj, lane + e * kWarpSize);
    }
  }
  T* oi = o + out_off(s, bh, i);
  const float inv = 1.0f / l;
#pragma unroll
  for (int e = 0; e < E; ++e) store_f(oi, lane + e * kWarpSize, acc[e] * inv);
  if (lane == 0) lse[row] = m + logf(l);
}

// delta_i = sum_d dO_id * O_id (one warp per row; o and dout contiguous)
template <class T>
__global__ void delta_kernel(const T* __restrict__ o, const T* __restrict__ dout,
                             float* __restrict__ delta, int64_t rows, int D) {
  const int lane = threadIdx.x % kWarpSize;
  const int64_t row = blockIdx.x * (int64_t)kWarps + threadIdx.x / kWarpSize;
  if (row >= rows) return;
  float acc = 0.0f;
  for (int d = lane; d < D; d += kWarpSize)
    acc += load_f(o, row * D + d) * load_f(dout, row * D + d);
  acc = warp_sum(acc);
  if (lane == 0) delta[row] = acc;
}

// dq_i = scale * sum_{j <= i} ds_ij k_j  (one warp per query row)
template <class T, int D>
__global__ void dq_simt(const T* __restrict__ q, const T* __restrict__ k,
                        const T* __restrict__ v, const T* __restrict__ dout,
                        const float* __restrict__ lse, const float* __restrict__ delta,
                        T* __restrict__ dq, AttnShape s, float scale) {
  constexpr int E = D / kWarpSize;
  const int lane = threadIdx.x % kWarpSize;
  const int64_t row = blockIdx.x * (int64_t)kWarps + threadIdx.x / kWarpSize;
  if (row >= (int64_t)s.B * s.H * s.T) return;
  const int bh = static_cast<int>(row / s.T), i = static_cast<int>(row % s.T);
  float qv[E], dov[E], acc[E];
  const T* qi = q + in_off(s, bh, i);
  const T* doi = dout + out_off(s, bh, i);
#pragma unroll
  for (int e = 0; e < E; ++e) {
    qv[e] = load_f(qi, lane + e * kWarpSize);
    dov[e] = load_f(doi, lane + e * kWarpSize);
    acc[e] = 0.0f;
  }
  const float li = lse[row], di = delta[row];
  for (int j = 0; j <= i; ++j) {
    const T* kj = k + in_off(s, bh, j);
    const T* vj = v + in_off(s, bh, j);
    float ps = 0.0f, pd = 0.0f;
#pragma unroll
    for (int e = 0; e < E; ++e) {
      ps += qv[e] * load_f(kj, lane + e * kWarpSize);
      pd += dov[e] * load_f(vj, lane + e * kWarpSize);
    }
    const float p = expf(warp_sum(ps) * scale - li);
    const float ds = p * (warp_sum(pd) - di);
#pragma unroll
    for (int e = 0; e < E; ++e) acc[e] += ds * load_f(kj, lane + e * kWarpSize);
  }
  T* dqi = dq + out_off(s, bh, i);
#pragma unroll
  for (int e = 0; e < E; ++e) store_f(dqi, lane + e * kWarpSize, acc[e] * scale);
}

// dk_j, dv_j over the queries i >= j  (one warp per key row)
template <class T, int D>
__global__ void dkdv_simt(const T* __restrict__ q, const T* __restrict__ k,
                          const T* __restrict__ v, const T* __restrict__ dout,
                          const float* __restrict__ lse, const float* __restrict__ delta,
                          T* __restrict__ dk, T* __restrict__ dv, AttnShape s, float scale) {
  constexpr int E = D / kWarpSize;
  const int lane = threadIdx.x % kWarpSize;
  const int64_t row = blockIdx.x * (int64_t)kWarps + threadIdx.x / kWarpSize;
  if (row >= (int64_t)s.B * s.H * s.T) return;
  const int bh = static_cast<int>(row / s.T), j = static_cast<int>(row % s.T);
  float kv[E], vv[E], dka[E], dva[E];
  const T* kj = k + in_off(s, bh, j);
  const T* vj = v + in_off(s, bh, j);
#pragma unroll
  for (int e = 0; e < E; ++e) {
    kv[e] = load_f(kj, lane + e * kWarpSize);
    vv[e] = load_f(vj, lane + e * kWarpSize);
    dka[e] = 0.0f;
    dva[e] = 0.0f;
  }
  const int64_t base = (int64_t)bh * s.T;
  for (int i = j; i < s.T; ++i) {
    const T* qi = q + in_off(s, bh, i);
    const T* doi = dout + out_off(s, bh, i);
    float qe[E], de[E], ps = 0.0f, pd = 0.0f;
#pragma unroll
    for (int e = 0; e < E; ++e) {
      qe[e] = load_f(qi, lane + e * kWarpSize);
      de[e] = load_f(doi, lane + e * kWarpSize);
      ps += qe[e] * kv[e];
      pd += de[e] * vv[e];
    }
    const float p = expf(warp_sum(ps) * scale - lse[base + i]);
    const float ds = p * (warp_sum(pd) - delta[base + i]);
#pragma unroll
    for (int e = 0; e < E; ++e) {
      dva[e] += p * de[e];
      dka[e] += ds * qe[e];
    }
  }
  T* dkj = dk + out_off(s, bh, j);
  T* dvj = dv + out_off(s, bh, j);
#pragma unroll
  for (int e = 0; e < E; ++e) {
    store_f(dkj, lane + e * kWarpSize, dka[e] * scale);
    store_f(dvj, lane + e * kWarpSize, dva[e]);
  }
}

template <class F>
void dispatch_d(int D, F&& f) {
  if (D == 32)
    f(std::integral_constant<int, 32>{});
  else if (D == 64)
    f(std::integral_constant<int, 64>{});
  else
    f(std::integral_constant<int, 128>{});
}

unsigned row_blocks(const AttnShape& s) {
  return static_cast<unsigned>(((int64_t)s.B * s.H * s.T + kWarps - 1) / kWarps);
}

}  // namespace

void attention_fwd(const void* q, const void* k, const void* v, void* o, float* lse,
                   AttnShape s, DType t, cudaStream_t stream) {
  if ((int64_t)s.B * s.H * s.T == 0) return;
  if (attention_fwd_tc(q, k, v, o, lse, s, t, stream)) return;
  const float scale = 1.0f / sqrtf(static_cast<float>(s.D));
  dispatch(t, [&](auto* tag) {
    using T = std::remove_pointer_t<decltype(tag)>;
    dispatch_d(s.D, [&](auto dc) {
      fwd_simt<T, decltype(dc)::value><<<row_blocks(s), kWarps * kWarpSize, 0, stream>>>(
          static_cast<const T*>(q), static_cast<const T*>(k), static_cast<const T*>(v),
          static_cast<T*>(o), lse, s, scale);
    });
  });
}

void attention_bwd(const void* q, const void* k, const void* v, const void* o, const void* dout,
                   const float* lse, float* delta, void* dq, void* dk, void* dv, AttnShape s,
                   DType t, cudaStream_t stream) {
  const int64_t rows = (int64_t)s.B * s.H * s.T;
  if (rows == 0) return;
  const float scale = 1.0f / sqrtf(static_cast<float>(s.D));
  dispatch(t, [&](auto* tag) {
    using T = std::remove_pointer_t<decltype(tag)>;
    delta_kernel<T><<<row_blocks(s), kWarps * kWarpSize, 0, stream>>>(
        static_cast<const T*>(o), static_cast<const T*>(dout), delta, rows, s.D);
  });
  if (attention_bwd_tc(q, k, v, dout, lse, delta, dq, dk, dv, s, t, stream)) return;
  dispatch(t, [&](auto* tag) {
    using T = std::remove_pointer_t<decltype(tag)>;
    dispatch_d(s.D, [&](auto dc) {
      constexpr int D = decltype(dc)::value;
      dq_simt<T, D><<<row_blocks(s), kWarps * kWarpSize, 0, stream>>>(
          static_cast<const T*>(q), static_cast<const T*>(k), static_cast<const T*>(v),
          static_cast<const T*>(dout), lse, delta, static_cast<T*>(dq), s, scale);
      dkdv_simt<T, D><<<row_blocks(s), kWarps * kWarpSize, 0, stream>>>(
          static_cast<const T*>(q), static_cast<const T*>(k), static_cast<const T*>(v),
          static_cast<const T*>(dout), lse, delta, static_cast<T*>(dk), static_cast<T*>(dv), s,
          scale);
    });
  });
}

}  // namespace gptk
