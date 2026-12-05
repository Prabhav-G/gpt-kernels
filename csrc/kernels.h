// Host-side entry points of the CUDA kernels. Plain C++ with raw pointers, so the kernels
// build without PyTorch (CI compiles them on their own); csrc/bindings.cpp wraps them for
// PyTorch. Every launcher runs on the given stream and does not synchronize.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace gptk {

// Storage type of a tensor. All arithmetic inside the kernels is fp32.
enum class DType : int { F32 = 0, BF16 = 1 };

// ---- GELU (tanh approximation)
void gelu_fwd(const void* x, void* y, int64_t n, DType t, cudaStream_t s);
void gelu_bwd(const void* x, const void* dy, void* dx, int64_t n, DType t, cudaStream_t s);

// ---- out = residual + (y + bias); y, residual: (rows, C); bias: (C)
void bias_residual_fwd(const void* y, DType ty, const void* bias, DType tb, const void* res,
                       DType tr, void* out, DType tout, int64_t rows, int C, cudaStream_t s);

// ---- column sums of a (rows, C) matrix into fp32 out[C], deterministic (fixed order).
// `partial` must hold colsum_partial_rows(rows) * C floats.
int colsum_partial_rows(int64_t rows);
void colsum(const void* g, DType tg, int64_t rows, int C, float* partial, float* out,
            cudaStream_t s);

// ---- LayerNorm over the last dimension; mean and rstd are fp32 (rows)
void layernorm_fwd(const void* x, const void* w, const void* b, void* y, float* mean,
                   float* rstd, int64_t rows, int C, float eps, DType t, cudaStream_t s);
// dx (dtype t); dw, db as fp32 column sums (deterministic), using `partial` as for colsum
// (2 * colsum_partial_rows(rows) * C floats).
void layernorm_bwd(const void* dy, const void* x, const void* w, const float* mean,
                   const float* rstd, void* dx, float* dw, float* db, float* partial,
                   int64_t rows, int C, DType t, cudaStream_t s);

// ---- softmax + cross-entropy; logits (rows, V), targets int64 (rows)
// loss: one fp32 (mean over rows); lse: fp32 (rows); row_loss: fp32 scratch (rows)
void cross_entropy_fwd(const void* logits, const int64_t* targets, float* lse, float* row_loss,
                       float* loss, int64_t rows, int V, DType t, cudaStream_t s);
// dlogits = (softmax - onehot) * dloss / rows; dloss is one fp32 on the device
void cross_entropy_bwd(const void* logits, const int64_t* targets, const float* lse,
                       const float* dloss, void* dlogits, int64_t rows, int V, DType t,
                       cudaStream_t s);

// ---- causal attention, q/k/v (B, H, T, D) with D in {32, 64, 128}.
// q, k and v share one layout: element (b, h, t, d) is at b*sb + h*sh + t*st + d (so the
// model's strided views of one qkv projection can be read without a copy). o, do, dq, dk, dv
// are contiguous (B, H, T, D); lse and delta are fp32 (B, H, T).
struct AttnShape {
  int B, H, T, D;
  int64_t sb, sh, st;
};
void attention_fwd(const void* q, const void* k, const void* v, void* o, float* lse,
                   AttnShape s, DType t, cudaStream_t stream);
// delta (scratch, B*H*T floats) = rowsum(do * o); then dq, dk, dv. Deterministic (no atomics).
void attention_bwd(const void* q, const void* k, const void* v, const void* o, const void* dout,
                   const float* lse, float* delta, void* dq, void* dk, void* dv, AttnShape s,
                   DType t, cudaStream_t stream);

// ---- GEMM study: C (M, N) = A (M, K) @ B (N, K)^T, bf16 row-major, fp32 accumulation.
// Not used by the model (which calls cuBLAS through torch.matmul); see csrc/gemm.cu.
enum class GemmAlgo : int { Smem = 0, Reg = 1, TensorCore = 2 };
void gemm_bf16(const void* a, const void* b, void* c, int M, int N, int K, GemmAlgo algo,
               cudaStream_t s);

// ---- one AdamW step over many fp32 tensors in a single launch.
// Each tensor is split into chunks of kAdamWChunk elements; one block handles one chunk.
// `table` is a device array of n_tensors entries; chunk_begin is the running count of chunks
// before this tensor, so block b belongs to the last tensor with chunk_begin <= b.
constexpr int64_t kAdamWChunk = 16384;
struct AdamWTensor {
  float* p;
  const float* g;
  float* m;
  float* v;
  int64_t n;
  int64_t chunk_begin;
};
// Coefficients are computed in double on the host and rounded once, exactly as
// torch.optim.AdamW passes its Python-float scalars to its fp32 kernels:
//   decay = 1 - lr * wd, w1 = 1 - beta1, w2 = 1 - beta2, step_size = lr / bc1.
struct AdamWCoeffs {
  float decay, w1, beta2, w2, bc2_sqrt, eps, step_size;
};
void adamw(const AdamWTensor* table, int n_tensors, int64_t total_chunks, AdamWCoeffs c,
           cudaStream_t s);

}  // namespace gptk
