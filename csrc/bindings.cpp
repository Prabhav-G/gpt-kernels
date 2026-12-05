// PyTorch bindings for the CUDA kernels in csrc/*.cu. Checks shapes, dtypes and devices,
// allocates outputs, launches on the current stream and raises a Python exception on any
// launch error. Autograd lives in Python (gptk/ops/_functions.py).
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <vector>

#include "kernels.h"

namespace {

using gptk::DType;

DType dtype_of(const at::Tensor& t) {
  if (t.scalar_type() == at::kFloat) return DType::F32;
  if (t.scalar_type() == at::kBFloat16) return DType::BF16;
  TORCH_CHECK(false, "unsupported dtype ", t.scalar_type(), " (expected float32 or bfloat16)");
}

void check_cuda(const at::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

cudaStream_t stream() { return at::cuda::getCurrentCUDAStream(); }

int last_dim(const at::Tensor& t) {
  TORCH_CHECK(t.dim() >= 1, "tensor must have at least one dimension");
  TORCH_CHECK(t.size(-1) <= INT32_MAX, "last dimension too large");
  return static_cast<int>(t.size(-1));
}

at::Tensor gelu_fwd(const at::Tensor& x) {
  check_cuda(x, "x");
  const c10::cuda::CUDAGuard guard(x.device());
  auto y = at::empty_like(x);
  gptk::gelu_fwd(x.data_ptr(), y.data_ptr(), x.numel(), dtype_of(x), stream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}

at::Tensor gelu_bwd(const at::Tensor& x, const at::Tensor& dy) {
  check_cuda(x, "x");
  check_cuda(dy, "dy");
  TORCH_CHECK(x.sizes() == dy.sizes() && x.scalar_type() == dy.scalar_type(),
              "x and dy must match in shape and dtype");
  const c10::cuda::CUDAGuard guard(x.device());
  auto dx = at::empty_like(x);
  gptk::gelu_bwd(x.data_ptr(), dy.data_ptr(), dx.data_ptr(), x.numel(), dtype_of(x), stream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return dx;
}

at::Tensor bias_residual_fwd(const at::Tensor& y, const at::Tensor& b, const at::Tensor& r) {
  check_cuda(y, "y");
  check_cuda(b, "bias");
  check_cuda(r, "residual");
  const int C = last_dim(y);
  TORCH_CHECK(b.dim() == 1 && b.size(0) == C, "bias must have shape (C,)");
  TORCH_CHECK(y.sizes() == r.sizes(), "y and residual must have the same shape");
  const auto out_type = at::promote_types(at::promote_types(y.scalar_type(), b.scalar_type()),
                                          r.scalar_type());
  auto out = at::empty(y.sizes(), y.options().dtype(out_type));
  const c10::cuda::CUDAGuard guard(y.device());
  gptk::bias_residual_fwd(y.data_ptr(), dtype_of(y), b.data_ptr(), dtype_of(b), r.data_ptr(),
                          dtype_of(r), out.data_ptr(), dtype_of(out), y.numel() / C, C,
                          stream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

// fp32 column sums of g viewed as (rows, C)
at::Tensor colsum(const at::Tensor& g) {
  check_cuda(g, "g");
  const int C = last_dim(g);
  const int64_t rows = C ? g.numel() / C : 0;
  const c10::cuda::CUDAGuard guard(g.device());
  auto opts = g.options().dtype(at::kFloat);
  auto out = at::empty({C}, opts);
  auto partial = at::empty({gptk::colsum_partial_rows(rows), C}, opts);
  gptk::colsum(g.data_ptr(), dtype_of(g), rows, C, partial.data_ptr<float>(),
               out.data_ptr<float>(), stream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

std::vector<at::Tensor> layernorm_fwd(const at::Tensor& x, const at::Tensor& w,
                                      const at::Tensor& b, double eps) {
  check_cuda(x, "x");
  check_cuda(w, "weight");
  check_cuda(b, "bias");
  const int C = last_dim(x);
  TORCH_CHECK(w.dim() == 1 && w.size(0) == C && b.dim() == 1 && b.size(0) == C,
              "weight and bias must have shape (C,)");
  TORCH_CHECK(w.scalar_type() == x.scalar_type() && b.scalar_type() == x.scalar_type(),
              "x, weight and bias must have the same dtype");
  const int64_t rows = x.numel() / C;
  const c10::cuda::CUDAGuard guard(x.device());
  auto y = at::empty_like(x);
  auto mean = at::empty({rows}, x.options().dtype(at::kFloat));
  auto rstd = at::empty({rows}, x.options().dtype(at::kFloat));
  gptk::layernorm_fwd(x.data_ptr(), w.data_ptr(), b.data_ptr(), y.data_ptr(),
                      mean.data_ptr<float>(), rstd.data_ptr<float>(), rows, C,
                      static_cast<float>(eps), dtype_of(x), stream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {y, mean, rstd};
}

std::vector<at::Tensor> layernorm_bwd(const at::Tensor& dy, const at::Tensor& x,
                                      const at::Tensor& w, const at::Tensor& mean,
                                      const at::Tensor& rstd) {
  check_cuda(dy, "dy");
  check_cuda(x, "x");
  check_cuda(w, "weight");
  TORCH_CHECK(dy.sizes() == x.sizes() && dy.scalar_type() == x.scalar_type(),
              "dy and x must match in shape and dtype");
  const int C = last_dim(x);
  const int64_t rows = x.numel() / C;
  const c10::cuda::CUDAGuard guard(x.device());
  auto f32 = x.options().dtype(at::kFloat);
  auto dx = at::empty_like(x);
  auto dw = at::empty({C}, f32);
  auto db = at::empty({C}, f32);
  auto partial = at::empty({2 * gptk::colsum_partial_rows(rows), C}, f32);
  gptk::layernorm_bwd(dy.data_ptr(), x.data_ptr(), w.data_ptr(), mean.data_ptr<float>(),
                      rstd.data_ptr<float>(), dx.data_ptr(), dw.data_ptr<float>(),
                      db.data_ptr<float>(), partial.data_ptr<float>(), rows, C, dtype_of(x),
                      stream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {dx, dw, db};
}

std::vector<at::Tensor> cross_entropy_fwd(const at::Tensor& logits, const at::Tensor& targets) {
  check_cuda(logits, "logits");
  check_cuda(targets, "targets");
  TORCH_CHECK(logits.dim() == 2, "logits must be (rows, V)");
  TORCH_CHECK(targets.scalar_type() == at::kLong && targets.dim() == 1 &&
                  targets.size(0) == logits.size(0),
              "targets must be int64 of shape (rows,)");
  const int64_t rows = logits.size(0);
  TORCH_CHECK(rows > 0 && rows <= INT32_MAX, "bad number of rows");
  const int V = last_dim(logits);
  const c10::cuda::CUDAGuard guard(logits.device());
  auto f32 = logits.options().dtype(at::kFloat);
  auto lse = at::empty({rows}, f32);
  auto row_loss = at::empty({rows}, f32);
  auto loss = at::empty({}, f32);
  gptk::cross_entropy_fwd(logits.data_ptr(), targets.data_ptr<int64_t>(),
                          lse.data_ptr<float>(), row_loss.data_ptr<float>(),
                          loss.data_ptr<float>(), rows, V, dtype_of(logits), stream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {loss, lse};
}

at::Tensor cross_entropy_bwd(const at::Tensor& logits, const at::Tensor& targets,
                             const at::Tensor& lse, const at::Tensor& dloss) {
  check_cuda(logits, "logits");
  check_cuda(targets, "targets");
  check_cuda(lse, "lse");
  check_cuda(dloss, "dloss");
  TORCH_CHECK(dloss.numel() == 1 && dloss.scalar_type() == at::kFloat,
              "dloss must be one float32");
  const int64_t rows = logits.size(0);
  const int V = last_dim(logits);
  const c10::cuda::CUDAGuard guard(logits.device());
  auto dlogits = at::empty_like(logits);
  gptk::cross_entropy_bwd(logits.data_ptr(), targets.data_ptr<int64_t>(), lse.data_ptr<float>(),
                          dloss.data_ptr<float>(), dlogits.data_ptr(), rows, V,
                          dtype_of(logits), stream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return dlogits;
}

// ---- causal attention. q, k, v: (B, H, T, D) with one shared layout whose last stride is 1
// (the model passes strided views of one qkv projection); outputs are contiguous.
gptk::AttnShape attn_shape(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v) {
  for (const auto* t : {&q, &k, &v}) TORCH_CHECK(t->is_cuda(), "q, k, v must be CUDA tensors");
  TORCH_CHECK(q.dim() == 4, "q, k, v must be (B, H, T, D)");
  TORCH_CHECK(q.sizes() == k.sizes() && q.sizes() == v.sizes(), "q, k, v must have one shape");
  TORCH_CHECK(q.strides() == k.strides() && q.strides() == v.strides(),
              "q, k, v must have the same strides");
  TORCH_CHECK(q.scalar_type() == k.scalar_type() && q.scalar_type() == v.scalar_type(),
              "q, k, v must have the same dtype");
  TORCH_CHECK(q.stride(3) == 1, "q, k, v must have unit stride in the last dimension");
  const int64_t D = q.size(3);
  TORCH_CHECK(D == 32 || D == 64 || D == 128, "head size must be 32, 64 or 128");
  TORCH_CHECK(q.size(0) * q.size(1) * q.size(2) <= INT32_MAX, "too many rows");
  return {static_cast<int>(q.size(0)), static_cast<int>(q.size(1)), static_cast<int>(q.size(2)),
          static_cast<int>(D),         q.stride(0),                  q.stride(1),
          q.stride(2)};
}

std::vector<at::Tensor> attention_fwd(const at::Tensor& q, const at::Tensor& k,
                                      const at::Tensor& v) {
  const auto s = attn_shape(q, k, v);
  const c10::cuda::CUDAGuard guard(q.device());
  auto o = at::empty(q.sizes(), q.options().memory_format(at::MemoryFormat::Contiguous));
  auto lse = at::empty({q.size(0), q.size(1), q.size(2)}, q.options().dtype(at::kFloat));
  gptk::attention_fwd(q.data_ptr(), k.data_ptr(), v.data_ptr(), o.data_ptr(),
                      lse.data_ptr<float>(), s, dtype_of(q), stream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {o, lse};
}

// Returns dq, dk, dv, contiguous (B, H, T, D).
std::vector<at::Tensor> attention_bwd(const at::Tensor& q, const at::Tensor& k,
                                      const at::Tensor& v, const at::Tensor& o,
                                      const at::Tensor& dout, const at::Tensor& lse) {
  const auto s = attn_shape(q, k, v);
  check_cuda(o, "o");
  check_cuda(dout, "dout");
  check_cuda(lse, "lse");
  TORCH_CHECK(o.sizes() == q.sizes() && dout.sizes() == q.sizes(),
              "o and dout must have the shape of q");
  TORCH_CHECK(o.scalar_type() == q.scalar_type() && dout.scalar_type() == q.scalar_type(),
              "o and dout must have the dtype of q");
  TORCH_CHECK(lse.scalar_type() == at::kFloat && lse.numel() == q.numel() / q.size(3),
              "lse must be float32 (B, H, T)");
  const c10::cuda::CUDAGuard guard(q.device());
  auto opts = q.options().memory_format(at::MemoryFormat::Contiguous);
  auto dq = at::empty(q.sizes(), opts);
  auto dk = at::empty(q.sizes(), opts);
  auto dv = at::empty(q.sizes(), opts);
  auto delta = at::empty_like(lse);
  gptk::attention_bwd(q.data_ptr(), k.data_ptr(), v.data_ptr(), o.data_ptr(), dout.data_ptr(),
                      lse.data_ptr<float>(), delta.data_ptr<float>(), dq.data_ptr(),
                      dk.data_ptr(), dv.data_ptr(), s, dtype_of(q), stream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {dq, dk, dv};
}

// GEMM study: a (M, K) @ b (N, K)^T, bf16; algo 0 = smem, 1 = reg, 2 = tensor core
at::Tensor gemm(const at::Tensor& a, const at::Tensor& b, int64_t algo) {
  check_cuda(a, "a");
  check_cuda(b, "b");
  TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && a.size(1) == b.size(1),
              "a must be (M, K) and b (N, K)");
  TORCH_CHECK(a.scalar_type() == at::kBFloat16 && b.scalar_type() == at::kBFloat16,
              "a and b must be bfloat16");
  TORCH_CHECK(algo >= 0 && algo <= 2, "algo must be 0, 1 or 2");
  TORCH_CHECK(a.size(0) <= INT32_MAX && b.size(0) <= INT32_MAX && a.size(1) <= INT32_MAX,
              "matrix too large");
  const c10::cuda::CUDAGuard guard(a.device());
  auto c = at::empty({a.size(0), b.size(0)}, a.options());
  gptk::gemm_bf16(a.data_ptr(), b.data_ptr(), c.data_ptr(), static_cast<int>(a.size(0)),
                  static_cast<int>(b.size(0)), static_cast<int>(a.size(1)),
                  static_cast<gptk::GemmAlgo>(algo), stream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return c;
}

// `table` is a CUDA uint8 tensor holding n_tensors packed gptk::AdamWTensor entries, built by
// the caller once per parameter set (see gptk/ops/cuda_ops.py).
void adamw(const at::Tensor& table, int64_t n_tensors, int64_t total_chunks, double decay,
           double w1, double beta2, double w2, double bc2_sqrt, double eps, double step_size) {
  check_cuda(table, "table");
  TORCH_CHECK(table.numel() == n_tensors * static_cast<int64_t>(sizeof(gptk::AdamWTensor)),
              "table size does not match n_tensors");
  const c10::cuda::CUDAGuard guard(table.device());
  const gptk::AdamWCoeffs c{static_cast<float>(decay), static_cast<float>(w1),
                            static_cast<float>(beta2), static_cast<float>(w2),
                            static_cast<float>(bc2_sqrt), static_cast<float>(eps),
                            static_cast<float>(step_size)};
  gptk::adamw(reinterpret_cast<const gptk::AdamWTensor*>(table.data_ptr()),
              static_cast<int>(n_tensors), total_chunks, c, stream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gelu_fwd", &gelu_fwd);
  m.def("gelu_bwd", &gelu_bwd);
  m.def("bias_residual_fwd", &bias_residual_fwd);
  m.def("colsum", &colsum);
  m.def("layernorm_fwd", &layernorm_fwd);
  m.def("layernorm_bwd", &layernorm_bwd);
  m.def("cross_entropy_fwd", &cross_entropy_fwd);
  m.def("cross_entropy_bwd", &cross_entropy_bwd);
  m.def("attention_fwd", &attention_fwd);
  m.def("attention_bwd", &attention_bwd);
  m.def("gemm", &gemm);
  m.def("adamw", &adamw);
  m.attr("adamw_entry_bytes") = static_cast<int64_t>(sizeof(gptk::AdamWTensor));
  m.attr("adamw_chunk") = gptk::kAdamWChunk;
}
