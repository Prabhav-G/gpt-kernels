"""GEMM study (docs/DESIGN.md section 2): C = A @ B^T for bf16 A (M, K) and B (N, K) with fp32
accumulation and a bf16 result, the layout of `F.linear`.

Implementations, compared with cuBLAS (`torch`) by tests/test_gemm.py and bench/gemm.py:

* ``torch``: ``a @ b.T`` (cuBLAS).
* ``cuda_smem``, ``cuda_reg``, ``cuda_tc``: the three steps in csrc/gemm.cu (shared-memory
  tiling, register blocking, tensor-core ``mma.sync``).
* ``triton``: a ``tl.dot`` GEMM, autotuned over tile sizes, pipeline depth and warps.

The model does not use these: it keeps cuBLAS unless one is faster at its shapes.
"""

from __future__ import annotations

import os

import torch

# Same floating-point contraction setting as the model's Triton kernels (gptk/ops/triton_ops.py),
# set before Triton reads it.
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

IMPLS = ("torch", "cuda_smem", "cuda_reg", "cuda_tc", "triton")
_CUDA_ALGO = {"cuda_smem": 0, "cuda_reg": 1, "cuda_tc": 2}


def gemm(a: torch.Tensor, b: torch.Tensor, impl: str) -> torch.Tensor:
    if impl == "torch":
        return a @ b.T
    if impl in _CUDA_ALGO:
        from gptk.ops.cuda_ops import _ext

        return _ext.gemm(a.contiguous(), b.contiguous(), _CUDA_ALGO[impl])
    if impl == "triton":
        return _triton_gemm(a, b)
    raise ValueError(f"unknown GEMM implementation {impl!r}; expected one of {IMPLS}")


_triton_kernel = None


def _build_triton_kernel():
    import triton
    import triton.language as tl

    configs = [
        triton.Config({"BM": bm, "BN": bn, "BK": bk, "GROUP": 8}, num_stages=s, num_warps=w)
        for bm, bn, bk, s, w in [
            (128, 128, 32, 4, 4),
            (128, 128, 64, 3, 8),
            (128, 256, 32, 3, 8),
            (256, 128, 32, 3, 8),
            (128, 64, 32, 4, 4),
            (64, 128, 32, 4, 4),
            (64, 64, 32, 5, 4),
        ]
    ]

    @triton.autotune(configs=configs, key=["M", "N", "K"])
    @triton.jit
    def kernel(a_ptr, b_ptr, c_ptr, M, N, K, sam, sak, sbn, sbk, scm, scn, BM: tl.constexpr,
               BN: tl.constexpr, BK: tl.constexpr, GROUP: tl.constexpr):  # fmt: skip
        # grouped ordering of the output tiles, so neighbouring programs share A rows in L2
        pid = tl.program_id(0)
        n_m, n_n = tl.cdiv(M, BM), tl.cdiv(N, BN)
        per_group = GROUP * n_n
        first_m = (pid // per_group) * GROUP
        group_m = tl.minimum(n_m - first_m, GROUP)
        pid_m = first_m + (pid % per_group) % group_m
        pid_n = (pid % per_group) // group_m
        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_n = pid_n * BN + tl.arange(0, BN)
        offs_k = tl.arange(0, BK)
        a_p = a_ptr + offs_m[:, None].to(tl.int64) * sam + offs_k[None, :] * sak
        b_p = b_ptr + offs_n[None, :].to(tl.int64) * sbn + offs_k[:, None] * sbk  # (BK, BN)
        acc = tl.zeros([BM, BN], tl.float32)
        for k0 in range(0, K, BK):
            k_ok = offs_k + k0 < K
            a = tl.load(a_p, mask=(offs_m[:, None] < M) & k_ok[None, :], other=0.0)
            b = tl.load(b_p, mask=k_ok[:, None] & (offs_n[None, :] < N), other=0.0)
            acc = tl.dot(a, b, acc)
            a_p += BK * sak
            b_p += BK * sbk
        c_p = c_ptr + offs_m[:, None].to(tl.int64) * scm + offs_n[None, :] * scn
        mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        tl.store(c_p, acc.to(c_ptr.dtype.element_ty), mask=mask)

    return kernel


def _triton_gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    import triton

    global _triton_kernel
    if _triton_kernel is None:
        _triton_kernel = _build_triton_kernel()
    if a.dim() != 2 or b.dim() != 2 or a.shape[1] != b.shape[1]:
        raise ValueError("a must be (M, K) and b (N, K)")
    if a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16:
        raise ValueError("a and b must be bfloat16")
    M, K = a.shape
    N = b.shape[0]
    c = torch.empty((M, N), device=a.device, dtype=a.dtype)
    if c.numel() == 0:
        return c

    def grid(meta):
        return (triton.cdiv(M, meta["BM"]) * triton.cdiv(N, meta["BN"]),)

    _triton_kernel[grid](a, b, c, M, N, K, *a.stride(), *b.stride(), *c.stride())
    return c
