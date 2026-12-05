"""GEMM study kernels (gptk/gemm.py) against cuBLAS and an fp64 reference, with the same pass
rule as the model's kernels (docs/DESIGN.md 4.2). Skipped where CUDA or Triton cannot load."""

from __future__ import annotations

import pytest
import torch

from gptk.gemm import IMPLS, gemm
from gptk.testing import check

GPU = torch.cuda.is_available()
SHAPES = [(1, 1, 1), (17, 33, 65), (130, 257, 40), (128, 128, 128), (64, 96, 7), (3, 4, 0),
          (0, 5, 3), (200, 136, 1000)]  # fmt: skip
if GPU:
    # the model's GEMMs at micro-batch 16 (M = 16 x 1024): qkv, MLP down; LM head (fewer rows)
    SHAPES += [(16384, 2304, 768), (16384, 768, 3072), (4096, 50304, 768)]


def _impl(impl: str):
    if not GPU:
        pytest.skip("needs a CUDA GPU")
    try:
        if impl.startswith("cuda"):
            import gptk.ops.cuda_ops  # noqa: F401
        elif impl == "triton":
            import triton  # noqa: F401
    except ImportError as e:
        pytest.skip(str(e))
    return impl


@pytest.mark.parametrize("mnk", SHAPES, ids=str)
@pytest.mark.parametrize("impl", [i for i in IMPLS if i != "torch"])
def test_gemm(impl, mnk):
    impl = _impl(impl)
    M, N, K = mnk
    g = torch.Generator(device="cuda").manual_seed(0)
    a = torch.randn(M, K, generator=g, device="cuda").to(torch.bfloat16)
    b = torch.randn(N, K, generator=g, device="cuda").to(torch.bfloat16)
    y = gemm(a, b, impl)
    assert y.dtype == torch.bfloat16 and y.shape == (M, N)
    v = check(y, gemm(a, b, "torch"), a.double() @ b.double().T)
    assert v.ok, str(v)


@pytest.mark.parametrize("impl", ["cuda_tc", "triton"])
def test_gemm_strided_input(impl):
    """A transposed view must be handled (copied by the CUDA path, strided in Triton)."""
    impl = _impl(impl)
    g = torch.Generator(device="cuda").manual_seed(1)
    a = torch.randn(96, 72, generator=g, device="cuda").to(torch.bfloat16).T  # (72, 96) view
    b = torch.randn(40, 96, generator=g, device="cuda").to(torch.bfloat16)
    v = check(gemm(a, b, impl), a @ b.T, a.double() @ b.double().T)
    assert v.ok, str(v)
