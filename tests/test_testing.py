"""The references and the pass rule are themselves checked before any kernel relies on them."""

import math

import torch
import torch.nn.functional as F

from gptk.testing import (
    check,
    ref_attention,
    ref_cross_entropy,
    ref_gelu,
    ref_layernorm,
)


def test_references_agree_with_pytorch_in_fp64():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(7, 33, generator=g, dtype=torch.float64) * 3
    w, b = torch.randn(33, dtype=torch.float64), torch.randn(33, dtype=torch.float64)
    assert torch.allclose(ref_gelu(x), F.gelu(x, approximate="tanh"), atol=1e-14)
    assert torch.allclose(
        ref_layernorm(x, w, b, 1e-5), F.layer_norm(x, (33,), w, b, 1e-5), atol=1e-12
    )
    t = torch.randint(0, 33, (7,), generator=g)
    assert torch.allclose(ref_cross_entropy(x, t), F.cross_entropy(x, t), atol=1e-13)
    q, k, v = (torch.randn(2, 3, 17, 8, generator=g, dtype=torch.float64) for _ in range(3))
    assert torch.allclose(
        ref_attention(q, k, v), F.scaled_dot_product_attention(q, k, v, is_causal=True), atol=1e-12
    )


def test_cross_entropy_reference_is_stable_for_large_logits():
    z = torch.tensor([[1e4, 0.0, -1e4]], dtype=torch.float64)
    assert torch.isfinite(ref_cross_entropy(z, torch.tensor([1])))


def test_pass_rule_accepts_pytorch_and_rejects_planted_errors():
    g = torch.Generator().manual_seed(1)
    x = torch.randn(64, 768, generator=g)
    w, b = torch.ones(768), torch.zeros(768)
    ref = ref_layernorm(x, w, b, 1e-5)
    for dtype in (torch.float32, torch.bfloat16):
        xd = x.to(dtype)
        ref_d = ref_layernorm(xd, w, b, 1e-5)
        y_torch = F.layer_norm(xd.float(), (768,), w, b, 1e-5).to(dtype)
        assert check(y_torch, y_torch, ref_d).ok  # PyTorch passes against itself
        bad = y_torch.clone()
        bad[3, 5] += 0.25  # one wrong element
        assert not check(bad, y_torch, ref_d).ok
        shifted = y_torch.roll(1, dims=-1)  # an indexing bug
        assert not check(shifted, y_torch, ref_d).ok
        nan = y_torch.clone()
        nan[0, 0] = float("nan")
        assert not check(nan, y_torch, ref_d).ok
    assert ref.shape == x.shape


def test_pass_rule_rounding_term():
    ref = torch.linspace(-2, 2, 1001, dtype=torch.float64) * math.pi
    rounded = ref.float()
    assert check(rounded, rounded, ref).ok  # the correctly rounded answer always passes
    exact = torch.tensor([0.5, -1.0, 2.0], dtype=torch.float64)
    # PyTorch exact and the answer representable: the kernel must be exact as well
    assert check(exact.float(), exact.float(), exact).ok
    assert not check(torch.nextafter(exact.float(), torch.zeros(3)), exact.float(), exact).ok
    assert not check(rounded + 1e-4, rounded, ref).ok
