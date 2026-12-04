"""Test the kernel tests: plug buggy implementations in as the `cuda` backend and check that
the harness in test_kernels.py rejects every one of them (docs/DESIGN.md section 4.4).

Each bug is the kind a real kernel could have. Some bugs change the output by less than
PyTorch's own bf16 error, so no fair bf16 tolerance can see them; they are listed with the
dtype in which they are expected to be missed, and every one must still be caught in fp32.
That is why every kernel is also tested in fp32.
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

import tests.test_kernels as tk
from gptk import ops
from gptk.testing import (
    ref_attention,
    ref_bias_residual,
    ref_cross_entropy,
    ref_gelu,
    ref_layernorm,
)


def gelu_erf(x):  # the exact (erf) GELU instead of the tanh approximation
    return F.gelu(x)


def gelu_wrong_constant(x):
    return 0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.04 * x**3)))


def ln_unbiased_var(x, w, b, eps):
    mean = x.float().mean(-1, keepdim=True)
    var = x.float().var(-1, keepdim=True, unbiased=True)
    return ((x.float() - mean) / torch.sqrt(var + eps) * w.float() + b.float()).to(x.dtype)


def ln_one_pass_var(x, w, b, eps):  # E[x^2] - E[x]^2 in fp32: cancels badly for large means
    xf = x.float()
    mean = xf.mean(-1, keepdim=True)
    var = (xf * xf).mean(-1, keepdim=True) - mean * mean
    return ((xf - mean) * torch.rsqrt(var.clamp_min(0) + eps) * w.float() + b.float()).to(x.dtype)


def ln_eps_outside_sqrt(x, w, b, eps):
    xf = x.float()
    mean = xf.mean(-1, keepdim=True)
    var = ((xf - mean) ** 2).mean(-1, keepdim=True)
    return ((xf - mean) / (torch.sqrt(var) + eps) * w.float() + b.float()).to(x.dtype)


class _NoBiasGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y, bias, residual):
        return residual + (y + bias)

    @staticmethod
    def backward(ctx, g):
        return g, None if False else torch.zeros_like(g.sum(tuple(range(g.dim() - 1)))), g


def br_missing_dbias(y, bias, residual):
    return _NoBiasGrad.apply(y, bias, residual)


def ce_no_max_subtraction(logits, targets):
    z = logits.float()
    lse = torch.log(torch.exp(z).sum(-1))
    return (lse - z.gather(-1, targets[:, None]).squeeze(-1)).mean()


def ce_sum_not_mean(logits, targets):
    return F.cross_entropy(logits.float(), targets, reduction="sum")


def attn_mask_off_by_one(q, k, v):  # each position also sees the next one
    T = q.shape[-2]
    mask = torch.ones(T, T, dtype=torch.bool, device=q.device).tril(diagonal=1)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)


def attn_wrong_scale(q, k, v):  # 1/d instead of 1/sqrt(d)
    return F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=1.0 / q.shape[-1])


def attn_no_mask(q, k, v):
    return F.scaled_dot_product_attention(q, k, v)


# op, bug, reference, input builder, dtypes in which the bug is NOT expected to be visible
BUGS = {
    "gelu_erf": ("gelu", gelu_erf, ref_gelu, {torch.bfloat16}),
    "gelu_wrong_constant": ("gelu", gelu_wrong_constant, ref_gelu, {torch.bfloat16}),
    "ln_unbiased_var": ("layernorm", ln_unbiased_var, ref_layernorm, {torch.bfloat16}),
    "ln_one_pass_var": ("layernorm", ln_one_pass_var, ref_layernorm, set()),
    "ln_eps_outside_sqrt": ("layernorm", ln_eps_outside_sqrt, ref_layernorm, {torch.bfloat16}),
    "br_missing_dbias": ("bias_residual", br_missing_dbias, ref_bias_residual, set()),
    "ce_no_max_subtraction": ("cross_entropy", ce_no_max_subtraction, ref_cross_entropy, set()),
    "ce_sum_not_mean": ("cross_entropy", ce_sum_not_mean, ref_cross_entropy, set()),
    "attn_mask_off_by_one": ("attention", attn_mask_off_by_one, ref_attention, set()),
    "attn_wrong_scale": ("attention", attn_wrong_scale, ref_attention, set()),
    "attn_no_mask": ("attention", attn_no_mask, ref_attention, set()),
}


def _cases(op: str, dtype: torch.dtype):
    """The same inputs test_kernels.py uses, at a few representative shapes."""
    if op == "gelu":
        for shape in [(4, 769), (64, 3072)]:
            yield [tk.randn(*shape, dtype=dtype, seed=1, scale=3.0)], tk.randn(
                *shape, dtype=dtype, seed=2), ()  # fmt: skip
    elif op == "layernorm":
        for scale, offset in [(1.0, 0.0), (1.0, 1e3), (1e4, 0.0)]:
            inputs, g = tk._ln_inputs((6, 768), dtype, scale=scale, offset=offset)
            yield inputs, g, (1e-5,)
    elif op == "bias_residual":
        s = (127, 769)
        y, b = tk.randn(*s, dtype=dtype, seed=1), tk.randn(769, dtype=dtype, seed=2)
        r, g = tk.randn(*s, dtype=dtype, seed=3), tk.randn(*s, dtype=dtype, seed=4)
        yield [y, b, r], g, ()
    elif op == "cross_entropy":
        g = torch.tensor(1.0, device=tk.DEVICE)
        yield tk._ce_inputs((127, 50304), dtype), g, ()
        yield tk._ce_inputs((9, 50304), dtype, scale=1e4), g, ()
    elif op == "attention":
        for bhtd in [(2, 3, 17, 64), (2, 2, 127, 64)]:
            qkv = [tk.randn(*bhtd, dtype=dtype, seed=s) for s in (1, 2, 3)]
            yield qkv, tk.randn(*bhtd, dtype=dtype, seed=4), ()


def _caught(op, bug, ref, dtype) -> bool:
    for inputs, g, extra in _cases(op, dtype):
        try:
            tk.assert_matches(op, "cuda", ref, inputs, g, extra)
        except AssertionError:
            return True
    return False


@pytest.fixture
def plant(monkeypatch):
    def _plant(op, fn):
        monkeypatch.setitem(ops._registry, (op, "cuda"), fn)

    return _plant


@pytest.mark.parametrize("dtype", tk.DTYPES, ids=tk.DTYPE_IDS)
@pytest.mark.parametrize("name", list(BUGS))
def test_planted_bug_is_caught(plant, name, dtype):
    op, bug, ref, blind = BUGS[name]
    plant(op, bug)
    caught = _caught(op, bug, ref, dtype)
    if dtype in blind:
        assert not caught, (
            f"{name} is now caught in {dtype}; update its expected-blind dtypes in BUGS"
        )
    else:
        assert caught, f"planted bug {name} was NOT caught in {dtype}"


# ---------------------------------------------------------------- controls
# Correct implementations written differently from PyTorch (other formulas, summation orders
# and fp32 internals, as a kernel would have). The harness must accept them, or it is too
# strict for real kernels.


def gelu_fp32_formula(x):
    xf = x.float()
    inner = 0.7978845608028654 * (xf + 0.044715 * xf * xf * xf)
    return (0.5 * xf * (1.0 + torch.tanh(inner))).to(x.dtype)


def ln_fp32_chunked(x, w, b, eps):
    """Two-pass LayerNorm with fp32 partial sums over chunks of 32 (like a warp reduction)."""
    xf = x.float()
    n = xf.shape[-1]
    pad = (-n) % 32
    xp = F.pad(xf, (0, pad))
    mean = xp.view(*xp.shape[:-1], -1, 32).sum(-1).sum(-1, keepdim=True) / n
    d = F.pad(xf - mean, (0, pad))
    var = (d * d).view(*d.shape[:-1], -1, 32).sum(-1).sum(-1, keepdim=True) / n
    return ((xf - mean) * torch.rsqrt(var + eps) * w.float() + b.float()).to(x.dtype)


def br_other_order(y, bias, residual):
    out = torch.result_type(residual, y)
    return ((residual.float() + y.float()) + bias.float()).to(torch.promote_types(out, bias.dtype))


def ce_fp32_logsumexp(logits, targets):
    z = logits.float()
    return (torch.logsumexp(z, -1) - z.gather(-1, targets[:, None]).squeeze(-1)).mean()


def attn_fp32_explicit(q, k, v):
    """Materialized fp32 softmax: what a naive kernel computes before tiling."""
    qf, kf, vf = q.float(), k.float(), v.float()
    T = q.shape[-2]
    s = qf @ kf.transpose(-1, -2) / math.sqrt(q.shape[-1])
    s = s.masked_fill(~torch.ones(T, T, dtype=torch.bool, device=q.device).tril(), -math.inf)
    return (torch.softmax(s, -1) @ vf).to(q.dtype)


CONTROLS = {
    "gelu_fp32_formula": ("gelu", gelu_fp32_formula, ref_gelu),
    "ln_fp32_chunked": ("layernorm", ln_fp32_chunked, ref_layernorm),
    "br_other_order": ("bias_residual", br_other_order, ref_bias_residual),
    "ce_fp32_logsumexp": ("cross_entropy", ce_fp32_logsumexp, ref_cross_entropy),
    "attn_fp32_explicit": ("attention", attn_fp32_explicit, ref_attention),
}


@pytest.mark.parametrize("dtype", tk.DTYPES, ids=tk.DTYPE_IDS)
@pytest.mark.parametrize("name", list(CONTROLS))
def test_correct_alternative_implementation_passes(plant, name, dtype):
    op, fn, ref = CONTROLS[name]
    plant(op, fn)
    for inputs, g, extra in _cases(op, dtype):
        tk.assert_matches(op, "cuda", ref, inputs, g, extra)
