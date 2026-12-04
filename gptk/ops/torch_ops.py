"""The `torch` backend: plain PyTorch. This is the reference model and the speed baseline."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from gptk.ops import register


@register("gelu", "torch")
def gelu(x: torch.Tensor) -> torch.Tensor:
    return F.gelu(x, approximate="tanh")


@register("bias_residual", "torch")
def bias_residual(y: torch.Tensor, bias: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    return residual + (y + bias)


@register("layernorm", "torch")
def layernorm(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float
) -> torch.Tensor:
    return F.layer_norm(x, (x.shape[-1],), weight, bias, eps)


@register("cross_entropy", "torch")
def cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Mean cross-entropy over all positions. logits: (..., V), targets: (...)."""
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), targets.reshape(-1))


@register("attention", "torch")
def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Causal attention. q, k, v: (B, H, T, head_dim)."""
    return F.scaled_dot_product_attention(q, k, v, is_causal=True)
