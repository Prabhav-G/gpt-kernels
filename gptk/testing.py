"""Test infrastructure shared by the model tests, the kernel tests and the benchmarks.

* fp64 reference implementations written from the formulas, independent of the `torch`
  backend (they never call F.layer_norm, F.gelu, F.cross_entropy or SDPA), so a bug shared by
  the backend and a kernel cannot hide.
* The pass rule of docs/DESIGN.md section 4.2.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

# ---------------------------------------------------------------- fp64 references


def ref_gelu(x: torch.Tensor) -> torch.Tensor:
    x = x.double()
    return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x**3)))


def ref_layernorm(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, eps: float) -> torch.Tensor:
    x = x.double()
    mean = x.sum(-1, keepdim=True) / x.shape[-1]
    var = ((x - mean) ** 2).sum(-1, keepdim=True) / x.shape[-1]  # biased, as in LayerNorm
    return (x - mean) / torch.sqrt(var + eps) * w.double() + b.double()


def ref_bias_residual(y: torch.Tensor, bias: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    return residual.double() + y.double() + bias.double()


def ref_cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    z = logits.double().reshape(-1, logits.shape[-1])
    t = targets.reshape(-1)
    m = z.max(-1, keepdim=True).values
    lse = m.squeeze(-1) + torch.log(torch.exp(z - m).sum(-1))
    return (lse - z.gather(1, t[:, None]).squeeze(1)).mean()


def ref_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Causal attention as an explicit masked softmax. q, k, v: (B, H, T, D)."""
    q, k, v = q.double(), k.double(), v.double()
    T = q.shape[-2]
    s = (q @ k.transpose(-1, -2)) / math.sqrt(q.shape[-1])
    mask = torch.ones(T, T, dtype=torch.bool, device=q.device).tril()
    s = s.masked_fill(~mask, float("-inf"))
    s = s - s.max(-1, keepdim=True).values
    p = torch.exp(s)
    p = p / p.sum(-1, keepdim=True)
    return p @ v


def ref_adamw(
    p: torch.Tensor, g: torch.Tensor, m: torch.Tensor, v: torch.Tensor, step: int,
    lr: float, beta1: float, beta2: float, eps: float, weight_decay: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # fmt: skip
    """One AdamW step in fp64 from the published update rule (decoupled weight decay)."""
    p, g, m, v = p.double(), g.double(), m.double(), v.double()
    m = beta1 * m + (1 - beta1) * g
    v = beta2 * v + (1 - beta2) * g * g
    m_hat = m / (1 - beta1**step)
    v_hat = v / (1 - beta2**step)
    p = p * (1 - lr * weight_decay) - lr * m_hat / (torch.sqrt(v_hat) + eps)
    return p, m, v


# ---------------------------------------------------------------- pass rule (DESIGN.md 4.2)


@dataclass
class ErrorReport:
    max_err: float
    rel_l2: float | None


def error(y: torch.Tensor, ref: torch.Tensor) -> ErrorReport:
    d = y.double() - ref.double()
    rn = ref.double().norm().item()
    return ErrorReport(
        d.abs().max().item() if d.numel() else 0.0, d.norm().item() / rn if rn > 0 else None
    )


@dataclass
class Verdict:
    ok: bool
    kernel: ErrorReport
    torch_: ErrorReport
    bound_max: float
    bound_rel: float | None

    def __str__(self) -> str:
        return (
            f"{'PASS' if self.ok else 'FAIL'}: max_err {self.kernel.max_err:.3e} "
            f"(bound {self.bound_max:.3e}, torch {self.torch_.max_err:.3e}); rel_l2 "
            f"{self.kernel.rel_l2} (bound {self.bound_rel}, torch {self.torch_.rel_l2})"
        )


def check(
    y_kernel: torch.Tensor,
    y_torch: torch.Tensor,
    ref: torch.Tensor,
    dtype: torch.dtype | None = None,
    factor: float = 4.0,
) -> Verdict:
    """err(kernel) <= factor * err(torch) + err(ref rounded to D), for max_err and rel_l2.

    The second term is the error of the correctly rounded answer in the output dtype D: the
    least any implementation can achieve. It lets a kernel differ from an exact PyTorch result
    by output rounding alone, and adds no hand-picked constant (DESIGN.md 4.2).
    """
    if y_kernel.shape != ref.shape or y_torch.shape != ref.shape:
        raise ValueError(f"shape mismatch {y_kernel.shape} {y_torch.shape} {ref.shape}")
    dtype = dtype or y_kernel.dtype
    ek, et = error(y_kernel, ref), error(y_torch, ref)
    er = error(ref.to(dtype), ref)
    bound_max = factor * et.max_err + er.max_err
    ok = math.isfinite(ek.max_err) and ek.max_err <= bound_max
    bound_rel = None
    if ek.rel_l2 is not None and et.rel_l2 is not None:
        bound_rel = factor * et.rel_l2 + (er.rel_l2 or 0.0)
        ok = ok and math.isfinite(ek.rel_l2) and ek.rel_l2 <= bound_rel
    return Verdict(ok, ek, et, bound_max, bound_rel)
