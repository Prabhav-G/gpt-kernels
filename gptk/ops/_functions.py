"""Autograd wrappers shared by the `cuda` and `triton` backends.

A backend supplies raw kernels with the same calling convention (the `Kernels` protocol
below); `register_backend` wraps them in `torch.autograd.Function`s and registers the ops. Both
backends therefore go through identical autograd code, and differ only in their kernels.

Dtypes at every op boundary match the `torch` backend (docs/DESIGN.md section 3): outputs and
gradients have the dtypes PyTorch would give them, and reductions are accumulated in fp32.
"""

from __future__ import annotations

from typing import Protocol

import torch

from gptk.ops import register


class Kernels(Protocol):
    def gelu_fwd(self, x: torch.Tensor) -> torch.Tensor: ...
    def gelu_bwd(self, x: torch.Tensor, dy: torch.Tensor) -> torch.Tensor: ...
    def bias_residual_fwd(
        self, y: torch.Tensor, b: torch.Tensor, r: torch.Tensor
    ) -> torch.Tensor: ...
    def colsum(self, g: torch.Tensor) -> torch.Tensor: ...  # fp32 sums over all but last dim
    def layernorm_fwd(
        self, x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, eps: float
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ...  # y, mean, rstd (fp32)
    def layernorm_bwd(
        self, dy, x, w, mean, rstd
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ...  # dx, dw (fp32), db (fp32)
    def cross_entropy_fwd(
        self, logits: torch.Tensor, targets: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]: ...  # mean loss (fp32 scalar), lse (fp32)
    def cross_entropy_bwd(self, logits, targets, lse, dloss) -> torch.Tensor: ...
    def attention_fwd(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]: ...  # o (contiguous), lse (fp32, B x H x T)
    def attention_bwd(
        self, q, k, v, o, dout, lse
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ...  # dq, dk, dv (contiguous)
    def adamw(
        self, params, grads, exp_avgs, exp_avg_sqs, step, lr, beta1, beta2, eps, weight_decay
    ) -> None: ...  # fmt: skip


def register_backend(backend: str, K: Kernels) -> None:
    class Gelu(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            x = x.contiguous()
            ctx.save_for_backward(x)
            return K.gelu_fwd(x)

        @staticmethod
        def backward(ctx, dy):
            (x,) = ctx.saved_tensors
            return K.gelu_bwd(x, dy.to(x.dtype).contiguous())

    class BiasResidual(torch.autograd.Function):
        @staticmethod
        def forward(ctx, y, bias, residual):
            ctx.dtypes = (y.dtype, bias.dtype, residual.dtype)
            return K.bias_residual_fwd(y.contiguous(), bias.contiguous(), residual.contiguous())

        @staticmethod
        def backward(ctx, dout):
            ty, tb, tr = ctx.dtypes
            g = dout.contiguous()
            # d/dy and d/dresidual are the output gradient itself; d/dbias sums it over rows
            return g.to(ty), K.colsum(g).to(tb), g.to(tr)

    class LayerNorm(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, weight, bias, eps):
            x = x.contiguous()
            y, mean, rstd = K.layernorm_fwd(x, weight.contiguous(), bias.contiguous(), eps)
            ctx.save_for_backward(x, weight, mean, rstd)
            ctx.bias_dtype = bias.dtype
            return y

        @staticmethod
        def backward(ctx, dy):
            x, w, mean, rstd = ctx.saved_tensors
            dx, dw, db = K.layernorm_bwd(dy.to(x.dtype).contiguous(), x, w.contiguous(),
                                         mean, rstd)  # fmt: skip
            return dx, dw.to(w.dtype), db.to(ctx.bias_dtype), None

    class CrossEntropy(torch.autograd.Function):
        @staticmethod
        def forward(ctx, logits, targets):
            shape = logits.shape
            lg = logits.reshape(-1, shape[-1]).contiguous()
            tg = targets.reshape(-1).contiguous()
            loss, lse = K.cross_entropy_fwd(lg, tg)
            ctx.save_for_backward(lg, tg, lse)
            ctx.shape = shape
            return loss

        @staticmethod
        def backward(ctx, dloss):
            lg, tg, lse = ctx.saved_tensors
            d = K.cross_entropy_bwd(lg, tg, lse, dloss.float().reshape(1).contiguous())
            return d.view(ctx.shape), None

    class Attention(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q, k, v):
            # The kernels read q, k, v in place when they share one layout with unit stride in
            # the last dimension (the model's views of one qkv projection); otherwise copy.
            same = q.stride() == k.stride() == v.stride() and q.stride(-1) == 1
            if not same:
                q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
            o, lse = K.attention_fwd(q, k, v)
            ctx.save_for_backward(q, k, v, o, lse)
            return o

        @staticmethod
        def backward(ctx, dout):
            q, k, v, o, lse = ctx.saved_tensors
            return K.attention_bwd(q, k, v, o, dout.to(o.dtype).contiguous(), lse)

    @register("gelu", backend)
    def gelu(x: torch.Tensor) -> torch.Tensor:
        return Gelu.apply(x)

    @register("bias_residual", backend)
    def bias_residual(y, bias, residual):
        return BiasResidual.apply(y, bias, residual)

    @register("layernorm", backend)
    def layernorm(x, weight, bias, eps):
        return LayerNorm.apply(x, weight, bias, eps)

    @register("cross_entropy", backend)
    def cross_entropy(logits, targets):
        return CrossEntropy.apply(logits, targets)

    @register("attention", backend)
    def attention(q, k, v):
        return Attention.apply(q, k, v)

    @register("adamw", backend)
    @torch.no_grad()
    def adamw(params, grads, exp_avgs, exp_avg_sqs, step, lr, beta1, beta2, eps, weight_decay):
        for t in (*params, *grads, *exp_avgs, *exp_avg_sqs):
            if t.dtype != torch.float32 or not t.is_contiguous():
                raise ValueError("fused AdamW needs contiguous fp32 tensors")
        K.adamw(params, grads, exp_avgs, exp_avg_sqs, step, lr, beta1, beta2, eps, weight_decay)
