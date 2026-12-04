"""GPT-2-small-shaped decoder (docs/DESIGN.md section 1).

Written plainly on purpose: it is the reference every kernel backend is checked against. Every
op that has a custom kernel goes through the op registry, so a backend can be swapped one op at
a time; the GEMMs are ordinary `F.linear` calls (cuBLAS on GPU) in every backend.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

from gptk import ops
from gptk.config import GPTConfig


class _Ops:
    """The op functions one model instance uses, resolved once from an ops spec."""

    def __init__(self, spec: str | Mapping[str, str] | None):
        self.backends = ops.parse_ops(spec)
        self.gelu = ops.get("gelu", self.backends["gelu"])
        self.bias_residual = ops.get("bias_residual", self.backends["bias_residual"])
        self.layernorm = ops.get("layernorm", self.backends["layernorm"])
        self.cross_entropy = ops.get("cross_entropy", self.backends["cross_entropy"])
        self.attention = ops.get("attention", self.backends["attention"])


class LayerNorm(nn.Module):
    def __init__(self, d: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.bias = nn.Parameter(torch.zeros(d))
        self.eps = eps

    def forward(self, x: torch.Tensor, o: _Ops) -> torch.Tensor:
        return o.layernorm(x, self.weight, self.bias, self.eps)


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        d = cfg.n_embd
        self.n_head = cfg.n_head
        self.ln1 = LayerNorm(d, cfg.ln_eps)
        self.qkv = nn.Linear(d, 3 * d)
        self.attn_proj = nn.Linear(d, d)  # bias applied by bias_residual
        self.ln2 = LayerNorm(d, cfg.ln_eps)
        self.fc = nn.Linear(d, 4 * d)
        self.mlp_proj = nn.Linear(4 * d, d)  # bias applied by bias_residual

    def forward(self, x: torch.Tensor, o: _Ops) -> torch.Tensor:
        B, T, d = x.shape
        h = self.ln1(x, o)
        q, k, v = self.qkv(h).split(d, dim=-1)
        q, k, v = (t.view(B, T, self.n_head, d // self.n_head).transpose(1, 2) for t in (q, k, v))
        y = o.attention(q, k, v).transpose(1, 2).reshape(B, T, d)
        x = o.bias_residual(F.linear(y, self.attn_proj.weight), self.attn_proj.bias, x)

        h = o.gelu(self.fc(self.ln2(x, o)))
        x = o.bias_residual(F.linear(h, self.mlp_proj.weight), self.mlp_proj.bias, x)
        return x


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig, ops_spec: str | Mapping[str, str] | None = None):
        super().__init__()
        self.cfg = cfg
        self.ops = _Ops(ops_spec)
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.wpe = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = LayerNorm(cfg.n_embd, cfg.ln_eps)
        self.reset_parameters()

    def set_ops(self, ops_spec: str | Mapping[str, str] | None) -> None:
        self.ops = _Ops(ops_spec)

    @torch.no_grad()
    def reset_parameters(self) -> None:
        std = self.cfg.init_std
        resid_std = std / math.sqrt(2 * self.cfg.n_layer)
        for name, p in self.named_parameters():
            if name.endswith(("attn_proj.weight", "mlp_proj.weight")):
                nn.init.normal_(p, 0.0, resid_std)
            elif name.startswith(("wte", "wpe")) or name.endswith(("qkv.weight", "fc.weight")):
                nn.init.normal_(p, 0.0, std)
            elif "ln" in name and name.endswith("weight"):
                nn.init.ones_(p)
            elif name.endswith("bias"):
                nn.init.zeros_(p)
            else:
                raise RuntimeError(f"no init rule for parameter {name}")

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """idx: (B, T) token ids. Returns (logits (B, T, V), mean loss or None)."""
        _, T = idx.shape
        if T > self.cfg.block_size:
            raise ValueError(f"sequence length {T} > block size {self.cfg.block_size}")
        pos = torch.arange(T, device=idx.device)
        x = self.wte(idx) + self.wpe(pos)
        for block in self.blocks:
            x = block(x, self.ops)
        x = self.ln_f(x, self.ops)
        logits = F.linear(x, self.wte.weight)  # tied LM head
        loss = None if targets is None else self.ops.cross_entropy(logits, targets)
        return logits, loss

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def param_groups(self, weight_decay: float) -> list[dict]:
        """Weight decay on parameters with >= 2 dims only (DESIGN.md section 6)."""
        decay = [p for p in self.parameters() if p.dim() >= 2]
        no_decay = [p for p in self.parameters() if p.dim() < 2]
        return [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        generator: torch.Generator | None = None,
        vocab_limit: int | None = None,
    ) -> torch.Tensor:
        """Sample continuations (no KV cache; for fixed-prompt samples only)."""
        for _ in range(max_new_tokens):
            ctx = idx[:, -self.cfg.block_size :]
            logits, _ = self(ctx)
            logits = logits[:, -1, :].float()
            if vocab_limit is not None:
                logits[:, vocab_limit:] = float("-inf")
            if temperature == 0.0:
                nxt = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None:
                    kth = torch.topk(logits, top_k, dim=-1).values[:, -1:]
                    logits = logits.masked_fill(logits < kth, float("-inf"))
                probs = torch.softmax(logits, dim=-1)
                nxt = torch.multinomial(probs, 1, generator=generator)
            idx = torch.cat([idx, nxt], dim=1)
        return idx
