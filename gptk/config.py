"""Model configuration and parameter / FLOP arithmetic (see docs/DESIGN.md sections 1 and 5.1)."""

from __future__ import annotations

from dataclasses import asdict, dataclass

GPT2_VOCAB = 50257
EOT_TOKEN = 50256


def pad_vocab(vocab: int, multiple: int = 64) -> int:
    return ((vocab + multiple - 1) // multiple) * multiple


@dataclass(frozen=True)
class GPTConfig:
    vocab_size: int = pad_vocab(GPT2_VOCAB)  # 50,304
    block_size: int = 1024
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    ln_eps: float = 1e-5
    init_std: float = 0.02

    def __post_init__(self) -> None:
        if self.n_embd % self.n_head:
            raise ValueError("n_embd must be divisible by n_head")

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head

    def to_dict(self) -> dict:
        return asdict(self)


def param_count(cfg: GPTConfig) -> int:
    """N = V·d + T·d + L·(12d² + 13d) + 2d (tied LM head adds no parameters)."""
    V, T, L, d = cfg.vocab_size, cfg.block_size, cfg.n_layer, cfg.n_embd
    return V * d + T * d + L * (12 * d * d + 13 * d) + 2 * d


def flops_per_token(cfg: GPTConfig, seq_len: int | None = None) -> int:
    """Training FLOPs per token, forward + backward: 6·N_matmul + 12·L·T·d.

    N_matmul excludes the position embedding (a lookup). The attention term counts the full
    T×T score and value products (the usual convention), not the causal half.
    """
    T = cfg.block_size if seq_len is None else seq_len
    n_matmul = param_count(cfg) - cfg.block_size * cfg.n_embd
    return 6 * n_matmul + 12 * cfg.n_layer * T * cfg.n_embd


def mfu(
    cfg: GPTConfig, tokens_per_s: float, peak_flops: float, seq_len: int | None = None
) -> float:
    return flops_per_token(cfg, seq_len) * tokens_per_s / peak_flops
