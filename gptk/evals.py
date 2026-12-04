"""Downstream evaluation: multiple choice by completion log-likelihood, and last-word
prediction (LAMBADA). Task data and prompts are in gptk/eval_data.py; the metrics are fixed in
docs/DESIGN.md section 8.

Multiple choice:

For each item the model reads `context + ending_j` for every candidate ending and scores the
ending tokens only. Two accuracies are reported:

* `acc`: the ending with the highest total log-likelihood;
* `acc_norm`: the ending with the highest mean log-likelihood per ending token.

The softmax is restricted to the real vocabulary (`vocab_limit`), so padded logit columns
never take probability mass.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

import torch

from gptk.config import GPT2_VOCAB


@dataclass
class MCItem:
    context: str
    endings: list[str]
    label: int


@dataclass
class MCResult:
    n: int
    acc: float
    acc_norm: float
    acc_ci95: tuple[float, float]
    acc_norm_ci95: tuple[float, float]
    chance: float
    correct: list[bool]  # per item, acc
    correct_norm: list[bool]  # per item, acc_norm


def wilson_interval(successes: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """95% Wilson score interval for a binomial proportion."""
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (centre - half, centre + half)


def encode_item(enc, item: MCItem) -> tuple[list[int], list[list[int]]]:
    """Context tokens and per-ending tokens; each ending is preceded by a space."""
    ctx = enc.encode_ordinary(item.context)
    ends = [enc.encode_ordinary(" " + e.strip()) for e in item.endings]
    if not ctx or any(not e for e in ends):
        raise ValueError("empty context or ending")
    return ctx, ends


@torch.no_grad()
def ending_logprobs(
    model, ctx: list[int], ends: list[list[int]], device, vocab_limit: int = GPT2_VOCAB
) -> tuple[torch.Tensor, torch.Tensor]:
    """(sum, mean) log-likelihood of each ending given the context, batched with padding."""
    rows = [ctx + e for e in ends]
    L = max(len(r) for r in rows)
    if L > model.cfg.block_size:
        # keep the end of the context; endings are never truncated
        cut = L - model.cfg.block_size
        rows = [r[cut:] for r in rows]
        ctx_len = len(ctx) - cut
        L = model.cfg.block_size
    else:
        ctx_len = len(ctx)
    tok = torch.zeros(len(rows), L, dtype=torch.long)
    mask = torch.zeros(len(rows), L, dtype=torch.bool)
    for i, r in enumerate(rows):
        tok[i, : len(r)] = torch.tensor(r)
        mask[i, ctx_len : len(r)] = True  # positions holding ending tokens
    tok, mask = tok.to(device), mask.to(device)
    logits, _ = model(tok)
    lp = torch.log_softmax(logits[..., :vocab_limit].float(), dim=-1)
    # token at position t is predicted by logits at t - 1
    tgt_lp = lp[:, :-1].gather(-1, tok[:, 1:, None]).squeeze(-1)
    m = mask[:, 1:]
    total = (tgt_lp * m).sum(-1)
    return total.cpu(), (total / m.sum(-1)).cpu()


def evaluate_mc(model, items: Iterable[MCItem], enc, device, log=None) -> MCResult:
    model.eval()
    hits: list[bool] = []
    hits_norm: list[bool] = []
    chance = 0.0
    for item in items:
        ctx, ends = encode_item(enc, item)
        s, m = ending_logprobs(model, ctx, ends, device)
        hits.append(s.argmax().item() == item.label)
        hits_norm.append(m.argmax().item() == item.label)
        chance += 1.0 / len(item.endings)
        n, correct, correct_norm = len(hits), sum(hits), sum(hits_norm)
        if log and n % 1000 == 0:
            log(f"{n} items: acc {correct / n:.4f}, acc_norm {correct_norm / n:.4f}")
    if not hits:
        raise ValueError("no items")
    return MCResult(
        n=n,
        acc=correct / n,
        acc_norm=correct_norm / n,
        acc_ci95=wilson_interval(correct, n),
        acc_norm_ci95=wilson_interval(correct_norm, n),
        chance=chance / n,
        correct=hits,
        correct_norm=hits_norm,
    )


@dataclass
class LastWordResult:
    n: int
    acc: float
    acc_ci95: tuple[float, float]
    ppl: float  # exp of the mean (over items) negative log-likelihood of the whole last word
    correct: list[bool]


@torch.no_grad()
def last_word_scores(
    model, ctx: list[int], tgt: list[int], device, vocab_limit: int = GPT2_VOCAB
) -> tuple[bool, float]:
    """(greedy prediction reproduces every target token, total log-likelihood of target)."""
    row = (ctx + tgt)[-model.cfg.block_size :]
    n_ctx = len(row) - len(tgt)
    if n_ctx < 1:
        raise ValueError("target longer than the context window")
    tok = torch.tensor([row], device=device)
    logits, _ = model(tok)
    lp = torch.log_softmax(logits[0, n_ctx - 1 : -1, :vocab_limit].float(), dim=-1)
    t = tok[0, n_ctx:]
    greedy = bool((lp.argmax(-1) == t).all().item())
    return greedy, lp.gather(-1, t[:, None]).sum().item()


def evaluate_last_word(model, items, enc, device, log=None) -> LastWordResult:
    """LAMBADA: the model must predict the final word of a passage. Context and target are
    encoded separately (the target with its leading space), so the split is on a token
    boundary."""
    model.eval()
    hits: list[bool] = []
    nll = 0.0
    for item in items:
        ctx = enc.encode_ordinary(item.context)
        tgt = enc.encode_ordinary(" " + item.target)
        ok, ll = last_word_scores(model, ctx, tgt, device)
        hits.append(ok)
        nll -= ll
        n, correct = len(hits), sum(hits)
        if log and n % 1000 == 0:
            log(f"{n} items: acc {correct / n:.4f}, ppl {math.exp(nll / n):.2f}")
    if not hits:
        raise ValueError("no items")
    return LastWordResult(n, correct / n, wilson_interval(correct, n), math.exp(nll / n), hits)


def mcnemar_exact(a: list[bool], b: list[bool]) -> tuple[int, int, float]:
    """Paired comparison of two models on the same items: (only a right, only b right,
    two-sided exact p-value from the binomial distribution of the discordant pairs)."""
    if len(a) != len(b):
        raise ValueError("results are not on the same items")
    n10 = sum(x and not y for x, y in zip(a, b, strict=True))
    n01 = sum(y and not x for x, y in zip(a, b, strict=True))
    n = n10 + n01
    if n == 0:
        return n10, n01, 1.0
    k = min(n10, n01)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return n10, n01, min(1.0, 2 * tail)
