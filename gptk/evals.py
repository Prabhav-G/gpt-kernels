"""Multiple-choice evaluation by completion log-likelihood (HellaSwag-style).

For each item the model reads `context + ending_j` for every candidate ending and scores the
ending tokens only. Two accuracies are reported:

* `acc`: the ending with the highest total log-likelihood;
* `acc_norm`: the ending with the highest mean log-likelihood per ending token.

The softmax is restricted to the real vocabulary (`vocab_limit`), so padded logit columns
never take probability mass.
"""

from __future__ import annotations

import json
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
    n = correct = correct_norm = 0
    chance = 0.0
    for item in items:
        ctx, ends = encode_item(enc, item)
        s, m = ending_logprobs(model, ctx, ends, device)
        correct += int(s.argmax().item() == item.label)
        correct_norm += int(m.argmax().item() == item.label)
        chance += 1.0 / len(item.endings)
        n += 1
        if log and n % 1000 == 0:
            log(f"{n} items: acc {correct / n:.4f}, acc_norm {correct_norm / n:.4f}")
    return MCResult(
        n=n,
        acc=correct / n,
        acc_norm=correct_norm / n,
        acc_ci95=wilson_interval(correct, n),
        acc_norm_ci95=wilson_interval(correct_norm, n),
        chance=chance / n,
    )


def load_hellaswag_jsonl(path) -> list[MCItem]:
    """The published HellaSwag validation format: one JSON object per line with `ctx`,
    `endings` (4 strings) and `label`."""
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                items.append(MCItem(d["ctx"], d["endings"], int(d["label"])))
    return items
