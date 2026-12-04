import math

import pytest
import torch

from gptk.config import GPTConfig
from gptk.evals import MCItem, ending_logprobs, evaluate_mc, wilson_interval
from gptk.model import GPT

TINY = GPTConfig(vocab_size=128, block_size=24, n_layer=2, n_head=2, n_embd=32)


class ByteEnc:
    """A toy tokenizer: one token per character code (< 128)."""

    def encode_ordinary(self, s):
        return [ord(c) % 128 for c in s]


def test_wilson_interval_known_values():
    lo, hi = wilson_interval(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-4) and hi == pytest.approx(0.5962, abs=1e-4)
    lo, hi = wilson_interval(0, 10)
    assert lo == pytest.approx(0.0, abs=1e-12) and hi == pytest.approx(0.2775, abs=1e-4)


def _unbatched(model, ctx, end, vocab_limit):
    """Score one ending with its own forward pass and no padding."""
    row = torch.tensor([ctx + end])
    logits, _ = model(row)
    lp = torch.log_softmax(logits[0, :, :vocab_limit].double(), -1)
    return sum(lp[len(ctx) + j - 1, t].item() for j, t in enumerate(end))


def test_batched_padded_scores_equal_separate_passes():
    torch.manual_seed(0)
    m = GPT(TINY).eval()
    ctx = [5, 9, 13]
    ends = [[1, 2], [3, 4, 5, 6, 7], [8]]
    s, mean = ending_logprobs(m, ctx, ends, "cpu", vocab_limit=100)
    for j, e in enumerate(ends):
        ref = _unbatched(m, ctx, e, 100)
        assert s[j].item() == pytest.approx(ref, abs=1e-4)
        assert mean[j].item() == pytest.approx(ref / len(e), abs=1e-4)


def test_long_context_is_truncated_from_the_left():
    torch.manual_seed(0)
    m = GPT(TINY).eval()
    ctx = list(range(1, 31))  # longer than block_size 24
    ends = [[40, 41], [42, 43, 44]]
    s, _ = ending_logprobs(m, ctx, ends, "cpu", vocab_limit=128)
    cut = len(ctx) + 3 - 24
    ref = _unbatched(m, ctx[cut:], ends[1], 128)
    assert s[1].item() == pytest.approx(ref, abs=1e-4)


def test_evaluate_mc_counts_and_chance():
    torch.manual_seed(0)
    m = GPT(TINY).eval()
    items = [MCItem("abc", ["d", "efg", "h", "ij"], k % 4) for k in range(8)]
    r = evaluate_mc(m, items, ByteEnc(), "cpu")
    assert r.n == 8 and r.chance == 0.25
    # identical items: the same ending wins every time, so exactly 2 of 8 labels match
    assert r.acc == 0.25 and r.acc_norm == 0.25
    assert r.acc_ci95[0] < 0.25 < r.acc_ci95[1]
    assert not math.isnan(r.acc_norm_ci95[1])


def test_mcnemar_exact():
    from gptk.evals import mcnemar_exact

    # 10 discordant pairs, all favouring a: p = 2 * 0.5**10
    a = [True] * 10 + [True] * 5
    b = [False] * 10 + [True] * 5
    n10, n01, p = mcnemar_exact(a, b)
    assert (n10, n01) == (10, 0) and p == pytest.approx(2 / 1024)
    assert mcnemar_exact(a, a)[2] == 1.0
    # balanced discordance: p = 1
    assert mcnemar_exact([True, False], [False, True])[2] == 1.0
    with pytest.raises(ValueError):
        mcnemar_exact([True], [True, False])
