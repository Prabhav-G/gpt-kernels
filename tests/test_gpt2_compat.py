"""The reference model, loaded with the released GPT-2 weights, must reproduce Hugging Face's
GPT-2 logits. Skipped when `transformers` (the `compat` extra) or the weights are unavailable."""

import pytest
import torch

transformers = pytest.importorskip("transformers")

from gptk.config import GPT2_VOCAB  # noqa: E402
from gptk.pretrained import load_gpt2  # noqa: E402


@pytest.fixture(scope="module")
def models():
    try:
        hf = transformers.GPT2LMHeadModel.from_pretrained("gpt2").eval()
        ours = load_gpt2("gpt2")
    except OSError as e:  # no network and no cache
        pytest.skip(f"GPT-2 weights unavailable: {e}")
    return hf.double(), ours.double()


def test_logits_match_huggingface_gpt2(models):
    hf, ours = models
    g = torch.Generator().manual_seed(0)
    idx = torch.randint(0, GPT2_VOCAB, (2, 200), generator=g)
    with torch.no_grad():
        ref = hf(idx).logits
        got, _ = ours(idx)
    assert torch.allclose(got[..., :GPT2_VOCAB], ref, rtol=0, atol=1e-9), (
        (got[..., :GPT2_VOCAB] - ref).abs().max()
    )
    assert torch.all(got[..., GPT2_VOCAB:] == 0)  # zero padded rows give zero logits


def test_loss_on_real_text_is_plausible(models):
    tiktoken = pytest.importorskip("tiktoken")
    _, ours = models
    enc = tiktoken.get_encoding("gpt2")
    text = (
        "The quick brown fox jumps over the lazy dog. In 1492, Columbus sailed across the "
        "Atlantic Ocean, reaching the islands of the Caribbean. The capital of France is Paris."
    )
    idx = torch.tensor([enc.encode(text)])
    with torch.no_grad():
        logits, _ = ours(idx[:, :-1])
    lp = torch.log_softmax(logits[..., :GPT2_VOCAB], -1)
    nll = -lp.gather(-1, idx[:, 1:, None]).mean().item()
    assert 1.5 < nll < 5.0, nll  # a trained model, far below ln(50257) = 10.8
