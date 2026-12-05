import math

import pytest
import torch

from gptk import ops
from gptk.config import GPTConfig, flops_per_token, pad_vocab, param_count
from gptk.model import GPT
from gptk.testing import ref_attention, ref_gelu, ref_layernorm

TINY = GPTConfig(vocab_size=96, block_size=32, n_layer=2, n_head=4, n_embd=32)


def test_param_count_matches_formula_and_gpt2():
    cfg = GPTConfig()
    assert cfg.vocab_size == 50_304 == pad_vocab(50_257)
    assert GPT(cfg).num_params() == param_count(cfg) == 124_475_904
    assert param_count(GPTConfig(vocab_size=50_257)) == 124_439_808  # GPT-2 small
    assert GPT(TINY).num_params() == param_count(TINY)


def test_flops_per_token_value():
    # DESIGN.md 5.1: 6 * 123,689,472 + 12 * 12 * 1024 * 768
    assert flops_per_token(GPTConfig()) == 855_383_040


def test_output_shapes_and_loss():
    m = GPT(TINY)
    x = torch.randint(0, TINY.vocab_size, (3, 17))
    logits, loss = m(x, x)
    assert logits.shape == (3, 17, TINY.vocab_size)
    assert loss.shape == () and torch.isfinite(loss)
    _, none = m(x)
    assert none is None


def test_sequence_longer_than_block_rejected():
    with pytest.raises(ValueError):
        GPT(TINY)(torch.zeros(1, TINY.block_size + 1, dtype=torch.long))


def test_causality_future_tokens_do_not_change_past_logits():
    torch.manual_seed(0)
    m = GPT(TINY).eval()
    x = torch.randint(0, TINY.vocab_size, (2, 24))
    for t in (0, 5, 23):
        x2 = x.clone()
        x2[:, t] = (x2[:, t] + 1) % TINY.vocab_size
        with torch.no_grad():
            a, _ = m(x)
            b, _ = m(x2)
        assert torch.equal(a[:, :t], b[:, :t]), f"position < {t} changed"
        assert not torch.allclose(a[:, t:], b[:, t:]), "the changed position had no effect"


def test_init_statistics():
    torch.manual_seed(0)
    cfg = GPTConfig(n_layer=4)
    m = GPT(cfg)
    assert abs(m.wte.weight.std().item() - 0.02) < 1e-3
    resid = m.blocks[0].mlp_proj.weight.std().item()
    assert abs(resid - 0.02 / math.sqrt(8)) < 5e-4
    assert torch.all(m.blocks[0].qkv.bias == 0)
    assert torch.all(m.blocks[0].ln1.weight == 1)


def test_lm_head_is_tied_to_token_embedding():
    m = GPT(TINY)
    x = torch.randint(0, TINY.vocab_size, (2, 8))
    _, loss = m(x, x)
    loss.backward()
    names = {n for n, _ in m.named_parameters()}
    assert not any("lm_head" in n for n in names)
    # the gradient reaches embedding rows that never appear in the input (only via the head)
    unused = sorted(set(range(TINY.vocab_size)) - set(x.flatten().tolist()))
    assert m.wte.weight.grad[unused].abs().sum() > 0


def test_weight_decay_groups():
    m = GPT(TINY)
    decay, no_decay = m.param_groups(0.1)
    assert all(p.dim() >= 2 for p in decay["params"])
    assert all(p.dim() < 2 for p in no_decay["params"])
    assert len(decay["params"]) + len(no_decay["params"]) == len(list(m.parameters()))


def naive_forward(m: GPT, idx: torch.Tensor) -> torch.Tensor:
    """The whole model from the fp64 reference formulas, reading the model's weights."""
    cfg = m.cfg
    B, T = idx.shape
    d, H = cfg.n_embd, cfg.n_head
    W = {n: p.detach().double() for n, p in m.named_parameters()}
    x = W["wte.weight"][idx] + W["wpe.weight"][:T]
    for i in range(cfg.n_layer):
        p = f"blocks.{i}."
        h = ref_layernorm(x, W[p + "ln1.weight"], W[p + "ln1.bias"], cfg.ln_eps)
        qkv = h @ W[p + "qkv.weight"].T + W[p + "qkv.bias"]
        q, k, v = (t.reshape(B, T, H, d // H).transpose(1, 2) for t in qkv.split(d, -1))
        y = ref_attention(q, k, v).transpose(1, 2).reshape(B, T, d)
        x = x + y @ W[p + "attn_proj.weight"].T + W[p + "attn_proj.bias"]
        h = ref_layernorm(x, W[p + "ln2.weight"], W[p + "ln2.bias"], cfg.ln_eps)
        h = ref_gelu(h @ W[p + "fc.weight"].T + W[p + "fc.bias"])
        x = x + h @ W[p + "mlp_proj.weight"].T + W[p + "mlp_proj.bias"]
    x = ref_layernorm(x, W["ln_f.weight"], W["ln_f.bias"], cfg.ln_eps)
    return x @ W["wte.weight"].T


def test_model_matches_independent_fp64_formula():
    torch.manual_seed(0)
    m = GPT(TINY)
    with torch.no_grad():  # nonzero biases and LayerNorm params so every term is exercised
        for n, p in m.named_parameters():
            if n.endswith("bias") or ".ln" in n or n.startswith("ln_f"):
                p.add_(torch.randn_like(p) * 0.1)
    x = torch.randint(0, TINY.vocab_size, (2, 19))
    ref = naive_forward(m, x)
    got64, _ = m.double()(x)
    assert torch.allclose(got64, ref, rtol=0, atol=1e-10)
    got32, _ = m.float()(x)
    assert (got32.double() - ref).abs().max() < 1e-4


def test_overfits_a_single_batch():
    torch.manual_seed(0)
    m = GPT(TINY)
    x = torch.randint(0, TINY.vocab_size, (4, TINY.block_size + 1))
    inp, tgt = x[:, :-1], x[:, 1:]
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.0)
    first = None
    for _ in range(300):
        _, loss = m(inp, tgt)
        first = first if first is not None else loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert first > 4.0
    assert loss.item() < 0.05, loss.item()


def test_ops_spec_parsing():
    assert ops.parse_ops(None) == dict.fromkeys(ops.OPS, "torch")
    spec = ops.parse_ops("cuda,attention=torch,gelu=triton")
    assert spec["attention"] == "torch" and spec["gelu"] == "triton"
    assert spec["layernorm"] == "cuda"
    for bad in ("cudaa", "torch,foo=cuda", "torch,gelu=jax"):
        with pytest.raises(ValueError):
            ops.parse_ops(bad)


def test_unavailable_backend_fails_loudly():
    """On a machine without CUDA, asking for a GPU backend must raise, not fall back."""
    if torch.cuda.is_available():
        pytest.skip("the CUDA and Triton backends load on this machine")
    with pytest.raises((RuntimeError, NotImplementedError)):
        ops.get("gelu", "cuda")
    with pytest.raises((RuntimeError, NotImplementedError)):
        GPT(TINY, ops_spec="triton")
