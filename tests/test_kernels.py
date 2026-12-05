"""Kernel correctness, written once for every backend (docs/DESIGN.md section 4).

Each case runs the backend under test and the `torch` backend on the same inputs in dtype D,
and an fp64 reference on those inputs upcast. The backend passes if, for the output and every
input gradient, its error is at most 4x PyTorch's own error plus that of the correctly
rounded answer (docs/DESIGN.md 4.2).

Backends that cannot load here (CUDA and Triton on a Mac) are skipped. On a machine without a
GPU the `torch` backend is compared with itself, which checks the references and the test
machinery; the real checks run on the GPU.
"""

from __future__ import annotations

import pytest
import torch

from gptk import ops
from gptk.testing import (
    check,
    ref_adamw,
    ref_attention,
    ref_bias_residual,
    ref_cross_entropy,
    ref_gelu,
    ref_layernorm,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
GPU = DEVICE == "cuda"
DTYPES = [torch.float32, torch.bfloat16]
DTYPE_IDS = ["fp32", "bf16"]


def backend_fn(op: str, backend: str):
    try:
        return ops.get(op, backend)
    except (RuntimeError, NotImplementedError) as e:
        pytest.skip(str(e))


@pytest.fixture(params=ops.BACKENDS)
def backend(request):
    return request.param


def _gen(seed: int) -> torch.Generator:
    return torch.Generator(device=DEVICE).manual_seed(seed)


def randn(*shape, dtype, seed, scale=1.0):
    return (torch.randn(*shape, generator=_gen(seed), device=DEVICE) * scale).to(dtype)


def run(fn, inputs: list[torch.Tensor], grad_out: torch.Tensor | None):
    """Forward and (optionally) backward; returns output and gradients of float inputs."""
    leaves = [t.detach().clone().requires_grad_(t.is_floating_point()) for t in inputs]
    y = fn(*leaves)
    grads = []
    if grad_out is not None:
        y.backward(grad_out)
        grads = [t.grad for t in leaves if t.is_floating_point()]
    return y.detach(), grads


def assert_matches(op, backend, ref_fn, inputs, grad_out, extra=(), wrap=None):
    """Compare backend vs torch vs fp64 reference for the output and all gradients.

    `wrap`, if given, turns each of the three functions into the one that is tested (for
    example, to call it on views of the inputs).
    """
    kfn = backend_fn(op, backend)
    tfn = ops.get(op, "torch")
    if wrap is not None:
        kfn, tfn, ref_fn = wrap(kfn), wrap(tfn), wrap(ref_fn)
    yk, gk = run(lambda *a: kfn(*a, *extra), inputs, grad_out)
    yt, gt = run(lambda *a: tfn(*a, *extra), inputs, grad_out)
    ref_in = [t.detach().double().requires_grad_(True) if t.is_floating_point() else t
              for t in inputs]  # fmt: skip
    yr = ref_fn(*ref_in, *extra)
    assert yk.dtype == yt.dtype, f"output dtype {yk.dtype} != torch's {yt.dtype}"
    v = check(yk, yt, yr.detach())
    assert v.ok, f"forward: {v}"
    if grad_out is not None:
        yr.backward(grad_out.double())
        refs = [t.grad for t in ref_in if t.is_floating_point()]
        for i, (a, b, r) in enumerate(zip(gk, gt, refs, strict=True)):
            assert a.dtype == b.dtype
            v = check(a, b, r)
            assert v.ok, f"grad of input {i}: {v}"


# ---------------------------------------------------------------- GELU

GELU_SHAPES = [(1,), (3, 5), (127,), (4, 769), (64, 3072)]
if GPU:
    GELU_SHAPES += [(16, 1024, 3072)]  # model shape: micro-batch 16


@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
@pytest.mark.parametrize("shape", GELU_SHAPES, ids=str)
def test_gelu(backend, dtype, shape):
    x = randn(*shape, dtype=dtype, seed=1, scale=3.0)
    g = randn(*shape, dtype=dtype, seed=2)
    assert_matches("gelu", backend, ref_gelu, [x], g)


@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
@pytest.mark.parametrize("kind", ["zeros", "large"])
def test_gelu_edge_inputs(backend, dtype, kind):
    x = torch.zeros(5, 769, device=DEVICE, dtype=dtype)
    if kind == "large":
        x = randn(5, 769, dtype=dtype, seed=3, scale=1e4)
    g = randn(5, 769, dtype=dtype, seed=4)
    assert_matches("gelu", backend, ref_gelu, [x], g)


# ---------------------------------------------------------------- bias + residual

BR_SHAPES = [(1, 768), (3, 5), (127, 769), (2, 64, 768)]
if GPU:
    BR_SHAPES += [(16, 1024, 768)]


@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
@pytest.mark.parametrize("shape", BR_SHAPES, ids=str)
def test_bias_residual(backend, dtype, shape):
    y = randn(*shape, dtype=dtype, seed=1)
    b = randn(shape[-1], dtype=dtype, seed=2)
    r = randn(*shape, dtype=dtype, seed=3)
    g = randn(*shape, dtype=dtype, seed=4)
    assert_matches("bias_residual", backend, ref_bias_residual, [y, b, r], g)


def test_bias_residual_mixed_precision(backend):
    """The training case under autocast: bf16 GEMM output, fp32 bias and fp32 residual."""
    shape = (4, 33, 768)
    y = randn(*shape, dtype=torch.bfloat16, seed=1)
    b = randn(768, dtype=torch.float32, seed=2)
    r = randn(*shape, dtype=torch.float32, seed=3)
    g = randn(*shape, dtype=torch.float32, seed=4)
    assert_matches("bias_residual", backend, ref_bias_residual, [y, b, r], g)


# ---------------------------------------------------------------- LayerNorm

LN_SHAPES = [(1, 768), (3, 768), (127, 769), (64, 768), (7, 1), (5, 33), (9, 4096)]
if GPU:
    LN_SHAPES += [(16 * 1024, 768)]


def _ln_inputs(shape, dtype, scale=1.0, offset=0.0):
    x = randn(*shape, dtype=torch.float32, seed=1, scale=scale).add(offset).to(dtype)
    w = randn(shape[-1], dtype=dtype, seed=2, scale=0.5).add(1)
    b = randn(shape[-1], dtype=dtype, seed=3, scale=0.5)
    g = randn(*shape, dtype=dtype, seed=4)
    return [x, w, b], g


@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
@pytest.mark.parametrize("shape", LN_SHAPES, ids=str)
def test_layernorm(backend, dtype, shape):
    inputs, g = _ln_inputs(shape, dtype)
    assert_matches("layernorm", backend, ref_layernorm, inputs, g, extra=(1e-5,))


@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
@pytest.mark.parametrize("kind", ["zeros", "large", "offset"])
def test_layernorm_edge_inputs(backend, dtype, kind):
    shape = (6, 768)
    if kind == "zeros":
        inputs, g = _ln_inputs(shape, dtype, scale=0.0)
    elif kind == "large":
        inputs, g = _ln_inputs(shape, dtype, scale=1e4)
    else:  # large mean, unit spread: breaks a one-pass E[x^2] - E[x]^2 variance in fp32
        inputs, g = _ln_inputs(shape, dtype, scale=1.0, offset=1e3)
    assert_matches("layernorm", backend, ref_layernorm, inputs, g, extra=(1e-5,))


# ---------------------------------------------------------------- softmax + cross-entropy

CE_SHAPES = [(1, 50304), (3, 50257), (127, 50304), (5, 1000), (7, 33)]
if GPU:
    CE_SHAPES += [(4096, 50304)]


def _ce_inputs(shape, dtype, scale=2.0):
    n, V = shape
    logits = randn(n, V, dtype=dtype, seed=1, scale=scale)
    tgt = torch.randint(0, min(V, 50257), (n,), generator=_gen(2), device=DEVICE)
    return [logits, tgt]


@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
@pytest.mark.parametrize("shape", CE_SHAPES, ids=str)
def test_cross_entropy(backend, dtype, shape):
    g = torch.tensor(1.0, device=DEVICE)  # d(loss)/d(loss)
    assert_matches("cross_entropy", backend, ref_cross_entropy, _ce_inputs(shape, dtype), g)


@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
@pytest.mark.parametrize("kind", ["zeros", "large"])
def test_cross_entropy_edge_inputs(backend, dtype, kind):
    """Zero logits (loss = ln V exactly) and ±1e4 logits (overflow without max-subtraction)."""
    scale = 0.0 if kind == "zeros" else 1e4
    g = torch.tensor(1.0, device=DEVICE)
    inputs = _ce_inputs((9, 50304), dtype, scale=scale)
    assert_matches("cross_entropy", backend, ref_cross_entropy, inputs, g)


# ---------------------------------------------------------------- attention

ATTN_CASES = [(1, 1, 1, 64), (2, 3, 17, 64), (1, 2, 64, 64), (2, 2, 127, 64), (1, 2, 65, 32),
              (1, 2, 33, 128)]  # fmt: skip
if GPU:
    ATTN_CASES += [(2, 12, 1024, 64), (16, 12, 1024, 64)]


@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
@pytest.mark.parametrize("bhtd", ATTN_CASES, ids=str)
def test_attention(backend, dtype, bhtd):
    q = randn(*bhtd, dtype=dtype, seed=1)
    k = randn(*bhtd, dtype=dtype, seed=2)
    v = randn(*bhtd, dtype=dtype, seed=3)
    g = randn(*bhtd, dtype=dtype, seed=4)
    assert_matches("attention", backend, ref_attention, [q, k, v], g)


@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
def test_attention_large_scores(backend, dtype):
    """Scores of order 1e3: the online softmax must subtract the running max."""
    shape = (1, 2, 70, 64)
    q = randn(*shape, dtype=dtype, seed=1, scale=8.0)
    k = randn(*shape, dtype=dtype, seed=2, scale=8.0)
    v = randn(*shape, dtype=dtype, seed=3)
    g = randn(*shape, dtype=dtype, seed=4)
    assert_matches("attention", backend, ref_attention, [q, k, v], g)


def _heads_of_qkv(n_head: int):
    """Call attention on q, k, v made as the model makes them: strided head views of one
    (B, T, 3C) projection, with output (B, H, T, D)."""

    def wrap(fn):
        def f(qkv):
            B, T, C3 = qkv.shape
            q, k, v = qkv.split(C3 // 3, dim=-1)
            return fn(*(t.view(B, T, n_head, -1).transpose(1, 2) for t in (q, k, v)))

        return f

    return wrap


@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
@pytest.mark.parametrize("bthd", [(2, 129, 4, 64), (1, 70, 2, 32)], ids=str)
def test_attention_model_layout(backend, dtype, bthd):
    B, T, H, D = bthd
    qkv = randn(B, T, 3 * H * D, dtype=dtype, seed=1)
    g = randn(B, H, T, D, dtype=dtype, seed=4)
    assert_matches("attention", backend, ref_attention, [qkv], g, wrap=_heads_of_qkv(H))


# ---------------------------------------------------------------- AdamW

ADAMW_HP = {"lr": 6e-4, "beta1": 0.9, "beta2": 0.95, "eps": 1e-8, "weight_decay": 0.1}
ADAMW_SHAPES = [(50304, 768), (768,), (3, 769), (1,)]


def _adamw_params(seed: int):
    return [randn(*s, dtype=torch.float32, seed=seed + i, scale=0.02)
            for i, s in enumerate(ADAMW_SHAPES)]  # fmt: skip


@pytest.mark.parametrize("steps", [1, 10])
def test_adamw(backend, steps):
    fn = backend_fn("adamw", backend)
    params = _adamw_params(0)
    grad_seq = [_adamw_params(100 * (s + 1)) for s in range(steps)]

    # backend under test: functional step on fp32 state
    pk = [p.clone() for p in params]
    mk, vk = [torch.zeros_like(p) for p in pk], [torch.zeros_like(p) for p in pk]
    for s, grads in enumerate(grad_seq, 1):
        fn(pk, grads, mk, vk, s, **ADAMW_HP)

    # torch.optim.AdamW (fp32, non-fused)
    pt = [p.clone().requires_grad_(True) for p in params]
    opt = torch.optim.AdamW(pt, lr=ADAMW_HP["lr"], betas=(0.9, 0.95), eps=1e-8,
                            weight_decay=0.1, foreach=False)  # fmt: skip
    for grads in grad_seq:
        for p, g in zip(pt, grads, strict=True):
            p.grad = g.clone()
        opt.step()

    # fp64 reference
    for i, p0 in enumerate(params):
        pr, mr, vr = p0.double(), torch.zeros_like(p0, dtype=torch.float64), None
        vr = torch.zeros_like(mr)
        for s, grads in enumerate(grad_seq, 1):
            pr, mr, vr = ref_adamw(pr, grads[i], mr, vr, s, **ADAMW_HP)
        st = opt.state[pt[i]]
        for name, k, t, r in [("param", pk[i], pt[i].detach(), pr),
                              ("exp_avg", mk[i], st["exp_avg"], mr),
                              ("exp_avg_sq", vk[i], st["exp_avg_sq"], vr)]:  # fmt: skip
            v = check(k, t, r)
            assert v.ok, f"{name} of tensor {i} after {steps} steps: {v}"


def test_torch_functional_adamw_is_bit_identical_to_torch_optim():
    """The `torch` backend's functional AdamW reproduces torch.optim.AdamW exactly, so it can
    stand in for it in the optimizer comparison."""
    fn = ops.get("adamw", "torch")
    params = _adamw_params(0)
    pk = [p.clone() for p in params]
    mk, vk = [torch.zeros_like(p) for p in pk], [torch.zeros_like(p) for p in pk]
    pt = [p.clone().requires_grad_(True) for p in params]
    opt = torch.optim.AdamW(pt, lr=6e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1,
                            foreach=False)  # fmt: skip
    for s in range(1, 6):
        grads = _adamw_params(10 * s)
        fn(pk, grads, mk, vk, s, **ADAMW_HP)
        for p, g in zip(pt, grads, strict=True):
            p.grad = g.clone()
        opt.step()
    for a, b in zip(pk, pt, strict=True):
        assert torch.equal(a, b.detach())
