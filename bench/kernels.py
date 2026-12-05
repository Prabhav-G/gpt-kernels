#!/usr/bin/env python3
"""Per-kernel speed at the model's real shapes (micro-batch 16, T = 1024, GPT-2 small).

For every op and backend (PyTorch eager, `torch.compile`, CUDA, Triton) the forward and the
backward pass are timed separately with CUDA events and an L2 flush before every run
(docs/DESIGN.md section 5). Achieved bandwidth uses the minimum bytes the op must move (each
input read once, each output written once); the fraction of datasheet peak comes from
docs/HARDWARE.md. AdamW is timed for one step over all GPT-2 small parameters, against
torch.optim.AdamW in its default (foreach) and fused forms.

    python bench/kernels.py --hw HW-1 --out results/<session> --name kernels
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gptk import ops
from gptk.benchmark import (
    bandwidth_gbs,
    environment,
    pct,
    read_hardware,
    time_fn,
    timing_dict,
    write_results,
)
from gptk.config import GPTConfig
from gptk.model import GPT

B, T, D, V = 16, 1024, 768, 50304
BF16, F32 = torch.bfloat16, torch.float32


def nbytes(*ts: torch.Tensor) -> int:
    return sum(t.numel() * t.element_size() for t in ts)


def cases(gen: torch.Generator):
    """(name, op, inputs, extra args, forward bytes, backward bytes). Dtypes are those of the
    training step under bf16 autocast (docs/DESIGN.md section 3)."""

    def r(*shape, dtype, scale=1.0):
        return (torch.randn(*shape, generator=gen, device="cuda") * scale).to(dtype)

    x = r(B, T, 4 * D, dtype=BF16, scale=2.0)
    yield "gelu", "gelu", [x], (), nbytes(x, x), nbytes(x, x, x)

    y, b, res = r(B, T, D, dtype=BF16), r(D, dtype=F32), r(B, T, D, dtype=F32)
    out = torch.empty(B, T, D, device="cuda", dtype=F32)
    yield ("bias_residual", "bias_residual", [y, b, res], (), nbytes(y, res, out),
           nbytes(out, y))  # fmt: skip  # bwd: read dout, write dy (dresidual is dout itself)

    h, w, bb = r(B * T, D, dtype=F32), r(D, dtype=F32).add(1), r(D, dtype=F32)
    yield "layernorm", "layernorm", [h, w, bb], (1e-5,), nbytes(h, h), nbytes(h, h, h)

    logits = r(B * T, V, dtype=BF16, scale=2.0)
    tgt = torch.randint(0, 50257, (B * T,), generator=gen, device="cuda")
    yield ("cross_entropy", "cross_entropy", [logits, tgt], (), nbytes(logits),
           nbytes(logits, logits))  # fmt: skip


def backend_fn(op: str, backend: str):
    if backend == "compile":
        return torch.compile(ops.get(op, "torch"), dynamic=False)
    return ops.get(op, backend)


def bench_op(name, op, inputs, extra, fwd_bytes, bwd_bytes, backend, hw, warmup, runs):
    fn = backend_fn(op, backend)
    leaves = [t.detach().clone().requires_grad_(t.is_floating_point()) for t in inputs]
    float_leaves = [t for t in leaves if t.requires_grad]

    def fwd():
        with torch.no_grad():
            return fn(*leaves, *extra)

    y = fn(*leaves, *extra)
    g = torch.ones_like(y) if y.dim() == 0 else torch.randn_like(y)

    def bwd():
        torch.autograd.grad(y, float_leaves, g, retain_graph=True)

    rows = []
    for phase, f, nb in (("forward", fwd, fwd_bytes), ("backward", bwd, bwd_bytes)):
        t = time_fn(f, warmup=warmup, runs=runs, flush_l2=True)
        gbs = bandwidth_gbs(nb, t.median_ms)
        rows.append({"op": name, "backend": backend, "phase": phase, "bytes": nb,
                     **timing_dict(t), "gbs_median": gbs,
                     "pct_peak_bw": pct(gbs, hw.peak_bw_gbs) if hw else None})  # fmt: skip
    return rows


def bench_adamw(backend, hw, warmup, runs):
    model = GPT(GPTConfig()).cuda()
    params = [p.detach() for p in model.parameters()]
    gen = torch.Generator(device="cuda").manual_seed(1)
    grads = [torch.randn(p.shape, generator=gen, device="cuda") * 1e-3 for p in params]
    ms = [torch.zeros_like(p) for p in params]
    vs = [torch.zeros_like(p) for p in params]
    hp = {"lr": 6e-4, "beta1": 0.9, "beta2": 0.95, "eps": 1e-8, "weight_decay": 0.1}
    if backend in ("torch_foreach", "torch_fused"):
        ps = [p.clone().requires_grad_(True) for p in params]
        for p, g in zip(ps, grads, strict=True):
            p.grad = g
        opt = torch.optim.AdamW(ps, lr=hp["lr"], betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1,
                                **({"fused": True} if backend == "torch_fused" else
                                   {"foreach": True}))  # fmt: skip

        def step():
            opt.step()
    else:
        fn = ops.get("adamw", backend)
        state = {"s": 0}

        def step():
            state["s"] += 1
            fn(params, grads, ms, vs, state["s"], **hp)

    t = time_fn(step, warmup=warmup, runs=runs, flush_l2=True)
    n = sum(p.numel() for p in params)
    nb = 7 * 4 * n  # read p, g, m, v; write p, m, v (fp32)
    gbs = bandwidth_gbs(nb, t.median_ms)
    peak = pct(gbs, hw.peak_bw_gbs) if hw else None
    return [{"op": "adamw", "backend": backend, "phase": "step", "bytes": nb, **timing_dict(t),
             "gbs_median": gbs, "pct_peak_bw": peak}]  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    ap.add_argument("--hw", help="hardware ID in docs/HARDWARE.md")
    ap.add_argument("--backends", default="torch,compile,cuda,triton")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--name", default="kernels")
    args = ap.parse_args()
    hw = read_hardware(args.hw) if args.hw else None
    backends = args.backends.split(",")
    rows = []
    gen = torch.Generator(device="cuda").manual_seed(0)
    for case in cases(gen):
        for be in backends:
            rows += bench_op(*case, be, hw, args.warmup, args.runs)
            for r in rows[-2:]:
                print(f"{r['op']:>14} {r['backend']:>8} {r['phase']:>8} "
                      f"{r['median_ms']:9.4f} ms  {r['gbs_median']:8.1f} GB/s  "
                      f"{(r['pct_peak_bw'] or 0):5.1f}% of peak")  # fmt: skip
    adamw_backends = ["torch_foreach", "torch_fused"] + [b for b in backends
                                                         if b in ("cuda", "triton")]  # fmt: skip
    for be in adamw_backends:
        rows += bench_adamw(be, hw, args.warmup, args.runs)
        r = rows[-1]
        print(f"{'adamw':>14} {be:>13} {r['median_ms']:9.4f} ms  {r['gbs_median']:8.1f} GB/s  "
              f"{(r['pct_peak_bw'] or 0):5.1f}% of peak")  # fmt: skip
    if args.out:
        print("wrote", write_results(rows, args.out, args.name, environment()))


if __name__ == "__main__":
    main()
