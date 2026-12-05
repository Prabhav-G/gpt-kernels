#!/usr/bin/env python3
"""Causal attention speed at the model's shape (micro-batch 16, 12 heads, T = 1024, head size
64, bf16), with q, k, v as strided views of one qkv projection exactly as the model passes
them. Forward and backward are timed separately with CUDA events and an L2 flush, for PyTorch
SDPA (`torch`), `torch.compile` of it, and the CUDA and Triton kernels.

Throughput counts only the FLOPs the causal mask leaves (half the T x T products): forward
2 matmuls x 2BHT^2D / 2 = 2BHT^2D, backward 5 matmuls = 2.5x forward. (gptk/config.py counts
the full T x T products for MFU, the usual convention; that is a different number.)

    python bench/attention.py --hw HW-1 --out results/<session> --name attention
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gptk import ops
from gptk.benchmark import environment, pct, read_hardware, time_fn, timing_dict, write_results

B, H, T, D = 16, 12, 1024, 64


def attention_fn(backend: str):
    if backend == "compile":
        return torch.compile(ops.get("attention", "torch"), dynamic=False)
    return ops.get("attention", backend)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    ap.add_argument("--hw", help="hardware ID in docs/HARDWARE.md")
    ap.add_argument("--backends", default="torch,compile,cuda,triton")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--name", default="attention")
    args = ap.parse_args()
    hw = read_hardware(args.hw) if args.hw else None
    gen = torch.Generator(device="cuda").manual_seed(0)
    qkv0 = torch.randn(B, T, 3 * H * D, generator=gen, device="cuda").to(torch.bfloat16)
    dout = torch.randn(B, H, T, D, generator=gen, device="cuda").to(torch.bfloat16)
    fwd_flops = 2 * B * H * T * T * D
    flops = {"forward": fwd_flops, "backward": 5 * fwd_flops // 2}
    rows = []
    for be in args.backends.split(","):
        fn = attention_fn(be)
        qkv = qkv0.clone().requires_grad_(True)

        def forward(fn=fn, qkv=qkv):
            q, k, v = qkv.split(H * D, dim=-1)
            return fn(*(t.view(B, T, H, D).transpose(1, 2) for t in (q, k, v)))

        y = forward()

        def backward(y=y, qkv=qkv):
            qkv.grad = None
            torch.autograd.backward(y, dout, retain_graph=True)

        for phase, f in (("forward", forward), ("backward", backward)):
            with torch.no_grad() if phase == "forward" else torch.enable_grad():
                t = time_fn(f, warmup=args.warmup, runs=args.runs, flush_l2=True)
            tflops = flops[phase] / (t.median_ms * 1e-3) / 1e12
            row = {"op": "attention", "backend": be, "phase": phase, "B": B, "H": H, "T": T,
                   "D": D, "causal_flops": flops[phase], **timing_dict(t),
                   "tflops_median": tflops,
                   "pct_peak_bf16": pct(tflops, hw.peak_bf16_tflops) if hw else None}  # fmt: skip
            rows.append(row)
            print(f"attention {be:>8} {phase:>8} {t.median_ms:9.4f} ms {tflops:7.1f} TFLOP/s "
                  f"{(row['pct_peak_bf16'] or 0):5.1f}% of peak")  # fmt: skip
    if args.out:
        print("wrote", write_results(rows, args.out, args.name, environment()))


if __name__ == "__main__":
    main()
