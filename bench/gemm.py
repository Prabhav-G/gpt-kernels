#!/usr/bin/env python3
"""GEMM study benchmark: C = A @ B^T (bf16 in and out, fp32 accumulation) at the model's
forward GEMM shapes, micro-batch 16 (M = 16 x 1024 rows), for cuBLAS and the hand-written
implementations in gptk/gemm.py. The largest difference from cuBLAS is recorded with each
timing (correctness against fp64 is tested by tests/test_gemm.py); throughput is 2MNK / time,
with the fraction of the bf16 dense peak from docs/HARDWARE.md.

    python bench/gemm.py --hw HW-1 --out results/<session> --name gemm
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gptk.benchmark import environment, pct, read_hardware, time_fn, timing_dict, write_results
from gptk.gemm import IMPLS, gemm

M = 16 * 1024
SHAPES = {  # name: (N, K) of the weight; A is (M, K)
    "attn_qkv": (2304, 768),
    "attn_proj": (768, 768),
    "mlp_fc": (3072, 768),
    "mlp_proj": (768, 3072),
    "lm_head": (50304, 768),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    ap.add_argument("--hw", help="hardware ID in docs/HARDWARE.md")
    ap.add_argument("--impls", default=",".join(IMPLS))
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--name", default="gemm")
    args = ap.parse_args()
    hw = read_hardware(args.hw) if args.hw else None
    gen = torch.Generator(device="cuda").manual_seed(0)
    rows = []
    for name, (N, K) in SHAPES.items():
        a = torch.randn(M, K, generator=gen, device="cuda").to(torch.bfloat16)
        b = torch.randn(N, K, generator=gen, device="cuda").to(torch.bfloat16)
        ref = gemm(a, b, "torch")
        flops = 2 * M * N * K
        for impl in args.impls.split(","):
            y = gemm(a, b, impl)  # also triggers compilation and autotuning
            agree = (y.float() - ref.float()).abs().max().item()
            run = lambda a=a, b=b, impl=impl: gemm(a, b, impl)  # noqa: E731
            t = time_fn(run, warmup=args.warmup, runs=args.runs, flush_l2=True)
            tflops = flops / (t.median_ms * 1e-3) / 1e12
            row = {"shape": name, "M": M, "N": N, "K": K, "impl": impl, **timing_dict(t),
                   "tflops_median": tflops, "max_abs_diff_vs_cublas": agree,
                   "pct_peak_bf16": pct(tflops, hw.peak_bf16_tflops) if hw else None}  # fmt: skip
            rows.append(row)
            peak = row["pct_peak_bf16"] or 0
            print(f"{name:>9} {impl:>9} {t.median_ms:9.4f} ms {tflops:7.1f} TFLOP/s "
                  f"{peak:5.1f}% of peak, max|diff| {agree:.3g}")  # fmt: skip
    if args.out:
        print("wrote", write_results(rows, args.out, args.name, environment()))


if __name__ == "__main__":
    main()
