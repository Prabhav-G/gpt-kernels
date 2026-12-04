#!/usr/bin/env python3
"""Whole-model training throughput: tokens/s and MFU for one configuration.

One timed run = one full optimizer step (forward, backward, gradient clipping, AdamW) on a
micro-batch of random tokens, with no gradient accumulation. Warm-up steps absorb
`torch.compile` and autotuning time; their cost is reported separately.

    python bench/train_throughput.py --hw HW-1 --mode eager --micro-batch 16
    python bench/train_throughput.py --hw HW-1 --mode compile --ops cuda,attention=torch
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gptk.benchmark import environment, pct, read_hardware, time_fn, timing_dict, write_results
from gptk.config import GPTConfig, flops_per_token
from gptk.model import GPT


def run(args) -> dict:
    device = torch.device(args.device)
    torch.manual_seed(0)
    cfg = GPTConfig(**json.loads(args.model))
    T = args.seq_len or cfg.block_size
    model = GPT(cfg, ops_spec=args.ops).to(device)
    opt = torch.optim.AdamW(
        model.param_groups(0.1), lr=1e-4, betas=(0.9, 0.95), eps=1e-8,
        **({"fused": True} if args.fused_adamw else {"foreach": False}),
    )  # fmt: skip
    fwd = torch.compile(model) if args.mode == "compile" else model
    x = torch.randint(0, 50257 if cfg.vocab_size > 50257 else cfg.vocab_size,
                      (args.micro_batch, T + 1), device=device)  # fmt: skip
    inp, tgt = x[:, :-1], x[:, 1:]
    bf16 = device.type == "cuda" and not args.fp32

    def step():
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
            _, loss = fwd(inp, tgt)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    step()  # first step: compilation, autotuning, allocator warm-up
    if device.type == "cuda":
        torch.cuda.synchronize()
    first_step_s = time.perf_counter() - t0

    t = time_fn(step, warmup=args.warmup, runs=args.runs, flush_l2=False)
    tokens = args.micro_batch * T
    fpt = flops_per_token(cfg, T)
    row = {
        "mode": args.mode, "ops": args.ops, "micro_batch": args.micro_batch, "seq_len": T,
        "precision": "bf16-autocast" if bf16 else "fp32", "fused_adamw": args.fused_adamw,
        "first_step_s": round(first_step_s, 3), **timing_dict(t),
        "tok_per_s_median": tokens / (t.median_ms * 1e-3),
        "tok_per_s_min": tokens / (t.max_ms * 1e-3),
        "tok_per_s_max": tokens / (t.min_ms * 1e-3),
        "flops_per_token": fpt,
    }  # fmt: skip
    if args.hw:
        hw = read_hardware(args.hw)
        achieved = fpt * row["tok_per_s_median"] / 1e12
        row |= {"hw": args.hw, "achieved_tflops": achieved,
                "mfu_pct": pct(achieved, hw.peak_bf16_tflops)}  # fmt: skip
    if device.type == "cuda":
        row["peak_mem_gib"] = torch.cuda.max_memory_allocated() / 2**30
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    ap.add_argument("--hw", help="hardware ID in docs/HARDWARE.md (for MFU)")
    ap.add_argument("--mode", choices=["eager", "compile"], default="eager")
    ap.add_argument("--ops", default="torch")
    ap.add_argument("--micro-batch", type=int, default=16)
    ap.add_argument("--seq-len", type=int, default=None)
    ap.add_argument("--model", default="{}", help="GPTConfig overrides as JSON")
    ap.add_argument("--fused-adamw", action="store_true")
    ap.add_argument("--fp32", action="store_true", help="disable bf16 autocast")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, help="results directory (CSV + environment JSON)")
    ap.add_argument("--name", default="train_throughput")
    args = ap.parse_args()
    row = run(args)
    for k, v in row.items():
        print(f"{k:>18}: {v}")
    if args.out:
        print("wrote", write_results([row], args.out, args.name, environment()))


if __name__ == "__main__":
    main()
