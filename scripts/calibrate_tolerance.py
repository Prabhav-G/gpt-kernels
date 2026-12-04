#!/usr/bin/env python3
"""Calibrate the factor in the kernel pass rule (docs/DESIGN.md 4.2) before any kernel exists.

For each correct alternative implementation (tests/test_kernel_harness.py CONTROLS) it prints
the smallest factor f with err <= f * err(torch) + err(rounded reference) that the
implementation needs, over all test inputs, the output and every gradient. For each planted
bug (BUGS) it prints the largest such factor among its outputs and gradients: any rule factor
below it catches the bug.

    uv run python scripts/calibrate_tolerance.py > results/m0/tolerance_calibration.txt
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import tests.test_kernel_harness as th
import tests.test_kernels as tk
from gptk import ops
from gptk.benchmark import environment
from gptk.testing import error


def _needed(e_k: float, e_t: float, e_r: float) -> float:
    if e_k <= e_r:
        return 0.0
    return (e_k - e_r) / e_t if e_t > 0 else float("inf")


def factors(op, fn, ref, dtype) -> list[float]:
    """Needed factor for every (input case, output or gradient, measure)."""
    out = []
    for inputs, g, extra in th._cases(op, dtype):
        yk, gk = tk.run(lambda *a, fn=fn, extra=extra: fn(*a, *extra), inputs, g)
        tf = ops.get(op, "torch")
        yt, gt = tk.run(lambda *a, tf=tf, extra=extra: tf(*a, *extra), inputs, g)
        ri = [t.detach().double().requires_grad_(True) if t.is_floating_point() else t
              for t in inputs]  # fmt: skip
        yr = ref(*ri, *extra)
        yr.backward(g.double())
        refs = [yr.detach()] + [t.grad for t in ri if t.is_floating_point()]
        for a, b, r in zip([yk, *gk], [yt, *gt], refs, strict=True):
            ek, et, er = error(a, r), error(b, r), error(r.to(a.dtype), r)
            out.append(_needed(ek.max_err, et.max_err, er.max_err))
            if ek.rel_l2 is not None and et.rel_l2 is not None:
                out.append(_needed(ek.rel_l2, et.rel_l2, er.rel_l2 or 0.0))
    return out


def main() -> None:
    env = environment()
    print(f"# commit {env['commit']} dirty={env['dirty']} torch {env['torch']} "
          f"device {tk.DEVICE} gpu {env.get('gpu')}")  # fmt: skip
    print("# correct implementations: factor needed to pass (max over all checks)")
    for name, (op, fn, ref) in th.CONTROLS.items():
        for dt, dn in zip(tk.DTYPES, tk.DTYPE_IDS, strict=True):
            print(f"control {name:22s} {dn}  needs {max(factors(op, fn, ref, dt)):.3g}")
    print("# planted bugs: caught by any factor below (max over all checks)")
    for name, (op, fn, ref, _blind) in th.BUGS.items():
        for dt, dn in zip(tk.DTYPES, tk.DTYPE_IDS, strict=True):
            print(f"bug     {name:22s} {dn}  caught below {max(factors(op, fn, ref, dt)):.3g}")


if __name__ == "__main__":
    torch.manual_seed(0)
    main()
