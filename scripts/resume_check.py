#!/usr/bin/env python3
"""Resume rehearsal on the GPU, before any long run that may be interrupted (DESIGN.md 7).

On the CPU, resume is bit-exact (tests/test_train.py). On the GPU some kernels are not
deterministic, so exactness cannot be asked for there. This script checks instead that an
interruption adds no difference beyond the GPU's own run-to-run variation. With the M5
settings (same schedule, 4800 steps) it trains three times for the first STEPS steps:

  a: uninterrupted
  b: uninterrupted again (the run-to-run variation)
  c: stopped after STEPS/2 steps (checkpoint written), then resumed in a new process

and compares the per-step training loss and gradient norm of b and c with a.

    python scripts/resume_check.py --arm custom --out runs/resume_check > resume_check.txt

Pass rule (fixed before running): in each half (before and after the interruption), the
largest |loss difference| of c from a must be at most 2 x that of b, or at most 1e-6 when b
shows no variation. Extra arguments after `--` go to gptk.train (used by the CPU test).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARMS = {
    "baseline": ["--ops", "torch", "--compile", "--fused-adamw"],
    "cuda": ["--ops", "cuda", "--adamw-backend", "cuda"],
    "triton": ["--ops", "triton", "--adamw-backend", "triton"],
    "eager": ["--ops", "torch"],  # for the CPU test
}


def train(out: Path, arm: str, stop_at: int, data: str, extra: list[str]) -> None:
    cmd = [sys.executable, "-m", "gptk.train", "--data", data, "--out", str(out),
           "--stop-at", str(stop_at), "--val-every", "0", "--ckpt-every", "250",
           *ARMS[arm], *extra]  # fmt: skip
    subprocess.run(cmd, cwd=ROOT, check=True, stdout=subprocess.DEVNULL)


def records(out: Path) -> list[dict]:
    return [json.loads(l) for l in (out / "log.jsonl").read_text().splitlines()]


def max_diff(x: list[dict], y: list[dict], key: str, steps: range) -> float:
    xs = {r["step"]: r[key] for r in x}
    ys = {r["step"]: r[key] for r in y}
    return max(abs(xs[s] - ys[s]) for s in steps)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    ap.add_argument("--arm", choices=sorted(ARMS), required=True)
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--data", default="data/fineweb_edu")
    ap.add_argument("--out", type=Path, default=Path("runs/resume_check"))
    ap.add_argument("extra", nargs="*", help="after --: more gptk.train arguments")
    a = ap.parse_args()
    half = a.steps // 2
    root = a.out / a.arm
    shutil.rmtree(root, ignore_errors=True)
    train(root / "a", a.arm, a.steps, a.data, a.extra)
    train(root / "b", a.arm, a.steps, a.data, a.extra)
    train(root / "c", a.arm, half, a.data, a.extra)
    train(root / "c", a.arm, a.steps, a.data, a.extra)  # resumes from the checkpoint at step `half`
    ra, rb, rc = records(root / "a"), records(root / "b"), records(root / "c")
    assert [r["step"] for r in rc] == list(range(a.steps)), "resumed log is not contiguous"
    first, second = range(0, half), range(half, a.steps)
    print(f"resume check, arm {a.arm}: {a.steps} steps, interrupted after {half}")
    res = {}
    for key in ("loss", "grad_norm"):
        for name, steps in (("before", first), ("after", second)):
            db, dc = max_diff(ra, rb, key, steps), max_diff(ra, rc, key, steps)
            res[key, name] = (db, dc)
            print(f"  {key:>9} {name:>6} interruption: max |b - a| {db:.3e}   "
                  f"max |c - a| {dc:.3e}")  # fmt: skip
    ok = all(dc <= max(2 * db, 1e-6) for db, dc in (res["loss", "before"], res["loss", "after"]))
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
