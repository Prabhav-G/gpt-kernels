"""M4 equivalence analysis, exactly as pre-registered in docs/M4_EQUIVALENCE.md.

For each custom backend, the paired differences d_s = L_backend(s) - L_torch(s) of the final
validation loss over seeds s are tested for equivalence with margin DELTA by two one-sided
t-tests (TOST) at alpha = 0.05: the backend is called equivalent if the 90% confidence
interval of the mean difference lies inside (-DELTA, +DELTA).

    python -m gptk.equivalence runs/m4 > results/<session>/m4_equivalence.txt

Several directories may be given when the runs were split over sessions (a deviation recorded in
docs/M4_EQUIVALENCE.md); each run must then be found in exactly one of them.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

# Pre-registered (docs/M4_EQUIVALENCE.md); never change these after the first M4 run.
DELTA = 0.02  # nats
ALPHA = 0.05
REFERENCE = "torch"
BACKENDS = ("cuda", "triton")
SEEDS = (1, 2, 3)
VAL_STEPS = (49, 99, 149, 199)  # steps whose validation loss is logged; the last is primary
FINAL_STEP = 199


def _t_pdf(x: float, df: int) -> float:
    c = math.lgamma((df + 1) / 2) - math.lgamma(df / 2) - 0.5 * math.log(df * math.pi)
    return math.exp(c - (df + 1) / 2 * math.log1p(x * x / df))


def t_cdf(x: float, df: int, n: int = 20000) -> float:
    """Student t CDF by Simpson's rule on [0, |x|] (accurate to ~1e-10 for |x| < 50)."""
    a = abs(x)
    h = a / n
    s = _t_pdf(0.0, df) + _t_pdf(a, df)
    for i in range(1, n):
        s += (4 if i % 2 else 2) * _t_pdf(i * h, df)
    half = s * h / 3
    return 0.5 + half if x >= 0 else 0.5 - half


def t_quantile(p: float, df: int) -> float:
    """Inverse of t_cdf by bisection, for 0.5 <= p < 1."""
    if not 0.5 <= p < 1:
        raise ValueError("p must be in [0.5, 1)")
    lo, hi = 0.0, 1.0
    while t_cdf(hi, df) < p:
        hi *= 2
    for _ in range(100):
        mid = (lo + hi) / 2
        if t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


@dataclass
class Tost:
    diffs: list[float]
    mean: float
    sd: float
    ci_low: float
    ci_high: float
    equivalent: bool

    def __str__(self) -> str:
        verdict = "EQUIVALENT" if self.equivalent else "NOT SHOWN EQUIVALENT"
        return (f"mean diff {self.mean:+.5f} nats, sd {self.sd:.5f}, "
                f"{100 * (1 - 2 * ALPHA):.0f}% CI [{self.ci_low:+.5f}, {self.ci_high:+.5f}] "
                f"vs margin +/-{DELTA}: {verdict}")  # fmt: skip


def tost(diffs: list[float], delta: float = DELTA, alpha: float = ALPHA) -> Tost:
    n = len(diffs)
    if n < 2:
        raise ValueError("need at least two paired differences")
    mean = sum(diffs) / n
    sd = math.sqrt(sum((d - mean) ** 2 for d in diffs) / (n - 1))
    half = t_quantile(1 - alpha, n - 1) * sd / math.sqrt(n)
    lo, hi = mean - half, mean + half
    return Tost(diffs, mean, sd, lo, hi, -delta < lo and hi < delta)


def read_val_losses(run_dir: Path) -> dict[int, float]:
    """{step: val_loss} from a run's log.jsonl; refuses a run with a non-finite loss."""
    out = {}
    for line in (run_dir / "log.jsonl").read_text().splitlines():
        rec = json.loads(line)
        if not math.isfinite(rec["loss"]):
            raise ValueError(f"{run_dir}: non-finite training loss at step {rec['step']}")
        if "val_loss" in rec:
            out[rec["step"]] = rec["val_loss"]
    return out


def find_run(roots: tuple[Path, ...], name: str) -> Path | None:
    """The directory of run `name` among `roots`; an error if more than one root has it."""
    found = [r / name for r in roots if (r / name / "log.jsonl").exists()]
    if len(found) > 1:
        raise ValueError(f"run {name} found in more than one directory: {found}")
    return found[0] if found else None


def analyze(*roots: Path) -> str:
    if not roots:
        raise ValueError("need at least one directory")
    runs = {}
    for be in (REFERENCE, *BACKENDS):
        for s in SEEDS:
            d = find_run(roots, f"{be}_s{s}")
            runs[be, s] = read_val_losses(d) if d else None
    where = ", ".join(str(r) for r in roots)
    lines = [f"M4 equivalence analysis (docs/M4_EQUIVALENCE.md), runs in {where}", ""]
    lines.append(f"Final validation loss (step {FINAL_STEP}):")
    for be in (REFERENCE, *BACKENDS):
        vals = [runs[be, s].get(FINAL_STEP) if runs[be, s] else None for s in SEEDS]
        cells = [f"s{s} {v:.5f}" if v is not None else f"s{s} missing"
                 for s, v in zip(SEEDS, vals, strict=True)]  # fmt: skip
        lines.append(f"  {be:>7}: " + ", ".join(cells))
    lines += ["", "Primary endpoint (paired by seed, backend - torch):"]
    for be in BACKENDS:
        pairs = [(runs[be, s], runs[REFERENCE, s]) for s in SEEDS]
        if any(a is None or b is None or FINAL_STEP not in a or FINAL_STEP not in b
               for a, b in pairs):  # fmt: skip
            lines.append(f"  {be}: incomplete (an arm is missing a run); NOT SHOWN EQUIVALENT")
            continue
        lines.append(f"  {be}: {tost([a[FINAL_STEP] - b[FINAL_STEP] for a, b in pairs])}")
    lines += ["", "Secondary (descriptive, no decision): mean paired difference by step"]
    for be in BACKENDS:
        cells = []
        for st in VAL_STEPS:
            ds = [runs[be, s][st] - runs[REFERENCE, s][st] for s in SEEDS
                  if runs[be, s] and runs[REFERENCE, s] and st in runs[be, s]
                  and st in runs[REFERENCE, s]]  # fmt: skip
            cells.append(f"step {st}: " + (f"{sum(ds) / len(ds):+.5f} (n={len(ds)})" if ds
                                            else "n/a"))  # fmt: skip
        lines.append(f"  {be}: " + "; ".join(cells))
    ref = [runs[REFERENCE, s][FINAL_STEP] for s in SEEDS
           if runs[REFERENCE, s] and FINAL_STEP in runs[REFERENCE, s]]  # fmt: skip
    if len(ref) >= 2:
        m = sum(ref) / len(ref)
        sd = math.sqrt(sum((x - m) ** 2 for x in ref) / (len(ref) - 1))
        lines.append(f"  seed-to-seed sd of the torch final loss: {sd:.5f} (n={len(ref)})")
    rep = find_run(roots, f"{REFERENCE}_s{SEEDS[0]}_repeat")
    if rep and runs[REFERENCE, SEEDS[0]]:
        a = read_val_losses(rep).get(FINAL_STEP)
        b = runs[REFERENCE, SEEDS[0]].get(FINAL_STEP)
        if a is not None and b is not None:
            lines.append(f"  run-to-run floor (torch s{SEEDS[0]} repeated): {a - b:+.5f}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    ap.add_argument("roots", type=Path, nargs="+",
                    help="directories holding <backend>_s<seed>/log.jsonl")  # fmt: skip
    print(analyze(*ap.parse_args().roots))


if __name__ == "__main__":
    main()
