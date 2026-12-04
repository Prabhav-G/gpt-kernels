"""Benchmark harness (docs/DESIGN.md section 5).

* CUDA-event timing of each run separately, after warm-up runs; median, min and max reported.
* The L2 cache is flushed before every timed run by default, so memory-bound kernels are not
  measured on inputs already in cache.
* Every result carries the environment: GPU, driver, CUDA, torch, commit, clocks.
* Datasheet peaks are read from docs/HARDWARE.md by hardware ID; nothing is hard-coded here.
"""

from __future__ import annotations

import csv
import json
import platform
import re
import statistics
import subprocess
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- environment


def _run(cmd: list[str]) -> str | None:
    try:
        return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def git_commit() -> dict:
    sha = _run(["git", "-C", str(ROOT), "rev-parse", "HEAD"])
    dirty = _run(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"])
    return {"commit": sha, "dirty": bool(dirty)}


def gpu_state() -> dict | None:
    """Clocks, temperature and power from nvidia-smi (None without an NVIDIA GPU)."""
    q = "clocks.sm,clocks.mem,clocks.max.sm,clocks.max.mem,temperature.gpu,power.draw"
    out = _run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits", "-i", "0"])
    if not out:
        return None
    keys = ["sm_mhz", "mem_mhz", "max_sm_mhz", "max_mem_mhz", "temp_c", "power_w"]
    return dict(zip(keys, [v.strip() for v in out.split(",")], strict=True))


def environment() -> dict:
    env = {
        "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        **git_commit(),
    }
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        env |= {
            "gpu": p.name,
            "sm_count": p.multi_processor_count,
            "gpu_mem_gib": round(p.total_memory / 2**30, 2),
            "capability": f"{p.major}.{p.minor}",
            "driver": _run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]),
            "nvcc": (_run(["nvcc", "--version"]) or "").splitlines()[-1:] or None,
        }
        try:
            import triton

            env["triton"] = triton.__version__
        except ImportError:
            env["triton"] = None
    else:
        env |= {"gpu": None, "cpu": platform.processor() or platform.machine()}
    return env


# ---------------------------------------------------------------- hardware table


@dataclass
class Hardware:
    id: str
    gpu: str
    peak_bf16_tflops: float | None
    peak_bw_gbs: float | None


def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def _leading_number(text: str) -> float | None:
    m = re.match(r"[\d.,]+", text)
    return float(m.group().replace(",", "")) if m else None


def read_hardware(hw_id: str, path: Path = ROOT / "docs" / "HARDWARE.md") -> Hardware:
    """Find the row of the hardware table whose first cell is `hw_id`."""
    lines = path.read_text().splitlines()
    header = _cells(next(l for l in lines if l.startswith("| ID")))
    for line in lines:
        cells = _cells(line)
        if line.startswith("|") and cells[0] == hw_id:
            row = dict(zip(header, cells, strict=False))
            bf16 = next(h for h in header if h.startswith("Peak dense bf16"))
            bw = next(h for h in header if h.startswith("Peak memory"))
            return Hardware(
                hw_id, row.get("GPU", ""), _leading_number(row[bf16]), _leading_number(row[bw])
            )
    raise KeyError(f"hardware ID {hw_id!r} not in {path}")


# ---------------------------------------------------------------- timing


@dataclass
class Timing:
    median_ms: float
    min_ms: float
    max_ms: float
    runs: int
    warmup: int
    l2_flushed: bool

    @classmethod
    def from_samples(cls, ms: list[float], warmup: int, l2_flushed: bool) -> Timing:
        if not ms:
            raise ValueError("no timed runs")
        return cls(statistics.median(ms), min(ms), max(ms), len(ms), warmup, l2_flushed)


_l2_buf: torch.Tensor | None = None


def _flush_l2() -> None:
    global _l2_buf
    if _l2_buf is None:
        # larger than any current L2 (H100: 50 MB); 256 MiB
        _l2_buf = torch.empty(64 * 2**20, dtype=torch.int32, device="cuda")
    _l2_buf.zero_()


def time_fn(
    fn: Callable[[], object], warmup: int = 10, runs: int = 20, flush_l2: bool = True
) -> Timing:
    """Time `fn` once per run. On CUDA each run is bracketed by its own events; elsewhere
    `time.perf_counter` is used (CPU numbers are for testing the harness, not claims)."""
    if runs < 1:
        raise ValueError("runs must be >= 1")
    for _ in range(warmup):
        fn()
    ms: list[float] = []
    if torch.cuda.is_available():
        flush = flush_l2
        torch.cuda.synchronize()
        for _ in range(runs):
            if flush:
                _flush_l2()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            end.synchronize()
            ms.append(start.elapsed_time(end))
    else:
        flush = False
        for _ in range(runs):
            t0 = time.perf_counter()
            fn()
            ms.append((time.perf_counter() - t0) * 1e3)
    return Timing.from_samples(ms, warmup, flush)


def bandwidth_gbs(nbytes: int, ms: float) -> float:
    return nbytes / (ms * 1e-3) / 1e9


def pct(value: float | None, peak: float | None) -> float | None:
    return None if value is None or not peak else 100.0 * value / peak


# ---------------------------------------------------------------- output


def write_results(rows: list[dict], out_dir: Path, name: str, env: dict | None = None) -> Path:
    """Write rows to <out_dir>/<name>.csv and the environment to <name>.env.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.csv"
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    (out_dir / f"{name}.env.json").write_text(json.dumps(env or environment(), indent=2))
    return path


def timing_dict(t: Timing, prefix: str = "") -> dict:
    return {f"{prefix}{k}": v for k, v in asdict(t).items()}
