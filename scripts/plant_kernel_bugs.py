#!/usr/bin/env python3
"""Plant one small bug at a time in the real kernel sources and check the test suite fails
(docs/DESIGN.md section 4.4). Each source file is restored byte for byte afterwards, and the
script refuses to start if a planted pattern does not occur exactly once.

Needs a GPU. Run from the repository root:

    python scripts/plant_kernel_bugs.py | tee results/<session>/planted_kernel_bugs.txt
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# (id, file, original text, planted text, pytest -k expression)
BUGS = [
    ("cuda_gelu_skip_last", "csrc/gelu.cu",
     "for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < n;\n       i += (int64_t)gridDim.x * blockDim.x) {\n    const float v = load_f(x, i);\n    const float inner",  # noqa: E501
     "for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < n - 1;\n       i += (int64_t)gridDim.x * blockDim.x) {\n    const float v = load_f(x, i);\n    const float inner",  # noqa: E501
     "gelu and cuda"),
    ("cuda_bias_wrong_column", "csrc/bias_residual.cu",
     "load_f(b, i % C)", "load_f(b, (i + 1) % C)", "bias_residual and cuda"),
    ("cuda_colsum_no_sync", "csrc/colsum.cuh",
     "  for (int k = 0; k < K; ++k) sm[k][threadIdx.y][threadIdx.x] = acc[k];\n  __syncthreads();",
     "  for (int k = 0; k < K; ++k) sm[k][threadIdx.y][threadIdx.x] = acc[k];",
     "(bias_residual or layernorm) and cuda"),
    ("cuda_ln_unbiased_var", "csrc/layernorm.cu",
     "const float var = warp_sum(ss) / C;", "const float var = warp_sum(ss) / (C - 1 > 0 ? C - 1 : 1);",  # noqa: E501
     "layernorm and cuda"),
    ("cuda_ce_drop_last_warp", "csrc/cross_entropy.cu",
     "acc = lane < (int)(blockDim.x / kWarpSize) ? sm[lane]",
     "acc = lane < (int)(blockDim.x / kWarpSize) - 1 ? sm[lane]", "cross_entropy and cuda"),
    ("cuda_adamw_chunk_end", "csrc/adamw.cu",
     "begin + kAdamWChunk < t.n ? begin + kAdamWChunk : t.n;",
     "begin + kAdamWChunk < t.n ? begin + kAdamWChunk : t.n - 1;", "adamw and cuda"),
    ("triton_gelu_skip_last", "gptk/ops/triton_ops.py",
     "    mask = offs < n\n    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)\n    inner",  # noqa: E501
     "    mask = offs < n - 1\n    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)\n    inner",  # noqa: E501
     "gelu and triton"),
    ("triton_ln_unbiased_var", "gptk/ops/triton_ops.py",
     "var = tl.sum(d * d, axis=0) / C  # two-pass, biased",
     "var = tl.sum(d * d, axis=0) / tl.maximum(C - 1, 1)", "layernorm and triton"),
    ("triton_ce_no_rescale", "gptk/ops/triton_ops.py",
     "s = s * tl.exp(m - m_new) + tl.sum", "s = s + tl.sum", "cross_entropy and triton"),
    ("triton_colsum_drop_chunk", "gptk/ops/triton_ops.py",
     "for j in range(0, n_chunks):", "for j in range(0, n_chunks - 1):",
     "(bias_residual or layernorm) and triton"),
    ("triton_adamw_wrong_momentum", "gptk/ops/triton_ops.py",
     "m = m0 + w1 * (g - m0)", "m = m0 + w1 * g", "adamw and triton"),
]  # fmt: skip


def run_tests(expr: str) -> tuple[int, str]:
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider",
                        "tests/test_kernels.py", "-k", expr], cwd=ROOT, capture_output=True,
                       text=True)  # fmt: skip
    tail = [l for l in p.stdout.splitlines() if "passed" in l or "failed" in l or "error" in l]
    return p.returncode, (tail[-1] if tail else p.stdout[-300:])


def main() -> int:
    for bid, f, old, _new, _k in BUGS:
        n = (ROOT / f).read_text().count(old)
        if n != 1:
            print(f"{bid}: pattern occurs {n} times in {f}; refusing to run")
            return 2
    caught = 0
    for bid, f, old, new, k in BUGS:
        path = ROOT / f
        original = path.read_text()
        try:
            path.write_text(original.replace(old, new))
            code, summary = run_tests(k)
        finally:
            path.write_text(original)
        ok = code == 1  # pytest: 1 = tests failed (0 passed, 2+ = errors such as a build failure)
        caught += ok
        verdict = "CAUGHT" if ok else ("BUILD/COLLECTION ERROR" if code > 1 else "MISSED")
        print(f"{bid:32s} {verdict:22s} {summary}")
        assert path.read_text() == original
    print(f"caught {caught} / {len(BUGS)}; every source restored")
    return 0


if __name__ == "__main__":
    sys.exit(main())
