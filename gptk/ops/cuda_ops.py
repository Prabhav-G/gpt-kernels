"""The `cuda` backend: hand-written CUDA kernels (csrc/), built on first import as a PyTorch
extension and cached in build/torch_ext/.

The CUDA toolkit used to build must have the same major version as the CUDA that PyTorch was
built with (`torch.version.cuda`); point CUDA_HOME at it if the default /usr/local/cuda differs.
"""

from __future__ import annotations

import os
import shutil
import struct
import sys
from pathlib import Path

import torch

if not torch.cuda.is_available():
    raise ImportError("CUDA is not available")

from torch.utils.cpp_extension import load

from gptk.ops._functions import register_backend

# The build needs ninja, installed next to this Python; make sure it is found even when the
# environment's bin directory is not on PATH (a failed build must never fall back to a stale
# library built from older sources).
_bin = str(Path(sys.executable).parent)
if shutil.which("ninja") is None and (Path(_bin) / "ninja").exists():
    os.environ["PATH"] = _bin + os.pathsep + os.environ.get("PATH", "")
if shutil.which("ninja") is None:
    raise ImportError("ninja is required to build the CUDA extension")

_ROOT = Path(__file__).resolve().parents[2]
_CSRC = _ROOT / "csrc"
_BUILD = _ROOT / "build" / "torch_ext"
_BUILD.mkdir(parents=True, exist_ok=True)

_ext = load(
    name="gptk_cuda",
    sources=[str(_CSRC / "bindings.cpp"), *sorted(str(p) for p in _CSRC.glob("*.cu"))],
    extra_include_paths=[str(_CSRC)],
    extra_cflags=["-O3", "-std=c++20"],
    extra_cuda_cflags=["-O3", "-std=c++20", "-lineinfo"],
    build_directory=str(_BUILD),
    verbose=False,
)

_ENTRY = struct.Struct("<QQQQqq")  # gptk::AdamWTensor: p, g, m, v, n, chunk_begin
assert _ENTRY.size == _ext.adamw_entry_bytes, "AdamWTensor layout changed"


class _CudaKernels:
    gelu_fwd = staticmethod(_ext.gelu_fwd)
    gelu_bwd = staticmethod(_ext.gelu_bwd)
    bias_residual_fwd = staticmethod(_ext.bias_residual_fwd)
    colsum = staticmethod(_ext.colsum)
    cross_entropy_fwd = staticmethod(_ext.cross_entropy_fwd)
    cross_entropy_bwd = staticmethod(_ext.cross_entropy_bwd)

    def __init__(self):
        self._table_key = None
        self._table = None

    @staticmethod
    def layernorm_fwd(x, w, b, eps):
        return tuple(_ext.layernorm_fwd(x, w, b, float(eps)))

    @staticmethod
    def layernorm_bwd(dy, x, w, mean, rstd):
        return tuple(_ext.layernorm_bwd(dy, x, w, mean, rstd))

    @staticmethod
    def attention_fwd(q, k, v):
        return tuple(_ext.attention_fwd(q, k, v))

    @staticmethod
    def attention_bwd(q, k, v, o, dout, lse):
        return tuple(_ext.attention_bwd(q, k, v, o, dout, lse))

    def _adamw_table(self, params, grads, ms, vs):
        """Device table of tensor pointers, rebuilt only when any pointer changes."""
        key = tuple((t.data_ptr(), t.numel()) for t in (*params, *grads, *ms, *vs))
        if key != self._table_key:
            chunk = _ext.adamw_chunk
            buf, begin = bytearray(), 0
            for p, g, m, v in zip(params, grads, ms, vs, strict=True):
                n = p.numel()
                if not (g.numel() == m.numel() == v.numel() == n):
                    raise ValueError("AdamW tensors differ in size")
                buf += _ENTRY.pack(p.data_ptr(), g.data_ptr(), m.data_ptr(), v.data_ptr(), n,
                                   begin)  # fmt: skip
                begin += (n + chunk - 1) // chunk
            dev = params[0].device
            self._table = torch.frombuffer(buf, dtype=torch.uint8).to(dev) if buf else None
            self._chunks = begin
            self._table_key = key
        return self._table, self._chunks

    def adamw(self, params, grads, exp_avgs, exp_avg_sqs, step, lr, beta1, beta2, eps,
              weight_decay):  # fmt: skip
        if not params:
            return
        table, chunks = self._adamw_table(params, grads, exp_avgs, exp_avg_sqs)
        # Python floats (double), rounded to fp32 once in the binding, as torch.optim.AdamW does
        bc1 = 1 - beta1**step
        bc2_sqrt = (1 - beta2**step) ** 0.5
        _ext.adamw(table, len(params), chunks, 1 - lr * weight_decay, 1 - beta1, beta2,
                   1 - beta2, bc2_sqrt, eps, lr / bc1)  # fmt: skip


register_backend("cuda", _CudaKernels())
