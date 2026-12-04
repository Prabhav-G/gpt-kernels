"""Op registry: each op has interchangeable `torch`, `cuda` and `triton` backends.

The model asks for an op by name and backend at construction time. Backends register their
implementations on import; a backend that cannot load (for example `cuda` on a Mac) raises a
clear error only when it is actually requested.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping

OPS = ("gelu", "bias_residual", "layernorm", "cross_entropy", "attention")
# Optimizer ops are registered the same way but are not part of a model's ops spec.
OPTIM_OPS = ("adamw",)
BACKENDS = ("torch", "cuda", "triton")

_BACKEND_MODULES = {
    "torch": "gptk.ops.torch_ops",
    "cuda": "gptk.ops.cuda_ops",
    "triton": "gptk.ops.triton_ops",
}

_registry: dict[tuple[str, str], Callable] = {}


def register(op: str, backend: str) -> Callable[[Callable], Callable]:
    if op not in OPS + OPTIM_OPS:
        raise ValueError(f"unknown op {op!r}")
    if backend not in BACKENDS:
        raise ValueError(f"unknown backend {backend!r}")

    def deco(fn: Callable) -> Callable:
        _registry[(op, backend)] = fn
        return fn

    return deco


def get(op: str, backend: str) -> Callable:
    if op not in OPS + OPTIM_OPS:
        raise ValueError(f"unknown op {op!r}; expected one of {OPS + OPTIM_OPS}")
    if backend not in BACKENDS:
        raise ValueError(f"unknown backend {backend!r}; expected one of {BACKENDS}")
    if (op, backend) not in _registry:
        try:
            importlib.import_module(_BACKEND_MODULES[backend])
        except ImportError as e:
            raise RuntimeError(f"backend {backend!r} is not available here: {e}") from e
    if (op, backend) not in _registry:
        raise NotImplementedError(f"op {op!r} has no {backend!r} implementation yet")
    return _registry[(op, backend)]


def parse_ops(spec: str | Mapping[str, str] | None) -> dict[str, str]:
    """Turn an ops spec into {op: backend}.

    Accepted forms: None or "torch" (everything torch); "cuda" (everything cuda);
    "cuda,attention=torch" (default backend, then per-op overrides); or a mapping.
    """
    if spec is None:
        return dict.fromkeys(OPS, "torch")
    if isinstance(spec, Mapping):
        out = dict.fromkeys(OPS, "torch")
        for op, be in spec.items():
            if op not in OPS or be not in BACKENDS:
                raise ValueError(f"bad ops entry {op}={be}")
            out[op] = be
        return out
    parts = [p.strip() for p in spec.split(",") if p.strip()]
    default = "torch"
    if parts and "=" not in parts[0]:
        default = parts.pop(0)
        if default not in BACKENDS:
            raise ValueError(f"unknown backend {default!r}")
    out = dict.fromkeys(OPS, default)
    for p in parts:
        op, _, be = p.partition("=")
        if op not in OPS or be not in BACKENDS:
            raise ValueError(f"bad ops entry {p!r}")
        out[op] = be
    return out
