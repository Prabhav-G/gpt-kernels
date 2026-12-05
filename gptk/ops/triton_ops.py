"""The `triton` backend: the same ops as csrc/, written in Triton.

Same algorithms as the CUDA kernels where Triton allows it, so the two can be compared: fp32
arithmetic on bf16/fp32 storage, two-pass LayerNorm statistics, online softmax for the
cross-entropy, deterministic two-stage column sums for the bias and LayerNorm parameter
gradients, and a single launch for AdamW over all parameters.
"""

from __future__ import annotations

import os

import torch

# Pin Triton's floating-point contraction (FMA fusion) to its current default, so results do
# not change when Triton 3.10 flips the default. Where contraction would break an exact
# cancellation, the kernel uses an explicitly rounded multiply instead (see _ln_bwd_dx).
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

if not torch.cuda.is_available():
    raise ImportError("CUDA is not available")

import triton
import triton.language as tl
from triton.language.extra import libdevice

from gptk.ops._functions import register_backend

_BETA = tl.constexpr(0.7978845608028654)  # sqrt(2 / pi)
_KAPPA = tl.constexpr(0.044715)
_ELEM_BLOCK = 1024


# ---------------------------------------------------------------- GELU


@triton.jit
def _gelu_fwd(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    inner = _BETA * (x + _KAPPA * x * x * x)
    y = 0.5 * x * (1.0 + libdevice.tanh(inner))
    tl.store(y_ptr + offs, y.to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _gelu_bwd(x_ptr, dy_ptr, dx_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    x2 = x * x
    t = libdevice.tanh(_BETA * (x + _KAPPA * x2 * x))
    d = 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * _BETA * (1.0 + 3.0 * _KAPPA * x2)
    tl.store(dx_ptr + offs, (dy * d).to(dx_ptr.dtype.element_ty), mask=mask)


# ---------------------------------------------------------------- bias + residual


@triton.jit
def _bias_residual_fwd(y_ptr, b_ptr, r_ptr, out_ptr, n, C, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    y = tl.load(y_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + offs % C, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(r_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + offs, (r + (y + b)).to(out_ptr.dtype.element_ty), mask=mask)


# ---------------------------------------------------------------- column sums (deterministic)

_CS_COLS = 64
_CS_ROWS = 16


def _colsum_chunks(rows: int) -> int:
    return max(1, min(128, triton.cdiv(rows, 64)))


@triton.jit
def _colsum_partial(g_ptr, x_ptr, mean_ptr, rstd_ptr, partial_ptr, rows, C, n_chunks,
                    LN: tl.constexpr, BR: tl.constexpr, BC: tl.constexpr):  # fmt: skip
    """Partial column sums of g (LN=False) or of (g * xhat, g) (LN=True) over one row chunk."""
    cb, chunk = tl.program_id(0), tl.program_id(1)
    cols = cb * BC + tl.arange(0, BC)
    cmask = cols < C
    per = tl.cdiv(rows, n_chunks)
    r0 = chunk * per
    r1 = tl.minimum(r0 + per, rows)
    acc0 = tl.zeros([BC], dtype=tl.float32)
    acc1 = tl.zeros([BC], dtype=tl.float32)
    for start in range(r0, r1, BR):
        r = start + tl.arange(0, BR)
        rmask = r < r1
        m2 = rmask[:, None] & cmask[None, :]
        idx = r.to(tl.int64)[:, None] * C + cols[None, :]
        g = tl.load(g_ptr + idx, mask=m2, other=0.0).to(tl.float32)
        if LN:
            x = tl.load(x_ptr + idx, mask=m2, other=0.0).to(tl.float32)
            mu = tl.load(mean_ptr + r, mask=rmask, other=0.0)
            rs = tl.load(rstd_ptr + r, mask=rmask, other=0.0)
            acc0 += tl.sum(g * ((x - mu[:, None]) * rs[:, None]), axis=0)
            acc1 += tl.sum(g, axis=0)
        else:
            acc0 += tl.sum(g, axis=0)
    tl.store(partial_ptr + chunk * C + cols, acc0, mask=cmask)
    if LN:
        tl.store(partial_ptr + (n_chunks + chunk) * C + cols, acc1, mask=cmask)


@triton.jit
def _colsum_final(partial_ptr, out_ptr, n_chunks, C, BC: tl.constexpr):
    cols = tl.program_id(0) * BC + tl.arange(0, BC)
    k = tl.program_id(1)
    cmask = cols < C
    acc = tl.zeros([BC], dtype=tl.float32)
    for j in range(0, n_chunks):
        acc += tl.load(partial_ptr + (k * n_chunks + j) * C + cols, mask=cmask, other=0.0)
    tl.store(out_ptr + k * C + cols, acc, mask=cmask)


def _colsum(g, x=None, mean=None, rstd=None):
    """fp32 column sums: of g, or (if x is given) LayerNorm's (dw, db) stacked as (2, C)."""
    C = g.shape[-1]
    rows = g.numel() // C if C else 0
    k = 2 if x is not None else 1
    n_chunks = _colsum_chunks(rows)
    partial = torch.empty(k * n_chunks, C, device=g.device, dtype=torch.float32)
    out = torch.empty(k, C, device=g.device, dtype=torch.float32)
    grid = (triton.cdiv(C, _CS_COLS), n_chunks)
    if x is None:
        _colsum_partial[grid](g, g, g, g, partial, rows, C, n_chunks, LN=False, BR=_CS_ROWS,
                              BC=_CS_COLS)  # fmt: skip
    else:
        _colsum_partial[grid](g, x, mean, rstd, partial, rows, C, n_chunks, LN=True,
                              BR=_CS_ROWS, BC=_CS_COLS)  # fmt: skip
    _colsum_final[(triton.cdiv(C, _CS_COLS), k)](partial, out, n_chunks, C, BC=_CS_COLS)
    return out


# ---------------------------------------------------------------- LayerNorm


@triton.jit
def _ln_fwd(x_ptr, w_ptr, b_ptr, y_ptr, mean_ptr, rstd_ptr, C, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < C
    x = tl.load(x_ptr + row * C + cols, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / C
    d = tl.where(mask, x - mean, 0.0)
    var = tl.sum(d * d, axis=0) / C  # two-pass, biased
    rstd = libdevice.rsqrt(var + eps)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(y_ptr + row * C + cols, (d * rstd * w + b).to(y_ptr.dtype.element_ty), mask=mask)
    tl.store(mean_ptr + row, mean)
    tl.store(rstd_ptr + row, rstd)


@triton.jit
def _ln_bwd_dx(dy_ptr, x_ptr, w_ptr, mean_ptr, rstd_ptr, dx_ptr, C, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < C
    dy = tl.load(dy_ptr + row * C + cols, mask=mask, other=0.0).to(tl.float32)
    x = tl.load(x_ptr + row * C + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    mu = tl.load(mean_ptr + row)
    rs = tl.load(rstd_ptr + row)
    xhat = (x - mu) * rs
    # mul_rn: no FMA contraction, so dxhat - mean(dxhat) cancels exactly where it should
    dxhat = libdevice.mul_rn(dy, w)
    a = tl.sum(dxhat, axis=0) / C
    b = tl.sum(dxhat * xhat, axis=0) / C
    dx = rs * (dxhat - a - xhat * b)
    tl.store(dx_ptr + row * C + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask)


def _ln_block(C: int) -> tuple[int, int]:
    block = triton.next_power_of_2(C)
    if block > 16384:
        raise ValueError(f"LayerNorm width {C} too large for the Triton kernel")
    warps = 4 if block <= 1024 else 8 if block <= 4096 else 16
    return block, warps


# ---------------------------------------------------------------- softmax + cross-entropy

_CE_BLOCK = 4096


@triton.jit
def _ce_fwd(logits_ptr, tgt_ptr, lse_ptr, row_loss_ptr, V, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    base = logits_ptr + row * V
    m = tl.full([], -float("inf"), tl.float32)
    s = tl.full([], 0.0, tl.float32)
    for start in range(0, V, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        x = tl.load(base + cols, mask=cols < V, other=-float("inf")).to(tl.float32)
        m_new = tl.maximum(m, tl.max(x, axis=0))
        s = s * tl.exp(m - m_new) + tl.sum(tl.exp(x - m_new), axis=0)
        m = m_new
    lse = m + tl.log(s)
    t = tl.load(tgt_ptr + row)
    xt = tl.load(base + t).to(tl.float32)
    tl.store(lse_ptr + row, lse)
    tl.store(row_loss_ptr + row, lse - xt)


@triton.jit
def _mean(v_ptr, out_ptr, n, BLOCK: tl.constexpr):
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(0, n, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        acc += tl.load(v_ptr + offs, mask=offs < n, other=0.0)
    tl.store(out_ptr, tl.sum(acc, axis=0) / n)


@triton.jit
def _ce_bwd(logits_ptr, tgt_ptr, lse_ptr, dloss_ptr, dlogits_ptr, rows, V, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    lse = tl.load(lse_ptr + row)
    t = tl.load(tgt_ptr + row)
    scale = tl.load(dloss_ptr) / rows
    for start in range(0, V, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        mask = cols < V
        x = tl.load(logits_ptr + row * V + cols, mask=mask, other=0.0).to(tl.float32)
        p = tl.exp(x - lse)
        d = (p - tl.where(cols == t, 1.0, 0.0)) * scale
        tl.store(dlogits_ptr + row * V + cols, d.to(dlogits_ptr.dtype.element_ty), mask=mask)


# ---------------------------------------------------------------- AdamW

_ADAMW_CHUNK = 16384
_ADAMW_BLOCK = 1024


@triton.jit
def _adamw(table_ptr, chunk_tensor_ptr, chunk_begin_ptr, decay, w1, beta2, w2, bc2_sqrt, eps,
           step_size, CHUNK: tl.constexpr, BLOCK: tl.constexpr):  # fmt: skip
    """One program per chunk. table: int64 rows (p, g, m, v, numel) per tensor."""
    chunk = tl.program_id(0)
    ti = tl.load(chunk_tensor_ptr + chunk).to(tl.int64)
    first = tl.load(chunk_begin_ptr + ti)
    p_ptr = tl.load(table_ptr + ti * 5 + 0).to(tl.pointer_type(tl.float32))
    g_ptr = tl.load(table_ptr + ti * 5 + 1).to(tl.pointer_type(tl.float32))
    m_ptr = tl.load(table_ptr + ti * 5 + 2).to(tl.pointer_type(tl.float32))
    v_ptr = tl.load(table_ptr + ti * 5 + 3).to(tl.pointer_type(tl.float32))
    n = tl.load(table_ptr + ti * 5 + 4)
    begin = (chunk - first).to(tl.int64) * CHUNK
    for start in range(0, CHUNK, BLOCK):
        offs = begin + start + tl.arange(0, BLOCK)
        mask = offs < n
        g = tl.load(g_ptr + offs, mask=mask, other=0.0)
        p = tl.load(p_ptr + offs, mask=mask, other=0.0) * decay
        m0 = tl.load(m_ptr + offs, mask=mask, other=0.0)
        m = m0 + w1 * (g - m0)
        v = tl.load(v_ptr + offs, mask=mask, other=0.0) * beta2 + w2 * g * g
        denom = tl.sqrt_rn(v) / bc2_sqrt + eps
        tl.store(p_ptr + offs, p + (-step_size) * (m / denom), mask=mask)
        tl.store(m_ptr + offs, m, mask=mask)
        tl.store(v_ptr + offs, v, mask=mask)


# ---------------------------------------------------------------- attention
# FlashAttention-2 style, causal. q, k, v share strides (sb, sh, st) with unit stride in the
# last dimension; o, dout, dq, dk, dv are contiguous (B, H, T, D); lse and delta are fp32.
# Products run on tensor cores for bf16 (P and dS rounded to bf16 first, as in the CUDA path);
# fp32 inputs use input_precision="ieee" so that no TF32 rounding is introduced.


@triton.jit
def _attn_fwd(q_ptr, k_ptr, v_ptr, o_ptr, lse_ptr, H, T, sb, sh, st, scale,
              D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, PREC: tl.constexpr):  # fmt: skip
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    base = (bh // H).to(tl.int64) * sb + (bh % H).to(tl.int64) * sh
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    row_ok = offs_m < T
    q = tl.load(q_ptr + base + offs_m[:, None] * st + offs_d[None, :], mask=row_ok[:, None],
                other=0.0)  # fmt: skip
    m_i = tl.full([BM], float("-inf"), tl.float32)
    l_i = tl.zeros([BM], tl.float32)
    acc = tl.zeros([BM, D], tl.float32)
    hi = tl.minimum((pid_m + 1) * BM, T)  # causal: no key past the block's last row
    for start_n in range(0, hi, BN):
        offs_n = start_n + tl.arange(0, BN)
        col_ok = offs_n < T
        kv_off = base + offs_n[:, None] * st + offs_d[None, :]
        k = tl.load(k_ptr + kv_off, mask=col_ok[:, None], other=0.0)
        v = tl.load(v_ptr + kv_off, mask=col_ok[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k), input_precision=PREC) * scale
        live = (offs_n[None, :] <= offs_m[:, None]) & col_ok[None, :]
        s = tl.where(live, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_new = tl.where(m_new == float("-inf"), 0.0, m_new)  # rows past T: all masked
        p = tl.exp(s - m_new[:, None])
        alpha = tl.exp(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, input_precision=PREC)
        m_i = m_new
    out = (bh.to(tl.int64) * T + offs_m[:, None]) * D + offs_d[None, :]
    tl.store(o_ptr + out, (acc / l_i[:, None]).to(o_ptr.dtype.element_ty), mask=row_ok[:, None])
    tl.store(lse_ptr + bh.to(tl.int64) * T + offs_m, m_i + tl.log(l_i), mask=row_ok)


@triton.jit
def _attn_delta(o_ptr, do_ptr, delta_ptr, rows, D: tl.constexpr, BR: tl.constexpr):
    offs_r = tl.program_id(0).to(tl.int64) * BR + tl.arange(0, BR)
    offs_d = tl.arange(0, D)
    mask = (offs_r < rows)[:, None]
    off = offs_r[:, None] * D + offs_d[None, :]
    o = tl.load(o_ptr + off, mask=mask, other=0.0).to(tl.float32)
    do = tl.load(do_ptr + off, mask=mask, other=0.0).to(tl.float32)
    tl.store(delta_ptr + offs_r, tl.sum(o * do, 1), mask=offs_r < rows)


@triton.jit
def _attn_bwd_dkdv(q_ptr, k_ptr, v_ptr, do_ptr, lse_ptr, delta_ptr, dk_ptr, dv_ptr, H, T, sb,
                   sh, st, scale, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                   PREC: tl.constexpr):  # fmt: skip
    """One program per key block; walks the query blocks from the diagonal down."""
    pid_n = tl.program_id(0)
    bh = tl.program_id(1)
    base = (bh // H).to(tl.int64) * sb + (bh % H).to(tl.int64) * sh
    obase = bh.to(tl.int64) * T
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_d = tl.arange(0, D)
    col_ok = offs_n < T
    kv_off = base + offs_n[:, None] * st + offs_d[None, :]
    k = tl.load(k_ptr + kv_off, mask=col_ok[:, None], other=0.0)
    v = tl.load(v_ptr + kv_off, mask=col_ok[:, None], other=0.0)
    dk = tl.zeros([BN, D], tl.float32)
    dv = tl.zeros([BN, D], tl.float32)
    lo = (pid_n * BN) // BM * BM
    for start_m in range(lo, T, BM):
        offs_m = start_m + tl.arange(0, BM)
        row_ok = offs_m < T
        q = tl.load(q_ptr + base + offs_m[:, None] * st + offs_d[None, :], mask=row_ok[:, None],
                    other=0.0)  # fmt: skip
        do = tl.load(do_ptr + (obase + offs_m[:, None]) * D + offs_d[None, :],
                     mask=row_ok[:, None], other=0.0)  # fmt: skip
        lse = tl.load(lse_ptr + obase + offs_m, mask=row_ok, other=0.0)
        delta = tl.load(delta_ptr + obase + offs_m, mask=row_ok, other=0.0)
        s_t = tl.dot(k, tl.trans(q), input_precision=PREC) * scale  # (BN, BM)
        live = (offs_m[None, :] >= offs_n[:, None]) & row_ok[None, :] & col_ok[:, None]
        p_t = tl.where(live, tl.exp(s_t - lse[None, :]), 0.0)
        dv += tl.dot(p_t.to(do.dtype), do, input_precision=PREC)
        dp_t = tl.dot(v, tl.trans(do), input_precision=PREC)
        ds_t = p_t * (dp_t - delta[None, :])
        dk += tl.dot(ds_t.to(q.dtype), q, input_precision=PREC)
    out = (obase + offs_n[:, None]) * D + offs_d[None, :]
    tl.store(dk_ptr + out, (dk * scale).to(dk_ptr.dtype.element_ty), mask=col_ok[:, None])
    tl.store(dv_ptr + out, dv.to(dv_ptr.dtype.element_ty), mask=col_ok[:, None])


@triton.jit
def _attn_bwd_dq(q_ptr, k_ptr, v_ptr, do_ptr, lse_ptr, delta_ptr, dq_ptr, H, T, sb, sh, st,
                 scale, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                 PREC: tl.constexpr):  # fmt: skip
    """One program per query block; walks the key blocks up to the diagonal."""
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    base = (bh // H).to(tl.int64) * sb + (bh % H).to(tl.int64) * sh
    obase = bh.to(tl.int64) * T
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    row_ok = offs_m < T
    q = tl.load(q_ptr + base + offs_m[:, None] * st + offs_d[None, :], mask=row_ok[:, None],
                other=0.0)  # fmt: skip
    do = tl.load(do_ptr + (obase + offs_m[:, None]) * D + offs_d[None, :], mask=row_ok[:, None],
                 other=0.0)  # fmt: skip
    lse = tl.load(lse_ptr + obase + offs_m, mask=row_ok, other=0.0)
    delta = tl.load(delta_ptr + obase + offs_m, mask=row_ok, other=0.0)
    dq = tl.zeros([BM, D], tl.float32)
    hi = tl.minimum((pid_m + 1) * BM, T)
    for start_n in range(0, hi, BN):
        offs_n = start_n + tl.arange(0, BN)
        col_ok = offs_n < T
        kv_off = base + offs_n[:, None] * st + offs_d[None, :]
        k = tl.load(k_ptr + kv_off, mask=col_ok[:, None], other=0.0)
        v = tl.load(v_ptr + kv_off, mask=col_ok[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k), input_precision=PREC) * scale
        live = (offs_n[None, :] <= offs_m[:, None]) & col_ok[None, :] & row_ok[:, None]
        p = tl.where(live, tl.exp(s - lse[:, None]), 0.0)
        dp = tl.dot(do, tl.trans(v), input_precision=PREC)
        ds = p * (dp - delta[:, None])
        dq += tl.dot(ds.to(k.dtype), k, input_precision=PREC)
    out = (obase + offs_m[:, None]) * D + offs_d[None, :]
    tl.store(dq_ptr + out, (dq * scale).to(dq_ptr.dtype.element_ty), mask=row_ok[:, None])


def _attn_config(q: torch.Tensor) -> dict:
    D = q.shape[-1]
    if D not in (32, 64, 128):
        raise ValueError("head size must be 32, 64 or 128")
    fp32 = q.dtype == torch.float32
    block = 32 if D * q.element_size() > 256 else 64  # fp32 with D=128: smaller tiles
    return {"D": D, "BM": block, "BN": block, "PREC": "ieee" if fp32 else "tf32",
            "num_warps": 4, "num_stages": 2}  # fmt: skip


# ---------------------------------------------------------------- the kernel set


class _TritonKernels:
    def __init__(self):
        self._adamw_key = None

    @staticmethod
    def gelu_fwd(x):
        y = torch.empty_like(x)
        n = x.numel()
        _gelu_fwd[(triton.cdiv(n, _ELEM_BLOCK),)](x, y, n, BLOCK=_ELEM_BLOCK)
        return y

    @staticmethod
    def gelu_bwd(x, dy):
        dx = torch.empty_like(x)
        n = x.numel()
        _gelu_bwd[(triton.cdiv(n, _ELEM_BLOCK),)](x, dy, dx, n, BLOCK=_ELEM_BLOCK)
        return dx

    @staticmethod
    def bias_residual_fwd(y, b, r):
        C = y.shape[-1]
        if b.shape != (C,) or r.shape != y.shape:
            raise ValueError("bias must be (C,) and residual the shape of y")
        dtype = torch.promote_types(torch.promote_types(y.dtype, b.dtype), r.dtype)
        out = torch.empty(y.shape, device=y.device, dtype=dtype)
        n = y.numel()
        _bias_residual_fwd[(triton.cdiv(n, _ELEM_BLOCK),)](y, b, r, out, n, C,
                                                           BLOCK=_ELEM_BLOCK)  # fmt: skip
        return out

    @staticmethod
    def colsum(g):
        return _colsum(g)[0]

    @staticmethod
    def layernorm_fwd(x, w, b, eps):
        C = x.shape[-1]
        if w.dtype != x.dtype or b.dtype != x.dtype:
            raise ValueError("x, weight and bias must have the same dtype")
        rows = x.numel() // C
        block, warps = _ln_block(C)
        y = torch.empty_like(x)
        mean = torch.empty(rows, device=x.device, dtype=torch.float32)
        rstd = torch.empty(rows, device=x.device, dtype=torch.float32)
        _ln_fwd[(rows,)](x, w, b, y, mean, rstd, C, eps, BLOCK=block, num_warps=warps)
        return y, mean, rstd

    @staticmethod
    def layernorm_bwd(dy, x, w, mean, rstd):
        C = x.shape[-1]
        rows = x.numel() // C
        block, warps = _ln_block(C)
        dx = torch.empty_like(x)
        _ln_bwd_dx[(rows,)](dy, x, w, mean, rstd, dx, C, BLOCK=block, num_warps=warps)
        dwdb = _colsum(dy, x, mean, rstd)
        return dx, dwdb[0], dwdb[1]

    @staticmethod
    def cross_entropy_fwd(logits, targets):
        rows, V = logits.shape
        lse = torch.empty(rows, device=logits.device, dtype=torch.float32)
        row_loss = torch.empty_like(lse)
        loss = torch.empty((), device=logits.device, dtype=torch.float32)
        _ce_fwd[(rows,)](logits, targets, lse, row_loss, V, BLOCK=_CE_BLOCK, num_warps=8)
        _mean[(1,)](row_loss, loss, rows, BLOCK=1024)
        return loss, lse

    @staticmethod
    def cross_entropy_bwd(logits, targets, lse, dloss):
        rows, V = logits.shape
        d = torch.empty_like(logits)
        _ce_bwd[(rows,)](logits, targets, lse, dloss, d, rows, V, BLOCK=_CE_BLOCK, num_warps=8)
        return d

    @staticmethod
    def attention_fwd(q, k, v):
        B, H, T, D = q.shape
        cfg = _attn_config(q)
        o = torch.empty((B, H, T, D), device=q.device, dtype=q.dtype)
        lse = torch.empty((B, H, T), device=q.device, dtype=torch.float32)
        if o.numel():
            sb, sh, st, _ = q.stride()
            grid = (triton.cdiv(T, cfg["BM"]), B * H)
            _attn_fwd[grid](q, k, v, o, lse, H, T, sb, sh, st, D**-0.5, **cfg)
        return o, lse

    @staticmethod
    def attention_bwd(q, k, v, o, dout, lse):
        B, H, T, D = q.shape
        cfg = _attn_config(q)
        dq, dk, dv = (torch.empty((B, H, T, D), device=q.device, dtype=q.dtype) for _ in "qkv")
        if not dq.numel():
            return dq, dk, dv
        rows = B * H * T
        delta = torch.empty_like(lse)
        _attn_delta[(triton.cdiv(rows, 32),)](o, dout, delta, rows, D=D, BR=32)
        sb, sh, st, _ = q.stride()
        scale = D**-0.5
        _attn_bwd_dkdv[(triton.cdiv(T, cfg["BN"]), B * H)](
            q, k, v, dout, lse, delta, dk, dv, H, T, sb, sh, st, scale, **cfg
        )
        _attn_bwd_dq[(triton.cdiv(T, cfg["BM"]), B * H)](
            q, k, v, dout, lse, delta, dq, H, T, sb, sh, st, scale, **cfg
        )
        return dq, dk, dv

    def _tables(self, params, grads, ms, vs):
        key = tuple((t.data_ptr(), t.numel()) for t in (*params, *grads, *ms, *vs))
        if key != self._adamw_key:
            rows, chunk_tensor, chunk_begin = [], [], []
            for i, (p, g, m, v) in enumerate(zip(params, grads, ms, vs, strict=True)):
                n = p.numel()
                if not (g.numel() == m.numel() == v.numel() == n):
                    raise ValueError("AdamW tensors differ in size")
                rows.append([p.data_ptr(), g.data_ptr(), m.data_ptr(), v.data_ptr(), n])
                chunk_begin.append(len(chunk_tensor))
                chunk_tensor += [i] * triton.cdiv(n, _ADAMW_CHUNK)
            dev = params[0].device
            self._table = torch.tensor(rows, dtype=torch.int64, device=dev)
            self._chunk_tensor = torch.tensor(chunk_tensor, dtype=torch.int32, device=dev)
            self._chunk_begin = torch.tensor(chunk_begin, dtype=torch.int32, device=dev)
            self._adamw_key = key
        return self._table, self._chunk_tensor, self._chunk_begin

    def adamw(self, params, grads, exp_avgs, exp_avg_sqs, step, lr, beta1, beta2, eps,
              weight_decay):  # fmt: skip
        if not params:
            return
        table, chunk_tensor, chunk_begin = self._tables(params, grads, exp_avgs, exp_avg_sqs)
        if chunk_tensor.numel() == 0:
            return
        # Python floats (double) become fp32 kernel arguments: rounded once, as in torch
        bc1 = 1 - beta1**step
        bc2_sqrt = (1 - beta2**step) ** 0.5
        _adamw[(chunk_tensor.numel(),)](
            table, chunk_tensor, chunk_begin, 1 - lr * weight_decay, 1 - beta1, beta2,
            1 - beta2, bc2_sqrt, eps, lr / bc1, CHUNK=_ADAMW_CHUNK, BLOCK=_ADAMW_BLOCK,
        )  # fmt: skip


register_backend("triton", _TritonKernels())
