"""Lane-by-lane emulation of csrc/attention_tc.cu (fwd_tc, dkdv_tc, dq_tc), to check its index
math, fragment layouts and masking before running it on a GPU.

mma.sync.m16n8k16 operand layouts are those of the PTX ISA (and of csrc/gemm.cu, which passed
its GPU tests): lane = 4g + qd;
  A (16x16): a0 = A[g][2qd..+1], a1 = A[g+8][2qd..], a2 = A[g][2qd+8..], a3 = A[g+8][2qd+8..]
  B (16x8):  b0 = B[2qd..+1][g], b1 = B[2qd+8..+9][g]
  C (16x8):  c0,c1 = C[g][2qd..+1], c2,c3 = C[g+8][2qd..+1]
Each kernel below mirrors the CUDA source statement by statement; global memory is a flat
float32 array of bf16-representable values, shared memory is numpy arrays of the same shape.
Barriers are implicit (each step runs to completion for all warps), so races are not modelled:
compute-sanitizer covers those on the GPU. Keep this file in step with the CUDA source.

    uv run python scripts/emulate_attention_tc.py  # also run by the CPU tests
"""

import math
import sys

import numpy as np

kB, kNW, kPad = 64, 4, 8
kTLd = kB + kPad
kThreads = kNW * 32
LOG2E = np.float32(1.4426950408889634)
LN2 = np.float32(0.6931471805599453)
F = np.float32


def bf16(x):
    x = np.asarray(x, dtype=np.float32)
    u = x.view(np.uint32).astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) >> 16 << 16
    return u.astype(np.uint32).view(np.float32)


def pack(lo, hi):
    return (float(bf16(lo)), float(bf16(hi)))


def ld32(mem, off):
    return (float(mem[off]), float(mem[off + 1]))


def mma(c, a, b):
    """c: [32][4] floats, a: [32][4] pairs, b: [32][2] pairs (one warp)."""
    A = np.zeros((16, 16), np.float64)
    B = np.zeros((16, 8), np.float64)
    C = np.zeros((16, 8), np.float64)
    for lane in range(32):
        g, q = lane // 4, lane % 4
        for j in range(2):
            A[g][2 * q + j] = a[lane][0][j]
            A[g + 8][2 * q + j] = a[lane][1][j]
            A[g][2 * q + 8 + j] = a[lane][2][j]
            A[g + 8][2 * q + 8 + j] = a[lane][3][j]
            B[2 * q + j][g] = b[lane][0][j]
            B[2 * q + 8 + j][g] = b[lane][1][j]
            C[g][2 * q + j] = c[lane][j]
            C[g + 8][2 * q + j] = c[lane][2 + j]
    C = (C + A @ B).astype(np.float32)
    for lane in range(32):
        g, q = lane // 4, lane % 4
        for j in range(2):
            c[lane][j] = C[g][2 * q + j]
            c[lane][2 + j] = C[g + 8][2 * q + j]


class Shape:
    def __init__(self, B, H, T, D, sb, sh, st):
        self.B, self.H, self.T, self.D, self.sb, self.sh, self.st = B, H, T, D, sb, sh, st


def in_off(s, bh, t):
    return (bh // s.H) * s.sb + (bh % s.H) * s.sh + t * s.st


def out_off(s, bh, t):
    return (bh * s.T + t) * s.D


def load_a(D, strided, src, s, bh, r0):
    a = [[[None] * 4 for _ in range(D // 16)] for _ in range(32)]
    for lane in range(32):
        g, qd = lane // 4, lane % 4
        for h in range(2):
            t = r0 + g + 8 * h
            row = in_off(s, bh, t) if strided else out_off(s, bh, t)
            for kk in range(D // 16):
                a[lane][kk][h] = ld32(src, row + kk * 16 + 2 * qd) if t < s.T else (0.0, 0.0)
                a[lane][kk][h + 2] = (
                    ld32(src, row + kk * 16 + 2 * qd + 8) if t < s.T else (0.0, 0.0)
                )
    return a


def frag_b(t, n, kk, g, qd):
    r = t[n * 8 + g]
    c = kk * 16 + 2 * qd
    return ((float(r[c]), float(r[c + 1])), (float(r[c + 8]), float(r[c + 9])))


def warp_b(t, n, kk):
    return [frag_b(t, n, kk, lane // 4, lane % 4) for lane in range(32)]


def chunks(D):
    return kB * D // 8 // kThreads


def fetch_tile(D, strided, src, s, bh, t0):
    """r[tid][i] = 8 values."""
    r = []
    for tid in range(kThreads):
        ri = []
        for i in range(chunks(D)):
            idx = tid + i * kThreads
            t, c = t0 + idx % kB, idx // kB * 8
            if t < s.T:
                base = (in_off(s, bh, t) if strided else out_off(s, bh, t)) + c
                ri.append(np.array(src[base : base + 8]))
            else:
                ri.append(np.zeros(8, np.float32))
        r.append(ri)
    return r


def stash_rows(D, r, dst):
    for tid in range(kThreads):
        for i in range(chunks(D)):
            idx = tid + i * kThreads
            dst[idx % kB, idx // kB * 8 : idx // kB * 8 + 8] = r[tid][i]


def stash_cols(D, r, dst):
    for tid in range(kThreads):
        for i in range(chunks(D)):
            idx = tid + i * kThreads
            t, c = idx % kB, idx // kB * 8
            for j in range(8):
                dst[c + j, t] = r[tid][i][j]


def store_acc(D, acc, mul0, mul1, out, s, bh, r0):
    for lane in range(32):
        g, qd = lane // 4, lane % 4
        for h in range(2):
            t = r0 + g + 8 * h
            if t >= s.T:
                continue
            mul = mul1[lane] if h else mul0[lane]
            row = out_off(s, bh, t)
            for n in range(D // 8):
                lo, hi = pack(F(acc[lane][n][2 * h]) * F(mul), F(acc[lane][n][2 * h + 1]) * F(mul))
                out[row + n * 8 + 2 * qd] = lo
                out[row + n * 8 + 2 * qd + 1] = hi


def shfl_xor(x, m):
    return [x[lane ^ m] for lane in range(32)]


def zeros_acc(n):
    return [[[0.0] * 4 for _ in range(n)] for _ in range(32)]


# ------------------------------------------------------------------ forward


def fwd_tc(D, q, k, v, o, lse, s, scale, grid_x, bx, bh):
    ks = np.zeros((kB, D + kPad), np.float32)
    vt = np.zeros((D, kTLd), np.float32)
    q0 = (grid_x - 1 - bx) * kB
    sl2 = F(scale) * LOG2E
    qa, acc, m, l, r0 = {}, {}, {}, {}, {}
    for w in range(kNW):
        r0[w] = q0 + w * 16
        qa[w] = load_a(D, True, q, s, bh, r0[w])
        acc[w] = zeros_acc(D // 8)
        m[w] = [[-np.inf, -np.inf] for _ in range(32)]
        l[w] = [[0.0, 0.0] for _ in range(32)]
    n_tiles = (min(q0 + kB, s.T) - 1) // kB + 1
    kr = fetch_tile(D, True, k, s, bh, 0)
    vr = fetch_tile(D, True, v, s, bh, 0)
    for jt in range(n_tiles):
        k0 = jt * kB
        stash_rows(D, kr, ks)
        stash_cols(D, vr, vt)
        if jt + 1 < n_tiles:
            kr = fetch_tile(D, True, k, s, bh, k0 + kB)
            vr = fetch_tile(D, True, v, s, bh, k0 + kB)
        for w in range(kNW):
            sc = zeros_acc(kB // 8)
            for n in range(kB // 8):
                for kk in range(D // 16):
                    mma(
                        [sc[ln][n] for ln in range(32)],
                        [qa[w][ln][kk] for ln in range(32)],
                        warp_b(ks, n, kk),
                    )
            need_mask = k0 + kB - 1 > r0[w] or k0 + kB > s.T
            mx = [[-np.inf, -np.inf] for _ in range(32)]
            for lane in range(32):
                g, qd = lane // 4, lane % 4
                for n in range(kB // 8):
                    for e in range(4):
                        key, row = k0 + n * 8 + 2 * qd + (e & 1), r0[w] + g + 8 * (e // 2)
                        x = F(sc[lane][n][e]) * sl2
                        if need_mask and not (key <= row and key < s.T):
                            x = F(-np.inf)
                        sc[lane][n][e] = x
                        mx[lane][e // 2] = max(mx[lane][e // 2], x)
            alpha = [[0.0, 0.0] for _ in range(32)]
            for h in range(2):
                col = [mx[ln][h] for ln in range(32)]
                col = [max(a, b) for a, b in zip(col, shfl_xor(col, 1), strict=True)]
                col = [max(a, b) for a, b in zip(col, shfl_xor(col, 2), strict=True)]
                for lane in range(32):
                    m_new = max(m[w][lane][h], col[lane])
                    if m_new == -np.inf:
                        m_new = 0.0
                    alpha[lane][h] = np.exp2(F(m[w][lane][h] - m_new))
                    m[w][lane][h] = m_new
            pa = [[[None] * 4 for _ in range(kB // 16)] for _ in range(32)]
            rs = [[0.0, 0.0] for _ in range(32)]
            for lane in range(32):
                mm = m[w][lane]
                for n in range(kB // 8):
                    p0, p1 = np.exp2(F(sc[lane][n][0] - mm[0])), np.exp2(F(sc[lane][n][1] - mm[0]))
                    p2, p3 = np.exp2(F(sc[lane][n][2] - mm[1])), np.exp2(F(sc[lane][n][3] - mm[1]))
                    rs[lane][0] += p0 + p1
                    rs[lane][1] += p2 + p3
                    pa[lane][n // 2][2 * (n % 2)] = pack(p0, p1)
                    pa[lane][n // 2][2 * (n % 2) + 1] = pack(p2, p3)
            for h in range(2):
                col = [rs[ln][h] for ln in range(32)]
                col = [a + b for a, b in zip(col, shfl_xor(col, 1), strict=True)]
                col = [a + b for a, b in zip(col, shfl_xor(col, 2), strict=True)]
                for lane in range(32):
                    l[w][lane][h] = l[w][lane][h] * alpha[lane][h] + col[lane]
            for lane in range(32):
                for i in range(D // 8 * 4):
                    acc[w][lane][i // 4][i % 4] *= alpha[lane][(i % 4) // 2]
            for n in range(D // 8):
                for kk in range(kB // 16):
                    mma(
                        [acc[w][ln][n] for ln in range(32)],
                        [pa[ln][kk] for ln in range(32)],
                        warp_b(vt, n, kk),
                    )
    for w in range(kNW):
        store_acc(
            D,
            acc[w],
            [1.0 / l[w][ln][0] for ln in range(32)],
            [1.0 / l[w][ln][1] for ln in range(32)],
            o,
            s,
            bh,
            r0[w],
        )
        for lane in range(32):
            g, qd = lane // 4, lane % 4
            if qd == 0:
                for h in range(2):
                    t = r0[w] + g + 8 * h
                    if t < s.T:
                        lse[bh * s.T + t] = m[w][lane][h] * LN2 + math.log(l[w][lane][h])


# ------------------------------------------------------------------ backward


def dkdv_tc(D, q, k, v, dout, lse, delta, dk, dv, s, scale, bx, bh):
    qs = np.zeros((kB, D + kPad), np.float32)
    dos = np.zeros((kB, D + kPad), np.float32)
    qt = np.zeros((D, kTLd), np.float32)
    dot = np.zeros((D, kTLd), np.float32)
    lse_s = np.zeros(kB, np.float32)
    delta_s = np.zeros(kB, np.float32)
    k0 = bx * kB
    sl2 = F(scale) * LOG2E
    ka, va, dka, dva, r0 = {}, {}, {}, {}, {}
    for w in range(kNW):
        r0[w] = k0 + w * 16
        ka[w] = load_a(D, True, k, s, bh, r0[w])
        va[w] = load_a(D, True, v, s, bh, r0[w])
        dka[w] = zeros_acc(D // 8)
        dva[w] = zeros_acc(D // 8)
    n_qt = (s.T + kB - 1) // kB

    def fetch(q0):
        qr = fetch_tile(D, True, q, s, bh, q0)
        dr = fetch_tile(D, False, dout, s, bh, q0)
        st = [
            (F(lse[bh * s.T + q0 + t]) * LOG2E, F(delta[bh * s.T + q0 + t]))
            if q0 + t < s.T
            else (0.0, 0.0)
            for t in range(kB)
        ]
        return qr, dr, st

    qr, dr, stats = fetch(k0)
    for it in range(k0 // kB, n_qt):
        q0 = it * kB
        stash_rows(D, qr, qs)
        stash_cols(D, qr, qt)
        stash_rows(D, dr, dos)
        stash_cols(D, dr, dot)
        for t in range(kB):
            lse_s[t], delta_s[t] = stats[t]
        if it + 1 < n_qt:
            qr, dr, stats = fetch(q0 + kB)
        for w in range(kNW):
            need_mask = q0 < r0[w] + 15 or q0 + kB > s.T or r0[w] + 16 > s.T
            for half in range(2):
                st = zeros_acc(4)
                dpt = zeros_acc(4)
                for n in range(4):
                    for kk in range(D // 16):
                        mma(
                            [st[ln][n] for ln in range(32)],
                            [ka[w][ln][kk] for ln in range(32)],
                            warp_b(qs, half * 4 + n, kk),
                        )
                        mma(
                            [dpt[ln][n] for ln in range(32)],
                            [va[w][ln][kk] for ln in range(32)],
                            warp_b(dos, half * 4 + n, kk),
                        )
                pa = [[[None] * 4 for _ in range(2)] for _ in range(32)]
                dsa = [[[None] * 4 for _ in range(2)] for _ in range(32)]
                for lane in range(32):
                    g, qd = lane // 4, lane % 4
                    for n in range(4):
                        p, ds = [0.0] * 4, [0.0] * 4
                        for e in range(4):
                            qc = (half * 4 + n) * 8 + 2 * qd + (e & 1)
                            qi, kj = q0 + qc, r0[w] + g + 8 * (e // 2)
                            with np.errstate(over="ignore"):
                                p[e] = np.exp2(F(st[lane][n][e]) * sl2 - lse_s[qc])
                            if need_mask and not (qi >= kj and qi < s.T and kj < s.T):
                                p[e] = F(0.0)
                            ds[e] = F(p[e]) * F(F(dpt[lane][n][e]) - delta_s[qc])
                        pa[lane][n // 2][2 * (n % 2)] = pack(p[0], p[1])
                        pa[lane][n // 2][2 * (n % 2) + 1] = pack(p[2], p[3])
                        dsa[lane][n // 2][2 * (n % 2)] = pack(ds[0], ds[1])
                        dsa[lane][n // 2][2 * (n % 2) + 1] = pack(ds[2], ds[3])
                for n in range(D // 8):
                    for kk in range(2):
                        mma(
                            [dva[w][ln][n] for ln in range(32)],
                            [pa[ln][kk] for ln in range(32)],
                            warp_b(dot, n, half * 2 + kk),
                        )
                        mma(
                            [dka[w][ln][n] for ln in range(32)],
                            [dsa[ln][kk] for ln in range(32)],
                            warp_b(qt, n, half * 2 + kk),
                        )
    for w in range(kNW):
        store_acc(D, dva[w], [1.0] * 32, [1.0] * 32, dv, s, bh, r0[w])
        store_acc(D, dka[w], [scale] * 32, [scale] * 32, dk, s, bh, r0[w])


def dq_tc(D, q, k, v, dout, lse, delta, dq, s, scale, grid_x, bx, bh):
    ks = np.zeros((kB, D + kPad), np.float32)
    vs = np.zeros((kB, D + kPad), np.float32)
    kt = np.zeros((D, kTLd), np.float32)
    q0 = (grid_x - 1 - bx) * kB
    sl2 = F(scale) * LOG2E
    qa, da, dqa, r0, lrow, drow = {}, {}, {}, {}, {}, {}
    for w in range(kNW):
        r0[w] = q0 + w * 16
        qa[w] = load_a(D, True, q, s, bh, r0[w])
        da[w] = load_a(D, False, dout, s, bh, r0[w])
        lrow[w], drow[w] = [], []
        for lane in range(32):
            g = lane // 4
            lr, dr_ = [], []
            for h in range(2):
                t = r0[w] + g + 8 * h
                lr.append(F(lse[bh * s.T + t]) * LOG2E if t < s.T else 0.0)
                dr_.append(F(delta[bh * s.T + t]) if t < s.T else 0.0)
            lrow[w].append(lr)
            drow[w].append(dr_)
        dqa[w] = zeros_acc(D // 8)
    n_tiles = (min(q0 + kB, s.T) - 1) // kB + 1
    kr = fetch_tile(D, True, k, s, bh, 0)
    vr = fetch_tile(D, True, v, s, bh, 0)
    for jt in range(n_tiles):
        k0 = jt * kB
        stash_rows(D, kr, ks)
        stash_cols(D, kr, kt)
        stash_rows(D, vr, vs)
        if jt + 1 < n_tiles:
            kr = fetch_tile(D, True, k, s, bh, k0 + kB)
            vr = fetch_tile(D, True, v, s, bh, k0 + kB)
        for w in range(kNW):
            need_mask = k0 + kB - 1 > r0[w] or k0 + kB > s.T or r0[w] + 16 > s.T
            for half in range(2):
                sc = zeros_acc(4)
                dp = zeros_acc(4)
                for n in range(4):
                    for kk in range(D // 16):
                        mma(
                            [sc[ln][n] for ln in range(32)],
                            [qa[w][ln][kk] for ln in range(32)],
                            warp_b(ks, half * 4 + n, kk),
                        )
                        mma(
                            [dp[ln][n] for ln in range(32)],
                            [da[w][ln][kk] for ln in range(32)],
                            warp_b(vs, half * 4 + n, kk),
                        )
                dsa = [[[None] * 4 for _ in range(2)] for _ in range(32)]
                for lane in range(32):
                    g, qd = lane // 4, lane % 4
                    for n in range(4):
                        ds = [0.0] * 4
                        for e in range(4):
                            h = e // 2
                            kj = k0 + (half * 4 + n) * 8 + 2 * qd + (e & 1)
                            qi = r0[w] + g + 8 * h
                            with np.errstate(over="ignore"):
                                p = np.exp2(F(sc[lane][n][e]) * sl2 - F(lrow[w][lane][h]))
                            if need_mask and not (kj <= qi and kj < s.T and qi < s.T):
                                p = F(0.0)
                            ds[e] = F(p) * F(F(dp[lane][n][e]) - F(drow[w][lane][h]))
                        dsa[lane][n // 2][2 * (n % 2)] = pack(ds[0], ds[1])
                        dsa[lane][n // 2][2 * (n % 2) + 1] = pack(ds[2], ds[3])
                for n in range(D // 8):
                    for kk in range(2):
                        mma(
                            [dqa[w][ln][n] for ln in range(32)],
                            [dsa[ln][kk] for ln in range(32)],
                            warp_b(kt, n, half * 2 + kk),
                        )
    for w in range(kNW):
        store_acc(D, dqa[w], [scale] * 32, [scale] * 32, dq, s, bh, r0[w])


# ------------------------------------------------------------------ check


def reference(q4, k4, v4, do4):
    """fp64 causal attention, forward and backward; inputs (B, H, T, D)."""
    D, T = q4.shape[-1], q4.shape[-2]
    scale = 1 / math.sqrt(D)
    S = np.einsum("bhid,bhjd->bhij", q4, k4) * scale
    S = np.where(np.tril(np.ones((T, T), bool)), S, -np.inf)
    lse = np.log(np.exp(S - S.max(-1, keepdims=True)).sum(-1)) + S.max(-1)
    P = np.exp(S - lse[..., None])
    O = P @ v4
    dV = np.einsum("bhij,bhid->bhjd", P, do4)
    dP = do4 @ np.swapaxes(v4, -1, -2)
    dS = P * (dP - (do4 * O).sum(-1, keepdims=True))
    dQ = dS @ k4 * scale
    dK = np.einsum("bhij,bhid->bhjd", dS, q4) * scale
    return O, lse, dQ, dK, dV


def run(B, H, T, D, seed):
    rng = np.random.default_rng(seed)
    C = H * D
    qkv = bf16(rng.standard_normal((B, T, 3 * C)).astype(np.float32))
    flat = qkv.reshape(-1)
    s = Shape(B, H, T, D, T * 3 * C, D, 3 * C)
    qf, kf, vf = flat, flat[C:], flat[2 * C :]  # q/k/v views share strides (model layout)

    def heads(i):
        return (
            qkv[..., i * C : (i + 1) * C]
            .reshape(B, T, H, D)
            .transpose(0, 2, 1, 3)
            .astype(np.float64)
        )

    q4, k4, v4 = heads(0), heads(1), heads(2)
    do4 = bf16(rng.standard_normal((B, H, T, D)).astype(np.float32)).astype(np.float64)
    dout = do4.astype(np.float32).reshape(-1)
    scale = 1.0 / math.sqrt(D)
    grid_x = (T + kB - 1) // kB

    o = np.zeros(B * H * T * D, np.float32)
    lse = np.zeros(B * H * T, np.float32)
    for bh in range(B * H):
        for bx in range(grid_x):
            fwd_tc(D, qf, kf, vf, o, lse, s, scale, grid_x, bx, bh)
    O, LSE, dQ, dK, dV = reference(q4, k4, v4, do4)
    # delta from the kernel's own (bf16) output, as attention.cu's delta_kernel does
    delta = (
        (dout.reshape(B * H, T, D).astype(np.float64) * o.reshape(B * H, T, D).astype(np.float64))
        .sum(-1)
        .astype(np.float32)
        .reshape(-1)
    )
    dq = np.zeros_like(o)
    dk = np.zeros_like(o)
    dv = np.zeros_like(o)
    for bh in range(B * H):
        for bx in range(grid_x):
            dkdv_tc(D, qf, kf, vf, dout, lse, delta, dk, dv, s, scale, bx, bh)
            dq_tc(D, qf, kf, vf, dout, lse, delta, dq, s, scale, grid_x, bx, bh)

    def err(got, ref):
        ref = ref.reshape(-1)
        return float(np.abs(got.astype(np.float64) - ref).max() / max(np.abs(ref).max(), 1e-30))

    def rnd(ref):  # error of merely rounding the reference to bf16
        return err(bf16(ref.reshape(-1).astype(np.float32)), ref)

    res = {
        "o": (err(o, O), rnd(O)),
        "lse": (err(lse, LSE), 0.0),
        "dq": (err(dq, dQ), rnd(dQ)),
        "dk": (err(dk, dK), rnd(dK)),
        "dv": (err(dv, dV), rnd(dV)),
    }
    ok = all(e < 0.03 for e, _ in res.values())
    line = " ".join(f"{n} {e:.2e} (bf16 rounding {r:.1e})" for n, (e, r) in res.items())
    print(f"B={B} H={H} T={T} D={D} seed={seed}: {line} -> {'OK' if ok else 'FAIL'}", flush=True)
    return ok


if __name__ == "__main__":
    cases = [(1, 2, 80, 32, 0), (1, 1, 64, 64, 1), (2, 1, 130, 64, 2), (1, 1, 17, 32, 3)]
    sys.exit(0 if all([run(*c) for c in cases]) else 1)
