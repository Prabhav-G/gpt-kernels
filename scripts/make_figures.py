"""README figures, drawn only from committed raw results (each figure names its log IDs).

uv run --extra plots python scripts/make_figures.py   # writes docs/figures/*.png
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "docs" / "figures"

# One colour per backend in every figure (blue / orange / aqua checked for colour-blind
# separation); torch.compile is a neutral grey reference.
COLOR = {"torch": "#2a78d6", "cuda": "#eb6834", "triton": "#1baf7a", "compile": "#8a8984"}
NAME = {
    "torch": "PyTorch",
    "compile": "torch.compile",
    "cuda": "CUDA (this project)",
    "triton": "Triton (this project)",
}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
PEAK_TFLOPS = 165.2  # HW-1, docs/HARDWARE.md

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
    }
)


def rows(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def save(fig, name: str, source: str) -> None:
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.text(0.01, 0.01, f"Source: {source}", fontsize=7.5, color=MUTED, ha="left", va="bottom")
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", OUT / name)


def bars(ax, groups, series, value, label_fmt="{:.0f}") -> None:
    """Grouped bars: groups on x, one bar per series key, value(group, key) -> float | None."""
    width = 0.8 / len(series)
    for i, key in enumerate(series):
        xs, ys = [], []
        for g, grp in enumerate(groups):
            v = value(grp, key)
            if v is not None:
                xs.append(g - 0.4 + width * (i + 0.5))
                ys.append(v)
        b = ax.bar(xs, ys, width * 0.9, color=COLOR[key], label=NAME[key])
        ax.bar_label(b, [label_fmt.format(y) for y in ys], fontsize=6.5, color=MUTED, padding=1)
    ax.set_xticks(range(len(groups)))


def loss_curves() -> None:
    d = RES / "2026-12-05-rtx4090-s5"
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10, 3.8), width_ratios=[1.6, 1])
    for arm, key in (("baseline", "torch"), ("cuda", "cuda")):
        log = [json.loads(line) for line in open(d / f"m5_{arm}" / "log.jsonl")]
        tr = [r for r in log if "loss" in r]
        va = [r for r in log if "val_loss" in r]
        k = 50  # moving average of the training loss over 50 steps
        sm = [sum(r["loss"] for r in tr[i - k : i]) / k for i in range(k, len(tr) + 1)]
        label = "PyTorch baseline" if arm == "baseline" else "custom CUDA kernels"
        tok = 524288 / 1e9
        ax.plot(
            [tr[i - 1]["step"] * tok for i in range(k, len(tr) + 1)],
            sm,
            lw=1.2,
            color=COLOR[key],
            alpha=0.6,
            label=f"{label}, train (50-step mean)",
        )
        ax.plot(
            [r["step"] * tok for r in va],
            [r["val_loss"] for r in va],
            "o-",
            ms=4,
            lw=2,
            color=COLOR[key],
            label=f"{label}, validation",
        )
        late = [r for r in va if r["step"] >= 2249]
        ax2.plot(
            [r["step"] * tok for r in late],
            [r["val_loss"] for r in late],
            "o-",
            ms=4,
            lw=2,
            color=COLOR[key],
            label=label,
        )
    ax.set(
        xlabel="tokens seen (billions)",
        ylabel="loss (nats/token)",
        ylim=(3.0, 6.0),
        title="M5: GPT-2 small, 2.52B tokens",
    )
    ax.legend(fontsize=7.5)
    ax2.set(xlabel="tokens seen (billions)", title="validation loss, second half")
    ax2.legend(fontsize=7.5)
    save(
        fig,
        "m5_loss.png",
        "R-030, R-031 (results/2026-12-05-rtx4090-s5/m5_*/log.jsonl); one run per arm",
    )


def kernel_bandwidth() -> None:
    r = rows(RES / "2026-12-05-rtx4090" / "kernels.csv")
    ops = [
        ("gelu", "GELU"),
        ("bias_residual", "bias +\nresidual"),
        ("layernorm", "LayerNorm"),
        ("cross_entropy", "softmax +\ncross-entropy"),
        ("adamw", "AdamW"),
    ]
    names = {x["op"] for x in r}
    ops = [(o, n) for o, n in ops if o in names]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, phase in zip(axes, ("forward", "backward"), strict=True):

        def ph(op, phase=phase):
            return "step" if op == "adamw" and phase == "forward" else phase

        groups = [o for o, _ in ops if any(x["op"] == o and x["phase"] == ph(o) for x in r)]

        def val(op, key, ph=ph):
            want = "torch_fused" if op == "adamw" and key == "torch" else key
            for x in r:
                if x["op"] == op and x["phase"] == ph(op) and x["backend"] == want:
                    return float(x["pct_peak_bw"])
            return None

        bars(ax, groups, ["torch", "compile", "cuda", "triton"], val)
        ax.set_xticklabels([dict(ops)[g] for g in groups], fontsize=8)
        ax.set(
            title="backward" if phase == "backward" else "forward (AdamW: one step, fused)",
            ylim=(0, 105),
        )
    axes[0].set_ylabel("% of peak memory bandwidth (1008 GB/s)")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        ncol=4,
        fontsize=8,
        bbox_to_anchor=(0.5, 1.06),
    )
    save(
        fig,
        "kernels_bandwidth.png",
        "R-012 (results/2026-12-05-rtx4090/kernels.csv); "
        "minimum bytes moved, so backward figures understate traffic for every backend",
    )


def gemm() -> None:
    r = rows(RES / "2026-12-05-rtx4090-m3" / "gemm.csv")
    shapes = list(dict.fromkeys(x["shape"] for x in r))
    impls = [
        ("torch", "cuBLAS (via PyTorch)", COLOR["torch"]),
        ("triton", "Triton, autotuned", COLOR["triton"]),
        ("cuda_tc", "CUDA mma.sync", COLOR["cuda"]),
        ("cuda_reg", "CUDA register-blocked", "#f3a27f"),
        ("cuda_smem", "CUDA shared-memory tiled", "#f8c9b4"),
    ]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    width = 0.8 / len(impls)
    for i, (impl, label, color) in enumerate(impls):
        ys = [
            next(
                (float(x["pct_peak_bf16"]) for x in r if x["shape"] == s and x["impl"] == impl),
                None,
            )
            for s in shapes
        ]
        xs = [g - 0.4 + width * (i + 0.5) for g in range(len(shapes))]
        b = ax.bar(xs, ys, width * 0.9, color=color, label=label)
        ax.bar_label(b, [f"{y:.0f}" for y in ys], fontsize=7, color=MUTED, padding=1)
    ax.set_xticks(range(len(shapes)))
    ax.set_xticklabels([s.replace("_", " ") for s in shapes])
    ax.set(
        ylabel="% of 165.2 TFLOP/s (bf16)",
        ylim=(0, 115),
        title="GEMM study at the model's shapes (M = 16,384)",
    )
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="upper center",
        ncol=5,
        fontsize=8,
        bbox_to_anchor=(0.5, 1.06),
    )
    save(
        fig,
        "gemm.png",
        "R-019 (results/2026-12-05-rtx4090-m3/gemm.csv); above 100% means "
        "the clock ran above the boost clock the peak assumes",
    )


def attention() -> None:
    old = rows(RES / "2026-12-05-rtx4090-m3" / "attention.csv")
    new = rows(RES / "2026-12-05-rtx4090-s4" / "attention.csv")
    entries = [
        ("PyTorch SDPA", new, "torch", COLOR["torch"]),
        ("Triton", new, "triton", COLOR["triton"]),
        ("CUDA, rewrite\n(mma.sync, R-027)", new, "cuda", COLOR["cuda"]),
        ("CUDA, first version\n(WMMA, R-018)", old, "cuda", "#f8c9b4"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for ax, phase in zip(axes, ("forward", "backward"), strict=True):
        labels, vals, colors = [], [], []
        for label, src, be, c in entries:
            x = next(x for x in src if x["backend"] == be and x["phase"] == phase)
            labels.append(label)
            vals.append(float(x["median_ms"]))
            colors.append(c)
        b = ax.barh(range(len(vals)), vals, color=colors, height=0.6)
        ax.bar_label(b, [f"{v:.2f} ms" for v in vals], fontsize=8, color=MUTED, padding=2)
        ax.set_yticks(range(len(vals)))
        ax.set_yticklabels(labels if phase == "forward" else [], fontsize=8)
        ax.invert_yaxis()
        ax.set_xscale("log")
        ax.set_xlim(0.1, 40)
        ax.set(xlabel="median time, ms (log scale)", title=phase)
        ax.grid(axis="y", visible=False)
    save(
        fig,
        "attention.png",
        "R-027 (results/2026-12-05-rtx4090-s4/attention.csv) and R-018 "
        "(results/2026-12-05-rtx4090-m3/attention.csv); causal, B 16, H 12, T 1024, D 64, bf16",
    )


def throughput() -> None:
    d = RES / "2026-12-05-rtx4090-s4"
    configs = [
        ("cuda", "all ops CUDA", "cuda"),
        ("cuda_attention_torch", "CUDA ops,\nSDPA attention", "cuda"),
        ("torch_attention_cuda", "PyTorch ops,\nCUDA attention", "cuda"),
        ("triton", "all ops Triton", "triton"),
        ("triton_attention_torch", "Triton ops,\nSDPA attention", "triton"),
        ("torch_attention_triton", "PyTorch ops,\nTriton attention", "triton"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, mode in zip(axes, ("eager", "compile"), strict=True):
        vals = []
        for suffix, _, _ in configs:
            x = rows(d / f"tp_{mode}_mb16_fused_{suffix}.csv")[0]
            vals.append((float(x["tok_per_s_median"]) / 1e3, float(x["mfu_pct"])))
        ax.barh(
            range(len(vals)),
            [v for v, _ in vals],
            color=[COLOR[c] for _, _, c in configs],
            height=0.6,
        )
        for i, (v, m) in enumerate(vals):
            ax.text(
                v - 2,
                i,
                f"{v:.0f}k ({m:.0f}% MFU)",
                ha="right",
                va="center",
                fontsize=7.5,
                color="white",
            )
        ax.axvline(127.129, color=COLOR["compile"], lw=1.5, ls="--")
        ax.set_yticks(range(len(vals)))
        ax.set_yticklabels([n.replace("\n", " ") for _, n, _ in configs], fontsize=8)
        ax.invert_yaxis()
        ax.set(
            xlim=(0, 150),
            xlabel="training throughput, thousand tok/s",
            title="eager" if mode == "eager" else "torch.compile",
        )
        ax.grid(axis="y", visible=False)
    axes[1].text(
        128.5,
        5.3,
        "dashed: PyTorch + torch.compile,\n127k (R-007, other host)",
        fontsize=7,
        color=MUTED,
        va="center",
    )
    save(
        fig,
        "throughput.png",
        "R-027 (results/2026-12-05-rtx4090-s4/tp_*.csv; a loaded shared "
        "host); reference line R-007. Micro-batch 16, fused AdamW, bf16 autocast",
    )


def equivalence() -> None:
    # Values as printed by gptk.equivalence (results/2026-12-05-rtx4090-s4/m4_equivalence.txt).
    text = (RES / "2026-12-05-rtx4090-s4" / "m4_equivalence.txt").read_text()
    found = {}
    for line in text.splitlines():
        line = line.strip()
        for be in ("cuda", "triton"):
            if line.startswith(f"{be}: mean diff"):
                mean = float(line.split("mean diff ")[1].split()[0])
                lo, hi = line.split("CI [")[1].split("]")[0].split(", ")
                found[be] = (mean, float(lo), float(hi))
    fig, ax = plt.subplots(figsize=(8, 2.8))
    ax.axvspan(-0.02, 0.02, color="#eef4fc", zorder=0)
    ax.axvline(0, color=MUTED, lw=0.8)
    for i, be in enumerate(("cuda", "triton")):
        m, lo, hi = found[be]
        ax.plot([lo, hi], [i, i], color=COLOR[be], lw=2.5)
        ax.plot([m], [i], "o", color=COLOR[be], ms=8)
        ax.text(
            hi + 0.002,
            i,
            f"mean {m:+.5f}, 90% CI [{lo:+.5f}, {hi:+.5f}]",
            va="center",
            fontsize=8,
            color=INK,
        )
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["CUDA − PyTorch", "Triton − PyTorch"])
    ax.set_ylim(-0.6, 1.6)
    ax.invert_yaxis()
    ax.set_xlim(-0.045, 0.1)
    ax.set_xlabel("difference in final validation loss after 200 steps (nats), 3 seeds")
    ax.text(0, -0.45, "pre-registered margin ±0.02", ha="center", fontsize=8, color=MUTED)
    ax.grid(axis="y", visible=False)
    save(
        fig,
        "m4_equivalence.png",
        "R-028 (results/2026-12-05-rtx4090-s4/m4_equivalence.txt); "
        "neither interval fits inside the margin, so equivalence is not shown",
    )


if __name__ == "__main__":
    loss_curves()
    kernel_bandwidth()
    gemm()
    attention()
    throughput()
    equivalence()
