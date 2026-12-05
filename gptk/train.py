"""Training loop: AdamW, warmup + cosine schedule, gradient clipping and accumulation, bf16
autocast on CUDA, periodic validation, and exact resume from checkpoints.

Usage (see `python -m gptk.train --help`):
    python -m gptk.train --data data/fineweb_edu --out runs/baseline --max-steps 4800
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from gptk.config import GPTConfig, flops_per_token
from gptk.data import TokenWindows, TrainBatches, shard_paths, val_batches
from gptk.model import GPT
from gptk.optim import OpsAdamW


@dataclass
class TrainConfig:
    data_dir: str = "data/fineweb_edu"
    out_dir: str = "runs/default"
    seed: int = 1337
    micro_batch: int = 16
    seq_len: int = 1024
    batch_tokens: int = 524_288  # tokens per optimizer step
    max_steps: int = 4800
    stop_at: int | None = None  # stop early (for resume tests) without changing the schedule
    warmup_steps: int = 200
    lr: float = 6e-4
    min_lr_frac: float = 0.1
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    grad_clip: float = 1.0
    val_every: int = 250
    val_windows: int = 2048
    ckpt_every: int = 250
    device: str = "auto"
    precision: str = "auto"  # "bf16" (autocast) or "fp32"; auto = bf16 on CUDA
    compile: bool = False
    ops: str = "torch"
    fused_adamw: bool = False  # torch's fused AdamW (CUDA only)
    adamw_backend: str = ""  # "" = torch.optim.AdamW, else the `adamw` op of this backend
    model: dict = field(default_factory=dict)  # GPTConfig overrides

    @property
    def accum(self) -> int:
        per_micro = self.micro_batch * self.seq_len
        if self.batch_tokens % per_micro:
            raise ValueError("batch_tokens must be a multiple of micro_batch * seq_len")
        return self.batch_tokens // per_micro


def lr_at(step: int, c: TrainConfig) -> float:
    """Linear warmup to c.lr over warmup_steps, then cosine decay to min_lr_frac · lr."""
    if step < c.warmup_steps:
        return c.lr * (step + 1) / c.warmup_steps
    if step >= c.max_steps:
        return c.lr * c.min_lr_frac
    progress = (step - c.warmup_steps) / max(1, c.max_steps - c.warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return c.lr * (c.min_lr_frac + (1.0 - c.min_lr_frac) * coeff)


def resolve_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------- checkpoints


def rng_state() -> dict:
    s = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        s["cuda"] = torch.cuda.get_rng_state_all()
    return s


def set_rng_state(s: dict) -> None:
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"])
    if "cuda" in s and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])


def save_checkpoint(
    path: Path, model: GPT, opt: torch.optim.Optimizer, step: int, cfg: TrainConfig, data_fp: dict
) -> None:
    """`step` is the next step to run. Written atomically (temp file + rename)."""
    state = {
        "step": step,
        "model": model.state_dict(),
        "optimizer": opt.state_dict(),
        "rng": rng_state(),
        "train_config": asdict(cfg),
        "model_config": model.cfg.to_dict(),
        "data": data_fp,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


# Settings that change the result of a run. Resuming with any of them changed is refused;
# the others (output paths, device, logging, validation and checkpoint cadence, stop_at, ops
# and AdamW backends) may change between the two halves of a run.
RESUME_INVARIANT = (
    "seed", "micro_batch", "seq_len", "batch_tokens", "max_steps", "warmup_steps", "lr",
    "min_lr_frac", "weight_decay", "beta1", "beta2", "eps", "grad_clip", "precision",
    "fused_adamw",
)  # fmt: skip


def load_checkpoint(
    path: Path, model: GPT, opt: torch.optim.Optimizer, data_fp: dict, cfg: TrainConfig
) -> int:
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state["data"] != data_fp:
        raise RuntimeError("checkpoint was made on a different dataset; refusing to resume")
    if state["model_config"] != model.cfg.to_dict():
        raise RuntimeError("checkpoint model config differs")
    old = state["train_config"]
    changed = [k for k in RESUME_INVARIANT if old[k] != getattr(cfg, k)]
    if changed:
        raise RuntimeError(f"training settings changed since the checkpoint: {changed}")
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["optimizer"])
    set_rng_state(state["rng"])
    return int(state["step"])


# ---------------------------------------------------------------- loop


@torch.no_grad()
def evaluate(
    model: GPT, windows: TokenWindows, c: TrainConfig, device: torch.device, autocast
) -> float:
    model.eval()
    total, count = 0.0, 0
    for x, y in val_batches(windows, c.micro_batch, c.val_windows):
        x, y = x.to(device), y.to(device)
        with autocast():
            _, loss = model(x, y)
        total += loss.item() * y.numel()
        count += y.numel()
    model.train()
    return total / count


def train(c: TrainConfig, log=print) -> dict:
    device = resolve_device(c.device)
    precision = c.precision
    if precision == "auto":
        precision = "bf16" if device.type == "cuda" else "fp32"
    if precision == "bf16":

        def autocast():
            return torch.autocast(device.type, dtype=torch.bfloat16)
    else:
        autocast = contextlib.nullcontext

    seed_everything(c.seed)
    out = Path(c.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    train_w = TokenWindows(shard_paths(c.data_dir, "train"), c.seq_len)
    val_w = TokenWindows(shard_paths(c.data_dir, "val"), c.seq_len)
    batches = TrainBatches(train_w, c.micro_batch, c.accum, c.seed)
    data_fp = {"train": train_w.fingerprint(), "val": val_w.fingerprint(), "seed": c.seed}

    mcfg = GPTConfig(**c.model)
    model = GPT(mcfg, ops_spec=c.ops).to(device)
    opt_kwargs = {"lr": c.lr, "betas": (c.beta1, c.beta2), "eps": c.eps}
    if c.adamw_backend:
        if c.fused_adamw:
            raise ValueError("fused_adamw and adamw_backend are alternatives; set one")
        opt = OpsAdamW(model.param_groups(c.weight_decay), c.adamw_backend, **opt_kwargs)
    else:
        if c.fused_adamw:
            opt_kwargs["fused"] = True
        else:
            opt_kwargs["foreach"] = False
        opt = torch.optim.AdamW(model.param_groups(c.weight_decay), **opt_kwargs)
    fwd = torch.compile(model) if c.compile else model

    ckpt_path = out / "ckpt.pt"
    start = 0
    if ckpt_path.exists():
        start = load_checkpoint(ckpt_path, model, opt, data_fp, c)
        log(f"resumed from {ckpt_path} at step {start}")
    else:
        (out / "config.json").write_text(
            json.dumps({"train": asdict(c), "model": mcfg.to_dict(), "data": data_fp}, indent=2)
        )

    log_path = out / "log.jsonl"
    fpt = flops_per_token(mcfg, c.seq_len)
    end = c.max_steps if c.stop_at is None else min(c.stop_at, c.max_steps)
    history = []
    with open(log_path, "a") as logf:
        for step in range(start, end):
            t0 = time.perf_counter()
            lr = lr_at(step, c)
            for g in opt.param_groups:
                g["lr"] = lr
            loss_sum = 0.0
            for m in range(c.accum):
                x, y = batches.get(step, m)
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                with autocast():
                    _, loss = fwd(x, y)
                (loss / c.accum).backward()
                loss_sum += loss.detach().float()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), c.grad_clip)
            opt.step()
            opt.zero_grad(set_to_none=True)
            train_loss = (loss_sum / c.accum).item()  # syncs the device
            if not math.isfinite(train_loss):
                raise FloatingPointError(f"non-finite loss {train_loss} at step {step}")
            dt = time.perf_counter() - t0
            rec = {
                "step": step,
                "loss": train_loss,
                "lr": lr,
                "grad_norm": norm.item(),
                "dt": dt,
                "tok_per_s": c.batch_tokens / dt,
                "flops_per_s": fpt * c.batch_tokens / dt,
            }
            last = step == c.max_steps - 1
            if c.val_every and ((step + 1) % c.val_every == 0 or last):
                rec["val_loss"] = evaluate(model, val_w, c, device, autocast)
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            history.append(rec)
            log(
                " ".join(
                    f"{k}={v:.5g}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()
                )
            )
            if c.ckpt_every and ((step + 1) % c.ckpt_every == 0 or step + 1 == end):
                save_checkpoint(ckpt_path, model, opt, step + 1, c, data_fp)
    return {"history": history, "model": model}


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    defaults = TrainConfig()
    for name, val in asdict(defaults).items():
        if name == "model":
            ap.add_argument(
                "--model",
                type=json.loads,
                default={},
                help="GPTConfig overrides as JSON, e.g. '{\"n_layer\": 2}'",
            )
        elif isinstance(val, bool):
            ap.add_argument(
                f"--{name.replace('_', '-')}", action=argparse.BooleanOptionalAction, default=val
            )
        else:
            typ = type(val) if val is not None else int
            ap.add_argument(f"--{name.replace('_', '-')}", type=typ, default=val)
    ap.add_argument("--data", dest="data_dir", default=argparse.SUPPRESS)
    ap.add_argument("--out", dest="out_dir", default=argparse.SUPPRESS)
    args = vars(ap.parse_args())
    train(TrainConfig(**args))


if __name__ == "__main__":
    main()
