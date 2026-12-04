"""Evaluate a model on the downstream tasks (docs/DESIGN.md section 8).

python -m gptk.evaluate --gpt2 --out results/m1/gpt2_evals.json      # released GPT-2 small
python -m gptk.evaluate --checkpoint runs/main/ckpt.pt --out ...      # a trained run
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import tiktoken
import torch

from gptk.benchmark import environment
from gptk.config import GPTConfig
from gptk.eval_data import TASKS, load
from gptk.evals import evaluate_last_word, evaluate_mc
from gptk.model import GPT


def load_checkpoint_model(path: Path, ops_spec: str | None = None) -> GPT:
    state = torch.load(path, map_location="cpu", weights_only=False)
    model = GPT(GPTConfig(**state["model_config"]), ops_spec=ops_spec)
    model.load_state_dict(state["model"])
    return model


def run(model: GPT, tasks, raw_dir: Path, device, limit: int | None = None, log=print) -> dict:
    enc = tiktoken.get_encoding("gpt2")
    model = model.to(device).eval()
    out = {}
    for task in tasks:
        items = load(task, raw_dir)[:limit]
        t0 = time.time()
        if task == "lambada":
            r = evaluate_last_word(model, items, enc, device, log)
        else:
            r = evaluate_mc(model, items, enc, device, log)
        out[task] = asdict(r) | {"seconds": round(time.time() - t0, 1)}
        log(f"{task}: {out[task]}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--gpt2", action="store_true", help="released GPT-2 small weights")
    src.add_argument("--checkpoint", type=Path)
    ap.add_argument("--tasks", default=",".join(TASKS))
    ap.add_argument("--raw-dir", type=Path, default=Path("data/evals/raw"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--limit", type=int, default=None, help="first N items (smoke tests only)")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    if a.gpt2:
        from gptk.pretrained import load_gpt2

        model, source = load_gpt2("gpt2"), "released GPT-2 small (Hugging Face 'gpt2')"
    else:
        model, source = load_checkpoint_model(a.checkpoint), str(a.checkpoint)
    torch.manual_seed(0)
    res = run(model, a.tasks.split(","), a.raw_dir, torch.device(a.device), a.limit)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        report = {"model": source, "device": a.device, "limit": a.limit, "results": res,
                  "environment": environment()}  # fmt: skip
        a.out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
