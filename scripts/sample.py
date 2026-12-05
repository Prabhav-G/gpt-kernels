"""Fixed-prompt samples from a trained checkpoint (PLAN.md, M5).

Runs on the CPU in fp32 with PyTorch ops, so the text depends only on the weights, the prompt,
the seed and the sampling settings below, not on the GPU or kernel backend used for training.

uv run python scripts/sample.py --checkpoint runs/m5_cuda/ckpt.pt --out results/.../samples_cuda.txt
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import tiktoken
import torch

from gptk.evaluate import load_checkpoint_model

PROMPTS = [
    "The water cycle is",
    "In 1905, Albert Einstein published",
    "To make a simple bread, you will need",
    "The main function of the heart is",
    "Once upon a time, in a small village,",
]
SEED = 1337
TEMPERATURE = 0.8
TOP_K = 200
NEW_TOKENS = 64


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    enc = tiktoken.get_encoding("gpt2")
    model = load_checkpoint_model(args.checkpoint).eval()
    lines = [
        f"checkpoint sha256: {hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()}",
        f"settings: seed {SEED} (reset for each prompt), temperature {TEMPERATURE}, "
        f"top_k {TOP_K}, {NEW_TOKENS} new tokens, CPU fp32, PyTorch ops",
        "",
    ]
    for i, prompt in enumerate(PROMPTS, 1):
        gen = torch.Generator().manual_seed(SEED)
        idx = torch.tensor([enc.encode(prompt)], dtype=torch.long)
        out = model.generate(
            idx,
            NEW_TOKENS,
            temperature=TEMPERATURE,
            top_k=TOP_K,
            generator=gen,
            vocab_limit=enc.n_vocab,
        )
        text = enc.decode(out[0].tolist())
        lines += [f"=== prompt {i}: {prompt!r}", text, ""]
    args.out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
