#!/usr/bin/env python3
"""Compare the reference model, loaded with the released GPT-2 small weights, with the
Hugging Face implementation on random tokens (needs the `compat` extra).

    uv run --extra compat python scripts/check_gpt2_logits.py > results/m0/gpt2_logit_agreement.txt
"""

import subprocess
import sys
from pathlib import Path

import torch
import transformers

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gptk.config import GPT2_VOCAB
from gptk.pretrained import load_gpt2

sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
print(f"# commit {sha} torch {torch.__version__} transformers {transformers.__version__}")
hf = transformers.GPT2LMHeadModel.from_pretrained("gpt2").eval()
ours = load_gpt2("gpt2")
for dt in (torch.float64, torch.float32):
    h, o = hf.to(dt), ours.to(dt)
    idx = torch.randint(0, GPT2_VOCAB, (2, 200), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        a = h(idx).logits
        b, _ = o(idx)
    d = (b[..., :GPT2_VOCAB].double() - a.double()).abs()
    pad_zero = bool((b[..., GPT2_VOCAB:] == 0).all())
    print(
        f"{str(dt)[6:]}: inputs 2x200 random tokens (seed 0); max |diff| {d.max().item():.3e}; "
        f"mean |diff| {d.mean().item():.3e}; max |logit| {a.abs().max().item():.2f}; "
        f"padded logits all zero: {pad_zero}"
    )
