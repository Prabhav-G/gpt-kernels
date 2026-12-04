"""Load the released GPT-2 small weights into `gptk.model.GPT`.

Used to check the reference model against an independent implementation (Hugging Face
`transformers`) and to give evaluations a known reference point. Needs the `compat` extra.
"""

from __future__ import annotations

import torch

from gptk.config import GPT2_VOCAB, GPTConfig
from gptk.model import GPT


def load_gpt2(name: str = "gpt2", ops_spec=None) -> GPT:
    from transformers import GPT2LMHeadModel

    hf = GPT2LMHeadModel.from_pretrained(name).eval()
    hc = hf.config
    cfg = GPTConfig(
        block_size=hc.n_positions,
        n_layer=hc.n_layer,
        n_head=hc.n_head,
        n_embd=hc.n_embd,
        ln_eps=hc.layer_norm_epsilon,
    )
    model = GPT(cfg, ops_spec=ops_spec).eval()
    sd = hf.state_dict()
    with torch.no_grad():
        # Padded vocabulary rows (50,257 and up) are zero: their logits are exactly 0, so any
        # evaluation must restrict the softmax to the real vocabulary (vocab_limit=50257).
        model.wte.weight.zero_()
        model.wte.weight[:GPT2_VOCAB].copy_(sd["transformer.wte.weight"])
        model.wpe.weight.copy_(sd["transformer.wpe.weight"])
        for i, blk in enumerate(model.blocks):
            p = f"transformer.h.{i}."
            # Hugging Face stores GPT-2 linear layers as Conv1D with weight shape (in, out).
            pairs = [
                (blk.ln1.weight, "ln_1.weight", False), (blk.ln1.bias, "ln_1.bias", False),
                (blk.qkv.weight, "attn.c_attn.weight", True),
                (blk.qkv.bias, "attn.c_attn.bias", False),
                (blk.attn_proj.weight, "attn.c_proj.weight", True),
                (blk.attn_proj.bias, "attn.c_proj.bias", False),
                (blk.ln2.weight, "ln_2.weight", False), (blk.ln2.bias, "ln_2.bias", False),
                (blk.fc.weight, "mlp.c_fc.weight", True), (blk.fc.bias, "mlp.c_fc.bias", False),
                (blk.mlp_proj.weight, "mlp.c_proj.weight", True),
                (blk.mlp_proj.bias, "mlp.c_proj.bias", False),
            ]  # fmt: skip
            for dst, key, transpose in pairs:
                src = sd[p + key]
                dst.copy_(src.T if transpose else src)
        model.ln_f.weight.copy_(sd["transformer.ln_f.weight"])
        model.ln_f.bias.copy_(sd["transformer.ln_f.bias"])
    return model
