"""Which CUDA attention path runs, and how fast: bf16 D=64 (tensor-core path if it applies),
fp32 D=64 and bf16 D=128 (SIMT path by construction)."""
import torch
from gptk import ops
from gptk.benchmark import time_fn
f = ops.get("attention", "cuda")
g = torch.Generator(device="cuda").manual_seed(0)
for dt, D, H in ((torch.bfloat16, 64, 12), (torch.float32, 64, 12), (torch.bfloat16, 128, 6)):
    q, k, v = (torch.randn(16, H, 1024, D, generator=g, device="cuda").to(dt) for _ in range(3))
    t = time_fn(lambda: f(q, k, v), warmup=3, runs=10, flush_l2=True)
    print(f"cuda attention fwd {str(dt):>15} D={D:<3} H={H:<2} median {t.median_ms:8.3f} ms")
