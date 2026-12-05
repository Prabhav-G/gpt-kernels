"""Kernel names launched by the CUDA attention backend, bf16 D=64, forward and backward."""
import torch
from torch.profiler import ProfilerActivity, profile
from gptk import ops
f = ops.get("attention", "cuda")
g = torch.Generator(device="cuda").manual_seed(0)
q, k, v = (torch.randn(16, 12, 1024, 64, generator=g, device="cuda").to(torch.bfloat16)
           .requires_grad_(True) for _ in range(3))
f(q, k, v).sum().backward()
torch.cuda.synchronize()
with profile(activities=[ProfilerActivity.CUDA]) as p:
    f(q, k, v).backward(torch.ones(16, 12, 1024, 64, device="cuda", dtype=torch.bfloat16))
    torch.cuda.synchronize()
for e in p.key_averages():
    if "gptk" in e.key or "fwd" in e.key or "dq" in e.key or "dkdv" in e.key:
        print(f"{e.key[:90]:<90} {e.device_time_total / 1e3:9.3f} ms x{e.count}")
