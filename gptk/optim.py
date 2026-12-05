"""AdamW whose update runs through a registered `adamw` op (torch, cuda or triton backend).

Same hyperparameters, parameter groups and per-parameter state layout as torch.optim.AdamW
(`step`, `exp_avg`, `exp_avg_sq`), so a checkpoint made with one loads into the other. Each
parameter group is updated by one call of the op (one kernel launch for the fused backends).
"""

from __future__ import annotations

import torch

from gptk import ops


class OpsAdamW(torch.optim.Optimizer):
    def __init__(self, params, backend: str, lr: float = 1e-3, betas=(0.9, 0.999),
                 eps: float = 1e-8, weight_decay: float = 1e-2):  # fmt: skip
        defaults = {"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay}
        super().__init__(params, defaults)
        self.backend = backend
        self._update = ops.get("adamw", backend)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            ps, gs, ms, vs, steps = [], [], [], [], set()
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.grad.is_sparse:
                    raise RuntimeError("OpsAdamW does not support sparse gradients")
                st = self.state[p]
                if not st:
                    st["step"] = torch.tensor(0.0)
                    st["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    st["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                st["step"] += 1
                steps.add(float(st["step"]))
                ps.append(p)
                gs.append(p.grad)
                ms.append(st["exp_avg"])
                vs.append(st["exp_avg_sq"])
            if not ps:
                continue
            if len(steps) != 1:  # one op call per group needs one step count
                raise RuntimeError("parameters in one group have different step counts")
            beta1, beta2 = group["betas"]
            self._update(ps, gs, ms, vs, int(steps.pop()), group["lr"], beta1, beta2,
                         group["eps"], group["weight_decay"])  # fmt: skip
        return loss
