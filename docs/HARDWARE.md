# Hardware

Every result in `RESULTS_LOG.md` names a hardware ID from this file. Datasheet peaks are dense
(no sparsity) and cited; clocks are measured with `nvidia-smi` on the day.

| ID | Machine | GPU | Driver | CUDA | Peak dense bf16 tensor (TFLOP/s) | Peak memory bandwidth (GB/s) | Datasheet source | Measured clocks (SM / memory, MHz) | Nsight Compute counters |
|---|---|---|---|---|---|---|---|---|---|
| HW-0 | Apple MacBook Air (M3, 24 GB) | none (CPU / MPS) | — | — | — | — | — | — | — |

Notes:
- HW-0 runs the CPU tests and the PyTorch reference model only. Nothing measured on it is a GPU performance claim.
