# Hardware

Every result in `RESULTS_LOG.md` names a hardware ID from this file. Datasheet peaks are dense
(no sparsity) and cited; clocks are measured with `nvidia-smi` on the day.

| ID | Machine | GPU | Driver | CUDA | Peak dense bf16 tensor (TFLOP/s) | Peak memory bandwidth (GB/s) | Datasheet source | Measured clocks (SM / memory, MHz) | Nsight Compute counters |
|---|---|---|---|---|---|---|---|---|---|
| HW-0 | Apple MacBook Air (M3, 24 GB) | none (CPU / MPS) | — | — | — | — | — | — | — |
| HW-1 | Runpod pod (Secure Cloud, US-NC-1, 2026-12-05) | NVIDIA GeForce RTX 4090 (24 GB) | 595.112.07 | 13.2 (driver); PyTorch 2.15.0+cu132; nvcc 13.2 installed on the pod | 165.2 (fp32 accumulate) | 1008 | [Ada architecture whitepaper](https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf), appendix table | max 3105 / 10501; 2520 / 10251 after the throughput sweep; clocks cannot be locked (no permission) | blocked (`ERR_NVGPUCTRPERM`) |

Notes:
- HW-0 runs the CPU tests and the PyTorch reference model only. Nothing measured on it is a GPU performance claim.
- HW-1 peaks were entered before first use, so that the session scripts can compute
  MFU. The measured columns were filled in on 2026-12-05 (results/2026-12-05-rtx4090/env.txt).
  The 165.2 and 1008 figures are still to be checked against the whitepaper's own appendix
  table (so far they come from a third-party copy of it); any correction is added as a dated
  note here, not made silently.
- HW-1 clocks are not locked (the pod does not allow it), so timings include boost-clock
  variation; the measured clocks are recorded with every result.
- HW-1: 165.2 TFLOP/s is the GeForce rate for bf16 with fp32 accumulation (what cuBLAS and
  PyTorch autocast use); the fp16-accumulate rate is twice that and is not used here.
