# Hardware

Every result in `RESULTS_LOG.md` names a hardware ID from this file. Datasheet peaks are dense
(no sparsity) and cited; clocks are measured with `nvidia-smi` on the day.

| ID | Machine | GPU | Driver | CUDA | Peak dense bf16 tensor (TFLOP/s) | Peak memory bandwidth (GB/s) | Datasheet source | Measured clocks (SM / memory, MHz) | Nsight Compute counters |
|---|---|---|---|---|---|---|---|---|---|
| HW-0 | Apple MacBook Air (M3, 24 GB) | none (CPU / MPS) | — | — | — | — | — | — | — |
| HW-1 | RunPod community pod | NVIDIA GeForce RTX 4090 (24 GB) | on the day | on the day | 165.2 (fp32 accumulate) | 1008 | [Ada architecture whitepaper](https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf), appendix table | on the day | on the day |
| HW-2 | RunPod pod | NVIDIA H100 SXM5 (80 GB) | on the day | on the day | 989.5 (1,979 with sparsity, halved) | 3350 | [H100 datasheet](https://www.nvidia.com/en-us/data-center/h100/) | on the day | on the day |

Notes:
- HW-0 runs the CPU tests and the PyTorch reference model only. Nothing measured on it is a GPU performance claim.
- HW-1 and HW-2 peaks were entered before first use, so that the session scripts can compute
  MFU. They must be checked against the cited documents on the day, together with the measured
  columns; any correction is added as a dated note here, not made silently.
- HW-1: 165.2 TFLOP/s is the GeForce rate for bf16 with fp32 accumulation (what cuBLAS and
  PyTorch autocast use); the fp16-accumulate rate is twice that and is not used here.
- HW-2: the H100 datasheet quotes bf16 with sparsity; the dense peak is half. H100 PCIe and
  NVL variants have lower peaks and need their own IDs.
