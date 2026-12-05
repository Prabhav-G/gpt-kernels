# Hardware

Every result in `RESULTS_LOG.md` names a hardware ID from this file. Datasheet peaks are dense
(no sparsity) and cited; clocks are measured with `nvidia-smi` on the day.

| ID | Machine | GPU | Driver | CUDA | Peak dense bf16 tensor (TFLOP/s) | Peak memory bandwidth (GB/s) | Datasheet source | Measured clocks (SM / memory, MHz) | Nsight Compute counters |
|---|---|---|---|---|---|---|---|---|---|
| HW-0 | Apple MacBook Air (M3, 24 GB) | none (CPU / MPS) | — | — | — | — | — | — | — |
| HW-1 | Runpod pod (Secure Cloud, US-NC-1, 2026-12-05) | NVIDIA GeForce RTX 4090 (24 GB) | 595.112.07 | 13.2 (driver); PyTorch 2.15.0+cu132; nvcc 13.2 installed on the pod | 165.2 (fp32 accumulate) | 1008 | [Ada architecture whitepaper](https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf), appendix table | max 3105 / 10501; 2520 / 10251 after the throughput sweep; clocks cannot be locked (no permission) | blocked (`ERR_NVGPUCTRPERM`) |
| HW-2 | Runpod pod (Community Cloud, 2026-12-05; set up but not used for M5, see docs/GPU_LOG.md session 5) | NVIDIA GeForce RTX 3090 (24 GB) | 580.65.06 | 13.0 (driver); PyTorch 2.15.0+cu132; nvcc 13.2 installed on the pod | not entered (no MFU or peak-relative claim is made on HW-2) | not entered | — | recorded with each result | not checked |

Notes:
- HW-0 runs the CPU tests and the PyTorch reference model only. Nothing measured on it is a GPU performance claim.
- HW-1 peaks were entered before first use, so that the session scripts can compute
  MFU. The measured columns were filled in on 2026-12-05 (results/2026-12-05-rtx4090/env.txt).
  The 165.2 and 1008 figures were at first taken from a third-party copy of the whitepaper.
- **2026-12-05, check against the source:** the whitepaper (NVIDIA Ada GPU Architecture,
  V2.02, downloaded from the link in the table; SHA-256 of the PDF `7cbe859b…0805ed1`), Appendix A,
  Table 2 "GeForce RTX 4090 vs RTX 3090 Ti vs 2080 Ti" (pages 29–30), gives for the RTX 4090:
  Peak BF16 Tensor TFLOPS with FP32 Accumulate **165.2**/330.4 (the second figure is with the
  sparsity feature, footnote 2); Peak FP16 Tensor TFLOPS with FP16 Accumulate 330.3/660.6;
  Memory Interface 384-bit, Memory Clock (Data Rate) 21 Gbps, Memory Bandwidth **1008 GB/sec**.
  Both values used here are confirmed; nothing changes. Footnote 1: peak rates are based on the
  GPU Boost Clock, **2520 MHz** for the RTX 4090.
- HW-1: the SM clock is allowed to exceed the 2520 MHz boost clock the peak assumes
  (`nvidia-smi` reports a maximum of 3105 MHz; 2520 MHz was read at the end of the first
  throughput sweep). While it runs faster than 2520 MHz the real peak is higher, so MFU against
  165.2 TFLOP/s can overstate efficiency by up to the clock ratio; the clocks recorded with each
  result bound this.
- HW-1 clocks are not locked (the pod does not allow it), so timings include boost-clock
  variation; the measured clocks are recorded with every result.
- HW-1: 165.2 TFLOP/s is the GeForce rate for bf16 with fp32 accumulation (what cuBLAS and
  PyTorch autocast use); the fp16-accumulate rate is twice that and is not used here.
- HW-1, session 2 (2026-12-05): a different Runpod Secure Cloud pod (EU-RO-1) with the same GPU
  model, driver (595.112.07) and CUDA (13.2); results from it carry the HW-1 ID and name the
  data center. Comparisons across the two pods (for example R-020 against R-007) cross
  machines and are marked as such.
