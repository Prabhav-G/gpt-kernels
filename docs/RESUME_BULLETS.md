# Resume bullets

Conservative bullets for this project, grouped by the kind of role. Every number traces to a row
in [RESULTS_LOG.md](../RESULTS_LOG.md) (IDs in brackets) or to [GPU_LOG.md](GPU_LOG.md). Pick two
to four; do not round numbers up or drop the qualifiers.

## GPU / kernel engineering

- Wrote CUDA and Triton kernels for GPT-2 training (GELU, fused bias + residual, LayerNorm,
  fused softmax + cross-entropy, fused AdamW, FlashAttention-style causal attention, forward and
  backward) and trained a 124M-parameter model on them end to end on one RTX 4090 [R-031].
- Rewrote a CUDA tensor-core attention kernel in the FlashAttention-2 style (scores held in
  `mma.sync` register fragments), cutting forward / backward time from 6.08 / 12.13 ms to
  0.32 / 1.28 ms (19× / 9.5×), within 1.3× of PyTorch SDPA [R-018, R-027].
- Built a GEMM study from shared-memory tiling (3% of peak) through register blocking (18–20%)
  to tensor-core `mma.sync` (49–70%), alongside an autotuned Triton GEMM that matched cuBLAS on
  the model's shapes [R-019].
- The fused CUDA and Triton cross-entropy kernels reach 86–92% of peak memory bandwidth against 12–15% for unfused
  PyTorch [R-012].

## ML infrastructure

- Built a training stack where each op runs on a PyTorch, CUDA or Triton backend chosen at run
  time, with bit-reproducible runs and exact checkpoint resume for the custom kernels
  [R-021, R-029].
- Ran two 2.52B-token GPT-2-small training runs (PyTorch and custom CUDA kernels) on rented
  GPUs: final validation loss 3.3138 vs 3.3113, throughput 118k vs 110k tokens/s (MFU 61% vs
  57%); GPU time for the whole project cost $7.41 [R-030, R-031; GPU_LOG].
- Reproduced the project from a clean clone on a new machine: data rebuilt and checked against
  its SHA-256 manifest, full test suite passed, and a logged training run repeated bit for bit
  on a different host [R-032].
- Pre-registered an equivalence test (±0.02 nats, 3 seeds) for the custom backends and reported
  the negative result: mean differences near zero, but equivalence not shown at that sample
  size [R-028].
- Diagnosed rented GPUs that listed as healthy but failed CUDA initialisation (a faulted GPU
  awaiting a host reboot) and added a two-minute check that deletes such machines before any work
  starts [GPU_LOG, session 5].

## Software engineering / testing

- Tested every kernel against fp64 reference implementations with tolerances fixed before
  testing; 412 tests pass on the GPU across three backends [R-009, R-029].
- Showed the tests catch real faults: 22 of 22 bugs planted in the kernel sources (off-by-one
  bounds, missing barriers, missing softmax rescale, dropped GEMM tiles) were detected [R-017,
  R-027]; compute-sanitizer memcheck, racecheck, synccheck and initcheck report 0 errors
  [R-010, R-016, R-027].
- Kept an append-only results log with commit, hardware, command and raw output for every
  number, including negative results such as a first attention kernel 13–25× slower than
  PyTorch's [R-018].
