# gpt-kernels

A GPT-2-small language model (124M parameters) trained from scratch on a single NVIDIA GPU, with
the forward and backward passes running on kernels written for this project, in **CUDA** and in
**Triton**: GELU, fused bias + residual, LayerNorm, fused softmax + cross-entropy, fused AdamW and
FlashAttention-style causal attention. Large matrix multiplies use cuBLAS; a separate study
compares hand-written CUDA and Triton GEMMs with it.

The point of the project is measurement and verification:

1. **Correctness.** Every kernel is checked against fp64 references with tolerances written down
   before testing ([docs/DESIGN.md](docs/DESIGN.md)), and whole training runs with each backend are
   compared against a pure-PyTorch run under a pre-registered equivalence test.
2. **Speed.** Per-kernel speed against PyTorch eager and `torch.compile`, achieved bandwidth or
   compute as a fraction of peak, and whole-run tokens/s and MFU.
3. **A trained model.** Validation loss, ARC-Easy, PIQA and LAMBADA accuracy, and samples,
   against a PyTorch baseline trained the same way.

Every reported number comes from a logged run in [RESULTS_LOG.md](RESULTS_LOG.md).

## Status

| Milestone | State |
|---|---|
| M0: repository, CI, design document | done |
| M1: PyTorch reference model, data pipeline, training loop | done (GPU baselines R-007) |
| M2: elementwise and reduction kernels (CUDA + Triton) | kernels written, tested, sanitized and benchmarked (R-009 to R-013); profiling pending (counters blocked on Runpod, R-008) |
| M3: GEMM study and FlashAttention-style attention | verified on the GPU (R-015 to R-020): every kernel test passes, sanitizers clean, 22/22 planted bugs caught. Triton attention within 10% of SDPA; Triton GEMM matches cuBLAS. The first CUDA attention was 13–25× slower than SDPA; the rewrite passes every GPU check (R-024, R-027) and takes 9.5–19× less time, 1.3× the time of SDPA (R-027) |
| M4: integration and equivalence test | done (R-028), negative result: with the pre-registered test ([docs/M4_EQUIVALENCE.md](docs/M4_EQUIVALENCE.md)), neither custom backend is shown equivalent to PyTorch within ±0.02 nats. Mean final-loss differences are small (CUDA −0.004, Triton −0.002 nats; 90% CIs [−0.0203, +0.0116] and [−0.0365, +0.0333]), but 3 seeds are too few for this margin. 3 of the 10 runs were rerun on a second machine after a GPU failure (recorded deviation) |
| M5: main training run and evaluation | done (R-029 to R-031): two 2.52B-token runs on one RTX 4090, PyTorch baseline and custom CUDA kernels. Final validation loss 3.3138 (baseline) and 3.3113 (CUDA); evaluation scores within each other's 95% intervals; the CUDA run is 6.8% slower than the compiled baseline. One run per arm, so no claim of equivalence or difference |
| M6: write-up | not started |

Measured so far (RTX 4090; every number traces to a row in RESULTS_LOG.md):

- The released GPT-2 small weights loaded into this model reproduce the Hugging Face logits
  (R-001) and score 38.2% ARC-Easy (acc_norm), 61.9% PIQA (acc_norm) and 32.6% LAMBADA with
  this evaluation code (R-004 to R-006).
- PyTorch baseline training throughput: 98k tokens/s eager, 127k with `torch.compile`
  (MFU 65.8%) (R-007).
- The CUDA and Triton kernels pass every correctness test (R-009), compute-sanitizer reports
  no errors (R-010), and all 11 bugs planted in their sources are caught (R-011).
- With them, eager training runs at 121k (CUDA) and 122k (Triton) tokens/s and uses 7.6 GiB
  less memory, still 4–5% behind `torch.compile`; the hand-written CUDA kernels are no faster than
  `torch.compile` on every op so far, Triton within 3% (R-012, R-013).
- Attention and GEMMs (R-015 to R-020): every kernel test passes on the GPU and all 22 planted
  bugs are caught. The Triton attention runs within 10% of PyTorch's SDPA (forward 9% faster,
  backward 10% slower), and a whole training step with all-Triton ops reaches 119k tokens/s in
  eager mode. The autotuned Triton GEMM matches cuBLAS on the model's shapes; the hand-written
  CUDA GEMMs reach 3%, 18–20% and 49–70% of peak (tiled, register-blocked, `mma.sync`). The
  first CUDA attention was 13–25× slower than SDPA (a negative result). Rewritten in the
  FlashAttention-2 style (scores kept in registers as `mma.sync` fragments), it passes every GPU
  test, sanitizer and planted bug (R-024, R-027) and takes 0.32 / 1.28 ms forward / backward
  against 6.08 / 12.13 ms before (R-027; SDPA 0.25 / 0.95).
- M4 equivalence (R-028, a negative result): after 200 steps, CUDA and Triton final validation
  losses differ from PyTorch by −0.004 and −0.002 nats on average over 3 seeds, but the 90%
  intervals ([−0.0203, +0.0116] and [−0.0365, +0.0333]) do not fit inside the pre-registered
  ±0.02 margin, so equivalence is not shown for either.
- Runs with the custom kernels are bit-reproducible on the GPU, and resuming from a checkpoint
  is exact for them (R-021).
- M5 (R-030, R-031): GPT-2 small trained from scratch on 2.52B tokens of FineWeb-Edu, once with
  PyTorch (`torch.compile`) and once with the custom CUDA kernels. Final validation loss 3.3138 vs
  3.3113 nats; ARC-Easy 48.0% vs 47.2% (acc, chance 25%), PIQA 60.3% vs 61.3% (acc_norm),
  LAMBADA 18.7% vs 18.8%; 118k vs 110k tokens/s (MFU 61% vs 57%), 6.0 h vs 6.4 h. With one run
  per arm these are descriptive; the loss gap (0.0025) is smaller than the run-to-run spread seen
  in M4. Fixed-prompt samples from both models are in
  [results/2026-12-05-rtx4090-s5/](results/2026-12-05-rtx4090-s5/).

## Layout

```
csrc/      CUDA kernels and bindings
gptk/      Python package: model, op registry and backends, data, training
tests/     correctness tests (CPU tests run in CI; GPU tests run on rented machines)
bench/     micro-benchmarks and training-throughput benchmarks
scripts/   data preparation, CUDA compile check, repository checks
results/   raw outputs of logged runs (small text and CSV)
docs/      design, hardware, GPU log
```

## Running the CPU part

```bash
uv sync
uv run pytest -q
```

Prepare a dataset (FineWeb-Edu, pinned revision; hashes go to `data/MANIFEST.md`):

```bash
uv run --extra data python scripts/prepare_data.py --out data/fineweb_edu --total-tokens 2600000000
```

Train (bf16 autocast on CUDA, fp32 on CPU):

```bash
uv run python -m gptk.train --data data/fineweb_edu --out runs/baseline
```

Each op can run on a different backend, for example `--ops cuda,attention=torch`.

## Contributing

Install the repository hooks once per clone:

```bash
git config core.hooksPath scripts/hooks
```

## Related work

This project follows ideas from Andrej Karpathy's [llm.c](https://github.com/karpathy/llm.c)
(GPT-2 training in raw C/CUDA) and [nanoGPT](https://github.com/karpathy/nanoGPT), from
[FlashAttention](https://arxiv.org/abs/2205.14135) (Dao et al.) and from the
[Triton](https://triton-lang.org) tutorials. No code is copied from them; where an idea came from
one of them, the code says so.

## License

MIT
