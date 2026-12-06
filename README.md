# gpt-kernels

A GPT-2-small language model (124M parameters) trained from scratch on a single NVIDIA RTX 4090,
with the forward and backward passes running on kernels written for this project, in **CUDA**
and in **Triton**: GELU, fused bias + residual, LayerNorm, fused softmax + cross-entropy, fused
AdamW and FlashAttention-style causal attention. Large matrix multiplies use cuBLAS; a separate
study compares hand-written CUDA and Triton GEMMs with it.

The point of the project is measurement and verification:

1. **Correctness.** Every kernel is checked against fp64 references with tolerances written down
   before testing ([docs/DESIGN.md](docs/DESIGN.md)), under compute-sanitizer, and against bugs
   planted on purpose to show that the tests catch them. Whole training runs with each backend
   are compared against a pure-PyTorch run under a pre-registered equivalence test.
2. **Speed.** Per-kernel speed against PyTorch eager and `torch.compile`, achieved bandwidth or
   compute as a fraction of peak, and whole-run tokens/s and MFU.
3. **A trained model.** Two 2.52B-token runs, one with PyTorch and one with the custom CUDA
   kernels: validation loss, ARC-Easy, PIQA and LAMBADA accuracy, and samples.

Every number below comes from a logged run in [RESULTS_LOG.md](RESULTS_LOG.md) (IDs such as
R-030), with its raw output under [results/](results/). Negative results are reported as such.

## Key results

| What | Result | Log |
|---|---|---|
| Kernel correctness | CUDA and Triton pass every kernel test against fp64 references (fp32 and bf16, edge shapes, model shapes); full suite 412 passed, 0 failed on the GPU | R-009, R-015, R-024, R-029 |
| Memory safety | compute-sanitizer memcheck, racecheck, synccheck and initcheck: 0 errors in the project's kernels | R-010, R-016, R-027 |
| Do the tests catch bugs? | 22 / 22 bugs planted in the kernel sources (off-by-one bounds, missing `__syncthreads`, missing online-softmax rescale, dropped GEMM tile, ...) are caught | R-017, R-027 |
| Elementwise and reduction kernels | Triton within 3% of `torch.compile` on every op; the CUDA kernels are slower than or equal to `torch.compile` on every op (up to 15% slower), at 42–89% of peak bandwidth | R-012 |
| GEMM study | autotuned Triton matches cuBLAS (94–102% vs 90–99% of peak); hand-written CUDA reaches 3% (shared-memory tiles), 18–20% (register blocking), 49–70% (`mma.sync` tensor cores) | R-019 |
| Attention (B 16, H 12, T 1024, D 64) | forward / backward: SDPA 0.25 / 0.95 ms, Triton 0.23 / 1.12, CUDA 0.32 / 1.28 ms. The first CUDA version took 6.08 / 12.13 ms; the rewrite (scores kept in `mma.sync` register fragments) takes 19× / 9.5× less time | R-018, R-027 |
| Training throughput (M5 runs) | PyTorch + `torch.compile` 118,078 tok/s (MFU 61.1%); custom CUDA kernels 110,098 tok/s (57.0%), 6.8% slower | R-030, R-031 |
| Equivalence after 200 steps (M4, 3 seeds) | mean loss difference vs PyTorch: CUDA −0.0044, Triton −0.0016 nats, but the 90% intervals do not fit the pre-registered ±0.02 margin: **equivalence not shown** for either | R-028 |
| Trained model (M5, 2.52B tokens) | final validation loss: PyTorch 3.3138, CUDA kernels 3.3113 nats | R-030, R-031 |
| Downstream evaluation (M5) | ARC-Easy acc 48.0% vs 47.2% (chance 25%); PIQA acc_norm 60.3% vs 61.3% (chance 50%); LAMBADA 18.7% vs 18.8%; each pair within each other's 95% interval | R-030, R-031 |
| Reproducibility | runs on the custom kernels are bit-reproducible, and resuming from a checkpoint is exact for them; a fresh machine following the steps below rebuilt the data (27 / 27 shards match), passed the full test suite and repeated a logged 200-step run bit for bit on a second host | R-021, R-029, R-032 |
| GPU cost | $7.41 for all sessions (about 20 hours on rented RTX 4090s) | [docs/GPU_LOG.md](docs/GPU_LOG.md) |

For reference, the released GPT-2 small weights loaded into this model reproduce the Hugging
Face logits (R-001) and score 38.2% ARC-Easy (acc_norm), 61.9% PIQA (acc_norm) and 32.6% LAMBADA
with the same evaluation code (R-004 to R-006). The models trained here saw different data
(2.5B tokens of FineWeb-Edu) and score 41.9–43.7% ARC-Easy acc_norm, so this is a reference
point, not a like-for-like comparison.

## Figures

All figures are drawn from the committed raw results by
[scripts/make_figures.py](scripts/make_figures.py); each one names its log IDs.

**Training curves (M5).** The two runs track each other over the whole run; the gap at the end
(0.0025 nats) is smaller than the run-to-run spread of the PyTorch baseline measured in M4
(0.0135).

![M5 loss curves](docs/figures/m5_loss.png)

**Elementwise and reduction kernels.** Achieved bandwidth as a fraction of the 4090's 1008 GB/s.
Unfused PyTorch cross-entropy writes out the full softmax and reaches 12–15%; every fused version
is near 90%.

![Kernel bandwidth](docs/figures/kernels_bandwidth.png)

**GEMM study.** Moving from register blocking to tensor-core `mma.sync` is the largest single
gain. What makes up the remaining gap to cuBLAS was not measured (no profiler counters, R-008).

![GEMM study](docs/figures/gemm.png)

**Attention.** The first CUDA version used WMMA; the rewrite keeps the scores in registers in
the FlashAttention-2 style.

![Attention](docs/figures/attention.png)

**Whole-step throughput by backend mix.** Compiled PyTorch with Triton attention is the fastest
mix measured in this session (122.6k tok/s); all-CUDA runs at about 113k, 11% below the
compiled-PyTorch figure of R-007, which was measured on another host.

![Throughput](docs/figures/throughput.png)

**M4 equivalence test.** Both means are close to 0, but 3 seeds leave intervals too wide for the
pre-registered margin; the pre-registration listed this as a known power limit.

![M4 equivalence](docs/figures/m4_equivalence.png)

## How it fits together

```mermaid
flowchart LR
    data["FineWeb-Edu shards<br/>(pinned revision, SHA-256 manifest)"] --> train["gptk/train.py<br/>bf16 autocast, grad accumulation,<br/>checkpoints, exact resume"]
    train --> model["gptk/model.py<br/>GPT-2 small"]
    model --> registry["op registry<br/>--ops cuda,attention=torch"]
    registry --> torch["torch backend<br/>(reference and baseline)"]
    registry --> cuda["CUDA backend<br/>csrc/*.cu via a PyTorch extension"]
    registry --> triton["Triton backend<br/>gptk/ops/triton_ops.py"]
    model -->|"matmuls"| cublas["cuBLAS"]
    tests["tests/: fp64 references,<br/>tolerances fixed in advance,<br/>planted bugs, sanitizers"] -.-> cuda
    tests -.-> triton
    train --> evals["gptk/evaluate.py<br/>ARC-Easy, PIQA, LAMBADA"]
```

Each op (GELU, bias + residual, LayerNorm, cross-entropy, attention, AdamW) has a `torch`, a
`cuda` and a `triton` implementation behind the same `torch.autograd.Function` interface, so one
test suite covers all backends and any op can be switched at run time
([docs/DESIGN.md](docs/DESIGN.md), section 2).

## Status

| Milestone | State |
|---|---|
| M0: repository, CI, design document | done |
| M1: PyTorch reference model, data pipeline, training loop | done (R-001 to R-008) |
| M2: elementwise and reduction kernels (CUDA + Triton) | done (R-009 to R-013); profiler counters unavailable on the rented GPUs (R-008) |
| M3: GEMM study and FlashAttention-style attention | done (R-015 to R-020, R-023, R-024, R-027) |
| M4: integration and equivalence test | done (R-028), negative result: equivalence not shown with 3 seeds |
| M5: main training runs and evaluation | done (R-029 to R-031) |
| M6: write-up and final reproduction | done: this README, the figures, [docs/RESUME_BULLETS.md](docs/RESUME_BULLETS.md) and a reproduction on a fresh machine (R-032) |

## Limitations

- **One run per arm in M5.** The comparison of the two trained models is descriptive; no claim
  of equivalence or difference is made from it.
- **M4 is underpowered.** With 3 seeds the intervals are wider than the ±0.02-nat margin, so
  equivalence is not shown even though both mean differences are near zero (R-028).
- **The custom kernels do not beat `torch.compile`.** The CUDA backend is 6.8% slower over the
  full M5 run; Triton is close to `torch.compile` but not faster overall.
- **No profiler counters.** Nsight Compute counters are blocked on the rented machines (R-008),
  so explanations of kernel speed (bank conflicts, occupancy) are reasoned, not measured. GPU
  clocks could not be locked either.
- **Shared hosts.** Several benchmarks ran on Community Cloud hosts that were also running other
  work (R-027 notes a load average near 300), and runs moved between hosts after GPU failures;
  each result names its host's driver.
- **One GPU architecture.** All GPU tests ran on the RTX 4090 (sm_89).
- **Attention memory scaling** (planned as a figure) was not measured.
- **Evaluation.** HellaSwag was replaced by ARC-Easy, PIQA and LAMBADA after its source
  repository was taken down (DESIGN.md section 8).

## Layout

```
csrc/      CUDA kernels and bindings
gptk/      Python package: model, op registry and backends, data, training, evaluation
tests/     correctness tests (CPU tests run in CI; GPU tests run on rented machines)
bench/     micro-benchmarks and training-throughput benchmarks
scripts/   data preparation, figures, samples; GPU session scripts in scripts/gpu/
results/   raw outputs of logged runs (small text and CSV)
docs/      design, hardware, GPU log and runbook, M4 pre-registration, figures
```

## Reproducing

**On a Mac or any CPU machine** (CPU tests, data preparation, figures, samples):

```bash
uv sync
uv run pytest -q
```

Prepare the training data (FineWeb-Edu, pinned revision; every shard is checked against
`data/MANIFEST.md`):

```bash
uv run --extra data python scripts/prepare_data.py --out data/fineweb_edu --total-tokens 2600000000
```

Redraw the figures from the committed results:

```bash
uv run --extra plots python scripts/make_figures.py
```

**On an NVIDIA GPU** (Linux, CUDA 13.2 toolkit to match the locked PyTorch build), follow
[docs/GPU_RUNBOOK.md](docs/GPU_RUNBOOK.md). The session scripts run what a milestone needs and
write raw outputs under `results/`:

```bash
uv sync --extra gpu --extra data
scripts/gpu/env_check.sh results/<dir>
scripts/gpu/data_on_pod.sh results/<dir>
scripts/gpu/m3.sh HW-1 results/<dir>
scripts/gpu/session5.sh results/<dir>
```

`m3.sh` runs the full test suite, compute-sanitizer, the planted-bug check and the attention,
GEMM and throughput benchmarks; `session5.sh` runs the tests, the resume rehearsal and both M5
runs (about 13 h on an RTX 4090). A single training run:

```bash
uv run python -m gptk.train --data data/fineweb_edu --out runs/baseline
```

Each op can run on a different backend, for example `--ops cuda,attention=torch`. Samples from a
checkpoint (fixed prompts, seed and temperature):

```bash
uv run python scripts/sample.py --checkpoint runs/m5_cuda/ckpt.pt --out samples.txt
```

## Contributing

Install the repository hooks once per clone:

```bash
git config core.hooksPath scripts/hooks
```

## Related work

This project follows ideas from Andrej Karpathy's [llm.c](https://github.com/karpathy/llm.c)
(GPT-2 training in raw C/CUDA) and [nanoGPT](https://github.com/karpathy/nanoGPT), from
[FlashAttention](https://arxiv.org/abs/2205.14135) and
[FlashAttention-2](https://arxiv.org/abs/2307.08691) (Dao et al.) and from the
[Triton](https://triton-lang.org) tutorials. No code is copied from them; where an idea came from
one of them, the code says so.

## License

MIT
