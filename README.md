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
| M1: PyTorch reference model, data pipeline, training loop | CPU part done; GPU baselines pending |
| M2: elementwise and reduction kernels (CUDA + Triton) | not started |
| M3: GEMM study and FlashAttention-style attention | not started |
| M4: integration and equivalence test | not started |
| M5: main training run and evaluation | not started |
| M6: write-up | not started |

No performance or training results yet. Reference points measured so far: the released GPT-2
small weights loaded into this model reproduce the Hugging Face logits (R-001) and score
38.2% ARC-Easy (acc_norm), 61.9% PIQA (acc_norm) and 32.6% LAMBADA with this evaluation code
(R-004 to R-006).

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
