# Design

This document fixes the model, the kernels, the numerics and the test tolerances **before** any
kernel is written or tested. Changes after a test has been run are recorded in the change log at
the bottom with their date and reason; tolerances are never loosened to make a test pass.

## 1. Model

A GPT-2-small-shaped decoder-only transformer.

| Setting | Value |
|---|---|
| Layers `L` | 12 |
| Heads `H` | 12 |
| Model width `d` | 768 (head size 64) |
| Context `T` | 1024 |
| Vocabulary | 50,257 GPT-2 BPE tokens (`tiktoken` `gpt2`), padded to **50,304** (multiple of 64) |
| Block | pre-LayerNorm: `x = x + attn(ln1(x))`, `x = x + mlp(ln2(x))`, final LayerNorm |
| MLP | `d → 4d → d`, GELU (tanh approximation, as in GPT-2) |
| Embeddings | learned token and position embeddings; LM head tied to the token embedding |
| Biases | in all linear layers and LayerNorms |
| Dropout | none |
| Init | normal(0, 0.02) for weights and embeddings; residual output projections scaled by `1/sqrt(2L)`; biases 0; LayerNorm weight 1 |

The padded logit columns (50,257 – 50,303) are real parameters of the tied embedding but no
target ever uses them; the training loss pushes their logits down. Padding exists only so the
LM-head GEMM has a friendly shape.

**Parameter count.** With vocabulary `V`, context `T`, width `d` and `L` layers:

```
N = V·d + T·d + L·(12d² + 13d) + 2d
```

per layer: `ln1` 2d, `qkv` 3d²+3d, attention output d²+d, `ln2` 2d, `fc` 4d²+4d, MLP output 4d²+d.
For `V = 50,304`: **N = 124,475,904**. For the unpadded `V = 50,257`: 124,439,808 (GPT-2 small).
`tests/test_model.py` checks the model against this formula.

## 2. Ops and backends

Every op below exists in three interchangeable **backends**, selected per op at run time:

* `torch`: plain PyTorch. This is the reference model and the baseline.
* `cuda`: hand-written CUDA C++ kernels, built as a PyTorch extension (`csrc/`).
* `triton`: Triton kernels (`gptk/triton_ops/`).

| Op | Forward | Backward | Notes |
|---|---|---|---|
| `gelu` | `y = gelu_tanh(x)` | `dx` | after the MLP `fc` GEMM |
| `bias_residual` | `out = residual + (y + bias)` | `dresidual`, `dy`, `dbias` | after both output projections; the GEMM itself runs without bias |
| `layernorm` | `y`, saves mean and rstd | `dx`, `dγ`, `dβ` | |
| `cross_entropy` | mean loss over the vocabulary, fused with softmax; never writes the full softmax | `dlogits` | ignores padded columns via targets only |
| `attention` | causal, head size 64; tiled with online softmax; saves log-sum-exp | recomputes the T×T scores; never stores them | FlashAttention-style |
| `adamw` | one fused step over all parameters | — | fp32 master weights and state |

All three backends use the same autograd wrapper shape (`torch.autograd.Function` per op), so the
test suite is written once and parametrized over backends: CUDA and Triton face identical tests.

**Matrix multiplies** (QKV, output projections, MLP, LM head) use cuBLAS/cuBLASLt through
`torch.matmul` in every backend. Separately, a GEMM study compares a hand-written CUDA GEMM
(shared-memory tiling → register blocking → tensor-core `mma.sync`), an autotuned Triton GEMM and
cuBLAS on the model's real shapes. A custom GEMM is used in training only if it beats cuBLAS on
those shapes, which is not expected.

**Reference implementations for tests** are separate from the `torch` backend: they compute in
fp64 with the most literal formula (for example, attention as an explicit masked softmax), so a
shared bug between the `torch` backend and a kernel cannot hide.

## 3. Numerics

Training uses mixed precision that mirrors `torch.autocast(dtype=torch.bfloat16)` on CUDA:

* **Master weights, gradients and AdamW state:** fp32.
* **GEMMs:** bf16 inputs, fp32 accumulation (cuBLAS default for bf16).
* **Residual stream:** fp32 (as under autocast, where `fp32 + bf16 → fp32`).
* **LayerNorm:** input in the residual-stream dtype; mean and variance accumulated in fp32;
  output bf16 when feeding a GEMM.
* **GELU, attention:** bf16 storage; all internal accumulation (softmax sums, dot products,
  running max) in fp32.
* **Cross-entropy:** logits bf16 in, max/log-sum-exp in fp32, loss fp32.

The custom backends keep **the same dtype at every op boundary as the `torch` backend under
autocast**, so `torch` vs `cuda` vs `triton` is a like-for-like comparison. Each kernel also has
an all-fp32 mode used for the fp32 correctness tests.

On CPU (Mac development and CI) the model runs in fp32 with no autocast; the bit-exact resume
test runs there.

## 4. Correctness tests and tolerances

### 4.1 Error measure

For an output `y` computed in dtype `D` and an fp64 reference `r` computed from **the same
inputs** (the `D` inputs upcast to fp64), define

* `max_err(y) = max |y − r|`
* `rel_l2(y) = ‖y − r‖₂ / ‖r‖₂` (only when `‖r‖₂ > 0`)

### 4.2 Pass condition

A custom kernel output `y_k` passes if, for **both** measures,

```
err(y_k) ≤ 2 · err(y_torch) + floor_D · scale
```

where `y_torch` is PyTorch's own result in the same dtype `D` on the same inputs, against the same
fp64 reference. Reasoning:

* The bound is relative to PyTorch's own error, so it adapts to each op's conditioning instead of
  being a guessed constant, which is what the plan requires for bf16.
* The factor **2** allows a different but equally valid summation order (a tree reduction instead
  of a sequential one gives a comparable, not identical, rounding error).
* The floor covers ops where PyTorch is exact on some inputs (error 0), which would otherwise
  demand bit-identical output. `scale = max(1, max |r|)` for `max_err` and `1` for `rel_l2`.

| Dtype `D` | `floor_D` | Meaning |
|---|---|---|
| fp32 | 2⁻²⁰ ≈ 9.5e-7 | 8 units in the last place of fp32 (ε = 2⁻²³) |
| bf16 | 2⁻⁷ ≈ 7.8e-3 | 1 unit in the last place of bf16 (ε = 2⁻⁷); output rounding alone gives ½ |

For **backward passes**, the reference is fp64 autograd through the fp64 reference forward, and
the same rule applies to every gradient (`dx`, `dγ`, `dβ`, `dbias`, `dq`, `dk`, `dv`, …).

For **AdamW**, the reference is an fp64 implementation of the step; `y_torch` is
`torch.optim.AdamW` (fp32, non-fused) on the same parameters, gradients and state, and the rule
applies to the updated parameters and both moment buffers after 1 and after 10 steps.

For the **loss** (cross-entropy), the scalar must satisfy the same rule.

### 4.3 Inputs

Each kernel is tested on:

* random shapes, including sizes that are not multiples of the block or tile size (for example
  rows of 1, 3, 127, 769 and width 50,257);
* one row; a very wide row (50,304); the real model shapes;
* all-zero inputs; large-magnitude inputs (values around ±1e4 for LayerNorm and softmax, which
  break a naive softmax without max subtraction);
* for attention: sequence lengths 1, 17, 64, 127, 1024 and head size 64 (plus 32 and 128 to check
  generality); causal masking at non-tile-multiple lengths.

Random inputs are drawn with a fixed seed per test case, so failures reproduce.

### 4.4 Test the tests

For every major kernel, a small bug is planted on purpose (wrong index, missing
`__syncthreads()`/barrier, off-by-one mask) and the suite must fail. The number of planted bugs
caught is logged in `RESULTS_LOG.md`, and `git diff` must be clean afterwards.

### 4.5 Memory checking

The CUDA tests run under `compute-sanitizer` with `memcheck`, `racecheck`, `initcheck` and
`synccheck`, and must report zero errors.

## 5. Performance measurement

* **Timing:** CUDA events; at least 10 warm-up runs, then at least 20 timed runs. Report the
  median with min and max; never the best run alone.
* **Clocks:** locked if the provider allows it; otherwise the `nvidia-smi` clocks are recorded
  before and after each benchmark.
* **Achieved memory bandwidth** (memory-bound kernels): `bytes_read + bytes_written` (the minimum
  each kernel must move, stated per kernel in the benchmark code) divided by the median time, as
  a percentage of the datasheet peak in `docs/HARDWARE.md`.
* **Compute throughput** (GEMM, attention): FLOPs as defined below divided by time, as a
  percentage of the datasheet dense bf16 tensor peak.
* **Baselines:** PyTorch eager and `torch.compile` (default mode) on the same inputs.
* Each reported number records the GPU, driver, CUDA version and commit.

### 5.1 Model FLOPs and MFU

FLOPs per token for one training step (forward + backward):

```
F = 6 · N_matmul + 12 · L · T · d
```

* `N_matmul = N − T·d` (all parameters except the position embedding, which is a lookup; the
  token embedding counts because the tied LM head is a `d × V` GEMM).
* `12 · L · T · d`: the attention score and value products, `2 · 2 · T · d` FLOPs per token per
  layer forward and twice that backward. This counts the full T×T matrices, the usual convention
  (PaLM, nanoGPT), although causal attention only needs half of them. Results state this.

For the padded model `N_matmul = 123,689,472`, so `F = 742,136,832 + 113,246,208 = 855,383,040`
FLOPs per token.

```
MFU = F · (tokens / s) / (datasheet dense bf16 tensor peak, FLOP/s)
```

Peaks come from NVIDIA datasheets, cited in `docs/HARDWARE.md`.

## 6. Training setup (reference values; the token budget is fixed after M1 measurements)

| Setting | Value |
|---|---|
| Optimizer | AdamW, β = (0.9, 0.95), ε = 1e-8, weight decay 0.1 on parameters with ≥ 2 dimensions only (see below) |
| Learning rate | 6e-4 peak, linear warmup, cosine decay to 10% of peak |
| Gradient clipping | global norm 1.0 |
| Batch | 524,288 tokens per step (micro-batch × 1024 × accumulation steps) |
| Precision | bf16 autocast on CUDA, fp32 elsewhere |
| Validation | fixed held-out shard, fixed windows, every K steps |

Weight decay applies to every parameter with 2 or more dimensions (all linear weights and both
embedding tables), and not to biases or LayerNorm parameters, as in GPT-2-style training setups.

The token budget is chosen after the first GPU session from measured throughput and the GPU
budget, and the arithmetic is written here before the main run.

## 7. Data

FineWeb-Edu (Hugging Face `HuggingFaceFW/fineweb-edu`, `sample-10BT`, pinned revision), tokenized
once with the GPT-2 BPE. Each document is preceded by the end-of-text token (50256). Tokens are
stored as little-endian uint16 in shards; shard 0 is the validation shard and is never trained
on. Shard names, sizes, token counts and SHA-256 hashes are in `data/MANIFEST.md`.

**Batches are a pure function of (seed, step).** The training tokens are cut into non-overlapping
windows of `T + 1` tokens (inputs and shifted targets). A seeded permutation orders the windows;
micro-batch `m` of step `s` takes rows `(s · A + m) · B … + B − 1` of that order, where `A` is the
number of accumulation steps and `B` the micro-batch size. Resuming therefore needs only the step
number, so it is exact by construction; the checkpoint also stores the seed and window count to
detect a changed dataset.

## Change log

| Date | Change | Reason |
|---|---|---|
| 2026-12-03 | Initial version | — |
